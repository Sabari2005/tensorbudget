import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .checkpoint import checkpoint_output, file_digest, resolve_checkpoint
from .common import BudgetError, GIB, MIB, integer, read_document, write_document
from .estimate import estimate
from .execution import _input_fingerprints, _rss
from .hardware import DeviceProfile
from .planner import seal
from .runtime_identity import torch_runtime_identity
from .schema import Workload

_SCHEMA="tensorbudget.distributed.plan.v1"


def distributed_plan(workload,world_size,profile=None):
    world=integer(world_size,"world_size",2,8)
    w=Workload.parse(workload.data if isinstance(workload,Workload) else workload)
    data=w.data
    if data["model"]["kind"]!="torch_mlp" or data["model"]["device"]!="cpu" or data["task"]["mode"]!="train":
        raise BudgetError("distributed execution currently supports explicit PyTorch CPU MLP training")
    profile=profile or DeviceProfile.detect()
    host=w.host_budget_bytes
    available=profile.effective_available_bytes
    limit=max(0,min(host,available)-int(data["budget"]["headroom_gib"]*GIB)) if available is not None else 0
    candidates=[]
    logical=data["task"]["effective_batch"]
    if len(data["permitted"]["dtypes"])*len(data["permitted"]["micro_batches"])>128:
        raise BudgetError("candidate space exceeds 128 configurations")
    for dtype in data["permitted"]["dtypes"]:
        for micro in sorted(data["permitted"]["micro_batches"],reverse=True):
            if logical%(world*micro):
                continue
            per_rank=estimate(w,dtype,micro)["peak_bytes"]
            total=world*per_rank+64*MIB
            status="ESTIMATED"
            if profile.os!="Linux" or available is None:
                status="UNCERTAIN"
            elif total>limit or world>profile.effective_cores:
                status="INFEASIBLE"
            candidates.append({"id":f"{dtype}-mb{micro}-r{world}","dtype":dtype,"micro_batch":micro,
                               "per_rank_batch":logical//world,"accumulation_steps":logical//(world*micro),
                               "per_rank_estimated_bytes":per_rank,"aggregate_estimated_bytes":total,"status":status})
    status="ESTIMATED" if any(c["status"]=="ESTIMATED" for c in candidates) else "UNCERTAIN" if any(c["status"]=="UNCERTAIN" for c in candidates) else "INFEASIBLE"
    return seal({"schema":_SCHEMA,"status":status,"world_size":world,"workload":data,"hardware_fingerprint":profile.fingerprint(),
                 "runtime_identity":torch_runtime_identity(),"limit_bytes":limit,"candidates":candidates,"selected":None,"observations":[],
                 "measurement_scope":"local Linux Gloo ranks; aggregate sampled RSS and conservative sum of individual rank peaks"})


def _fresh(plan):
    if not isinstance(plan,dict) or plan.get("schema")!=_SCHEMA or plan.get("digest")!=seal(plan)["digest"]:
        raise BudgetError("invalid distributed plan")
    fresh=distributed_plan(plan["workload"],plan["world_size"])
    if fresh["hardware_fingerprint"]!=plan["hardware_fingerprint"] or fresh["runtime_identity"]!=plan["runtime_identity"]:
        raise BudgetError("distributed hardware/runtime changed; replan")
    if not fresh["runtime_identity"]["torch"]:
        raise BudgetError("PyTorch is not installed")
    return fresh


def _group(plan,candidate,probe,seconds,inputs,resume=None,resume_digest=None,checkpoint=None,interval=10,artifact=None):
    if seconds<=0:
        return {"status":"TIMEOUT"}
    started=time.monotonic()
    world=plan["world_size"]
    with tempfile.TemporaryDirectory(prefix="tensorbudget-dist-") as d:
        root=Path(d)
        request=root/"request.json"
        write_document(request,{"workload":plan["workload"],"candidate":candidate,"world_size":world,"runtime_identity":plan["runtime_identity"],
                                "probe":probe,"rendezvous":(root/"rendezvous").as_uri(),"collective_timeout":max(1,min(60,seconds)),
                                "resume":resume,"resume_fingerprint":resume_digest,"input_fingerprints":inputs,
                                "checkpoint":checkpoint,"checkpoint_every":interval})
        env={**os.environ,"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","GLOO_SOCKET_IFNAME":"lo"}
        processes=[]
        observed=0
        decision=None
        try:
            for rank in range(world):
                with (root/f"rank-{rank}.log").open("wb") as log:
                    processes.append(subprocess.Popen([sys.executable,"-m","tensorbudget.distributed_worker",str(request),str(rank)],env=env,stdout=log,stderr=log))
            while True:
                observed=max(observed,sum(_rss(proc.pid) or 0 for proc in processes if proc.poll() is None))
                if observed>plan["limit_bytes"]:
                    decision="BUDGET_EXCEEDED"
                    break
                if any(proc.poll() not in (None,0) for proc in processes):
                    decision="RANK_FAILED"
                    break
                if any((root/f"rank-{rank}.log").stat().st_size>4*MIB for rank in range(world)):
                    decision="OUTPUT_LIMIT"
                    break
                if all(proc.poll() is not None for proc in processes):
                    break
                if time.monotonic()-started>=seconds:
                    decision="TIMEOUT"
                    break
                time.sleep(.02)
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.kill()
            for proc in processes:
                proc.wait()
        results=[read_document(root/f"rank-{rank}.json") for rank in range(world) if (root/f"rank-{rank}.json").is_file()]
        peaks=[r.get("peak_rss_bytes") for r in results]
        aggregate=max(observed,sum(v for v in peaks if type(v) is int and v>0))
        if decision is None:
            if len(results)!=world or any(r.get("status")!="PASSED" for r in results):
                decision="RANK_FAILED"
            elif any(type(v) is not int or v<=0 for v in peaks):
                decision="UNVERIFIED"
            elif aggregate>plan["limit_bytes"]:
                decision="BUDGET_EXCEEDED"
            elif len({r["parameter_digest"] for r in results})!=1 or len({r["training_state_digest"] for r in results})!=1 or len({r["committed_updates"] for r in results})!=1:
                decision="RANK_DIVERGENCE"
            elif not probe and results[0]["committed_updates"]!=plan["workload"]["task"]["steps"]:
                decision="INCOMPLETE"
            else:
                decision="PASSED"
        if decision=="RANK_FAILED" and any(r.get("status")=="OOM" for r in results):
            decision="OOM"
        if resume and checkpoint!=resume and file_digest(resume)!=resume_digest:
            raise BudgetError("checkpoint changed during distributed execution")
        if _input_fingerprints(plan["workload"])!=inputs:
            raise BudgetError("distributed input artifacts changed")
        result={"status":decision,"ranks":results,"aggregate_peak_rss_bytes":aggregate,"sampled_aggregate_peak_rss_bytes":observed,
                "elapsed_seconds":time.monotonic()-started}
        if decision=="PASSED":
            result.update(committed_updates=results[0]["committed_updates"],session_updates=results[0]["session_updates"],
                          training_samples_processed=results[0]["training_samples_processed"],parameter_digest=results[0]["parameter_digest"],
                          training_state_digest=results[0]["training_state_digest"],
                          validation_before=results[0]["validation_before"],validation_after=results[0]["validation_after"])
            if artifact and not probe:
                destination=Path(artifact)
                if destination.suffix!=".npz":
                    raise BudgetError("artifact must end in .npz")
                destination.parent.mkdir(parents=True,exist_ok=True)
                fd,staging=tempfile.mkstemp(prefix=".tensorbudget-dist-",dir=destination.parent)
                try:
                    with os.fdopen(fd,"wb") as out,(root/"weights.npz").open("rb") as source:
                        shutil.copyfileobj(source,out)
                        out.flush()
                        os.fsync(out.fileno())
                    os.link(staging,destination)
                finally:
                    os.unlink(staging)
                result["artifact_sha256"]=file_digest(destination)
        return result


def distributed_probe(plan,max_candidates=3,resume=None):
    count=integer(max_candidates,"max_candidates",1,128)
    fresh=_fresh(plan)
    inputs=_input_fingerprints(fresh["workload"])
    resume=str(resolve_checkpoint(resume)) if resume else None
    resume_digest=file_digest(resume) if resume else None
    deadline=time.monotonic()+fresh["workload"]["budget"]["probe_seconds"]
    observations=[]
    selected=None
    for c in [c for c in fresh["candidates"] if c["status"]=="ESTIMATED"][:count]:
        result=_group(fresh,c,True,deadline-time.monotonic(),inputs,resume,resume_digest)
        observations.append({"candidate_id":c["id"],**result})
        if result["status"]=="PASSED":
            selected=c["id"]
            break
        if result["status"] not in ("BUDGET_EXCEEDED","OOM"):
            break
    if resume and file_digest(resume)!=resume_digest:
        raise BudgetError("checkpoint changed during distributed probe")
    return seal({**fresh,"status":"PROBE_PASSED" if selected else "PROBE_FAILED","selected":selected,
                 "observations":observations,"input_fingerprints":inputs,"resume_fingerprint":resume_digest})


def distributed_run(plan,artifact=None,checkpoint=None,checkpoint_every=10,resume=None):
    fresh=_fresh(plan)
    if plan["status"]!="PROBE_PASSED" or not any(o["candidate_id"]==plan["selected"] and o["status"]=="PASSED" for o in plan["observations"]):
        raise BudgetError("distributed execution requires a passing probe")
    candidate=next((c for c in fresh["candidates"] if c["id"]==plan["selected"] and c["status"]=="ESTIMATED"),None)
    if candidate is None:
        raise BudgetError("selected rank configuration no longer fits")
    inputs=_input_fingerprints(fresh["workload"])
    if inputs!=plan["input_fingerprints"]:
        raise BudgetError("distributed inputs changed")
    resume=str(resolve_checkpoint(resume)) if resume else None
    resume_digest=file_digest(resume) if resume else None
    if resume_digest!=plan["resume_fingerprint"]:
        raise BudgetError("resume checkpoint does not match distributed probe")
    if artifact and (Path(artifact).exists() or Path(artifact).suffix!=".npz"):
        raise BudgetError("artifact must be a new .npz file")
    interval=integer(checkpoint_every,"checkpoint_every",1,100000)
    with checkpoint_output(checkpoint,resume,fresh["workload"],artifact) as target:
        result=_group(fresh,candidate,False,fresh["workload"]["budget"]["run_seconds"],inputs,resume,resume_digest,target,interval,artifact)
        if target and Path(target).is_file():
            result["checkpoint"]={"path":target,"sha256":file_digest(target)}
    return seal({"schema":"tensorbudget.distributed.report.v1","status":"RUN_COMPLETED" if result["status"]=="PASSED" else "RUN_FAILED",
                 "plan_digest":plan["digest"],"candidate_id":candidate["id"],"world_size":fresh["world_size"],"result":result})
