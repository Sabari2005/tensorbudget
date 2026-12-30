import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .common import BudgetError, choice, integer, number, read_document, write_document
from .checkpoint import checkpoint_output, file_digest as _file_digest, resolve_checkpoint
from .hardware import DeviceProfile
from .nvidia import assess_cuda, gpu_environment, process_memory
from .planner import Planner, seal, validate_plan
from .schema import MLP_KINDS, Workload
from .runtime_identity import numpy_runtime_identity, torch_runtime_identity, mlx_runtime_identity


def _input_fingerprints(work):
    files={}
    for section,key in (("dataset","path"),("model","weights")):
        if key in work[section]:
            files[f"{section}.{key}"]=_file_digest(work[section][key])
    return files


def _rss(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])*1024
    except (OSError,ValueError):
        pass
    try:
        import psutil
        return int(psutil.Process(pid).memory_info().rss)
    except Exception:
        return None


def _run_worker(work, candidate, probe, timeout, limit, artifact=None, expected_fingerprints=None, resume=None, resume_fingerprint=None, checkpoint=None, checkpoint_every=10):
    with tempfile.TemporaryDirectory(prefix="tensorbudget-") as directory:
        root=Path(directory)
        request=root/"request.json"
        output=root/"result.json"
        identity = torch_runtime_identity() if work["model"]["kind"]=="torch_mlp" else mlx_runtime_identity(work["model"]["device"]) if work["model"]["kind"]=="mlx_mlp" else numpy_runtime_identity()
        cuda=work["model"].get("device")=="cuda"
        if cuda:
            identity={**identity,"backend":"torch_cuda","gpu_uuid":candidate["gpu_uuid"]}
        write_document(request,{"runtime_identity":identity,"workload":work,"candidate":candidate,"probe":probe,"input_fingerprints":expected_fingerprints if expected_fingerprints is not None else _input_fingerprints(work),"resume":resume,"resume_fingerprint":resume_fingerprint,"checkpoint":checkpoint,"checkpoint_every":checkpoint_every})
        env={**os.environ, "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1"}
        if cuda:
            env.update(gpu_environment(candidate["gpu_uuid"]))
        started=time.monotonic()
        observed=0
        device_peak=0
        device_samples=0
        next_sample=started
        decision=None
        with (root/"worker.log").open("wb") as log:
            proc=subprocess.Popen([sys.executable,"-m","tensorbudget.worker",str(request),str(output)],env=env,stdout=log,stderr=log)
            try:
                while proc.poll() is None:
                    rss=_rss(proc.pid)
                    if rss is not None:
                        observed=max(observed,rss)
                    if cuda and time.monotonic()>=next_sample:
                        sample=process_memory(proc.pid,candidate["gpu_uuid"])
                        if sample is not None and sample>0:
                            device_peak=max(device_peak,sample)
                            device_samples+=1
                        next_sample=time.monotonic()+.25
                        if device_peak>candidate["gpu_budget_bytes"]:
                            decision="BUDGET_EXCEEDED"
                            break
                    if observed>limit:
                        decision="BUDGET_EXCEEDED"
                        break
                    if time.monotonic()-started>timeout:
                        decision="TIMEOUT"
                        break
                    time.sleep(0.02)
                if decision:
                    proc.kill()
                proc.wait(timeout=5)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        if decision:
            result={"status":decision,"peak_rss_bytes":observed,"elapsed_seconds":time.monotonic()-started}
            return assess_cuda(result,candidate["gpu_budget_bytes"],device_peak,device_samples,candidate["gpu_uuid"]) if cuda else result
        if not output.exists():
            return {"status":"WORKER_FAILED","returncode":proc.returncode,"peak_rss_bytes":observed}
        result=read_document(output)
        reported=result.get("peak_rss_bytes")
        if reported is not None or observed:
            result["peak_rss_bytes"]=max(reported or 0,observed)
        if result["status"]=="PASSED":
            if result.get("peak_rss_bytes") is None:
                result["status"]="UNVERIFIED"
                result["reason"]="peak process memory unavailable"
            elif result["peak_rss_bytes"]>limit:
                result["status"]="BUDGET_EXCEEDED"
                result["reason"]="measured peak exceeded budget"
            elif proc.returncode!=0:
                result["status"]="WORKER_FAILED"
        if cuda:
            result=assess_cuda(result,candidate["gpu_budget_bytes"],device_peak,device_samples,candidate["gpu_uuid"])
        if work["model"]["kind"]=="mlx_mlp" and result["status"]=="PASSED":
            peak=result.get("mlx_peak_memory_bytes")
            if type(peak) is not int or peak<=0:
                result.update(status="UNVERIFIED",reason="MLX allocator peak unavailable")
            elif peak>candidate["mlx_budget_bytes"]:
                result.update(status="BUDGET_EXCEEDED",reason="observed MLX allocator peak exceeds allowance")
        if result["status"]=="PASSED" and expected_fingerprints is not None and _input_fingerprints(work)!=expected_fingerprints:
            raise BudgetError("input artifacts changed during execution")
        if result.get("artifact") and result["status"]=="PASSED":
            if artifact is not None:
                destination=Path(artifact)
                if destination.suffix!=".npz":
                    raise BudgetError("artifact destination must end in .npz")
                destination.parent.mkdir(parents=True,exist_ok=True)
                source=root/"weights.npz"
                handle, staging = tempfile.mkstemp(prefix=".tensorbudget-weights-",dir=destination.parent)
                try:
                    with os.fdopen(handle,"wb") as stream, source.open("rb") as original:
                        shutil.copyfileobj(original,stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.link(staging,destination)
                finally:
                    os.unlink(staging)
                result["artifact"]=str(destination)
                result["artifact_sha256"]=_file_digest(destination)
            else:
                result["artifact"]=None
        else:
            result["artifact"]=None
        return result


def _fresh(plan):
    validate_plan(plan)
    profile=DeviceProfile.detect()
    if plan["hardware_fingerprint"]!=profile.fingerprint():
        raise BudgetError("hardware profile changed; generate a new plan")
    fresh = Planner(profile,plan.get("calibration_snapshot")).plan(Workload.parse(plan["workload"])).data
    if plan.get("runtime_identity") is not None and fresh.get("runtime_identity") != plan.get("runtime_identity"):
        raise BudgetError("runtime environment changed; generate a new plan")
    return fresh


def probe(plan, max_candidates=3, max_seconds=None, resume=None, selection="first-fit"):
    selection=choice(selection,("first-fit","lowest-rss","fastest"),"selection")
    max_candidates=integer(max_candidates,"max_candidates",1,128)
    if max_seconds is not None:
        max_seconds=number(max_seconds,"max_seconds",0.1,3600)
    fresh=_fresh(plan)
    if fresh["workload"]["model"]["kind"] not in MLP_KINDS:
        raise BudgetError("decoder workloads are estimate-only")
    if fresh["workload"]["model"]["kind"]=="torch_mlp" and not fresh["runtime_identity"]["torch"]:
        raise BudgetError("PyTorch is not installed; install tensorbudget[torch] and plan again")
    if fresh["workload"]["model"]["kind"]=="mlx_mlp" and not fresh["runtime_identity"]["mlx"]:
        raise BudgetError("MLX is not installed; install tensorbudget[mlx] and plan again")
    budget=fresh["workload"]["budget"]["probe_seconds"]
    if max_seconds is not None:
        budget=min(budget,max_seconds)
    deadline=time.monotonic()+budget
    fingerprints=_input_fingerprints(fresh["workload"])
    resume_path=str(resolve_checkpoint(resume)) if resume is not None else None
    if resume_path and fresh["workload"]["task"]["mode"]!="train":
        raise BudgetError("checkpoint resume requires a training workload")
    resume_hash=_file_digest(resume_path) if resume_path else None
    observations=[]
    selected=None
    selected_dtype=None
    passed=[]
    for candidate in [c for c in fresh["candidates"] if c["status"]=="ESTIMATED"][:max_candidates]:
        if selected_dtype is not None and candidate["dtype"]!=selected_dtype:
            break
        remaining=deadline-time.monotonic()
        if remaining<=0:
            break
        limit=fresh["effective_budget_bytes"]-fresh["headroom_bytes"]
        result=_run_worker(fresh["workload"],candidate,True,remaining,limit,expected_fingerprints=fingerprints,resume=resume_path,resume_fingerprint=resume_hash)
        observations.append({"candidate_id":candidate["id"],**result})
        if result["status"]=="PASSED":
            if selected_dtype is None:
                selected_dtype=candidate["dtype"]
            passed.append((candidate,result))
            if selection=="first-fit":
                break
        if result["status"]=="ERROR":
            break
    if passed:
        if selection=="lowest-rss":
            selected=min(passed,key=lambda item:(item[1]["peak_rss_bytes"],item[1]["elapsed_seconds"],-item[0]["micro_batch"]))[0]["id"]
        elif selection=="fastest":
            selected=min(passed,key=lambda item:(item[1]["elapsed_seconds"],item[1]["peak_rss_bytes"],-item[0]["micro_batch"]))[0]["id"]
        else:
            selected=passed[0][0]["id"]
    if _input_fingerprints(fresh["workload"])!=fingerprints:
        raise BudgetError("input artifacts changed during probe")
    if resume_path and _file_digest(resume_path)!=resume_hash:
        raise BudgetError("checkpoint changed during probe")
    return seal({**fresh,"status":"PROBE_PASSED" if selected else "PROBE_FAILED","selected":selected,"observations":observations,"selection_policy":selection,"input_fingerprints":fingerprints,**({"resume_fingerprint":resume_hash} if resume_hash else {})})


def run(plan, artifact=None, checkpoint=None, checkpoint_every=10, resume=None):
    fresh=_fresh(plan)
    if plan["status"]!="PROBE_PASSED":
        raise BudgetError("execution requires a probe-passed plan")
    selected=plan["selected"]
    if not any(o.get("candidate_id")==selected and o.get("status")=="PASSED" for o in plan["observations"]):
        raise BudgetError("selected configuration lacks passing observation")
    candidate=next((c for c in fresh["candidates"] if c["id"]==selected and c["status"]=="ESTIMATED"),None)
    if candidate is None:
        raise BudgetError("selected candidate no longer fits; replan")
    fingerprints=_input_fingerprints(plan["workload"])
    if plan.get("input_fingerprints")!=fingerprints:
        raise BudgetError("input artifacts changed; replan and probe")
    if artifact and Path(artifact).exists():
        raise BudgetError("artifact already exists; choose a new output")
    interval=integer(checkpoint_every,"checkpoint_every",1,100000)
    resume_path=str(resolve_checkpoint(resume)) if resume is not None else None
    resume_hash=_file_digest(resume_path) if resume_path else None
    if resume_hash!=plan.get("resume_fingerprint"):
        raise BudgetError("resume checkpoint does not match probe; replan and probe with --resume")
    if (checkpoint or resume) and plan["workload"]["task"]["mode"]!="train":
        raise BudgetError("checkpoints require training mode")
    limit=fresh["effective_budget_bytes"]-fresh["headroom_bytes"]
    with checkpoint_output(checkpoint,resume_path,plan["workload"],artifact) as target:
        result=_run_worker(plan["workload"],candidate,False,plan["workload"]["budget"]["run_seconds"],limit,artifact,expected_fingerprints=fingerprints,resume=resume_path,resume_fingerprint=resume_hash,checkpoint=target,checkpoint_every=interval)
        if target and Path(target).is_file():
            result["checkpoint"]={"path":target,"sha256":_file_digest(target)}
    if _input_fingerprints(plan["workload"])!=fingerprints:
        raise BudgetError("input artifacts changed during execution")
    return seal({"schema_version":1,"status":"RUN_COMPLETED" if result["status"]=="PASSED" else "RUN_FAILED","plan_digest":plan["digest"],"candidate_id":selected,"result":result,"hardware_fingerprint":plan["hardware_fingerprint"]})
