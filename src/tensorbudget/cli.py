import argparse
import json
import sys
import zipfile
import struct
from pathlib import Path

from . import __version__
from .common import BudgetError, integer, number, read_document, write_document
from .calibration import build_calibration, evidence_record
from .backends import describe_backends
from .adapters import adapter_plan, adapter_probe, adapter_run
from .adaptive import adaptive_run
from .distributed import distributed_plan, distributed_probe, distributed_run
from .checkpoint import checkpoint_info
from .migration import migrate_checkpoint
from .execution import probe, run
from .hardware import DeviceProfile
from .gguf_runtime import fit_gguf, probe_gguf
from .inspect import inspect_model
from .offload import plan_offload, probe_offload
from .multidevice import plan_multi_offload
from .planner import Planner
from .schema import Workload


def _emit(value, path=None):
    if path:
        write_document(path,value)
    print(json.dumps(value,indent=2,sort_keys=True,allow_nan=False))


def parser():
    p=argparse.ArgumentParser(prog="tensorbudget",description="Hardware-aware ML workload planning")
    p.add_argument("--version",action="version",version=__version__)
    commands=p.add_subparsers(dest="command",required=True)
    doctor=commands.add_parser("doctor")
    doctor.add_argument("--out")
    backends=commands.add_parser("backends")
    backends.add_argument("--out")
    state=commands.add_parser("checkpoint-info")
    state.add_argument("path")
    state.add_argument("--out")
    migrate=commands.add_parser("checkpoint-migrate")
    migrate.add_argument("--source",required=True)
    migrate.add_argument("--source-workload",required=True)
    migrate.add_argument("--target-workload",required=True)
    migrate.add_argument("--destination",required=True)
    migrate.add_argument("--dtype",choices=("fp32","fp64"),required=True)
    inspect=commands.add_parser("inspect")
    inspect.add_argument("path")
    inspect.add_argument("--out")
    for name in ("estimate","plan"):
        cmd=commands.add_parser(name)
        cmd.add_argument("--workload",required=True)
        cmd.add_argument("--out")
        cmd.add_argument("--calibration")
    calibrate=commands.add_parser("calibrate")
    calibrate.add_argument("--evidence",nargs=2,action="append",required=True,metavar=("PLAN","REPORT"))
    calibrate.add_argument("--out",required=True)
    verify=commands.add_parser("probe")
    verify.add_argument("--plan",required=True)
    verify.add_argument("--out",required=True)
    verify.add_argument("--max-candidates",type=int,default=3)
    verify.add_argument("--max-seconds",type=float)
    verify.add_argument("--resume")
    verify.add_argument("--selection",choices=("first-fit","lowest-rss","fastest"),default="first-fit")
    execute=commands.add_parser("run")
    execute.add_argument("--plan",required=True)
    execute.add_argument("--out")
    execute.add_argument("--artifact")
    execute.add_argument("--checkpoint")
    execute.add_argument("--checkpoint-every",type=int,default=10)
    execute.add_argument("--resume")
    adaptive=commands.add_parser("run-adaptive")
    adaptive.add_argument("--plan",required=True)
    adaptive.add_argument("--checkpoint",required=True)
    adaptive.add_argument("--artifact")
    adaptive.add_argument("--resume")
    adaptive.add_argument("--checkpoint-every",type=int,default=1)
    adaptive.add_argument("--max-attempts",type=int,default=4)
    adaptive.add_argument("--max-seconds",type=float)
    adaptive.add_argument("--out",required=True)
    fit=commands.add_parser("fit")
    fit.add_argument("--model",required=True)
    fit.add_argument("--prompt-tokens",type=int,required=True)
    fit.add_argument("--generation-tokens",type=int,default=128)
    fit.add_argument("--host-gib",type=float,required=True)
    fit.add_argument("--out")
    offload=commands.add_parser("fit-offload")
    offload.add_argument("--model",required=True)
    offload.add_argument("--prompt-tokens",type=int,required=True)
    offload.add_argument("--generation-tokens",type=int,default=128)
    offload.add_argument("--host-gib",type=float,required=True)
    offload.add_argument("--gpu-gib",type=float,required=True)
    offload.add_argument("--gpu-index",type=int)
    offload.add_argument("--out")
    multi=commands.add_parser("fit-multi-offload")
    multi.add_argument("--model",required=True)
    multi.add_argument("--prompt-tokens",type=int,required=True)
    multi.add_argument("--generation-tokens",type=int,default=128)
    multi.add_argument("--host-gib",type=float,required=True)
    multi.add_argument("--gpu-gib",type=float,action="append",required=True)
    multi.add_argument("--gpu-index",type=int,action="append")
    multi.add_argument("--out")
    gpu_probe=commands.add_parser("probe-offload")
    gpu_probe.add_argument("--plan",required=True)
    gpu_probe.add_argument("--llama-bench",default="llama-bench")
    gpu_probe.add_argument("--max-seconds",type=float,default=60)
    gpu_probe.add_argument("--out",required=True)
    gguf=commands.add_parser("probe-gguf")
    gguf.add_argument("--plan",required=True)
    gguf.add_argument("--llama-bench",default="llama-bench")
    gguf.add_argument("--max-seconds",type=float,default=60)
    gguf.add_argument("--out",required=True)
    dist=commands.add_parser("distributed-plan")
    dist.add_argument("--workload",required=True)
    dist.add_argument("--world-size",required=True,type=int)
    dist.add_argument("--out",required=True)
    for name in ("distributed-probe","distributed-run"):
        dist=commands.add_parser(name)
        dist.add_argument("--plan",required=True)
        dist.add_argument("--resume")
        dist.add_argument("--out",required=True)
        if name=="distributed-probe":
            dist.add_argument("--max-candidates",type=int,default=3)
        else:
            dist.add_argument("--artifact")
            dist.add_argument("--checkpoint")
            dist.add_argument("--checkpoint-every",type=int,default=10)
    external=commands.add_parser("adapter-plan")
    external.add_argument("--adapter",required=True,help="explicit trusted Python module:factory")
    external.add_argument("--workload",required=True)
    external.add_argument("--out",required=True)
    for name in ("adapter-probe","adapter-run"):
        external=commands.add_parser(name)
        external.add_argument("--adapter",required=True)
        external.add_argument("--plan",required=True)
        external.add_argument("--out",required=True)
        if name=="adapter-probe":
            external.add_argument("--max-candidates",type=int,default=3)
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    try:
        if args.command.startswith("distributed-"):
            target=Path(args.out).resolve()
            if args.command=="distributed-plan":
                w=Workload.from_file(args.workload)
                protected=[args.workload]
            else:
                plan=read_document(args.plan)
                w=Workload.parse(plan["workload"])
                protected=[args.plan,args.resume,getattr(args,"artifact",None),getattr(args,"checkpoint",None)]
            protected.extend(w.data[section].get(key) for section,key in (("model","weights"),("dataset","path")))
            if any(value and Path(value).resolve()==target for value in protected):
                raise BudgetError("distributed report must not overwrite inputs or artifacts")
            if args.command=="distributed-plan":
                result=distributed_plan(w,args.world_size)
            elif args.command=="distributed-probe":
                result=distributed_probe(plan,args.max_candidates,args.resume)
            else:
                result=distributed_run(plan,args.artifact,args.checkpoint,args.checkpoint_every,args.resume)
            _emit(result,args.out)
            return 0 if result["status"] in ("ESTIMATED","PROBE_PASSED","RUN_COMPLETED") else 3
        if args.command.startswith("adapter-"):
            if args.command=="adapter-plan":
                spec=read_document(args.workload)
                if isinstance(spec,dict) and isinstance(spec.get("input_files"),list):
                    base=Path(args.workload).resolve().parent
                    spec={**spec,"input_files":[str((base/path).resolve()) if isinstance(path,str) and path else path for path in spec["input_files"]]}
                result=adapter_plan(args.adapter,spec)
            elif args.command=="adapter-probe":
                result=adapter_probe(args.adapter,read_document(args.plan),args.max_candidates)
            else:
                result=adapter_run(args.adapter,read_document(args.plan))
            _emit(result,args.out)
            return 0 if result["status"] in ("ESTIMATED","PROBE_PASSED","RUN_COMPLETED") else 3
        if args.command=="backends":
            _emit(describe_backends(),args.out)
            return 0
        if args.command=="checkpoint-migrate":
            _emit(migrate_checkpoint(args.source,Workload.from_file(args.source_workload),Workload.from_file(args.target_workload),args.destination,args.dtype))
            return 0
        if args.command=="checkpoint-info":
            _emit(checkpoint_info(args.path),args.out)
            return 0
        if args.command=="calibrate":
            if len(args.evidence)>256:
                raise BudgetError("at most 256 evidence pairs are supported")
            result=build_calibration([evidence_record(read_document(p),read_document(r)) for p,r in args.evidence])
            _emit(result,args.out)
            return 0
        if args.command=="fit-multi-offload":
            if args.gpu_index is not None and len(args.gpu_index)!=len(args.gpu_gib):
                raise BudgetError("supply one GPU index for each GPU budget, or omit all indexes")
            gpus=[{"gib":g,**({"index":args.gpu_index[i]} if args.gpu_index else {})} for i,g in enumerate(args.gpu_gib)]
            result=plan_multi_offload(args.model,args.prompt_tokens,args.generation_tokens,args.host_gib,gpus)
            _emit(result,args.out)
            return 1 if result["status"] in ("INFEASIBLE","UNSUPPORTED") else 0
        if args.command=="fit-offload":
            result=plan_offload(args.model,args.prompt_tokens,args.generation_tokens,args.host_gib,args.gpu_gib,args.gpu_index)
            _emit(result,args.out)
            return 1 if result["status"] in ("INFEASIBLE","UNSUPPORTED") else 0
        if args.command=="fit":
            result=fit_gguf(args.model,args.prompt_tokens,args.generation_tokens,args.host_gib)
            _emit(result,args.out)
            return 0 if result["status"]=="ESTIMATED" else 1
        if args.command=="probe-offload":
            result=probe_offload(read_document(args.plan),args.llama_bench,args.max_seconds)
            _emit(result,args.out)
            return 0 if result["status"]=="PROBE_PASSED" else 3
        if args.command=="probe-gguf":
            result=probe_gguf(read_document(args.plan),args.llama_bench,args.max_seconds)
            _emit(result,args.out)
            return 0 if result["status"]=="PROBE_PASSED" else 3
        if args.command=="doctor":
            _emit(DeviceProfile.detect().to_dict(),args.out)
            return 0
        if args.command=="inspect":
            result=inspect_model(args.path)
            _emit(result,args.out)
            return 1 if result.get("status")=="UNSUPPORTED" else 0
        if args.command in ("plan","estimate"):
            result=Planner(DeviceProfile.detect(),read_document(args.calibration) if args.calibration else None).plan(Workload.from_file(args.workload)).data
            _emit(result,args.out)
            return 1 if result["status"]=="INFEASIBLE" else 0
        if args.command=="probe":
            count=integer(args.max_candidates,"max_candidates",1,128)
            seconds=number(args.max_seconds,"max_seconds",0.1,3600) if args.max_seconds is not None else None
            result=probe(read_document(args.plan),count,seconds,resume=args.resume,selection=args.selection)
            _emit(result,args.out)
            return 0 if result["status"]=="PROBE_PASSED" else 3
        if args.command=="run-adaptive":
            if any(Path(args.out).resolve()==Path(value).resolve() for value in (args.plan,args.checkpoint,args.artifact,args.resume) if value):
                raise BudgetError("adaptive report must not overwrite the plan, checkpoint or artifact")
            plan=read_document(args.plan)
            output=Path(args.out).resolve()
            if any(key in plan["workload"][section] and output==Path(plan["workload"][section][key]).resolve() for section,key in (("model","weights"),("dataset","path"))):
                raise BudgetError("adaptive report must not overwrite workload inputs")
            result=adaptive_run(plan,checkpoint=args.checkpoint,artifact=args.artifact,resume=args.resume,checkpoint_every=args.checkpoint_every,max_attempts=args.max_attempts,max_seconds=args.max_seconds)
            _emit(result,args.out)
            return 0 if result["status"]=="RUN_COMPLETED" else 3
        if args.command=="run":
            result=run(read_document(args.plan),args.artifact,checkpoint=args.checkpoint,checkpoint_every=args.checkpoint_every,resume=args.resume)
            _emit(result,args.out)
            return 0 if result["status"]=="RUN_COMPLETED" else 3
    except (BudgetError, OSError, ValueError, KeyError, TypeError, SyntaxError, zipfile.BadZipFile, struct.error) as exc:
        print(f"tensorbudget: {exc}",file=sys.stderr)
        return 2
    return 2
