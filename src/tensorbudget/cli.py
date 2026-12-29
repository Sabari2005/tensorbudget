import argparse
import json
import sys

from . import __version__
from .common import BudgetError, integer, number, read_document, write_document
from .execution import probe, run
from .hardware import DeviceProfile
from .gguf_runtime import fit_gguf, probe_gguf
from .inspect import inspect_model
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
    inspect=commands.add_parser("inspect")
    inspect.add_argument("path")
    inspect.add_argument("--out")
    for name in ("estimate","plan"):
        cmd=commands.add_parser(name)
        cmd.add_argument("--workload",required=True)
        cmd.add_argument("--out")
    verify=commands.add_parser("probe")
    verify.add_argument("--plan",required=True)
    verify.add_argument("--out",required=True)
    verify.add_argument("--max-candidates",type=int,default=3)
    verify.add_argument("--max-seconds",type=float)
    execute=commands.add_parser("run")
    execute.add_argument("--plan",required=True)
    execute.add_argument("--out")
    execute.add_argument("--artifact")
    fit=commands.add_parser("fit")
    fit.add_argument("--model",required=True)
    fit.add_argument("--prompt-tokens",type=int,required=True)
    fit.add_argument("--generation-tokens",type=int,default=128)
    fit.add_argument("--host-gib",type=float,required=True)
    fit.add_argument("--out")
    gguf=commands.add_parser("probe-gguf")
    gguf.add_argument("--plan",required=True)
    gguf.add_argument("--llama-bench",default="llama-bench")
    gguf.add_argument("--max-seconds",type=float,default=60)
    gguf.add_argument("--out",required=True)
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    try:
        if args.command=="fit":
            result=fit_gguf(args.model,args.prompt_tokens,args.generation_tokens,args.host_gib)
            _emit(result,args.out)
            return 0 if result["status"]=="ESTIMATED" else 1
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
            result=Planner(DeviceProfile.detect()).plan(Workload.from_file(args.workload)).data
            _emit(result,args.out)
            return 1 if result["status"]=="INFEASIBLE" else 0
        if args.command=="probe":
            count=integer(args.max_candidates,"max_candidates",1,128)
            seconds=number(args.max_seconds,"max_seconds",0.1,3600) if args.max_seconds is not None else None
            result=probe(read_document(args.plan),count,seconds)
            _emit(result,args.out)
            return 0 if result["status"]=="PROBE_PASSED" else 3
        if args.command=="run":
            result=run(read_document(args.plan),args.artifact)
            _emit(result,args.out)
            return 0 if result["status"]=="RUN_COMPLETED" else 3
    except (BudgetError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"tensorbudget: {exc}",file=sys.stderr)
        return 2
    return 2
