import argparse
import copy
import json
from pathlib import Path

from tensorbudget import DeviceProfile, Planner, Workload
from tensorbudget.calibration import build_calibration, evidence_record
from tensorbudget.common import write_document
from tensorbudget.execution import probe, run


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True)
    parser.add_argument("--backend",choices=("numpy_mlp","torch_mlp","mlx_mlp","both","all"),default="both")
    args=parser.parse_args()
    kinds=("numpy_mlp","torch_mlp","mlx_mlp") if args.backend=="all" else ("numpy_mlp","torch_mlp") if args.backend=="both" else (args.backend,)
    base=Workload.from_file(Path(__file__).resolve().parents[1]/"examples"/"torch-train.json").data
    records=[]
    for kind in kinds:
        for n,h in ((64,16),(96,24),(128,32),(192,48),(256,64),(384,96)):
            work=copy.deepcopy(base)
            work["model"].update(kind=kind,hidden_dim=h)
            if kind=="numpy_mlp":
                work["model"].pop("device",None)
            if kind=="mlx_mlp":
                work["budget"]["mlx_gib"]=.5
            work["dataset"]["samples"]=n
            work["task"]["steps"]=6
            work["permitted"]={"dtypes":["fp32"],"micro_batches":[8]}
            verified=probe(Planner(DeviceProfile.detect()).plan(Workload.parse(work)).data)
            if verified["status"]!="PROBE_PASSED":
                raise RuntimeError(verified["observations"])
            report=run(verified)
            records.append(evidence_record(verified,report))
    snapshot=build_calibration(records)
    write_document(args.out,snapshot)
    print(json.dumps([{k:v for k,v in g.items() if k not in ("key","envelope","id")} | {"kind":g["key"]["kind"]} for g in snapshot["groups"]],indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
