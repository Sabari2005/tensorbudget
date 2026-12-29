import argparse
import copy
import json
import tempfile
from pathlib import Path

from tensorbudget import DeviceProfile, Planner, Workload
from tensorbudget.checkpoint import checkpoint_info
from tensorbudget.common import write_document
from tensorbudget.execution import probe, run


def execute(work,artifact=None,checkpoint=None,resume=None):
    verified=probe(Planner(DeviceProfile.detect()).plan(Workload.parse(work)).data,resume=resume)
    if verified["status"]!="PROBE_PASSED":
        raise RuntimeError(verified["observations"])
    result=run(verified,artifact,checkpoint=checkpoint,checkpoint_every=2,resume=resume)
    if result["status"]!="RUN_COMPLETED":
        raise RuntimeError(result["result"])
    return result["result"]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True)
    parser.add_argument("--backend",choices=("numpy_mlp","torch_mlp","both"),default="both")
    args=parser.parse_args()
    import numpy as np
    kinds=("numpy_mlp","torch_mlp") if args.backend=="both" else (args.backend,)
    records=[]
    base=Workload.from_file(Path(__file__).resolve().parents[1]/"examples"/"torch-train.json").data
    with tempfile.TemporaryDirectory(prefix="tensorbudget-resume-smoke-") as directory:
        root=Path(directory)
        for kind in kinds:
            work=copy.deepcopy(base)
            work["model"]["kind"]=kind
            if kind=="numpy_mlp":
                work["model"].pop("device",None)
            work["task"]["steps"]=5
            work["permitted"]={"dtypes":["fp64"],"micro_batches":[1]}
            state=root/(kind+"-state.npz")
            first=execute(work,checkpoint=state)
            completed=checkpoint_info(state)["completed_updates"]
            work["task"]["steps"]=12
            work["permitted"]["micro_batches"]=[16]
            resumed=root/(kind+"-resumed.npz")
            full=root/(kind+"-full.npz")
            continuation=execute(work,resumed,checkpoint=state,resume=state)
            reference=execute(work,full)
            with np.load(resumed,allow_pickle=False) as a,np.load(full,allow_pickle=False) as b:
                difference=max(float(np.max(np.abs(a[key]-b[key]))) for key in a.files)
            records.append({"backend":kind,"checkpoint_step":completed,"initial_microbatch":1,"resumed_microbatch":16,"resumed_from_step":continuation["resumed_from_step"],"new_updates":continuation["session_updates"],"total_updates":continuation["committed_updates"],"final_checkpoint_step":checkpoint_info(state)["completed_updates"],"checkpoint_bytes":state.stat().st_size,"resumed_validation":continuation["validation_after"],"uninterrupted_validation":reference["validation_after"],"max_absolute_parameter_difference":difference,"equivalence_passed":difference<=1e-10 and completed==5 and continuation["committed_updates"]==12 and continuation["session_updates"]==7})
    result={"records":records,"limitations":"Small FP64 CPU MLP workloads with stateless SGD; no accelerator migration claim."}
    write_document(args.out,result)
    print(json.dumps(result,indent=2))
    return 0 if all(r["equivalence_passed"] for r in records) else 1


if __name__=="__main__":
    raise SystemExit(main())
