import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from tensorbudget import DeviceProfile, Planner, Workload
from tensorbudget.common import write_document
from tensorbudget.distributed import distributed_plan, distributed_probe, distributed_run
from tensorbudget.execution import probe, run


def spec(steps):
    return {"schema_version":1,"model":{"kind":"torch_mlp","input_dim":16,"hidden_dim":32,"classes":4},
            "task":{"mode":"train","effective_batch":16,"steps":steps,"learning_rate":.01,"seed":42,"optimizer":{"kind":"adamw"}},
            "dataset":{"samples":128,"validation_samples":64},"permitted":{"dtypes":["fp64"],"micro_batches":[4,2,1]},
            "budget":{"host_gib":3,"probe_seconds":90,"run_seconds":90}}


def verified(work, world_size, resume=None):
    result=distributed_probe(distributed_plan(work,world_size),resume=resume)
    if result["status"]!="PROBE_PASSED":
        raise RuntimeError(result)
    return result


def successful(report):
    if report["status"]!="RUN_COMPLETED":
        raise RuntimeError(report)
    return report["result"]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True)
    parser.add_argument("--world-size",type=int,choices=(2,4,8),default=2)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        state,actual,reference,single=(root/(name+".npz") for name in ("state","actual","reference","single"))
        first=successful(distributed_run(verified(spec(5),args.world_size),checkpoint=state,checkpoint_every=2))
        full=spec(12)
        continuation=successful(distributed_run(verified(full,args.world_size,state),actual,resume=state))
        plan=Planner(DeviceProfile.detect()).plan(Workload.parse(full)).data
        uninterrupted=successful(run(probe(plan),reference))
        resumed_single=successful(run(probe(plan,resume=state),single,resume=state))
        with np.load(actual) as a,np.load(reference) as b,np.load(single) as c:
            error=max(float(np.max(np.abs(a[k]-b[k]))) for k in a.files)
            single_error=max(float(np.max(np.abs(c[k]-b[k]))) for k in c.files)
        if max(error,single_error)>1e-10 or continuation["session_updates"]!=7 or resumed_single["session_updates"]!=7:
            raise RuntimeError("distributed continuation equivalence failed")
        result={"world_size":args.world_size,"checkpoint_step":first["committed_updates"],"continued_steps":continuation["session_updates"],
                "distributed_max_absolute_parameter_difference":error,"single_resume_max_absolute_parameter_difference":single_error,
                "rank_peak_rss_bytes":[r["peak_rss_bytes"] for r in continuation["ranks"]],
                "aggregate_peak_rss_bytes":continuation["aggregate_peak_rss_bytes"],
                "sampled_aggregate_peak_rss_bytes":continuation["sampled_aggregate_peak_rss_bytes"],
                "rank_digests_agree":len({r["parameter_digest"] for r in continuation["ranks"]})==1,
                "training_state_digests_agree":len({r["training_state_digest"] for r in continuation["ranks"]})==1,
                "distributed_validation":continuation["validation_after"],"single_validation":uninterrupted["validation_after"],
                "limitations":"Small CPU FP64 MLP on local Gloo ranks; no GPU or multi-host evaluation."}
    write_document(args.out,result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
