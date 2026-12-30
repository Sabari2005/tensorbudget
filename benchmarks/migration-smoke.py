import argparse
import copy
import json
import tempfile
from pathlib import Path

import numpy as np

from tensorbudget import DeviceProfile, Planner, Workload
from tensorbudget.common import write_document
from tensorbudget.execution import probe, run
from tensorbudget.migration import migrate_checkpoint


def execute(w,artifact=None,checkpoint=None,resume=None):
    p=probe(Planner(DeviceProfile.detect()).plan(Workload.parse(w)).data,resume=resume)
    if p["status"]!="PROBE_PASSED":
        raise RuntimeError(p["observations"])
    r=run(p,artifact,checkpoint=checkpoint,resume=resume,checkpoint_every=2)
    if r["status"]!="RUN_COMPLETED":
        raise RuntimeError(r["result"])
    return r["result"]


def spec(kind,steps,dtype):
    w={"schema_version":1,"model":{"kind":kind,"input_dim":16,"hidden_dim":32,"classes":4},
       "task":{"mode":"train","effective_batch":16,"steps":steps,"learning_rate":.01,"seed":42,"optimizer":{"kind":"adamw"}},
       "dataset":{"samples":128,"validation_samples":64},"permitted":{"dtypes":[dtype],"micro_batches":[4]},
       "budget":{"host_gib":1.5,"probe_seconds":60,"run_seconds":90}}
    if kind=="mlx_mlp":
        w["model"]["device"]="cpu"
        w["budget"]["mlx_gib"]=.5
    return w


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--backend",choices=("torch_mlp","mlx_mlp"),required=True)
    p.add_argument("--out",required=True)
    args=p.parse_args()
    dtype="fp64" if args.backend=="torch_mlp" else "fp32"
    records=[]
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        for src,dst in (("numpy_mlp",args.backend),(args.backend,"numpy_mlp")):
            prefix=src+"-"+dst
            old,new,actual,reference=(root/(prefix+"-"+n+".npz") for n in ("old","new","actual","reference"))
            source,target=spec(src,5,dtype),spec(dst,12,dtype)
            target["permitted"]["micro_batches"]=[8]
            execute(source,checkpoint=old)
            migration=migrate_checkpoint(old,source,target,new,dtype)
            result=execute(target,actual,resume=new)
            full=execute(target,reference)
            with np.load(actual) as a,np.load(reference) as b:
                error=max(float(np.max(np.abs(a[k]-b[k]))) for k in a.files)
            tolerance=1e-10 if dtype=="fp64" else 2e-5
            if error>tolerance or result["session_updates"]!=7:
                raise RuntimeError("migration equivalence failed")
            records.append({"source":migration["source_runtime"],"target":migration["target_runtime"],"dtype":dtype,
                            "checkpoint_step":migration["committed_updates"],"new_updates":result["session_updates"],
                            "total_updates":result["committed_updates"],"max_absolute_parameter_difference":error,"tolerance":tolerance,
                            "validation":result["validation_after"],"uninterrupted_validation":full["validation_after"],
                            **({"mlx_peak_memory_bytes":result["mlx_peak_memory_bytes"]} if dst=="mlx_mlp" else {})})
    results={"hardware":DeviceProfile.detect().to_dict(),"records":records,"limitations":"Small CPU FP32/FP64 MLP; no CUDA or Metal verification."}
    write_document(args.out,results)
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
