import argparse
import copy
import json
import platform
import tempfile
from pathlib import Path

from tensorbudget import DeviceProfile, Planner, Workload
from tensorbudget.common import write_document
from tensorbudget.execution import probe, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",required=True)
    args = parser.parse_args()
    import numpy as np
    profile = DeviceProfile.detect()
    spec = Workload.from_file(Path(__file__).resolve().parents[1]/"examples"/"torch-train.json").data
    spec["permitted"]={"dtypes":["fp64"],"micro_batches":[1,16]}
    records,paths = [],[]
    with tempfile.TemporaryDirectory(prefix="tensorbudget-torch-smoke-") as directory:
        for micro in (1,16):
            request = copy.deepcopy(spec)
            request["permitted"]={"dtypes":["fp64"],"micro_batches":[micro]}
            plan = Planner(profile).plan(Workload.parse(request)).data
            verified = probe(plan)
            if verified["status"]!="PROBE_PASSED":
                raise RuntimeError(f"probe failed for microbatch {micro}: {verified['observations']}")
            path = Path(directory)/f"weights-{micro}.npz"
            report = run(verified,path)
            if report["status"]!="RUN_COMPLETED":
                raise RuntimeError(f"execution failed: {report['result']}")
            observed = report["result"]
            record = {"micro_batch":micro,"estimate":plan["candidates"][0]["estimate"],"probe_status":verified["status"],"run_status":report["status"],"run":{k:v for k,v in observed.items() if k not in ("artifact","artifact_sha256")}}
            records.append(record)
            paths.append(path)
        with np.load(paths[0],allow_pickle=False) as a,np.load(paths[1],allow_pickle=False) as b:
            difference=max(float(np.max(np.abs(a[key]-b[key]))) for key in a.files)
    result={"platform":platform.system(),"architecture":platform.machine(),"effective_cpu_cores":profile.effective_cores,"workload":spec,"records":records,"max_absolute_parameter_difference":difference,"equivalence_passed":difference<=1e-10,"limitations":"Single repeat on a tiny synthetic CPU workload. Phase RSS is sampled; overall RSS is process peak where available. No speedup or CUDA claim."}
    write_document(args.out,result)
    print(json.dumps({"equivalence_passed":result["equivalence_passed"],"max_absolute_parameter_difference":difference,"runs":[{"micro_batch":r["micro_batch"],"peak_rss_bytes":r["run"]["peak_rss_bytes"],"validation_accuracy":r["run"]["validation_after"]["accuracy"],"validation_loss":r["run"]["validation_after"]["loss"]} for r in records]},indent=2))
    return 0 if result["equivalence_passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
