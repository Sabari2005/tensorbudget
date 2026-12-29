import argparse
import json
import sys

from tensorbudget import DeviceProfile, Planner, Workload
from tensorbudget.common import write_document
from tensorbudget.execution import probe, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--backend", choices=("numpy_mlp","torch_mlp","both"), default="both")
    args = parser.parse_args()
    records = []
    kinds = ("numpy_mlp","torch_mlp") if args.backend == "both" else (args.backend,)
    for kind in kinds:
        spec = {"schema_version": 1, "model": {"kind": kind, "input_dim":128, "hidden_dim":256, "classes":8},
                "task": {"mode":"train","effective_batch":128,"steps":30,"learning_rate":.01,"optimizer":{"kind":"adamw"}},
                "dataset": {"samples":2048,"validation_samples":512},
                "budget": {"host_gib":1.5,"probe_seconds":60,"run_seconds":90},
                "permitted": {"dtypes":["fp32"],"micro_batches":[1,8,32,128]}}
        for objective in ("fastest","lowest-rss"):
            plan = Planner(DeviceProfile.detect()).plan(Workload.parse(spec)).data
            verified = probe(plan,max_candidates=4,selection=objective)
            if verified["status"] != "PROBE_PASSED":
                raise RuntimeError(verified["observations"])
            passed = [o for o in verified["observations"] if o["status"] == "PASSED"]
            if len(passed) != 4:
                raise RuntimeError("not all candidate probes were successful")
            winner = next(o for o in passed if o["candidate_id"] == verified["selected"])
            field = "elapsed_seconds" if objective == "fastest" else "peak_rss_bytes"
            if winner[field] != min(o[field] for o in passed):
                raise RuntimeError("selected candidate does not match objective")
            report = run(verified)
            if report["status"] != "RUN_COMPLETED":
                raise RuntimeError(report["result"])
            records.append({"backend": kind,"objective":objective,"selected":verified["selected"],
                            "observations":[{k:o[k] for k in ("candidate_id","status","elapsed_seconds","peak_rss_bytes")} for o in verified["observations"]],
                            "full_run":{k:report["result"][k] for k in ("committed_updates","elapsed_seconds","peak_rss_bytes","validation_after")}})
    result = {"hardware": DeviceProfile.detect().to_dict(),"python":sys.version.split()[0],"records": records,
              "limitations":"One short probe per configuration; selection minimizes a measured probe metric, not a proven full-run optimum."}
    write_document(args.out,result)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
