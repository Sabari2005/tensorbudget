import argparse
import json
import os
from pathlib import Path

from tensorbudget import adapter_plan, adapter_probe, adapter_run
from tensorbudget.common import read_document, write_document


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    examples = Path(__file__).resolve().parents[1]/"examples"
    os.environ["PYTHONPATH"] = os.pathsep.join([str(examples), os.environ.get("PYTHONPATH", "")])
    reference = "adapter_demo:factory"
    spec = read_document(examples/"adapter-workload.json")
    plan = adapter_plan(reference, spec)
    verified = adapter_probe(reference, plan)
    if verified["status"] != "PROBE_PASSED":
        raise RuntimeError(verified["observations"])
    report = adapter_run(reference, verified)
    if report["status"] != "RUN_COMPLETED":
        raise RuntimeError(report["result"])
    probe = verified["observations"][-1]
    result = report["result"]
    selected = next(c for c in verified["candidates"] if c["id"] == verified["selected"])
    evidence = {"adapter": report["adapter_identity"], "candidate": selected["config"],
                "estimated_peak_bytes": selected["estimated_peak_bytes"], "budget_limit_bytes": verified["limit_bytes"],
                "probe_status": verified["status"], "probe_metrics": probe["metrics"], "probe_peak_rss_bytes": probe["peak_rss_bytes"],
                "run_status": report["status"], "run_metrics": result["metrics"], "run_peak_rss_bytes": result["peak_rss_bytes"],
                "measurement_scope": report["measurement_scope"]}
    write_document(args.out, evidence)
    print(json.dumps(evidence, indent=2))
    return 0 if result["metrics"]["updates"] == spec["config"]["steps"] and result["metrics"]["mean_squared_error"] < probe["metrics"]["mean_squared_error"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
