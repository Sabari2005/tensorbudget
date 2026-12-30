import argparse
import json
from pathlib import Path

from tensorbudget import DeviceProfile, Planner, Workload
from tensorbudget.common import read_document, write_document
from tensorbudget.execution import probe, run


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--calibration",required=True)
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    work=Workload.from_file(Path(__file__).resolve().parents[1]/"examples"/"mlx-calibrated-train.json")
    plan=Planner(DeviceProfile.detect(),read_document(args.calibration)).plan(work).data
    candidate=next(c for c in plan["candidates"] if c["id"]==plan["selected"])
    calibration=candidate["estimate"]["calibration"]
    if calibration["status"]!="MATCHED" or calibration["allocator"]["status"]!="MATCHED":
        raise RuntimeError(calibration)
    verified=probe(plan)
    if verified["status"]!="PROBE_PASSED":
        raise RuntimeError(verified)
    report=run(verified)
    if report["status"]!="RUN_COMPLETED":
        raise RuntimeError(report)
    result={"status":report["status"],"host_calibration":{k:v for k,v in calibration.items() if k!="allocator"},
            "allocator_calibration":calibration["allocator"],"observed_host_rss_bytes":report["result"]["peak_rss_bytes"],
            "observed_allocator_peak_bytes":report["result"]["mlx_peak_memory_bytes"],
            "analytical_host_peak_bytes":candidate["estimate"]["peak_bytes"],"analytical_allocator_peak_bytes":candidate["estimate"]["mlx_peak_bytes"],
            "committed_updates":report["result"]["committed_updates"],"runtime":plan["runtime_identity"],
            "limitations":"One additional synthetic CPU shape; guards do not replace a local probe or imply physical memory bounds."}
    write_document(args.out,result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
