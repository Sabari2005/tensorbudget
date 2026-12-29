import json
import platform
import statistics
import sys
from pathlib import Path

from tensorbudget.execution import probe, run
from tensorbudget.hardware import DeviceProfile
from tensorbudget.planner import Planner
from tensorbudget.schema import Workload


def main():
    workload=Workload.from_file(Path(__file__).parents[1]/"examples"/"train.json")
    results=[]
    for micro in (1,8,32):
        for repeat in range(3):
            spec={**workload.data,"permitted":{"dtypes":["fp32"],"micro_batches":[micro]}}
            plan=Planner(DeviceProfile.detect()).plan(Workload.parse(spec)).data
            verified=probe(plan)
            if verified["status"]!="PROBE_PASSED":
                raise RuntimeError(verified["observations"])
            result=run(verified)
            if result["status"]!="RUN_COMPLETED":
                raise RuntimeError(result)
            obs=result["result"]
            results.append({"micro_batch":micro,"repeat":repeat,"estimated_peak_bytes":plan["candidates"][0]["estimate"]["peak_bytes"],"peak_rss_bytes":obs["peak_rss_bytes"],"elapsed_seconds":obs["elapsed_seconds"],"initial_loss":obs["validation_before"]["loss"],"final_loss":obs["validation_after"]["loss"],"accuracy":obs["validation_after"]["accuracy"],"updates":obs["committed_updates"],"training_samples_processed":obs["training_samples_processed"],"numpy_version":obs["numpy_version"]})
    summary=[]
    for micro in (1,8,32):
        group=[r for r in results if r["micro_batch"]==micro]
        summary.append({"micro_batch":micro,"median_elapsed_seconds":statistics.median(r["elapsed_seconds"] for r in group),"median_peak_rss_bytes":statistics.median(r["peak_rss_bytes"] for r in group),"median_accuracy":statistics.median(r["accuracy"] for r in group),"median_final_loss":statistics.median(r["final_loss"] for r in group)})
    payload={"scope":"synthetic NumPy MLP CPU smoke benchmark; not a GPU or LLM performance benchmark","python":platform.python_version(),"platform":platform.system(),"architecture":platform.machine(),"results":results,"summary":summary}
    print(json.dumps(payload,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
