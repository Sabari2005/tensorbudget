import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

from tensorbudget import DeviceProfile, Planner, Workload
from tensorbudget.checkpoint import checkpoint_info
from tensorbudget.common import write_document
from tensorbudget.execution import probe, run


def execute(work, artifact=None, checkpoint=None, resume=None):
    plan = probe(Planner(DeviceProfile.detect()).plan(Workload.parse(work)).data, resume=resume)
    if plan["status"] != "PROBE_PASSED":
        raise RuntimeError(plan["observations"])
    report = run(plan, artifact, checkpoint=checkpoint, checkpoint_every=2, resume=resume)
    if report["status"] != "RUN_COMPLETED":
        raise RuntimeError(report["result"])
    return report["result"]


def main():
    import numpy as np
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--backend", choices=("numpy_mlp", "torch_mlp", "both"), default="both")
    args = parser.parse_args()
    kinds = ("numpy_mlp", "torch_mlp") if args.backend == "both" else (args.backend,)
    base = Workload.from_file(Path(__file__).resolve().parents[1]/"examples"/"torch-train.json").data
    settings = ({"kind": "sgd", "momentum": .85}, {"kind": "adamw", "weight_decay": .03})
    records = []
    with tempfile.TemporaryDirectory(prefix="tensorbudget-optimizer-smoke-") as directory:
        root = Path(directory)
        for kind in kinds:
            for opt in settings:
                w = copy.deepcopy(base)
                w["model"]["kind"] = kind
                if kind == "numpy_mlp":
                    w["model"].pop("device", None)
                w["task"].update(optimizer=opt, steps=5, learning_rate=.005)
                w["permitted"] = {"dtypes": ["fp64"], "micro_batches": [1]}
                prefix = kind+"-"+opt["kind"]
                state = root/(prefix+"-state.npz")
                first = execute(w, checkpoint=state)
                info = checkpoint_info(state)
                w["task"]["steps"] = 12
                w["permitted"]["micro_batches"] = [16]
                resumed = root/(prefix+"-resumed.npz")
                full = root/(prefix+"-full.npz")
                continuation = execute(w, resumed, resume=state)
                reference = execute(w, full)
                with np.load(resumed, allow_pickle=False) as a, np.load(full, allow_pickle=False) as b:
                    diff = max(float(np.max(np.abs(a[k]-b[k]))) for k in a.files)
                records.append({"backend": kind, "optimizer": first["optimizer"], "numpy_version": first["numpy_version"],
                                **({"torch_version": first["torch_version"]} if kind == "torch_mlp" else {}),
                                "checkpoint_step": info["completed_updates"], "checkpoint_bytes": state.stat().st_size,
                                "checkpoint_schema": info["schema_version"], "optimizer_tensors": len(info["optimizer"]["state"]),
                                "initial_microbatch": 1, "resumed_microbatch": 16, "resumed_from_step": continuation["resumed_from_step"],
                                "new_updates": continuation["session_updates"], "total_updates": continuation["committed_updates"],
                                "max_absolute_parameter_difference": diff, "run_peak_rss_bytes": continuation["peak_rss_bytes"],
                                "equivalence_passed": diff <= 1e-10 and info["completed_updates"] == 5 and continuation["session_updates"] == 7 and continuation["committed_updates"] == 12})
    result = {"records": records, "hardware": DeviceProfile.detect().to_dict(), "python": sys.version.split()[0],
              "limitations": "Small FP64 CPU MLP workloads; no cross-backend checkpoint migration or accelerator claim."}
    write_document(args.out, result)
    print(json.dumps(result, indent=2))
    return 0 if all(r["equivalence_passed"] for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
