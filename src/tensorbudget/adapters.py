import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Protocol

from .checkpoint import file_digest
from .common import BudgetError, GIB, canonical, digest, expect_keys, integer, mapping, number, read_document, write_document
from .execution import _rss
from .hardware import DeviceProfile
from .planner import seal

_SCHEMA = "tensorbudget.adapter.plan.v1"


class Adapter(Protocol):
    name: str
    version: str

    def estimate(self, config: dict, candidate: dict) -> int: ...

    def execute(self, config: dict, candidate: dict, *, probe: bool) -> dict: ...


def _reference(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", value):
        raise BudgetError("explicit trusted adapter must be module:factory")
    return value


def _inputs(paths):
    return {str(Path(path).resolve()): file_digest(Path(path).resolve()) for path in paths}


def _kill(process):
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.kill()
    process.wait()


def _invoke(request, limit, seconds):
    if seconds <= 0:
        return {"status": "TIMEOUT"}
    with tempfile.TemporaryDirectory(prefix="tensorbudget-adapter-") as directory:
        root = Path(directory)
        path, output = root/"request.json", root/"result.json"
        write_document(path, request)
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
        start = time.monotonic()
        proc = subprocess.Popen([sys.executable, "-m", "tensorbudget.adapter_worker", str(path), str(output)],
                                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=os.name == "posix")
        peak = 0
        status = None
        try:
            while proc.poll() is None:
                peak = max(peak, _rss(proc.pid) or 0)
                if peak > limit:
                    status = "BUDGET_EXCEEDED"
                    break
                if time.monotonic()-start >= seconds:
                    status = "TIMEOUT"
                    break
                time.sleep(0.01)
        finally:
            _kill(proc)
        elapsed = time.monotonic()-start
        if status is not None:
            return {"status": status, "peak_rss_bytes": peak, "elapsed_seconds": elapsed}
        if not output.exists():
            return {"status": "WORKER_FAILED", "returncode": proc.returncode, "peak_rss_bytes": peak}
        try:
            result = mapping(read_document(output), "adapter result")
        except (ValueError, BudgetError):
            return {"status": "ERROR", "reason": "invalid adapter result"}
        reported = result.get("peak_rss_bytes")
        if reported is not None:
            peak = max(peak, integer(reported, "adapter peak RSS", 0, 10**15))
        if result.get("status") == "PASSED":
            if proc.returncode != 0:
                result["status"] = "WORKER_FAILED"
            elif not peak:
                result["status"] = "UNVERIFIED"
            elif peak > limit:
                result["status"] = "BUDGET_EXCEEDED"
            elif elapsed > seconds:
                result["status"] = "TIMEOUT"
        return {**result, "peak_rss_bytes": peak, "elapsed_seconds": elapsed}


def _normalize(spec):
    spec = mapping(spec, "adapter workload")
    expect_keys(spec, {"config", "candidates", "budget"}, {"config", "candidates", "budget", "input_files"}, "adapter workload")
    config = mapping(spec["config"], "adapter config")
    candidates = spec["candidates"]
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 128:
        raise BudgetError("adapter requires 1 to 128 ordered candidates")
    if any(not isinstance(c, dict) for c in candidates) or len({digest(c) for c in candidates}) != len(candidates):
        raise BudgetError("adapter candidates must be distinct JSON objects")
    files = spec.get("input_files", [])
    if not isinstance(files, list) or len(files)>128 or any(not isinstance(path, str) or not path for path in files):
        raise BudgetError("input_files must contain up to 128 paths")
    files = sorted({str(Path(path).resolve()) for path in files})
    budget = mapping(spec["budget"], "budget")
    expect_keys(budget, {"host_gib"}, {"host_gib", "headroom_gib", "estimate_seconds", "probe_seconds", "run_seconds"}, "adapter budget")
    budget = {"host_gib": number(budget["host_gib"], "host_gib", .001, 10**6),
              "headroom_gib": number(budget.get("headroom_gib", .0625), "headroom_gib", 0, 10**6),
              "estimate_seconds": number(budget.get("estimate_seconds", 20), "estimate_seconds", .1, 3600),
              "probe_seconds": number(budget.get("probe_seconds", 20), "probe_seconds", .1, 3600),
              "run_seconds": number(budget.get("run_seconds", 120), "run_seconds", .1, 86400)}
    if budget["headroom_gib"] >= budget["host_gib"]:
        raise BudgetError("headroom must be smaller than host budget")
    result = {"config": config, "candidates": candidates, "input_files": files, "budget": budget}
    if len(canonical(result)) > 2*1024**2:
        raise BudgetError("adapter workload exceeds 2 MiB")
    return result


def _plan(adapter, spec, identity=None):
    adapter = _reference(adapter)
    spec = _normalize(spec)
    budget = spec["budget"]
    profile = DeviceProfile.detect()
    if profile.effective_available_bytes is None:
        raise BudgetError("host available memory could not be measured")
    limit = min(profile.effective_available_bytes, int(GIB*budget["host_gib"]))-int(GIB*budget["headroom_gib"])
    if limit <= 0:
        raise BudgetError("no host memory available after headroom")
    inputs = _inputs(spec["input_files"])
    request = {"adapter": adapter, "identity": identity, "operation": "estimate", "config": spec["config"], "candidates": spec["candidates"]}
    result = _invoke(request, limit, budget["estimate_seconds"])
    if result["status"] != "PASSED":
        raise BudgetError(f"adapter estimation failed: {result['status']}: {result.get('reason','')}")
    if _inputs(spec["input_files"]) != inputs:
        raise BudgetError("declared adapter inputs changed during estimation")
    if len(result["estimates"]) != len(spec["candidates"]):
        raise BudgetError("adapter returned an incorrect estimate count")
    candidates = [{"id": digest(c), "config": c, "estimated_peak_bytes": value,
                   "status": "ESTIMATED" if value <= limit else "INFEASIBLE"}
                  for c, value in zip(spec["candidates"], result["estimates"])]
    return seal({"schema": _SCHEMA, "adapter_identity": result["identity"], "workload": spec,
                 "hardware_fingerprint": profile.fingerprint(), "limit_bytes": limit, "input_fingerprints": inputs,
                 "candidates": candidates, "selected": None, "observations": [],
                 "status": "ESTIMATED" if any(c["status"] == "ESTIMATED" for c in candidates) else "INFEASIBLE",
                 "measurement_scope": "single worker host RSS; adapter estimates and metrics are self-reported"})


def adapter_plan(adapter: str, spec: dict) -> dict:
    return _plan(adapter, spec)


def _fresh(adapter, plan):
    adapter = _reference(adapter)
    if not isinstance(plan, dict) or plan.get("schema") != _SCHEMA or plan.get("digest") != seal(plan)["digest"]:
        raise BudgetError("invalid adapter plan integrity")
    if plan["adapter_identity"]["reference"] != adapter:
        raise BudgetError("explicit adapter does not match plan")
    if DeviceProfile.detect().fingerprint() != plan["hardware_fingerprint"] or _inputs(plan["workload"]["input_files"]) != plan["input_fingerprints"]:
        raise BudgetError("hardware or declared adapter inputs changed; replan")
    fresh = _plan(adapter, plan["workload"], plan["adapter_identity"])
    if [(c["id"], c["estimated_peak_bytes"]) for c in fresh["candidates"]] != [(c["id"], c["estimated_peak_bytes"]) for c in plan["candidates"]]:
        raise BudgetError("adapter estimates changed; replan")
    if fresh["hardware_fingerprint"] != plan["hardware_fingerprint"] or fresh["input_fingerprints"] != plan["input_fingerprints"]:
        raise BudgetError("declared adapter inputs changed; replan")
    return fresh


def _execute_candidate(plan, candidate, operation, seconds):
    request = {"adapter": plan["adapter_identity"]["reference"], "identity": plan["adapter_identity"],
               "operation": operation, "config": plan["workload"]["config"], "candidate": candidate["config"]}
    result = _invoke(request, plan["limit_bytes"], seconds)
    if _inputs(plan["workload"]["input_files"]) != plan["input_fingerprints"]:
        raise BudgetError("declared adapter inputs changed during execution")
    return {"candidate_id": candidate["id"], **result}


def adapter_probe(adapter: str, plan: dict, max_candidates: int = 3) -> dict:
    count = integer(max_candidates, "max_candidates", 1, 128)
    fresh = _fresh(adapter, plan)
    deadline = time.monotonic()+fresh["workload"]["budget"]["probe_seconds"]
    observations = []
    selected = None
    for candidate in [c for c in fresh["candidates"] if c["status"] == "ESTIMATED"][:count]:
        result = _execute_candidate(fresh, candidate, "probe", deadline-time.monotonic())
        observations.append(result)
        if result["status"] == "PASSED":
            selected = candidate["id"]
            break
        if result["status"] == "TIMEOUT":
            break
    return seal({**fresh, "status": "PROBE_PASSED" if selected else "PROBE_FAILED",
                 "selected": selected, "observations": observations})


def adapter_run(adapter: str, plan: dict) -> dict:
    fresh = _fresh(adapter, plan)
    if plan["status"] != "PROBE_PASSED" or not any(o.get("candidate_id") == plan["selected"] and o.get("status") == "PASSED" for o in plan["observations"]):
        raise BudgetError("adapter execution requires a passing probe")
    if not any(o.get("candidate_id") == plan["selected"] and o.get("status") == "PASSED" and 0 < o.get("peak_rss_bytes",0) <= fresh["limit_bytes"] for o in plan["observations"]):
        raise BudgetError("previously measured probe no longer fits; re-probe")
    candidate = next((c for c in fresh["candidates"] if c["id"] == plan["selected"] and c["status"] == "ESTIMATED"), None)
    if candidate is None:
        raise BudgetError("probed adapter candidate no longer fits; replan")
    result = _execute_candidate(fresh, candidate, "run", fresh["workload"]["budget"]["run_seconds"])
    return seal({"schema": "tensorbudget.adapter.report.v1", "plan_digest": plan["digest"],
                 "status": "RUN_COMPLETED" if result["status"] == "PASSED" else "RUN_FAILED",
                 "candidate_id": candidate["id"], "adapter_identity": fresh["adapter_identity"],
                 "hardware_fingerprint": fresh["hardware_fingerprint"], "result": result,
                 "measurement_scope": fresh["measurement_scope"]})
