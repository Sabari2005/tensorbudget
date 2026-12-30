import time
from pathlib import Path

from .checkpoint import checkpoint_info, checkpoint_output, file_digest, resolve_checkpoint
from .common import BudgetError, integer, number
from .execution import _fresh, _input_fingerprints, _run_worker
from .planner import seal
from .schema import MLP_KINDS

_RETRY = {"OOM", "BUDGET_EXCEEDED"}


def _progress(path):
    if path is None or not Path(path).is_file():
        return None
    info = checkpoint_info(path)
    return {"path": str(path), "sha256": file_digest(path), "completed_updates": info["completed_updates"]}


def adaptive_run(plan, *, checkpoint, artifact=None, resume=None, checkpoint_every=1, max_attempts=4, max_seconds=None):
    interval = integer(checkpoint_every, "checkpoint_every", 1, 100000)
    count = integer(max_attempts, "max_attempts", 1, 128)
    if not checkpoint:
        raise BudgetError("adaptive training requires a persistent checkpoint destination")
    fresh = _fresh(plan)
    work = fresh["workload"]
    if work["model"]["kind"] not in MLP_KINDS or work["model"].get("device","cpu")!="cpu" or work["task"]["mode"] != "train":
        raise BudgetError("adaptive recovery supports verified CPU MLP training only")
    if plan["status"] != "PROBE_PASSED":
        raise BudgetError("adaptive execution requires a probe-passed plan")
    selected = next((c for c in fresh["candidates"] if c["id"] == plan["selected"]), None)
    if selected is None or not any(o.get("candidate_id") == selected["id"] and o.get("status") == "PASSED" for o in plan["observations"]):
        raise BudgetError("adaptive execution requires a passing selected candidate")
    duration = work["budget"]["run_seconds"]
    if max_seconds is not None:
        duration = min(duration, number(max_seconds, "max_seconds", .1, 86400))
    fingerprints = _input_fingerprints(work)
    if fingerprints != plan.get("input_fingerprints"):
        raise BudgetError("workload inputs changed; replan and probe")
    if artifact and Path(artifact).exists():
        raise BudgetError("artifact already exists; choose a new output")
    resume_path = str(resolve_checkpoint(resume)) if resume else None
    resume_hash = file_digest(resume_path) if resume_path else None
    if resume_hash != plan.get("resume_fingerprint"):
        raise BudgetError("resume checkpoint does not match probe")
    candidates = sorted((c for c in fresh["candidates"] if c["dtype"] == selected["dtype"] and c["micro_batch"] <= selected["micro_batch"]),
                        key=lambda c: -c["micro_batch"])[:count]
    deadline = time.monotonic()+duration
    attempts = []
    result = {"status": "NO_FEASIBLE_CANDIDATE"}
    completed = False
    with checkpoint_output(checkpoint, resume_path, work, artifact) as target:
        state = _progress(resume_path)
        if resume_path and (not state or state["sha256"] != resume_hash):
            raise BudgetError("resume checkpoint changed before adaptive execution")
        for index, candidate in enumerate(candidates):
            if time.monotonic() >= deadline:
                result = {"status": "TIMEOUT", "reason": "adaptive session deadline exhausted"}
                break
            if _input_fingerprints(work) != fingerprints:
                raise BudgetError("workload inputs changed during adaptive execution")
            if state and file_digest(state["path"]) != state["sha256"]:
                raise BudgetError("adaptive checkpoint changed between attempts")
            current = _fresh(plan)
            candidate = next(c for c in current["candidates"] if c["id"] == candidate["id"])
            before = state["completed_updates"] if state else 0
            attempt = {"candidate_id": candidate["id"], "micro_batch": candidate["micro_batch"],
                       "dtype": candidate["dtype"], "resumed_from_step": before}
            attempts.append(attempt)
            if candidate["status"] != "ESTIMATED":
                result = {"status": "NO_LONGER_FITS", "reason": candidate["reason"]}
                attempt["result"] = result
                continue
            limit = current["effective_budget_bytes"]-current["headroom_bytes"]
            path, checksum = (state["path"],state["sha256"]) if state else (None,None)
            if index != 0:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    result = {"status":"TIMEOUT","reason":"adaptive session deadline exhausted"}
                    attempt["result"] = result
                    break
                check = _run_worker(work,candidate,True,min(work["budget"]["probe_seconds"],remaining),
                                    limit,expected_fingerprints=fingerprints,resume=path,resume_fingerprint=checksum)
                attempt["probe"] = check
                if _input_fingerprints(work) != fingerprints or (state and file_digest(state["path"]) != checksum):
                    raise BudgetError("inputs or checkpoint changed during adaptive probe")
                if check["status"] != "PASSED":
                    result = check
                    attempt["result"] = check
                    if check["status"] in _RETRY:
                        continue
                    break
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                result = {"status": "TIMEOUT", "reason": "adaptive session deadline exhausted"}
                attempt["result"] = result
                break
            result = _run_worker(work,candidate,False,remaining,limit,artifact,
                                 expected_fingerprints=fingerprints,resume=path,resume_fingerprint=checksum,
                                 checkpoint=target,checkpoint_every=interval)
            attempt["result"] = result
            if _input_fingerprints(work) != fingerprints:
                raise BudgetError("workload inputs changed during adaptive execution")
            if state and state["path"] != target and file_digest(state["path"]) != state["sha256"]:
                raise BudgetError("source resume checkpoint changed during adaptive execution")
            updated = _progress(target)
            if updated is not None:
                if not before <= updated["completed_updates"] <= work["task"]["steps"]:
                    raise BudgetError("adaptive checkpoint update count is inconsistent")
                state = updated
            attempt["committed_step"] = state["completed_updates"] if state else 0
            if result["status"] == "PASSED":
                steps = work["task"]["steps"]
                if not state or state["path"] != target or state["completed_updates"] != steps or result.get("committed_updates") != steps or result.get("session_updates") != steps-before or result.get("training_samples_processed") != steps*work["task"]["effective_batch"]:
                    raise BudgetError("adaptive worker completion and committed checkpoint disagree")
                completed = True
                break
            if state and state["completed_updates"] == work["task"]["steps"]:
                result = {**result,"reason": "target step committed but worker did not complete; checkpoint preserved"}
                attempt["result"] = result
                break
            if result["status"] not in _RETRY:
                break
        retained = _progress(target)
        if retained is not None and retained != state:
            raise BudgetError("adaptive checkpoint changed before report")
        if retained is None:
            retained = state
    return seal({"schema": "tensorbudget.adaptive.report.v1", "status": "RUN_COMPLETED" if completed else "RUN_FAILED",
                 "plan_digest": plan["digest"], "hardware_fingerprint": plan["hardware_fingerprint"],
                 "attempts": attempts, "result": result, "checkpoint": retained,
                 "policy": {"max_attempts": count, "max_seconds": duration, "checkpoint_every": interval,
                            "retry_on": sorted(_RETRY), "fixed_dtype": selected["dtype"]}})
