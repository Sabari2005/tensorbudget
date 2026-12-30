import math
import statistics

from .common import BudgetError, digest, integer
from .estimate import estimate
from .optimizer import DEFAULT, normalize
from .schema import MLP_KINDS, Workload

_SCHEMA = "tensorbudget.calibration.v1"
_ESTIMATOR = "mlp_peak_v1"
_MAX_RECORDS = 256
_GUARD = 1.15


def _seal(document):
    return {**document,"digest":digest(document)}


def _key(work, dtype, hardware, runtime):
    return {"estimator":_ESTIMATOR,"hardware_fingerprint":hardware,"runtime":runtime,"kind":work["model"]["kind"],"mode":work["task"]["mode"],"dtype":dtype,"dataset_source":"local" if "path" in work["dataset"] else "synthetic","weights_source":"local" if "weights" in work["model"] else "synthetic",**({"optimizer":work["task"]["optimizer"]} if "optimizer" in work["task"] else {})}


def _shape(work, micro):
    model,task,data = work["model"],work["task"],work["dataset"]
    return {k:model[k] for k in ("input_dim","hidden_dim","classes")} | {"samples":data["samples"],"validation_samples":data["validation_samples"],"effective_batch":task["effective_batch"],"micro_batch":micro,"steps":task["steps"] if task["mode"]=="train" else 0}


def evidence_record(plan, report):
    from .planner import seal, validate_plan
    validate_plan(plan)
    if not isinstance(report,dict) or report.get("digest")!=seal(report)["digest"] or report.get("schema_version")!=1:
        raise BudgetError("run report lacks a valid digest")
    if plan.get("status")!="PROBE_PASSED" or report.get("status")!="RUN_COMPLETED" or report.get("plan_digest")!=plan["digest"] or report.get("candidate_id")!=plan.get("selected") or report.get("hardware_fingerprint")!=plan["hardware_fingerprint"]:
        raise BudgetError("calibration requires a matching verified plan and successful full run")
    if not any(o.get("candidate_id")==plan["selected"] and o.get("status")=="PASSED" for o in plan["observations"]):
        raise BudgetError("calibration requires a passing probe observation")
    work = Workload.parse(plan["workload"])
    w = work.data
    if w["model"]["kind"] not in ("numpy_mlp","torch_mlp") or w["model"].get("device","cpu")!="cpu" or not plan.get("runtime_identity"):
        raise BudgetError("calibration currently supports version-identified MLP CPU runtimes")
    candidate = next((c for c in plan["candidates"] if c["id"]==plan["selected"] and c["status"]=="ESTIMATED"),None)
    if candidate is None:
        raise BudgetError("calibration candidate is missing or infeasible")
    micro = integer(candidate["micro_batch"],"micro_batch",1,w["task"]["effective_batch"])
    dtype = candidate["dtype"]
    if dtype not in w["permitted"]["dtypes"] or micro not in w["permitted"]["micro_batches"] or w["task"]["effective_batch"]%micro:
        raise BudgetError("invalid candidate configuration")
    result = report["result"]
    if result.get("status")!="PASSED" or result.get("resumed_from_step",0)!=0 or result.get("checkpoint") or plan.get("resume_fingerprint"):
        raise BudgetError("calibration excludes failed, checkpointed and resumed runs")
    expected = w["task"]["steps"] if w["task"]["mode"]=="train" else 0
    if result.get("committed_updates")!=expected or result.get("training_samples_processed")!=expected*w["task"]["effective_batch"]:
        raise BudgetError("calibration run did not complete the declared workload")
    actual = integer(result.get("peak_rss_bytes"),"peak_rss_bytes",1,10**15)
    if actual>plan["effective_budget_bytes"]-plan["headroom_bytes"]:
        raise BudgetError("calibration observation exceeds the verified budget")
    baseline = estimate(work,dtype,micro)["peak_bytes"]
    if candidate["estimate"]["peak_bytes"]!=baseline:
        raise BudgetError("calibration evidence uses an incompatible estimator")
    key = _key(w,dtype,plan["hardware_fingerprint"],plan["runtime_identity"])
    if result.get("optimizer",DEFAULT)!=w["task"].get("optimizer",DEFAULT):
        raise BudgetError("optimizer configuration does not match executed evidence")
    if result.get("numpy_version")!=key["runtime"]["numpy"] or (w["model"]["kind"]=="torch_mlp" and result.get("torch_version")!=key["runtime"]["torch"]):
        raise BudgetError("runtime version does not match executed evidence")
    return {"key":key,"shape":_shape(w,micro),"analytical_bytes":baseline,"observed_bytes":actual,"report_digest":report["digest"]}


def _record_check(record):
    if not isinstance(record,dict) or set(record)!={"key","shape","analytical_bytes","observed_bytes","report_digest"}:
        raise BudgetError("invalid calibration record")
    key = record["key"]
    if not isinstance(key,dict) or set(key)-{"optimizer"}!={"estimator","hardware_fingerprint","runtime","kind","mode","dtype","dataset_source","weights_source"} or key["estimator"]!=_ESTIMATOR or key["kind"] not in ("numpy_mlp","torch_mlp") or key["mode"] not in ("train","inference") or key["dtype"] not in ("fp32","fp64") or key["dataset_source"] not in ("local","synthetic") or key["weights_source"] not in ("local","synthetic"):
        raise BudgetError("incompatible calibration key")
    if "optimizer" in key and (key["mode"]!="train" or normalize(key["optimizer"])!=key["optimizer"] or key["optimizer"]==DEFAULT):
        raise BudgetError("invalid calibration optimizer configuration")
    runtime = key["runtime"]
    expected = {"backend","numpy","python","implementation"}|({"torch"} if key["kind"]=="torch_mlp" else set())
    if not isinstance(runtime,dict) or set(runtime)!=expected or runtime["backend"]!=("torch_cpu" if key["kind"]=="torch_mlp" else "numpy_cpu") or any(not isinstance(v,str) or not v or len(v)>256 for v in runtime.values()):
        raise BudgetError("invalid calibration runtime identity")
    for value in (key["hardware_fingerprint"],record["report_digest"]):
        if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
            raise BudgetError("invalid calibration fingerprint")
    shape = record["shape"]
    if not isinstance(shape,dict) or set(shape)!={"input_dim","hidden_dim","classes","samples","validation_samples","effective_batch","micro_batch","steps"}:
        raise BudgetError("invalid calibration shape")
    for k,v in shape.items():
        integer(v,k,0 if k=="steps" else 1,10**7)
    if shape["micro_batch"]>shape["effective_batch"] or shape["effective_batch"]%shape["micro_batch"]:
        raise BudgetError("invalid calibration microbatch")
    integer(record["analytical_bytes"],"analytical_bytes",1,10**15)
    integer(record["observed_bytes"],"observed_bytes",1,10**15)
    return record


def _groups(records):
    buckets = {}
    for record in records:
        buckets.setdefault(digest(record["key"]),[]).append(record)
    output = []
    for group_id,members in sorted(buckets.items()):
        distinct = {}
        for r in members:
            shape_id = digest(r["shape"])
            if shape_id not in distinct or r["observed_bytes"]/r["analytical_bytes"]>distinct[shape_id]["observed_bytes"]/distinct[shape_id]["analytical_bytes"]:
                distinct[shape_id]=r
        points = [distinct[k] for k in sorted(distinct)]
        group = {"id":group_id,"key":members[0]["key"],"observations":len(members),"distinct_shapes":len(points),"status":"INSUFFICIENT_DATA"}
        if len(points)>=6:
            held = [r for i,r in enumerate(points) if i%3==2]
            training = [r for i,r in enumerate(points) if i%3!=2]
            ratios = [r["observed_bytes"]/r["analytical_bytes"] for r in training]
            median = statistics.median(ratios)
            upper = max(ratios)*_GUARD
            covered = sum(r["observed_bytes"]<=math.ceil(r["analytical_bytes"]*upper) for r in held)
            base_errors = [abs(r["analytical_bytes"]-r["observed_bytes"])/r["observed_bytes"] for r in held]
            calibrated_errors = [abs(r["analytical_bytes"]*median-r["observed_bytes"])/r["observed_bytes"] for r in held]
            envelope = {k:[min(r["shape"][k] for r in training),max(r["shape"][k] for r in training)] for k in training[0]["shape"]}
            group.update(status="VALIDATED" if covered==len(held) else "HOLDOUT_MISS",train_shapes=len(training),holdout_shapes=len(held),holdout_covered=covered,median_ratio=median,guarded_upper_ratio=upper,baseline_holdout_median_ape=statistics.median(base_errors),calibrated_holdout_median_ape=statistics.median(calibrated_errors),envelope=envelope)
        output.append(group)
    return output


def build_calibration(records):
    if not isinstance(records,list) or not 1<=len(records)<=_MAX_RECORDS:
        raise BudgetError("calibration requires 1 to 256 successful run records")
    checked = [_record_check(r) for r in records]
    if len({r["report_digest"] for r in checked})!=len(checked):
        raise BudgetError("duplicate calibration report")
    ordered = sorted(checked,key=lambda r:r["report_digest"])
    return _seal({"schema":_SCHEMA,"records":ordered,"groups":_groups(ordered)})


def validate_calibration(document):
    if not isinstance(document,dict) or set(document)!={"schema","records","groups","digest"} or document["schema"]!=_SCHEMA:
        raise BudgetError("unsupported calibration schema")
    rebuilt = build_calibration(document["records"])
    if document!=rebuilt:
        raise BudgetError("calibration integrity or derived groups do not match")
    return rebuilt


def estimate_calibrated(snapshot, work, dtype, micro, analytical, hardware, runtime):
    key = _key(work,dtype,hardware,runtime)
    group = next((g for g in snapshot["groups"] if g["key"]==key),None)
    if group is None:
        return {"status":"NO_MATCH","admission_peak_bytes":analytical}
    if group["status"]!="VALIDATED":
        return {"status":group["status"],"admission_peak_bytes":analytical}
    shape = _shape(work,micro)
    if any(not lo<=shape[k]<=hi for k,(lo,hi) in group["envelope"].items()):
        return {"status":"OUT_OF_RANGE","admission_peak_bytes":analytical}
    predicted = math.ceil(analytical*group["median_ratio"])
    upper = math.ceil(analytical*group["guarded_upper_ratio"])
    return {"status":"MATCHED","group_id":group["id"],"predicted_peak_bytes":predicted,"empirical_guard_bytes":upper,"admission_peak_bytes":max(analytical,upper),"holdout_shapes":group["holdout_shapes"],"holdout_covered":group["holdout_covered"],"note":"empirical guard is not a probabilistic bound; a passing local probe is still required"}
