from dataclasses import dataclass

from .common import BudgetError, GIB, digest
from .estimate import estimate
from .nvidia import select_device
from .schema import MLP_KINDS, Workload
from .runtime_identity import numpy_runtime_identity, torch_runtime_identity, mlx_runtime_identity
from .calibration import estimate_calibrated, validate_calibration


def seal(plan):
    unsigned = {k:v for k,v in plan.items() if k!="digest"}
    return {**unsigned,"digest":digest(unsigned)}


def validate_plan(plan):
    if not isinstance(plan,dict) or plan.get("schema_version")!=1:
        raise BudgetError("unsupported plan schema")
    if plan.get("digest")!=seal(plan)["digest"]:
        raise BudgetError("plan digest does not match its content")
    Workload.parse(plan["workload"])
    if not isinstance(plan.get("candidates"),list):
        raise BudgetError("missing candidate list")
    return plan


@dataclass
class Plan:
    data: dict

    def explain(self):
        rows = [f"Status: {self.data['status']}",f"Candidates: {len(self.data['candidates'])}"]
        for c in self.data["candidates"]:
            rows.append(f"{c['id']}  {c['status']}  {c['estimate']['peak_bytes']/GIB:.3f} GiB  {c['reason']}")
        return "\n".join(rows)


class Planner:
    def __init__(self, profile, calibration=None):
        self.profile = profile
        self.calibration = validate_calibration(calibration) if calibration is not None else None

    def plan(self, workload):
        w=workload.data
        model,task=w["model"],w["task"]
        runtime_identity = torch_runtime_identity() if model["kind"]=="torch_mlp" else numpy_runtime_identity() if model["kind"]=="numpy_mlp" else mlx_runtime_identity(model["device"]) if model["kind"]=="mlx_mlp" else None
        mlx=model["kind"]=="mlx_mlp"
        cuda=model.get("device")=="cuda"
        gpu=select_device(self.profile,model["gpu_index"]) if cuda else None
        gpu_limit=None
        if cuda:
            runtime_identity={**runtime_identity,"backend":"torch_cuda","gpu_uuid":gpu["uuid"] if gpu else None}
            gpu_limit=max(0,min(int(w["budget"]["gpu_gib"]*GIB),gpu["free_bytes"])-int(w["budget"]["gpu_headroom_gib"]*GIB)) if gpu else None
        hardware_fingerprint = self.profile.fingerprint()
        effective = self.profile.effective_available_bytes
        limit = workload.host_budget_bytes
        if effective is not None:
            limit = min(limit,effective)
        headroom=int(w["budget"]["headroom_gib"]*GIB)
        mlx_limit=max(0,min(int(w["budget"]["mlx_gib"]*GIB),limit-headroom)) if mlx else None
        candidates=[]
        if len(w["permitted"]["dtypes"])*len(w["permitted"]["micro_batches"])>128:
            raise BudgetError("candidate space exceeds 128 configurations")
        for dtype in w["permitted"]["dtypes"]:
            for micro in w["permitted"]["micro_batches"]:
                active = task["effective_batch"] if model["kind"] in MLP_KINDS else task["batch"]
                if micro>active or active%micro:
                    continue
                e=estimate(workload,dtype,micro)
                if self.calibration is not None and model["kind"] in MLP_KINDS and not cuda and (not mlx or model["device"]=="cpu"):
                    e["calibration"] = estimate_calibrated(self.calibration,w,dtype,micro,e["peak_bytes"],hardware_fingerprint,runtime_identity,e.get("mlx_peak_bytes") if mlx else None)
                admission = e.get("calibration",{}).get("admission_peak_bytes",e["peak_bytes"])
                reason="analytical estimate within budget; probe required"
                status="ESTIMATED"
                if admission+headroom>limit:
                    status="INFEASIBLE"
                    reason="admission peak plus headroom exceeds available budget"
                elif effective is None:
                    status="UNCERTAIN"
                    reason="effective available memory is unknown"
                elif mlx and model["device"]=="metal" and (self.profile.os!="Darwin" or self.profile.architecture!="arm64"):
                    status,reason="UNCERTAIN","Metal requires native Apple Silicon"
                elif mlx and e.get("calibration",{}).get("allocator",{}).get("admission_peak_bytes",e["mlx_peak_bytes"])>mlx_limit:
                    status,reason="INFEASIBLE","MLX allocator admission peak exceeds unified memory allowance"
                elif cuda and gpu is None:
                    status,reason="UNCERTAIN","requested physical GPU UUID/free memory unavailable"
                elif cuda and e["gpu_peak_bytes"]>gpu_limit:
                    status,reason="INFEASIBLE","estimated device peak exceeds GPU budget"
                elif model["kind"]=="dense_decoder":
                    status="UNCERTAIN"
                    reason="architecture estimate only; no decoder executor in this release"
                elif model["kind"] in MLP_KINDS and task["mode"]=="train" and micro!=active:
                    reason="gradient accumulation preserves effective batch; floating point order may differ"
                candidates.append({"id":f"{dtype}-mb{micro}","dtype":dtype,"micro_batch":micro,"accumulation_steps":active//micro,"estimate":e,"status":status,"reason":reason,**({"gpu_uuid":gpu["uuid"],"gpu_budget_bytes":gpu_limit} if cuda and gpu else {}),**({"mlx_budget_bytes":mlx_limit} if mlx else {})})
        def memory(candidate):
            e=candidate["estimate"]
            return e.get("calibration",{}).get("admission_peak_bytes",e["peak_bytes"])
        for c in candidates:
            rivals = [r for r in candidates if r["dtype"] == c["dtype"] and r["status"] == c["status"]]
            c["pareto_efficient"] = not any(
                memory(r) <= memory(c) and
                r["accumulation_steps"] <= c["accumulation_steps"] and
                (memory(r) < memory(c) or r["accumulation_steps"] < c["accumulation_steps"])
                for r in rivals
            )
        order={"ESTIMATED":0,"UNCERTAIN":1,"INFEASIBLE":2}
        candidates.sort(key=lambda c:(order[c["status"]],w["permitted"]["dtypes"].index(c["dtype"]),-c["micro_batch"],memory(c)))
        selected=next((c["id"] for c in candidates if c["status"]=="ESTIMATED"),None)
        status="ESTIMATED" if selected else ("UNCERTAIN" if any(c["status"]=="UNCERTAIN" for c in candidates) else "INFEASIBLE")
        runtime = {"runtime_identity":runtime_identity} if runtime_identity is not None else {}
        if self.calibration is not None:
            runtime["calibration_snapshot"]=self.calibration
        return Plan(seal({**runtime,"schema_version":1,"workload":w,"profile":self.profile.to_dict(),"hardware_fingerprint":hardware_fingerprint,"effective_budget_bytes":limit,"headroom_bytes":headroom,"status":status,"selected":selected,"candidates":candidates,"observations":[]}))
