from pathlib import Path

from .common import BudgetError, GIB, MIB, digest, integer, number
from .gguf import inspect_gguf
from .gguf_runtime import fit_gguf
from .hardware import DeviceProfile


def plan_offload(path,prompt_tokens,generation_tokens,host_gib,gpu_gib,gpu_index=None,profile=None):
    profile=profile or DeviceProfile.detect()
    requested_gpu=int(number(gpu_gib,"gpu_gib",0.001,10**6)*GIB)
    if gpu_index is not None:
        integer(gpu_index,"gpu_index",0,10000)
        matches=[d for d in profile.accelerators if d.get("kind")=="nvidia" and d.get("index")==gpu_index]
        if len(matches)!=1 or type(matches[0].get("free_bytes")) is not int or matches[0]["free_bytes"]<0:
            raise BudgetError("requested GPU index and free memory are not present in the hardware inventory")
        device={"kind":"nvidia","index":gpu_index,"name":matches[0]["name"],"free_bytes":matches[0]["free_bytes"]}
        gpu_limit=min(requested_gpu,device["free_bytes"])
    else:
        device={"kind":"hypothetical","requested_bytes":requested_gpu}
        gpu_limit=requested_gpu
    path=Path(path).resolve(strict=True)
    spec=inspect_gguf(path)
    cpu=fit_gguf(path,prompt_tokens,generation_tokens,host_gib,profile)
    if cpu["model_fingerprint"]!=spec["fingerprint"]:
        raise BudgetError("GGUF metadata changed during offload planning")
    host_limit=cpu["budget_bytes"]
    layer_count=spec["model"]["block_count"]
    kv=cpu["estimate"]["kv_cache_bytes"]
    spans=spec["layer_tensor_span_bytes"]
    result={"schema":"tensorbudget.gguf-offload.v1","model_path":str(path),"model_fingerprint":spec["fingerprint"],"architecture":spec["architecture"],"request":{"prompt_tokens":prompt_tokens,"generation_tokens":generation_tokens,"host_gib":host_gib,"gpu_gib":gpu_gib,"gpu_index":gpu_index},"device":device,"host_budget_bytes":host_limit,"gpu_budget_bytes":gpu_limit,"candidates":[],"selected":None,"status":"UNCERTAIN","reason":None,"notes":["Analytical suffix-block placement only; no GPU runtime is launched.","Tensor spans include alignment padding. Non-block tensors and the output head remain on host.","F16 K/V cache is apportioned by block count. GPU runtime reserve is a 512 MiB heuristic; host reserve is 256 MiB.","The host load envelope assumes the complete source file and KV cache can be resident during staging. A candidate exceeding it is explicitly uncertain. Actual backend allocations and GPU placement require hardware-backed validation."]}
    if kv is None:
        result.update(status=cpu["status"],reason=cpu["reason"])
    elif type(layer_count) is not int or not 1<=layer_count<=4096 or set(spans)!={str(i) for i in range(layer_count)} or kv%layer_count:
        result.update(reason="complete contiguous block tensor spans and uniform per-layer KV cache are required")
    else:
        transferred=0
        kv_per_layer=kv//layer_count
        host_reserve=256*MIB
        gpu_reserve=512*MIB
        envelope=spec["file_bytes"]+kv+host_reserve
        for count in range(1,layer_count+1):
            transferred+=spans[str(layer_count-count)]
            gpu_kv=kv_per_layer*count
            gpu_bytes=transferred+gpu_kv+gpu_reserve
            host_bytes=spec["file_bytes"]-transferred+kv-gpu_kv+host_reserve
            if host_bytes>host_limit or gpu_bytes>gpu_limit:
                status="INFEASIBLE"
            elif envelope>host_limit or profile.effective_available_bytes is None:
                status="HOST_LOAD_UNCERTAIN"
            else:
                status="ESTIMATE_ONLY"
            result["candidates"].append({"gpu_layers":count,"host_layers":layer_count-count,"offloaded_weight_span_bytes":transferred,"gpu_kv_bytes":gpu_kv,"host_kv_bytes":kv-gpu_kv,"host_steady_state_bytes":host_bytes,"host_load_envelope_bytes":envelope,"gpu_estimated_bytes":gpu_bytes,"status":status})
        passing=[c for c in result["candidates"] if c["status"]=="ESTIMATE_ONLY"]
        uncertain=[c for c in result["candidates"] if c["status"]=="HOST_LOAD_UNCERTAIN"]
        if passing:
            result.update(status="ESTIMATE_ONLY",selected=passing[-1],reason="highest estimated trailing block count within both budgets")
        elif uncertain:
            result.update(status="HOST_LOAD_UNCERTAIN",selected=uncertain[-1],reason="steady state may fit, but host staging is not established")
        else:
            result.update(status="INFEASIBLE",reason="no offloaded block count fits the modeled budgets")
    return {**result,"digest":digest(result)}
