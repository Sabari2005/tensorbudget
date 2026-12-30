from bisect import bisect_right
from pathlib import Path

from .common import BudgetError, GIB, MIB, integer, mapping, number, expect_keys
from .gguf import inspect_gguf
from .gguf_runtime import fit_gguf
from .hardware import DeviceProfile
from .planner import seal

_RESERVE = 512*MIB


def _placement(weights, capacities):
    prefix=[0]
    for value in reversed(weights):
        prefix.append(prefix[-1]+value)
    limit=len(weights)
    states={0:(0,())}
    for mask in range(1<<len(capacities)):
        if mask not in states:
            continue
        covered, chain=states[mask]
        for i, capacity in enumerate(capacities):
            if mask&(1<<i) or capacity<=0 or covered==limit:
                continue
            end=bisect_right(prefix,prefix[covered]+capacity,lo=covered+1)-1
            if end<=covered:
                continue
            next_mask=mask|(1<<i)
            candidate=(end,chain+((i,covered,end),))
            previous=states.get(next_mask)
            if previous is None or candidate[0]>previous[0] or (candidate[0]==previous[0] and candidate[1]<previous[1]):
                states[next_mask]=candidate
    best=max(states.values(),key=lambda item:(item[0],-len(item[1]),tuple(-x[0] for x in item[1])))
    return best,len(states)


def _devices(spec, profile):
    if not isinstance(spec,list) or not 1<=len(spec)<=12:
        raise BudgetError("multi-device planning requires 1 to 12 GPU budgets")
    output=[]
    for item in spec:
        item=mapping(item,"GPU budget")
        expect_keys(item,{"gib"},{"gib","index"},"GPU budget")
        requested=int(number(item["gib"],"gpu.gib",.001,10**6)*GIB)
        index=item.get("index")
        if index is None:
            output.append({"kind":"hypothetical","index":None,"budget_bytes":requested})
        else:
            integer(index,"gpu.index",0,10000)
            match=[d for d in profile.accelerators if d.get("kind")=="nvidia" and d.get("index")==index]
            if len(match)!=1 or type(match[0].get("free_bytes")) is not int or match[0]["free_bytes"]<0:
                raise BudgetError("GPU index is absent from hardware inventory")
            output.append({"kind":"nvidia","index":index,"name":match[0]["name"],"budget_bytes":min(requested,match[0]["free_bytes"])})
    indexes=[d["index"] for d in output if d["index"] is not None]
    if len(indexes)!=len(set(indexes)):
        raise BudgetError("duplicate physical GPU index")
    if indexes and len(indexes)!=len(output):
        raise BudgetError("do not mix hypothetical and physical GPU budgets")
    return output


def plan_multi_offload(path,prompt_tokens,generation_tokens,host_gib,gpus,profile=None):
    profile=profile or DeviceProfile.detect()
    devices=_devices(gpus,profile)
    path=Path(path).resolve(strict=True)
    spec=inspect_gguf(path)
    cpu=fit_gguf(path,prompt_tokens,generation_tokens,host_gib,profile)
    if cpu["model_fingerprint"]!=spec["fingerprint"]:
        raise BudgetError("GGUF metadata changed during planning")
    result={"schema":"tensorbudget.gguf-multi-offload.v1","model_path":str(path),"model_fingerprint":spec["fingerprint"],
            "architecture":spec["architecture"],"profile_fingerprint":profile.fingerprint(),
            "request":{"prompt_tokens":prompt_tokens,"generation_tokens":generation_tokens,"host_gib":host_gib,"gpus":gpus},
            "devices":devices,"host_budget_bytes":cpu["budget_bytes"],"status":"UNCERTAIN","placement":[],
            "notes":["Analytical contiguous suffix-block assignment; no multi-GPU runtime is launched.",
                     "Non-block tensors/output head remain on host; F16 KV is distributed uniformly by block count.",
                     "Per-active-GPU runtime reserve is 512 MiB and host reserve is 256 MiB. Host staging assumes the full file and KV cache may be resident.",
                     "No P2P topology, communication overhead, tensor parallelism or allocator fragmentation measurement is included."]}
    kv=cpu["estimate"]["kv_cache_bytes"]
    layers=spec["model"]["block_count"]
    spans=spec["layer_tensor_span_bytes"]
    if kv is None:
        return seal({**result,"status":cpu["status"],"reason":cpu["reason"]})
    if type(layers) is not int or not 1<=layers<=4096 or set(spans)!={str(i) for i in range(layers)} or kv%layers:
        return seal({**result,"reason":"complete block spans and uniform per-layer KV are required"})
    raw=[spans[str(i)] for i in range(layers)]
    if any(type(v) is not int or v<=0 for v in raw) or sum(raw)>spec["file_bytes"]:
        return seal({**result,"reason":"invalid or incomplete tensor spans"})
    per_layer=kv//layers
    capacities=[max(0,d["budget_bytes"]-_RESERVE) for d in devices]
    (covered,chain),states=_placement([w+per_layer for w in raw],capacities)
    segments=[]
    for device_index,start,end in chain:
        first,last=layers-end,layers-start
        count=last-first
        weight=sum(raw[first:last])
        segments.append({"device_slot":device_index,"gpu_index":devices[device_index]["index"],
                         "first_layer":first,"last_layer_exclusive":last,"layer_count":count,
                         "weight_span_bytes":weight,"kv_bytes":count*per_layer,
                         "estimated_bytes":weight+count*per_layer+_RESERVE,"budget_bytes":devices[device_index]["budget_bytes"]})
    offloaded=sum(s["weight_span_bytes"] for s in segments)
    host=spec["file_bytes"]-offloaded+kv-covered*per_layer+256*MIB
    staging=spec["file_bytes"]+kv+256*MIB
    if covered==0 or host>cpu["budget_bytes"]:
        status,reason="INFEASIBLE","no nonempty contiguous GPU suffix fits the modeled host and GPU budgets"
    elif staging>cpu["budget_bytes"] or profile.effective_available_bytes is None:
        status,reason="HOST_LOAD_UNCERTAIN","steady-state estimate fits but host staging is not established"
    else:
        status,reason="ESTIMATE_ONLY","maximum suffix coverage under modeled budgets, minimizing active devices on ties"
    return seal({**result,"status":status,"reason":reason,"placement":sorted(segments,key=lambda s:s["first_layer"]),
                 "gpu_layers":covered,"host_layers":layers-covered,"host_steady_state_bytes":host,
                 "host_load_envelope_bytes":staging,"host_kv_bytes":kv-covered*per_layer,
                 "active_devices":len(segments),"search_states":states})
