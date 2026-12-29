import json
import struct
from pathlib import Path

from .common import BudgetError, MIB, integer


def safetensors_metadata(path):
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise BudgetError("truncated safetensors header")
        length = struct.unpack("<Q", prefix)[0]
        if not 2 <= length <= min(32*MIB, size-8):
            raise BudgetError("invalid or oversized safetensors header")
        header = json.loads(stream.read(length))
    if not isinstance(header,dict):
        raise BudgetError("invalid safetensors metadata")
    payload = size-8-length
    widths = {"BOOL":1,"U8":1,"I8":1,"I16":2,"U16":2,"I32":4,"U32":4,"I64":8,"U64":8,"F16":2,"BF16":2,"F32":4,"F64":8,"F8_E4M3":1,"F8_E5M2":1}
    count = 0
    tensors = []
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(spec,dict) or not isinstance(spec.get("shape"),list):
            raise BudgetError("invalid tensor descriptor")
        shape = spec["shape"]
        n = 1
        for axis in shape:
            n *= integer(axis,"tensor dimension",0,10**12)
        offsets = spec.get("data_offsets")
        if not isinstance(offsets,list) or len(offsets)!=2 or any(type(x) is not int for x in offsets):
            raise BudgetError("invalid tensor offsets")
        lo, hi = offsets
        width = widths.get(spec.get("dtype"))
        if not 0 <= lo <= hi <= payload or (width is not None and (hi-lo)!=n*width):
            raise BudgetError("tensor storage does not match header")
        tensors.append((lo,hi))
        count += n
    end = 0
    for lo,hi in sorted(tensors):
        if lo != end:
            raise BudgetError("overlapping or noncontiguous tensor data")
        end=hi
    if end != payload:
        raise BudgetError("unclaimed safetensors payload")
    return {"format":"safetensors", "tensor_count":len(tensors), "stored_elements":count, "tensor_bytes":payload, "file_bytes":size}


def inspect_model(path):
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".gguf":
        from .gguf import inspect_gguf
        return inspect_gguf(path)
    if path.is_file() and path.suffix == ".safetensors":
        return safetensors_metadata(path)
    config = path/"config.json" if path.is_dir() else path
    if config.suffix != ".json":
        raise BudgetError("supported metadata: config.json, .safetensors or .gguf")
    if config.stat().st_size > 8*MIB:
        raise BudgetError("model config too large")
    raw = json.loads(config.read_text())
    if not isinstance(raw,dict):
        raise BudgetError("model config must be an object")
    fields = {"layers":"num_hidden_layers","hidden_size":"hidden_size", "intermediate_size":"intermediate_size","attention_heads":"num_attention_heads","vocab_size":"vocab_size"}
    if not all(k in raw for k in fields.values()) or raw.get("model_type") not in ("llama","mistral","qwen2","qwen3","gemma","gemma2"):
        return {"format":"config.json","status":"UNSUPPORTED","model_type":raw.get("model_type"),"reason":"unknown or non-dense-decoder metadata"}
    if raw.get("num_experts",0) or raw.get("num_local_experts",0):
        return {"format":"config.json","status":"UNSUPPORTED","reason":"MoE parameter accounting not supported"}
    obj = {"kind":"dense_decoder",**{k:raw[v] for k,v in fields.items()}, "kv_heads":raw.get("num_key_value_heads",raw["num_attention_heads"]), "tied_embeddings":raw.get("tie_word_embeddings",False)}
    for key in fields.values():
        integer(raw[key],key,1,10**7)
    if raw["hidden_size"] % raw["num_attention_heads"]:
        raise BudgetError("invalid attention dimensions")
    integer(obj["kv_heads"],"num_key_value_heads",1,raw["num_attention_heads"])
    if raw["num_attention_heads"] % obj["kv_heads"]:
        raise BudgetError("invalid key-value head count")
    if raw.get("head_dim", raw["hidden_size"]//raw["num_attention_heads"]) != raw["hidden_size"]//raw["num_attention_heads"]:
        return {"format":"config.json","status":"UNSUPPORTED","reason":"nonstandard attention head dimension"}
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else []
    stored = [safetensors_metadata(p) for p in files]
    return {"format":"config.json","status":"ESTIMATED","model":obj,"model_type":raw["model_type"],"stored_tensors":stored,"stored_bytes":sum(item["tensor_bytes"] for item in stored),"notes":["Metadata only; no model weights loaded. Parameter estimates assume a conventional dense gated decoder. Stored elements may not equal semantic parameter count for quantized formats."]}
