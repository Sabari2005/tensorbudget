import math

from .common import MIB
from .optimizer import config, slots
from .schema import DTYPES, MLP_KINDS


def decoder_parameters(model):
    if "parameter_count" in model:
        return model["parameter_count"]
    h = model["hidden_size"]
    d = h//model["attention_heads"]
    k = model["kv_heads"]*d
    embeddings = model["vocab_size"]*h*(1 if model["tied_embeddings"] else 2)
    layer = 2*h*h + 2*h*k + 3*h*model["intermediate_size"] + 2*h
    return embeddings + model["layers"]*layer + h


def kv_bytes(model, batch, context, dtype):
    return math.ceil(2*model["layers"]*batch*context*model["kv_heads"]*(model["hidden_size"]//model["attention_heads"])*DTYPES[dtype])


def estimate(workload, dtype, micro_batch):
    w = workload.data
    model, task, dataset = w["model"], w["task"], w["dataset"]
    size = DTYPES[dtype]
    if model["kind"] in MLP_KINDS:
        i, h, c = model["input_dim"], model["hidden_dim"], model["classes"]
        weights = int((i*h+h+h*c+c)*size)
        samples = dataset["samples"] + dataset["validation_samples"]
        data = int(samples*(i*size+8))
        torch_backend = model["kind"] == "torch_mlp"
        mlx_backend=model["kind"]=="mlx_mlp"
        overhead = (512 if torch_backend else 384 if mlx_backend else 80)*MIB
        resident = overhead + data + weights
        activation = int(micro_batch*(i+3*h+4*c)*size)
        phase = {"load":resident+2*data+2*weights,"forward":resident+activation}
        state_bytes = len(slots(config(task)))*weights if task["mode"] == "train" else 0
        if task["mode"] == "train":
            phase["backward"] = resident+activation+weights*3
            phase["optimizer"] = resident+3*weights
            phase["checkpoint"] = resident+3*weights+MIB
        phase["evaluation"] = resident+int(max(micro_batch, min(256,dataset["validation_samples"]))*(i+3*h+4*c)*size)
        if state_bytes:
            phase = {key: value+state_bytes for key,value in phase.items()}
            phase["load"] += state_bytes
            phase["checkpoint"] += state_bytes
            phase["optimizer"] += 4*weights
        if mlx_backend:
            ml_peak=data+weights*(6 if task["mode"]=="train" else 2)+2*state_bytes+3*activation
            phase["allocator_envelope"]=overhead+ml_peak
            return {"model_bytes":weights,"data_bytes":data,"optimizer_state_bytes":state_bytes,"runtime_reserve_bytes":overhead,"phases":phase,"peak_bytes":max(max(phase.values()),overhead+ml_peak),"mlx_peak_bytes":ml_peak,"uncertainty":"uncalibrated MLX unified memory heuristic","executability":"mlx_"+model["device"]}
        if torch_backend:
            phase["load"] = max(phase["load"],overhead+data*3+weights*3+2*state_bytes)
            phase["evaluation"] = resident+activation+state_bytes
            phase["export"] = resident+2*weights+state_bytes
            if task["mode"]=="train":
                phase["forward"] += weights
                phase["backward"] += activation
            result={"model_bytes":weights,"data_bytes":data,**({"optimizer_state_bytes":state_bytes} if state_bytes else {}),"runtime_reserve_bytes":overhead,"phases":phase,"peak_bytes":max(phase.values()),"uncertainty":"uncalibrated PyTorch CPU heuristic","executability":"torch_cpu"}
            if model.get("device")=="cuda":
                gpu_resident=512*MIB+data+weights+state_bytes
                device_phases={"load":gpu_resident+weights,"forward":gpu_resident+activation,"evaluation":gpu_resident+activation,"export":gpu_resident}
                if task["mode"]=="train":
                    device_phases.update(backward=gpu_resident+3*weights+2*activation,optimizer=gpu_resident+5*weights,checkpoint=gpu_resident+weights)
                result.update(executability="torch_cuda_experimental",uncertainty="uncalibrated host/VRAM heuristic; hardware-backed probe required",gpu_phases=device_phases,gpu_peak_bytes=max(device_phases.values()))
            return result
        return {"model_bytes":weights,"data_bytes":data,**({"optimizer_state_bytes":state_bytes} if state_bytes else {}),"phases":phase,"peak_bytes":max(phase.values()),"uncertainty":"heuristic","executability":"numpy_cpu"}
    p = decoder_parameters(model)
    weights = math.ceil(p*size)
    if dtype in ("int4","int8"):
        weights = math.ceil(weights*1.12)
    h, layers, seq = model["hidden_size"],model["layers"],task["context_length"]
    overhead = 256*MIB
    phase = {"load":weights+overhead}
    if task["mode"] == "inference":
        cache = kv_bytes(model, micro_batch, seq, task["cache_dtype"])
        activation = math.ceil(micro_batch*seq*(8*h+model["vocab_size"])*max(2,size))
        phase["prefill"] = weights+cache+activation+overhead
        phase["decode"] = weights+cache+math.ceil(micro_batch*(4*h+model["vocab_size"])*max(2,size))+overhead
        details = {"kv_bytes":cache}
    else:
        if task["method"] == "lora":
            rank=task["lora_rank"]
            trainable=model["layers"]*rank*(4*h+2*(h+model["kv_heads"]*(h//model["attention_heads"]))+3*(h+model["intermediate_size"]))
        else:
            trainable=p
        gradient=trainable*4
        optimizer=trainable*8
        master=trainable*4 if dtype!="fp32" else 0
        adapter_weights=trainable*4 if task["method"]=="lora" else 0
        activation=math.ceil(micro_batch*seq*h*max(2,size)*8*(max(1,math.ceil(math.sqrt(layers))) if task["gradient_checkpointing"] else layers))
        resident=weights+adapter_weights+gradient+optimizer+master+overhead
        phase["forward"]=resident+activation
        phase["backward"]=resident+2*activation
        phase["optimizer"]=resident+gradient
        details={"trainable_parameters":trainable,"gradient_bytes":gradient,"optimizer_bytes":optimizer,"activation_bytes":activation}
    return {"parameters":p,"model_bytes":weights,"phases":phase,"peak_bytes":max(phase.values()),"uncertainty":"unvalidated architecture heuristic","executability":"estimate_only",**details}
