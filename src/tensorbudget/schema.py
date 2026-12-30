from dataclasses import dataclass
from pathlib import Path

from .common import BudgetError, GIB, choice, expect_keys, integer, mapping, number, read_document

from .optimizer import DEFAULT, normalize

MLP_KINDS = ("numpy_mlp", "torch_mlp", "mlx_mlp")

DTYPES = {"fp32": 4, "fp64": 8, "fp16": 2, "bf16": 2, "int8": 1, "int4": 0.5}


@dataclass(frozen=True)
class Workload:
    data: dict

    @classmethod
    def from_file(cls, path):
        document = read_document(path)
        if isinstance(document, dict) and isinstance(document.get("dataset"), dict) and document["dataset"].get("path"):
            document = dict(document)
            document["dataset"] = dict(document["dataset"])
            document["dataset"]["path"] = str((Path(path).resolve().parent / document["dataset"]["path"]).resolve())
        if isinstance(document, dict) and isinstance(document.get("model"), dict) and document["model"].get("weights"):
            document = dict(document)
            document["model"] = dict(document["model"])
            document["model"]["weights"] = str((Path(path).resolve().parent / document["model"]["weights"]).resolve())
        return cls.parse(document)

    @classmethod
    def from_yaml(cls, path):
        return cls.from_file(path)

    @classmethod
    def parse(cls, raw):
        raw = mapping(raw, "workload")
        expect_keys(raw, {"schema_version", "model", "task", "budget"}, {"schema_version", "model", "task", "budget", "dataset", "permitted"}, "workload")
        if type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
            raise BudgetError("only schema_version 1 is supported")
        model = mapping(raw["model"], "model")
        kind = choice(model.get("kind"), (*MLP_KINDS, "dense_decoder"), "model.kind")
        if kind in MLP_KINDS:
            keys = {"kind", "input_dim", "hidden_dim", "classes"}
            expect_keys(model, keys, keys|{"weights"}|({"device","gpu_index"} if kind=="torch_mlp" else {"device"} if kind=="mlx_mlp" else set()), "model")
            if kind=="torch_mlp":
                model = {**model,"device":choice(model.get("device","cpu"),("cpu","cuda"),"model.device")}
                if model["device"]=="cuda":
                    model["gpu_index"]=integer(model.get("gpu_index"),"model.gpu_index",0,10000)
                elif "gpu_index" in model:
                    raise BudgetError("gpu_index requires explicit CUDA execution")
            if kind=="mlx_mlp":
                model={**model,"device":choice(model.get("device","cpu"),("cpu","metal"),"model.device")}
            if "weights" in model and (not isinstance(model["weights"],str) or not model["weights"]):
                raise BudgetError("model.weights must be a nonempty path")
            model = {**model, **{k: integer(model[k], f"model.{k}", 2, 65536) for k in keys-{"kind"}}}
        else:
            required = {"kind", "layers", "hidden_size", "intermediate_size", "attention_heads", "kv_heads", "vocab_size"}
            expect_keys(model, required, required | {"tied_embeddings", "parameter_count"}, "model")
            model = {**model, **{k:integer(model[k], f"model.{k}", 1, 10**7) for k in required-{"kind"}}}
            if model["hidden_size"] % model["attention_heads"] or model["attention_heads"] % model["kv_heads"]:
                raise BudgetError("attention_heads must divide hidden_size and kv_heads must divide attention_heads")
            if type(model.get("tied_embeddings", False)) is not bool:
                raise BudgetError("tied_embeddings must be boolean")
            model["tied_embeddings"] = model.get("tied_embeddings", False)
            if "parameter_count" in model:
                integer(model["parameter_count"], "parameter_count", maximum=10**15)
        task = mapping(raw["task"], "task")
        mode = choice(task.get("mode"), ("inference", "train"), "task.mode")
        if kind in MLP_KINDS:
            allowed = {"mode", "effective_batch", "steps", "learning_rate", "seed", "optimizer"}
            expect_keys(task, {"mode"}, allowed, "task")
            optimizer = normalize(task.get("optimizer", DEFAULT))
            task = {"mode":mode, "effective_batch":integer(task.get("effective_batch", 16), "effective_batch", 1, 4096), "steps":integer(task.get("steps", 20), "steps", 1, 100000), "learning_rate":number(task.get("learning_rate", 0.05), "learning_rate", 1e-12, 10), "seed":integer(task.get("seed",42), "seed", 0, 2**32-1)}
            if optimizer != DEFAULT:
                if mode != "train":
                    raise BudgetError("stateful optimizers require training")
                if optimizer["kind"] == "adamw" and task["learning_rate"]*optimizer["weight_decay"] > 1:
                    raise BudgetError("learning_rate * weight_decay must not exceed one")
                task["optimizer"] = optimizer
        else:
            allowed = {"mode", "context_length", "batch", "dtype", "cache_dtype", "method", "lora_rank", "gradient_checkpointing"}
            expect_keys(task, {"mode", "context_length", "dtype"}, allowed, "task")
            task = {**task, "context_length":integer(task["context_length"], "context_length", 1, 10**7), "batch":integer(task.get("batch",1), "batch",1,100000)}
            choice(task["dtype"], tuple(DTYPES), "dtype")
            if mode == "train":
                task["method"] = choice(task.get("method", "full"), ("full", "lora"), "method")
                task["lora_rank"] = integer(task.get("lora_rank",8), "lora_rank",1,65536)
                if type(task.get("gradient_checkpointing",False)) is not bool:
                    raise BudgetError("gradient_checkpointing must be boolean")
                task["gradient_checkpointing"] = task.get("gradient_checkpointing",False)
            else:
                task["cache_dtype"] = choice(task.get("cache_dtype","fp16"), ("fp16","bf16","fp32","int8"), "cache_dtype")
        budget = mapping(raw["budget"], "budget")
        expect_keys(budget, {"host_gib"}, {"host_gib","headroom_gib","probe_seconds","run_seconds","gpu_gib","gpu_headroom_gib","mlx_gib"}, "budget")
        mlx_budget=number(budget.get("mlx_gib"),"mlx_gib",.001,10**6) if kind=="mlx_mlp" else None
        if kind!="mlx_mlp" and "mlx_gib" in budget:
            raise BudgetError("mlx_gib requires MLX execution")
        gpu_budget = None
        if model.get("device")=="cuda":
            gpu_budget={"gpu_gib":number(budget.get("gpu_gib"),"gpu_gib",0.001,10**6),"gpu_headroom_gib":number(budget.get("gpu_headroom_gib",0.25),"gpu_headroom_gib",0,10**6)}
            if gpu_budget["gpu_headroom_gib"]>=gpu_budget["gpu_gib"]:
                raise BudgetError("GPU headroom must be smaller than GPU budget")
        elif "gpu_gib" in budget or "gpu_headroom_gib" in budget:
            raise BudgetError("GPU budget requires explicit CUDA execution")
        budget = {"host_gib":number(budget["host_gib"], "host_gib",0.001,10**6), "headroom_gib":number(budget.get("headroom_gib",0.0625),"headroom_gib",0,10**6), "probe_seconds":number(budget.get("probe_seconds",20),"probe_seconds",0.1,3600), "run_seconds":number(budget.get("run_seconds",120),"run_seconds",0.1,86400)}
        if gpu_budget is not None:
            budget.update(gpu_budget)
        if mlx_budget is not None:
            if mlx_budget>budget["host_gib"]:
                raise BudgetError("MLX allocator budget must not exceed unified host budget")
            budget["mlx_gib"]=mlx_budget
        if budget["headroom_gib"] >= budget["host_gib"]:
            raise BudgetError("headroom must be smaller than host budget")
        dataset = mapping(raw.get("dataset", {}), "dataset")
        expect_keys(dataset, set(), {"samples","validation_samples","path"}, "dataset")
        dataset = {"samples":integer(dataset.get("samples",256), "samples",2,1000000), "validation_samples":integer(dataset.get("validation_samples",128),"validation_samples",2,1000000), **({"path":dataset["path"]} if "path" in dataset else {})}
        if "path" in dataset and (not isinstance(dataset["path"],str) or not dataset["path"]):
            raise BudgetError("dataset.path must be a nonempty string")
        if kind in MLP_KINDS and task["effective_batch"] > dataset["samples"]:
            raise BudgetError("effective_batch exceeds training samples")
        permitted = mapping(raw.get("permitted",{}), "permitted")
        expect_keys(permitted, set(), {"dtypes","micro_batches"}, "permitted")
        dtypes = permitted.get("dtypes", ["fp32"] if kind in MLP_KINDS else [task["dtype"]])
        if not isinstance(dtypes,list) or not dtypes:
            raise BudgetError("permitted.dtypes must be a nonempty list")
        for dtype in dtypes:
            choice(dtype, ("fp32",) if kind=="mlx_mlp" else ("fp32","fp64") if kind in MLP_KINDS else tuple(DTYPES), "permitted.dtype")
        batches = permitted.get("micro_batches",[1,2,4,8,16] if kind in MLP_KINDS else [task["batch"]])
        if not isinstance(batches,list) or not batches:
            raise BudgetError("permitted.micro_batches must be a nonempty list")
        batches = sorted(set(integer(b,"micro_batch",1,100000) for b in batches))
        permitted = {"dtypes":list(dict.fromkeys(dtypes)), "micro_batches":batches}
        return cls({"schema_version":1,"model":model,"task":task,"budget":budget,"dataset":dataset,"permitted":permitted})

    @property
    def host_budget_bytes(self):
        return int(self.data["budget"]["host_gib"]*GIB)
