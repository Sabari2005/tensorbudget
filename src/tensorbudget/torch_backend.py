import hashlib
import math
import os
import time

from .common import BudgetError
from .checkpoint import maybe_checkpoint, restore_checkpoint
from .optimizer import config, state_layout, torch_optimizer, torch_state
from .nvidia import process_memory
from .phase import PhaseProfiler
from .worker import _dataset, _peak_rss, _weights


def _forward(torch,x,parameters):
    w1,b1,w2,b2 = parameters
    return torch.tanh(x@w1+b1)@w2+b2


def _evaluate(torch,x,y,params,batch):
    total,correct = 0.0,0
    with torch.no_grad():
        for start in range(0,len(x),batch):
            target = y[start:start+batch]
            logits = _forward(torch,x[start:start+batch],params)
            loss = torch.nn.functional.cross_entropy(logits,target,reduction="sum")
            total += float(loss)
            correct += int((logits.argmax(dim=1)==target).sum())
    value = total/len(x)
    if not math.isfinite(value):
        raise BudgetError("non-finite validation loss")
    return {"loss":value,"accuracy":correct/len(x),"samples":len(x)}


def _execute(request,root):
    start = time.perf_counter()
    work,candidate = request["workload"],request["candidate"]
    model,task = work["model"],work["task"]
    cuda=model["device"]=="cuda"
    telemetry={}
    settings = config(task)
    micro = candidate["micro_batch"]
    active = task["effective_batch"]
    if micro<1 or active%micro:
        raise BudgetError("microbatch must divide logical batch")
    with PhaseProfiler() as phases:
        with phases.measure("load"):
            try:
                import numpy as np
                import torch
            except ImportError as exc:
                raise BudgetError("PyTorch CPU execution requires tensorbudget[torch]") from exc
            torch.set_num_threads(1)
            device=torch.device("cpu")
            if cuda:
                if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or os.environ.get("CUDA_VISIBLE_DEVICES")!=candidate.get("gpu_uuid"):
                    raise BudgetError("explicit CUDA GPU is not available; CPU fallback is forbidden")
                device=torch.device("cuda:0")
                free,total=torch.cuda.mem_get_info(device)
                budget=candidate["gpu_budget_bytes"]
                if budget<=0 or free<budget:
                    raise BudgetError("GPU availability changed; replan")
                torch.cuda.set_per_process_memory_fraction(min(1.0,budget/total),device)
                torch.cuda.reset_peak_memory_stats(device)
                torch.backends.cuda.matmul.allow_tf32=False
            dtype = np.float32 if candidate["dtype"]=="fp32" else np.float64
            x,y,vx,vy = [torch.from_numpy(a).to(device) for a in _dataset(np,work,dtype)]
            rng = np.random.default_rng(task["seed"]+2)
            restored = restore_checkpoint(np,request,rng)
            arrays,updates,initial,state = restored if restored is not None else (_weights(np,model,task,dtype),0,None,{})
            parameters = [torch.nn.Parameter(torch.from_numpy(a).to(device),requires_grad=task["mode"]=="train") for a in arrays]
            del arrays,restored
            optimizer = torch_optimizer(torch,parameters,settings,task["learning_rate"],state,updates) if task["mode"]=="train" else None
            del state
        if initial is None:
            with phases.measure("evaluation"):
                initial = _evaluate(torch,vx,vy,parameters,micro)
        resumed_from = updates
        processed = updates*active
        if task["mode"]=="train":
            remaining = task["steps"]-updates
            steps = min(2,remaining) if request["probe"] else remaining
            for _ in range(steps):
                indices = rng.choice(len(x),size=active,replace=False)
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0,active,micro):
                    ids = torch.from_numpy(indices[offset:offset+micro]).to(device)
                    with phases.measure("forward"):
                        logits = _forward(torch,x[ids],parameters)
                        loss = torch.nn.functional.cross_entropy(logits,y[ids],reduction="sum")/active
                        if not torch.isfinite(loss).item():
                            raise BudgetError("non-finite training loss")
                    with phases.measure("backward"):
                        loss.backward()
                    del loss,logits
                with phases.measure("optimizer"):
                    optimizer.step()
                    if not all(torch.isfinite(p).all().item() for p in parameters) or not all(torch.isfinite(optimizer.state[parameters[i]][slot]).all().item() for slot,i in state_layout(settings).values()):
                        raise BudgetError("non-finite model parameters")
                updates += 1
                processed += active
                if request.get("checkpoint") and not request["probe"] and (updates%request["checkpoint_every"]==0 or updates==task["steps"]):
                    with phases.measure("checkpoint"):
                        maybe_checkpoint(np,request,[p.detach().cpu().numpy() for p in parameters],rng,updates,initial,torch_state(optimizer,parameters,settings))
        with phases.measure("evaluation"):
            final = _evaluate(torch,vx,vy,parameters,micro)
        with phases.measure("export"):
            arrays = [p.detach().cpu().numpy() for p in parameters]
            h = hashlib.sha256()
            for a in arrays:
                h.update(a.tobytes())
            artifact = None
            if task["mode"]=="train" and not request["probe"]:
                artifact = root/"weights.npz"
                np.savez(artifact,**dict(zip(("w1","b1","w2","b2"),arrays)))
    if cuda:
        torch.cuda.synchronize(device)
        telemetry={"gpu_uuid":candidate["gpu_uuid"],"peak_allocated_bytes":int(torch.cuda.max_memory_allocated(device)),"peak_reserved_bytes":int(torch.cuda.max_memory_reserved(device)),"sampled_process_vram_bytes":process_memory(os.getpid(),candidate["gpu_uuid"]),"gpu_name":torch.cuda.get_device_name(device)}
    return {"status":"PASSED","backend":"torch_cuda" if cuda else "torch_cpu","device":"cuda" if cuda else "cpu",**({"device_telemetry":telemetry} if cuda else {}),"optimizer":settings,"torch_version":str(torch.__version__),"numpy_version":np.__version__,"peak_rss_bytes":_peak_rss(),"elapsed_seconds":time.perf_counter()-start,"committed_updates":updates,"training_samples_processed":processed,"resumed_from_step":resumed_from,"session_updates":updates-resumed_from,"validation_before":initial,"validation_after":final,"parameter_digest":h.hexdigest(),"artifact":artifact.name if artifact else None,"phase_measurement":"sampled process RSS at phase boundaries and every 5 ms; not an allocation-level peak","phases":phases.evidence()}


def execute(request,root):
    try:
        return _execute(request,root)
    except RuntimeError as exc:
        text = str(exc).lower()
        if type(exc).__name__=="OutOfMemoryError" or ("defaultcpuallocator" in text and "memory" in text):
            raise MemoryError("PyTorch allocation failed") from exc
        raise
