import hashlib
import math
import time

from .common import BudgetError
from .checkpoint import maybe_checkpoint, restore_checkpoint
from .optimizer import config, torch_optimizer, torch_state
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
    if model["device"]!="cpu":
        raise BudgetError("only explicit CPU execution is supported")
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
            dtype = np.float32 if candidate["dtype"]=="fp32" else np.float64
            x,y,vx,vy = [torch.from_numpy(a) for a in _dataset(np,work,dtype)]
            rng = np.random.default_rng(task["seed"]+2)
            restored = restore_checkpoint(np,request,rng)
            arrays,updates,initial,state = restored if restored is not None else (_weights(np,model,task,dtype),0,None,{})
            parameters = [torch.nn.Parameter(torch.from_numpy(a),requires_grad=task["mode"]=="train") for a in arrays]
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
                    ids = torch.from_numpy(indices[offset:offset+micro])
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
                    if not all(torch.isfinite(p).all().item() for p in parameters) or not all(np.isfinite(a).all() for a in torch_state(optimizer,parameters,settings).values()):
                        raise BudgetError("non-finite model parameters")
                updates += 1
                processed += active
                if request.get("checkpoint") and not request["probe"] and (updates%request["checkpoint_every"]==0 or updates==task["steps"]):
                    with phases.measure("checkpoint"):
                        maybe_checkpoint(np,request,[p.detach().numpy() for p in parameters],rng,updates,initial,torch_state(optimizer,parameters,settings))
        with phases.measure("evaluation"):
            final = _evaluate(torch,vx,vy,parameters,micro)
        with phases.measure("export"):
            arrays = [p.detach().numpy() for p in parameters]
            h = hashlib.sha256()
            for a in arrays:
                h.update(a.tobytes())
            artifact = None
            if task["mode"]=="train" and not request["probe"]:
                artifact = root/"weights.npz"
                np.savez(artifact,**dict(zip(("w1","b1","w2","b2"),arrays)))
    return {"status":"PASSED","backend":"torch_cpu","device":"cpu","optimizer":settings,"torch_version":str(torch.__version__),"numpy_version":np.__version__,"peak_rss_bytes":_peak_rss(),"elapsed_seconds":time.perf_counter()-start,"committed_updates":updates,"training_samples_processed":processed,"resumed_from_step":resumed_from,"session_updates":updates-resumed_from,"validation_before":initial,"validation_after":final,"parameter_digest":h.hexdigest(),"artifact":artifact.name if artifact else None,"phase_measurement":"sampled process RSS at phase boundaries and every 5 ms; not an allocation-level peak","phases":phases.evidence()}


def execute(request,root):
    try:
        return _execute(request,root)
    except RuntimeError as exc:
        text = str(exc).lower()
        if type(exc).__name__=="OutOfMemoryError" or ("defaultcpuallocator" in text and "memory" in text):
            raise MemoryError("PyTorch CPU allocation failed") from exc
        raise
