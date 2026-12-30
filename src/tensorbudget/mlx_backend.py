import hashlib
import importlib.metadata
import math
import platform
import sys
import time

from .checkpoint import maybe_checkpoint, restore_checkpoint
from .common import BudgetError
from .optimizer import PARAMETERS, config
from .phase import PhaseProfiler
from .worker import _dataset, _peak_rss, _weights


def _forward(mx,x,params):
    w1,b1,w2,b2=params
    return mx.tanh(x@w1+b1)@w2+b2


def _loss(mx,params,x,y,scale):
    logits=_forward(mx,x,params)
    chosen=mx.take_along_axis(logits,y[:,None],axis=1)[:,0]
    return mx.sum(mx.logsumexp(logits,axis=1)-chosen)/scale


def _evaluate(mx,x,y,params,batch):
    total=0.0
    correct=0
    for start in range(0,len(x),batch):
        logits=_forward(mx,x[start:start+batch],params)
        target=y[start:start+batch]
        loss=mx.sum(mx.logsumexp(logits,axis=1)-mx.take_along_axis(logits,target[:,None],axis=1)[:,0])
        count=mx.sum(mx.argmax(logits,axis=1)==target)
        mx.eval(loss,count)
        total+=float(loss.item())
        correct+=int(count.item())
    mean=total/len(x)
    if not math.isfinite(mean):
        raise BudgetError("non-finite MLX validation loss")
    return {"loss":mean,"accuracy":correct/len(x),"samples":len(x)}


def _step(mx,params,grads,state,settings,lr,step):
    result=[]
    for name,p,g in zip(PARAMETERS,params,grads):
        if settings["kind"]=="sgd":
            momentum=settings["momentum"]
            if momentum:
                key=f"momentum_buffer_{name}"
                state[key]=g if key not in state else momentum*state[key]+g
                g=state[key]
            result.append(p-lr*g)
        else:
            a,b=f"exp_avg_{name}",f"exp_avg_sq_{name}"
            b1,b2=settings["beta1"],settings["beta2"]
            state[a]=(1-b1)*g if a not in state else b1*state[a]+(1-b1)*g
            state[b]=(1-b2)*g*g if b not in state else b2*state[b]+(1-b2)*g*g
            result.append(p*(1-lr*settings["weight_decay"])-(lr/(1-b1**step))*state[a]/(mx.sqrt(state[b])/math.sqrt(1-b2**step)+settings["epsilon"]))
    mx.eval(*result,*state.values())
    if not all(bool(mx.all(mx.isfinite(a)).item()) for a in (*result,*state.values())):
        raise BudgetError("non-finite MLX parameters or optimizer state")
    return result


def execute(request,root):
    started=time.perf_counter()
    work,candidate=request["workload"],request["candidate"]
    model,task=work["model"],work["task"]
    settings=config(task)
    micro,active=candidate["micro_batch"],task["effective_batch"]
    if candidate["dtype"]!="fp32" or active%micro:
        raise BudgetError("MLX requires FP32 and a dividing physical microbatch")
    with PhaseProfiler() as phases:
        with phases.measure("load"):
            try:
                import mlx.core as mx
                import numpy as np
            except ImportError as exc:
                raise BudgetError("MLX execution requires a compatible tensorbudget[mlx] installation") from exc
            metal=model["device"]=="metal"
            if metal and (sys.platform!="darwin" or platform.machine()!="arm64"):
                raise BudgetError("Metal requires native Apple Silicon; CPU fallback is forbidden")
            device=mx.gpu if metal else mx.cpu
            if not mx.is_available(device):
                raise BudgetError("requested MLX device is unavailable; CPU fallback is forbidden")
            mx.set_default_device(device)
            limit=candidate["mlx_budget_bytes"]
            mx.set_memory_limit(limit)
            mx.set_cache_limit(max(0,limit//8))
            mx.reset_peak_memory()
            data=_dataset(np,work,np.float32)
            x,y,vx,vy=(mx.array(a,dtype=mx.float32 if i%2==0 else mx.int32) for i,a in enumerate(data))
            del data
            rng=np.random.default_rng(task["seed"]+2)
            restored=restore_checkpoint(np,request,rng)
            arrays,updates,initial,state=restored if restored is not None else (_weights(np,model,task,np.float32),0,None,{})
            params=[mx.array(a,dtype=mx.float32) for a in arrays]
            state={k:mx.array(a,dtype=mx.float32) for k,a in state.items()}
            mx.eval(x,y,vx,vy,*params,*state.values())
            del arrays,restored
            loss_grad=mx.value_and_grad(lambda p,bx,by:_loss(mx,p,bx,by,active))
        if initial is None:
            with phases.measure("evaluation"):
                initial=_evaluate(mx,vx,vy,params,micro)
        resumed=updates
        if task["mode"]=="train":
            remaining=task["steps"]-updates
            count=min(2,remaining) if request["probe"] else remaining
            for _ in range(count):
                indices=rng.choice(len(x),size=active,replace=False)
                grads=[mx.zeros_like(p) for p in params]
                for offset in range(0,active,micro):
                    ids=mx.array(indices[offset:offset+micro],dtype=mx.int32)
                    with phases.measure("forward_backward"):
                        loss,gradient=loss_grad(params,x[ids],y[ids])
                        grads=[a+b for a,b in zip(grads,gradient)]
                        mx.eval(loss,*grads)
                        if not math.isfinite(float(loss.item())):
                            raise BudgetError("non-finite MLX training loss")
                with phases.measure("optimizer"):
                    params=_step(mx,params,grads,state,settings,task["learning_rate"],updates+1)
                updates+=1
                if request.get("checkpoint") and not request["probe"] and (updates%request["checkpoint_every"]==0 or updates==task["steps"]):
                    with phases.measure("checkpoint"):
                        maybe_checkpoint(np,request,[np.array(p) for p in params],rng,updates,initial,{k:np.array(v) for k,v in state.items()})
        with phases.measure("evaluation"):
            final=_evaluate(mx,vx,vy,params,micro)
        with phases.measure("export"):
            arrays=[np.ascontiguousarray(np.array(p)) for p in params]
            h=hashlib.sha256()
            for a in arrays:
                h.update(a.tobytes())
            artifact=None
            if task["mode"]=="train" and not request["probe"]:
                artifact=root/"weights.npz"
                np.savez(artifact,**dict(zip(PARAMETERS,arrays)))
            mx.synchronize()
            peak=int(mx.get_peak_memory())
    return {"status":"PASSED","backend":"mlx_metal" if metal else "mlx_cpu","device":model["device"],
            "mlx_version":importlib.metadata.version("mlx"),"numpy_version":np.__version__,"optimizer":settings,
            "mlx_peak_memory_bytes":peak,"mlx_budget_bytes":limit,"peak_rss_bytes":_peak_rss(),
            "elapsed_seconds":time.perf_counter()-started,"committed_updates":updates,"training_samples_processed":updates*active,
            "resumed_from_step":resumed,"session_updates":updates-resumed,"validation_before":initial,"validation_after":final,
            "parameter_digest":h.hexdigest(),"artifact":artifact.name if artifact else None,
            "phase_measurement":"sampled process RSS; MLX lazy forward/backward evaluated together","phases":phases.evidence()}
