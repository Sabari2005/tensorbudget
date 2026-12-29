import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

from .common import BudgetError, MIB, read_document, write_document
from .checkpoint import maybe_checkpoint, restore_checkpoint
from .backends import dispatch


def _peak_rss():
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value*1024)
    except ImportError:
        try:
            import psutil
            return int(psutil.Process().memory_info().rss)
        except ImportError:
            return None


def _bounded_npz(path, maximum):
    with zipfile.ZipFile(path) as archive:
        members=archive.infolist()
        if len(members)>8 or any(info.file_size>maximum for info in members) or sum(info.file_size for info in members)>maximum:
            raise BudgetError("NPZ expanded storage exceeds expected limit")


def _dataset(np, work, dtype):
    model, data, task=work["model"],work["dataset"],work["task"]
    n,m,d,c=data["samples"],data["validation_samples"],model["input_dim"],model["classes"]
    if "path" in data:
        _bounded_npz(data["path"], (n+m)*(d*8+8)+MIB)
        with np.load(data["path"],allow_pickle=False) as archive:
            if set(archive.files)!={"train_x","train_y","val_x","val_y"}:
                raise BudgetError("dataset requires train_x, train_y, val_x, val_y")
            x,y,vx,vy=(archive[k] for k in ("train_x","train_y","val_x","val_y"))
            if x.shape!=(n,d) or vx.shape!=(m,d) or y.shape!=(n,) or vy.shape!=(m,):
                raise BudgetError("dataset shapes do not match workload")
            if x.dtype.kind not in "fiu" or vx.dtype.kind not in "fiu" or y.dtype.kind not in "iu" or vy.dtype.kind not in "iu":
                raise BudgetError("dataset types must be numeric inputs and integer labels")
            x,vx=x.astype(dtype),vx.astype(dtype)
            y,vy=y.astype(np.int64),vy.astype(np.int64)
    else:
        rng=np.random.default_rng(task["seed"]+1)
        teacher=rng.standard_normal((d,c)).astype(dtype)
        x=rng.standard_normal((n,d)).astype(dtype)
        vx=rng.standard_normal((m,d)).astype(dtype)
        y=(x@teacher).argmax(axis=1)
        vy=(vx@teacher).argmax(axis=1)
    if not np.isfinite(x).all() or not np.isfinite(vx).all() or not ((0<=y)&(y<c)).all() or not ((0<=vy)&(vy<c)).all():
        raise BudgetError("dataset contains invalid values or labels")
    return x,y,vx,vy


def _weights(np, model, task, dtype):
    d,h,c=model["input_dim"],model["hidden_dim"],model["classes"]
    shapes=((d,h),(h,),(h,c),(c,))
    if "weights" in model:
        _bounded_npz(model["weights"], sum(int(np.prod(s)) for s in shapes)*8+MIB)
        with np.load(model["weights"],allow_pickle=False) as archive:
            if set(archive.files)!={"w1","b1","w2","b2"}:
                raise BudgetError("weights archive has unexpected keys")
            values=[archive[k].astype(dtype) for k in ("w1","b1","w2","b2")]
            if any(v.shape!=s or not np.isfinite(v).all() for v,s in zip(values,shapes)):
                raise BudgetError("invalid model weight values or shape")
            return values
    rng=np.random.default_rng(task["seed"])
    return [(rng.standard_normal((d,h))/np.sqrt(d)).astype(dtype),np.zeros(h,dtype=dtype),(rng.standard_normal((h,c))/np.sqrt(h)).astype(dtype),np.zeros(c,dtype=dtype)]


def _forward(np, x, weights):
    w1,b1,w2,b2=weights
    hidden=np.tanh(x@w1+b1)
    logits=hidden@w2+b2
    logits-=logits.max(axis=1,keepdims=True)
    exp=np.exp(logits)
    return hidden, exp/exp.sum(axis=1,keepdims=True)


def _evaluate(np, x, y, weights, batch):
    total_loss=0.0
    correct=0
    for start in range(0,len(x),batch):
        _,prob=_forward(np,x[start:start+batch],weights)
        labels=y[start:start+batch]
        total_loss-=float(np.log(np.clip(prob[np.arange(len(labels)),labels],1e-30,None)).sum())
        correct+=int((prob.argmax(axis=1)==labels).sum())
    return {"loss":total_loss/len(x),"accuracy":correct/len(x),"samples":len(x)}


def execute(request,root):
    return dispatch(request,root,_execute_numpy)


def _execute_numpy(request,root):
    from .optimizer import config, numpy_step
    try:
        import numpy as np
    except ImportError as exc:
        raise BudgetError("CPU execution requires numpy; install tensorbudget[cpu]") from exc
    started=time.perf_counter()
    work=request["workload"]
    candidate=request["candidate"]
    model,task=work["model"],work["task"]
    if model["kind"]!="numpy_mlp":
        raise BudgetError("only numpy_mlp execution is supported")
    dtype=np.float32 if candidate["dtype"]=="fp32" else np.float64
    micro=candidate["micro_batch"]
    x,y,vx,vy=_dataset(np,work,dtype)
    rng=np.random.default_rng(task["seed"]+2)
    restored=restore_checkpoint(np,request,rng)
    settings=config(task)
    if restored is None:
        state={}
        weights=_weights(np,model,task,dtype)
        steps=0
        initial=_evaluate(np,vx,vy,weights,min(256,len(vx)))
    else:
        weights,steps,initial,state=restored
    resumed_from=steps
    samples=steps*task["effective_batch"]
    if task["mode"]=="train":
        remaining=task["steps"]-steps
        count=min(2,remaining) if request["probe"] else remaining
        for _ in range(count):
            idx=rng.choice(len(x),size=task["effective_batch"],replace=False)
            grads=[np.zeros_like(w) for w in weights]
            for start in range(0,len(idx),micro):
                ids=idx[start:start+micro]
                bx=x[ids]
                hidden,prob=_forward(np,bx,weights)
                prob[np.arange(len(ids)),y[ids]]-=1
                prob/=len(idx)
                dz=(prob@weights[2].T)*(1-hidden*hidden)
                grads[0]+=bx.T@dz
                grads[1]+=dz.sum(axis=0)
                grads[2]+=hidden.T@prob
                grads[3]+=prob.sum(axis=0)
            numpy_step(np,weights,grads,state,settings,task["learning_rate"],steps+1)
            if not all(np.isfinite(w).all() for w in weights):
                raise BudgetError("non-finite model parameters")
            steps+=1
            samples+=len(idx)
            maybe_checkpoint(np,request,weights,rng,steps,initial,state)
    final=_evaluate(np,vx,vy,weights,min(micro,len(vx)))
    artifact=None
    if task["mode"]=="train" and not request["probe"]:
        artifact=root/"weights.npz"
        np.savez(artifact,w1=weights[0],b1=weights[1],w2=weights[2],b2=weights[3])
    h=hashlib.sha256()
    for weight in weights:
        h.update(weight.tobytes())
    elapsed=time.perf_counter()-started
    return {"status":"PASSED","peak_rss_bytes":_peak_rss(),"elapsed_seconds":elapsed,"committed_updates":steps,"training_samples_processed":samples,"resumed_from_step":resumed_from,"session_updates":steps-resumed_from,"validation_before":initial,"validation_after":final,"parameter_digest":h.hexdigest(),"artifact":artifact.name if artifact else None,"numpy_version":np.__version__,"optimizer":settings}


def main():
    request_path=Path(sys.argv[1])
    result_path=Path(sys.argv[2])
    try:
        result=execute(read_document(request_path),result_path.parent)
    except MemoryError:
        result={"status":"OOM","reason":"worker raised MemoryError"}
    except Exception as exc:
        result={"status":"ERROR","reason":f"{type(exc).__name__}: {exc}"}
    write_document(result_path,result)
    return 0 if result["status"]=="PASSED" else 1


if __name__=="__main__":
    raise SystemExit(main())
