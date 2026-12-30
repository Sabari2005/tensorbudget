import hashlib
import json
import sys
from datetime import timedelta
from pathlib import Path

from .checkpoint import maybe_checkpoint, restore_checkpoint
from .common import BudgetError, read_document, write_document
from .optimizer import PARAMETERS, config, state_layout, torch_optimizer, torch_state
from .torch_backend import _evaluate, _forward
from .worker import _dataset, _peak_rss, _weights


def execute(request,rank,root):
    import numpy as np
    import torch
    import torch.distributed as dist
    if not dist.is_available() or not dist.is_gloo_available():
        raise BudgetError("PyTorch Gloo runtime unavailable")
    torch.set_num_threads(1)
    work,candidate=request["workload"],request["candidate"]
    model,task=work["model"],work["task"]
    world=request["world_size"]
    active,micro=task["effective_batch"],candidate["micro_batch"]
    if active%(world*micro):
        raise BudgetError("global logical batch must divide across ranks and microbatches")
    dtype=np.float32 if candidate["dtype"]=="fp32" else np.float64
    settings=config(task)
    dist.init_process_group("gloo",init_method=request["rendezvous"],rank=rank,world_size=world,
                            timeout=timedelta(seconds=request["collective_timeout"]))
    try:
        x,y,vx,vy=[torch.from_numpy(a) for a in _dataset(np,work,dtype)]
        rng=np.random.default_rng(task["seed"]+2)
        restored=restore_checkpoint(np,request,rng)
        arrays,updates,initial,state=restored if restored is not None else (_weights(np,model,task,dtype),0,None,{})
        params=[torch.nn.Parameter(torch.from_numpy(a)) for a in arrays]
        optimizer=torch_optimizer(torch,params,settings,task["learning_rate"],state,updates)
        del arrays,state,restored
        if initial is None and rank==0:
            initial=_evaluate(torch,vx,vy,params,micro)
        dist.barrier()
        resumed=updates
        remaining=task["steps"]-updates
        count=min(2,remaining) if request["probe"] else remaining
        for _ in range(count):
            ids=rng.choice(len(x),size=active,replace=False)[rank::world]
            optimizer.zero_grad(set_to_none=True)
            for start in range(0,len(ids),micro):
                positions=torch.from_numpy(ids[start:start+micro])
                loss=torch.nn.functional.cross_entropy(_forward(torch,x[positions],params),y[positions],reduction="sum")/active
                if not torch.isfinite(loss).item():
                    raise BudgetError("non-finite rank loss")
                loss.backward()
            for p in params:
                dist.all_reduce(p.grad,op=dist.ReduceOp.SUM)
            optimizer.step()
            if not all(torch.isfinite(p).all().item() for p in params) or not all(torch.isfinite(optimizer.state[params[i]][slot]).all().item() for slot,i in state_layout(settings).values()):
                raise BudgetError("non-finite distributed state")
            updates+=1
            dist.barrier()
            if rank==0 and request.get("checkpoint") and not request["probe"] and (updates%request["checkpoint_every"]==0 or updates==task["steps"]):
                maybe_checkpoint(np,request,[p.detach().numpy() for p in params],rng,updates,initial,torch_state(optimizer,params,settings))
            dist.barrier()
        arrays=[p.detach().numpy() for p in params]
        h=hashlib.sha256()
        for a in arrays:
            h.update(a.tobytes())
        state_hash=hashlib.sha256()
        for name,array in sorted(torch_state(optimizer,params,settings).items()):
            state_hash.update(name.encode())
            state_hash.update(array.tobytes())
        state_hash.update(json.dumps(rng.bit_generator.state,sort_keys=True,separators=(",",":")).encode())
        state_hash.update(str(updates).encode())
        result={"status":"PASSED","rank":rank,"committed_updates":updates,"session_updates":updates-resumed,
                "training_samples_processed":updates*active,"parameter_digest":h.hexdigest(),
                "training_state_digest":state_hash.hexdigest(),"peak_rss_bytes":_peak_rss()}
        if rank==0:
            result.update(validation_before=initial,validation_after=_evaluate(torch,vx,vy,params,micro))
            if not request["probe"]:
                np.savez(root/"weights.npz",**dict(zip(PARAMETERS,arrays)))
        dist.barrier()
        result["peak_rss_bytes"]=_peak_rss()
        return result
    finally:
        dist.destroy_process_group()


def main():
    request_path=Path(sys.argv[1])
    rank=int(sys.argv[2])
    try:
        result=execute(read_document(request_path),rank,request_path.parent)
    except MemoryError:
        result={"status":"OOM","rank":rank,"reason":"rank allocation failed"}
    except Exception as exc:
        result={"status":"OOM" if "DefaultCPUAllocator" in str(exc) or "out of memory" in str(exc).lower() else "ERROR","rank":rank,"reason":f"{type(exc).__name__}: {exc}"[:2048]}
    write_document(request_path.parent/f"rank-{rank}.json",result)
    return 0 if result["status"]=="PASSED" else 1


if __name__=="__main__":
    sys.exit(main())
