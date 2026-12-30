from pathlib import Path

from .checkpoint import checkpoint_info, checkpoint_output, file_digest, resolve_checkpoint, restore_checkpoint, save_checkpoint
from .common import BudgetError, choice, digest
from .execution import _input_fingerprints
from .hardware import DeviceProfile
from .optimizer import config, slots
from .planner import seal
from .runtime_identity import numpy_runtime_identity, torch_runtime_identity, mlx_runtime_identity
from .schema import MLP_KINDS, Workload


def _semantics(work):
    return {"model": {k: v for k, v in work["model"].items() if k not in ("kind", "device", "weights")},
            "dataset": {k: v for k, v in work["dataset"].items() if k != "path"},
            "task": {k: v for k, v in work["task"].items() if k != "steps"}}


def _runtime(kind):
    return torch_runtime_identity() if kind == "torch_mlp" else mlx_runtime_identity() if kind=="mlx_mlp" else numpy_runtime_identity()


def _check_identity(value, kind):
    expected = {"backend","numpy","python","implementation"} | ({"torch"} if kind == "torch_mlp" else {"mlx"} if kind=="mlx_mlp" else set())
    if not isinstance(value, dict) or set(value) != expected or value["backend"] != ("torch_cpu" if kind == "torch_mlp" else "mlx_cpu" if kind=="mlx_mlp" else "numpy_cpu") or any(not isinstance(v,str) or not v or len(v)>256 for v in value.values()):
        raise BudgetError("checkpoint does not identify a supported CPU runtime")


def migrate_checkpoint(source, source_workload, target_workload, destination, dtype):
    source = resolve_checkpoint(source)
    destination = resolve_checkpoint(destination)
    if source == destination:
        raise BudgetError("migration must use a new checkpoint destination")
    src = Workload.parse(source_workload.data if isinstance(source_workload,Workload) else source_workload).data
    dst = Workload.parse(target_workload.data if isinstance(target_workload,Workload) else target_workload).data
    if any(w["model"]["kind"] not in MLP_KINDS or w["model"].get("device","cpu")!="cpu" or w["task"]["mode"]!="train" for w in (src,dst)):
        raise BudgetError("migration supports built-in CPU MLP training checkpoints only")
    dtype = choice(dtype,("fp32","fp64"),"migration dtype")
    if any(dtype not in w["permitted"]["dtypes"] for w in (src,dst)):
        raise BudgetError("migration precision must be permitted by both workloads")
    if _semantics(src) != _semantics(dst):
        raise BudgetError("migration must preserve model dimensions, data dimensions and training semantics")
    inputs = _input_fingerprints(src)
    if inputs != _input_fingerprints(dst):
        raise BudgetError("migration requires identical input content fingerprints")
    for w in (src,dst):
        for section,key in (("model","weights"),("dataset","path")):
            if key in w[section] and destination==Path(w[section][key]).resolve():
                raise BudgetError("migration destination overlaps workload input")
    before = file_digest(source)
    info = checkpoint_info(source)
    source_runtime = info["runtime_identity"]
    target_runtime = _runtime(dst["model"]["kind"])
    _check_identity(source_runtime,src["model"]["kind"])
    _check_identity(target_runtime,dst["model"]["kind"])
    if info["completed_updates"] >= dst["task"]["steps"]:
        raise BudgetError("target workload must extend beyond the committed step")
    model = src["model"]
    parameter_bytes = (model["input_dim"]*model["hidden_dim"]+model["hidden_dim"]+model["hidden_dim"]*model["classes"]+model["classes"])*(4 if dtype=="fp32" else 8)
    required = 4*parameter_bytes*(1+len(slots(config(src["task"])))) + 128*1024**2
    available = DeviceProfile.detect().effective_available_bytes
    if available is None or required > min(available, int(dst["budget"]["host_gib"]*(1<<30))-int(dst["budget"]["headroom_gib"]*(1<<30))):
        raise BudgetError("migration memory estimate exceeds the available target host budget")
    try:
        import numpy as np
    except ImportError as exc:
        raise BudgetError("migration requires tensorbudget[cpu]") from exc
    source_request = {"workload":{**src,"task":{**src["task"],"steps":dst["task"]["steps"]}},
                      "candidate":{"dtype":dtype},"runtime_identity":source_runtime,
                      "input_fingerprints":inputs,"resume":str(source),"resume_fingerprint":before}
    target_request = {"workload":dst,"candidate":{"dtype":dtype},"runtime_identity":target_runtime,"input_fingerprints":inputs}
    rng = np.random.default_rng()
    arrays, completed, initial, state = restore_checkpoint(np,source_request,rng)
    rng_digest = digest(rng.bit_generator.state)
    with checkpoint_output(destination,None,dst,None) as target:
        if file_digest(source)!=before or any(_input_fingerprints(w)!=inputs for w in (src,dst)):
            raise BudgetError("source checkpoint or workload inputs changed during migration")
        save_checkpoint(np,target,target_request,arrays,rng,completed,initial,state)
        migrated_hash = file_digest(target)
        try:
            verification_rng = np.random.default_rng()
            verified_arrays, verified_step, verified_initial, verified_state = restore_checkpoint(np,{**target_request,"resume":target,"resume_fingerprint":migrated_hash},verification_rng)
            if verified_step!=completed or verified_initial!=initial or digest(verification_rng.bit_generator.state)!=rng_digest or any(not np.array_equal(a,b) for a,b in zip(arrays,verified_arrays)) or any(not np.array_equal(state[k],verified_state[k]) for k in state):
                raise BudgetError("migrated checkpoint verification failed")
            if file_digest(source)!=before or any(_input_fingerprints(w)!=inputs for w in (src,dst)):
                raise BudgetError("source checkpoint or workload inputs changed during migration")
        except Exception:
            Path(target).unlink(missing_ok=True)
            raise
    return seal({"schema":"tensorbudget.checkpoint-migration.v1","status":"MIGRATED","source_sha256":before,
                 "destination_sha256":migrated_hash,"source_runtime":source_runtime,"target_runtime":target_runtime,
                 "dtype":dtype,"committed_updates":completed,"optimizer":config(dst["task"]),"rng_digest":rng_digest,
                 "parameter_bytes":parameter_bytes,"state_tensor_count":len(state),"verification":"numeric arrays, optimizer state, RNG and input signature verified; a new target-runtime probe is required"})
