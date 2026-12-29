import ast
import hashlib
import json
import math
import os
import tempfile
import struct
import zipfile
from contextlib import contextmanager
from pathlib import Path

from .common import BudgetError, MIB, digest, integer
from .optimizer import PARAMETERS as _KEYS, config, slots, state_layout, validate_state

_VERSIONS = (1,2)


def file_digest(path):
    h = hashlib.sha256()
    with open(path,"rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def _signature(request):
    work = request["workload"]
    model = {k:v for k,v in work["model"].items() if k!="weights"}
    dataset = {k:v for k,v in work["dataset"].items() if k!="path"}
    task = {k:v for k,v in work["task"].items() if k!="steps"}
    return digest({"model":model,"dataset":dataset,"task":task,"dtype":request["candidate"]["dtype"],"inputs":request.get("input_fingerprints",{}),"runtime_identity":request.get("runtime_identity"),"optimizer":"numeric_state_v2" if slots(config(task)) else "sgd_no_momentum_v1"})


def _array_digest(value):
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(str(value.shape).encode())
    h.update(memoryview(value).cast("B"))
    return h.hexdigest()


def _metadata(request, arrays, rng, completed, initial, state):
    settings = config(request["workload"]["task"])
    unsigned = {"schema_version":2 if slots(settings) else 1,"signature":_signature(request),"completed_updates":completed,"rng":rng.bit_generator.state,"runtime_identity":request.get("runtime_identity"),"optimizer":{**settings,"state":{key:_array_digest(a) for key,a in state.items()}},"validation_before":initial,"arrays":{key:_array_digest(a) for key,a in zip(_KEYS,arrays)}}
    return {**unsigned,"digest":digest(unsigned)}


def save_checkpoint(np, path, request, arrays, rng, completed, initial, state=None):
    target = Path(path)
    values = [np.ascontiguousarray(a) for a in arrays]
    state = {key:np.ascontiguousarray(value) for key,value in (state or {}).items()}
    validate_state(np,config(request["workload"]["task"]),values,state)
    metadata = _metadata(request,values,rng,completed,initial,state)
    data = np.frombuffer(json.dumps(metadata,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),dtype=np.uint8)
    fd, staging = tempfile.mkstemp(prefix=".tensorbudget-checkpoint-",suffix=".npz",dir=target.parent)
    try:
        with os.fdopen(fd,"wb") as stream:
            np.savez(stream,metadata=data,**dict(zip(_KEYS,values)),**state)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging,target)
        if os.name=="posix":
            try:
                directory = os.open(target.parent,os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            except OSError:
                pass
    finally:
        if os.path.exists(staging):
            os.unlink(staging)


def _check_array_header(np, archive, name, shape, dtype):
    info = archive.getinfo(name+".npy")
    with archive.open(info) as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1,0):
            actual, fortran, kind = np.lib.format.read_array_header_1_0(stream)
        elif version == (2,0):
            actual, fortran, kind = np.lib.format.read_array_header_2_0(stream)
        else:
            raise BudgetError("unsupported checkpoint array format")
        if shape is None:
            if len(actual)!=1 or not 0 < actual[0] <= MIB:
                raise BudgetError("invalid checkpoint metadata shape")
            shape = actual
        if actual != shape or fortran or kind != dtype or info.file_size-stream.tell() != math.prod(shape)*dtype.itemsize:
            raise BudgetError("checkpoint NPY header does not match expected size, shape or dtype")


def restore_checkpoint(np, request, rng):
    path = request.get("resume")
    if not path:
        return None
    if request["workload"]["task"]["mode"]!="train":
        raise BudgetError("checkpoints support training only")
    model = request["workload"]["model"]
    d,h,c = (model[k] for k in ("input_dim","hidden_dim","classes"))
    shapes = ((d,h),(h,),(h,c),(c,))
    dtype = np.dtype(np.float32 if request["candidate"]["dtype"]=="fp32" else np.float64)
    settings = config(request["workload"]["task"])
    layout = state_layout(settings)
    names = (*_KEYS,*layout,"metadata")
    max_size = (d*h+h+h*c+c)*dtype.itemsize*(1+len(slots(settings)))+2*MIB
    if Path(path).stat().st_size>max_size or file_digest(path)!=request.get("resume_fingerprint"):
        raise BudgetError("checkpoint changed or exceeds expected size")
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members)!=len(names) or set(i.filename for i in members)!={k+".npy" for k in names} or sum(i.file_size for i in members)>max_size:
            raise BudgetError("checkpoint archive has invalid members or expanded size")
        _check_array_header(np,archive,"metadata",None,np.dtype(np.uint8))
        for key,shape in zip(_KEYS,shapes):
            _check_array_header(np,archive,key,shape,dtype)
        for key,(_,i) in layout.items():
            _check_array_header(np,archive,key,shapes[i],dtype)
    with np.load(path,allow_pickle=False) as archive:
        raw = archive["metadata"]
        if raw.ndim!=1 or raw.dtype!=np.uint8 or raw.size> MIB:
            raise BudgetError("invalid checkpoint metadata")
        metadata = json.loads(raw.tobytes())
        arrays = [archive[k] for k in _KEYS]
        state = {key:archive[key] for key in layout}
    if file_digest(path)!=request["resume_fingerprint"]:
        raise BudgetError("checkpoint changed during loading")
    expected = {"schema_version","signature","completed_updates","rng","runtime_identity","optimizer","validation_before","arrays","digest"}
    if not isinstance(metadata,dict) or set(metadata)!=expected or metadata["schema_version"]!=(2 if slots(settings) else 1) or metadata["digest"]!=digest({k:v for k,v in metadata.items() if k!="digest"}):
        raise BudgetError("invalid checkpoint metadata digest")
    if metadata["runtime_identity"]!=request.get("runtime_identity") or metadata["optimizer"]!={**settings,"state":{key:_array_digest(np.ascontiguousarray(a)) for key,a in state.items()}}:
        raise BudgetError("checkpoint runtime or optimizer state is incompatible")
    if metadata["signature"]!=_signature(request):
        raise BudgetError("checkpoint workload, precision or input data do not match")
    completed = integer(metadata["completed_updates"],"completed_updates",1,100000)
    if completed>=request["workload"]["task"]["steps"]:
        raise BudgetError("checkpoint already reached or exceeded the requested target step")
    if any(a.shape!=shape or a.dtype!=dtype or not np.isfinite(a).all() for a,shape in zip(arrays,shapes)):
        raise BudgetError("checkpoint parameters have invalid shape, dtype or values")
    if metadata["arrays"]!={key:_array_digest(np.ascontiguousarray(a)) for key,a in zip(_KEYS,arrays)}:
        raise BudgetError("checkpoint parameter digest mismatch")
    validate_state(np,settings,arrays,state)
    initial = metadata["validation_before"]
    if not isinstance(initial,dict) or set(initial)!={"loss","accuracy","samples"} or type(initial["samples"])!=int or initial["samples"]!=request["workload"]["dataset"]["validation_samples"] or not isinstance(initial["loss"],(float,int)) or not 0<=initial["loss"]<float("inf") or not isinstance(initial["accuracy"],(float,int)) or not 0<=initial["accuracy"]<=1:
        raise BudgetError("invalid checkpoint validation metrics")
    try:
        rng.bit_generator.state = metadata["rng"]
    except (ValueError,TypeError,KeyError) as exc:
        raise BudgetError("invalid checkpoint RNG state") from exc
    return arrays,completed,initial,state


def maybe_checkpoint(np, request, arrays, rng, completed, initial, state=None):
    path = request.get("checkpoint")
    if path and not request["probe"] and (completed%request["checkpoint_every"]==0 or completed==request["workload"]["task"]["steps"]):
        save_checkpoint(np,path,request,arrays,rng,completed,initial,state)


def resolve_checkpoint(path):
    target = Path(path).resolve()
    if target.suffix.lower()!=".npz":
        raise BudgetError("checkpoint paths must end in .npz")
    return target


@contextmanager
def checkpoint_output(path, resume, work, artifact):
    if path is None:
        yield None
        return
    target = resolve_checkpoint(path)
    for section,key in (("model","weights"),("dataset","path")):
        if key in work[section] and target==Path(work[section][key]).resolve():
            raise BudgetError("checkpoint destination overlaps a workload input")
    if artifact and target==Path(artifact).resolve():
        raise BudgetError("checkpoint and final artifact must be different files")
    target.parent.mkdir(parents=True,exist_ok=True)
    lock = target.with_name(target.name+".lock")
    try:
        handle = os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError as exc:
        raise BudgetError("checkpoint destination is already locked") from exc
    try:
        with os.fdopen(handle,"w") as stream:
            stream.write(str(os.getpid()))
        if target.exists() and (resume is None or target!=resolve_checkpoint(resume)):
            raise BudgetError("checkpoint already exists; resume it or choose a new destination")
        yield str(target)
    finally:
        lock.unlink(missing_ok=True)


def checkpoint_info(path):
    target=resolve_checkpoint(path)
    with zipfile.ZipFile(target) as archive:
        info=archive.getinfo("metadata.npy")
        if info.file_size>MIB+8192:
            raise BudgetError("oversized checkpoint metadata")
        with archive.open(info) as stream:
            if stream.read(6)!=b"\x93NUMPY":
                raise BudgetError("invalid checkpoint metadata array")
            version=stream.read(2)
            format_code="<H" if version==b"\x01\x00" else "<I" if version in (b"\x02\x00",b"\x03\x00") else None
            if format_code is None:
                raise BudgetError("unsupported NPY metadata version")
            length=struct.unpack(format_code,stream.read(struct.calcsize(format_code)))[0]
            if not 1<=length<=4096:
                raise BudgetError("invalid NPY metadata header size")
            header=ast.literal_eval(stream.read(length).decode("latin1"))
            data=stream.read(MIB+1)
    if not isinstance(header,dict) or header.get("descr")!="|u1" or header.get("fortran_order") is not False or header.get("shape")!=(len(data),) or len(data)>MIB:
        raise BudgetError("invalid checkpoint metadata array layout")
    metadata=json.loads(data)
    if not isinstance(metadata,dict) or metadata.get("schema_version") not in _VERSIONS or metadata.get("digest")!=digest({k:v for k,v in metadata.items() if k!="digest"}):
        raise BudgetError("invalid checkpoint metadata digest")
    integer(metadata.get("completed_updates"),"completed_updates",1,100000)
    return {"schema_version":metadata["schema_version"],"completed_updates":metadata["completed_updates"],"signature":metadata["signature"],"runtime_identity":metadata["runtime_identity"],"optimizer":metadata["optimizer"],"validation_before":metadata["validation_before"],"metadata_digest":metadata["digest"],"verification":"metadata only; parameter and workload validation occur during resume"}
