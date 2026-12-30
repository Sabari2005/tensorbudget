import importlib.metadata
import shutil
from dataclasses import asdict, dataclass

from .common import BudgetError


@dataclass(frozen=True)
class BackendSpec:
    name: str
    model_kind: str
    device: str
    modes: tuple
    dtypes: tuple
    checkpoint: bool
    calibration: bool
    execution: str
    dependency: str | None = None


_BACKENDS = (
    BackendSpec("numpy_cpu","numpy_mlp","cpu",("train","inference"),("fp32","fp64"),True,True,"worker","numpy"),
    BackendSpec("torch_cpu","torch_mlp","cpu",("train","inference"),("fp32","fp64"),True,True,"worker","torch"),
    BackendSpec("mlx_native","mlx_mlp","cpu/metal",("train","inference"),("fp32",),True,False,"worker","mlx"),
    BackendSpec("llama_bench_cpu","gguf","cpu",("inference_probe",),("model_defined",),False,False,"external_probe","llama-bench"),
    BackendSpec("decoder_estimator","dense_decoder","analytical",("train","inference"),("fp32","fp64","fp16","bf16","int8","int4"),False,False,"estimate_only"),
)


def get_backend(model_kind):
    backend = next((b for b in _BACKENDS if b.model_kind==model_kind),None)
    if backend is None:
        raise BudgetError(f"no registered backend for model kind {model_kind!r}")
    return backend


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def describe_backends():
    items=[]
    for spec in _BACKENDS:
        item=asdict(spec)
        if spec.execution=="external_probe":
            item.update(available=shutil.which(spec.dependency) is not None,version=None,availability_note="only PATH detection; supply a trusted explicit executable if needed")
        elif spec.dependency:
            version=_version(spec.dependency)
            available=version is not None and _version("numpy") is not None
            item.update(available=available,version=version,availability_note="package metadata only; a probe is required")
        else:
            item.update(available=True,version=None)
        items.append(item)
    return {"schema_version":1,"backends":items,"analytical_accelerator_planning":["gguf_single_gpu","gguf_multi_gpu"],"experimental_devices":["cuda","mlx_metal"],"unsupported_devices":["mps","multi_device"],"note":"Available does not mean verified or compatible with a workload."}


def dispatch(request,root,numpy_executor):
    spec = get_backend(request["workload"]["model"]["kind"])
    if spec.name=="numpy_cpu":
        return numpy_executor(request,root)
    if spec.name=="torch_cpu":
        from .torch_backend import execute
        return execute(request,root)
    if spec.name=="mlx_native":
        from .mlx_backend import execute
        return execute(request,root)
    raise BudgetError(f"{spec.name} has no generic workload worker")
