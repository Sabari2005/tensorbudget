import importlib.metadata
import platform
import sys


def _version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def torch_runtime_identity():
    return {"backend":"torch_cpu","torch":_version("torch"),"numpy":_version("numpy"),"python":platform.python_version(),"implementation":sys.implementation.name}


def numpy_runtime_identity():
    return {"backend":"numpy_cpu","numpy":_version("numpy"),"python":platform.python_version(),"implementation":sys.implementation.name}


def mlx_runtime_identity(device="cpu"):
    return {"backend":"mlx_metal" if device=="metal" else "mlx_cpu","mlx":_version("mlx"),"numpy":_version("numpy"),"python":platform.python_version(),"implementation":sys.implementation.name}
