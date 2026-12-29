import importlib
import platform
import sys
from pathlib import Path

from .checkpoint import file_digest
from .common import BudgetError, canonical, integer, mapping, read_document, write_document
from .worker import _peak_rss


def execute(request):
    module_name, factory_name = request["adapter"].split(":")
    module = importlib.import_module(module_name)
    factory = getattr(module, factory_name)
    backend = factory()
    identity = {"reference": request["adapter"], "name": backend.name, "version": backend.version,
                "python": platform.python_version(), "implementation": platform.python_implementation(),
                "source_sha256": file_digest(module.__file__)}
    if any(not isinstance(identity[key], str) or not 1 <= len(identity[key]) <= 256 for key in ("name", "version")):
        raise BudgetError("adapter name and version must be nonempty strings")
    if request.get("identity") is not None and request["identity"] != identity:
        raise BudgetError("adapter identity changed")
    config = request["config"]
    if request["operation"] == "estimate":
        estimates = [integer(backend.estimate(config, candidate), "estimated peak bytes", 1, 10**15)
                     for candidate in request["candidates"]]
        payload = {"estimates": estimates}
    else:
        metrics = backend.execute(config, request["candidate"], probe=request["operation"] == "probe")
        payload = {"metrics": mapping(metrics, "adapter metrics")}
        if len(canonical(payload)) > 1024**2:
            raise BudgetError("adapter metrics exceed 1 MiB")
    if file_digest(module.__file__) != identity["source_sha256"]:
        raise BudgetError("adapter source changed during execution")
    return {"status": "PASSED", "identity": identity, **payload, "peak_rss_bytes": _peak_rss()}


def main():
    try:
        result = execute(read_document(sys.argv[1]))
        write_document(sys.argv[2], result)
    except MemoryError:
        result = {"status": "OOM", "reason": "adapter raised MemoryError"}
        write_document(sys.argv[2], result)
    except Exception as exc:
        result = {"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"[:2048]}
        write_document(sys.argv[2], result)
    return 0 if result["status"] == "PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
