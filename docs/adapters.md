# External Python adapter SDK

TensorBudget can plan, probe and run an explicitly trusted Python adapter outside the built-in MLP and GGUF paths. The versioned SDK accepts ordinary JSON objects, so models are not restricted to a built-in architecture. The caller specifies ordered configurations; TensorBudget admits only estimates that fit the current host allowance, tests the feasible candidates in that order, and runs the first successful candidate in a separate worker.

Install the adapter in the same Python environment as TensorBudget, or place a trusted module on Python's import path. The adapter exports a zero-argument factory returning an object implementing the `Adapter` protocol:

```python
class MyAdapter:
    name = "example"
    version = "1"

    def estimate(self, config, candidate):
        return 64 * 1024**2 + candidate["batch"] * config["features"] * 4

    def execute(self, config, candidate, *, probe):
        from my_training_library import train
        return train(config, candidate, steps=2 if probe else config["steps"])

def factory():
    return MyAdapter()
```

This is the interface contract, not a standalone training implementation. The [matrix regression example](../examples/adapter_demo.py) implements actual NumPy training.

- `estimate` returns an integer estimate of total peak worker host memory in bytes, including imports, model, data, and runtime buffers.
- `execute` returns a JSON object of finite metrics. When `probe=True`, perform a short representative execution without publishing any durable artifact. Raise an exception on invalid or unsuccessful execution. A `MemoryError` is classified as OOM.
- `name` and `version` are nonempty strings. Increment the version when implementation or required dependencies change.
- Do not assume callbacks share memory or process state. Estimation, probe and full execution run separately.

## Command line

From the repository root after installing the CPU extra:

```bash
export PYTHONPATH="$PWD/examples"
tensorbudget adapter-plan --adapter adapter_demo:factory --workload examples/adapter-workload.json --out adapter-plan.json
tensorbudget adapter-probe --adapter adapter_demo:factory --plan adapter-plan.json --out adapter-verified.json
tensorbudget adapter-run --adapter adapter_demo:factory --plan adapter-verified.json --out adapter-report.json
```

The JSON workload contains `config` (an object), `candidates` (1–128 distinct objects in preference order), `budget` (host GiB, headroom and estimate/probe/run deadlines), and optional `input_files` containing local files to fingerprint. Command-line input file paths are relative to the workload file; Python API paths are relative to the current working directory. Adapter-specific paths inside config are interpreted by the adapter. Declare all input artifacts explicitly. Planning fails when memory availability cannot be measured or when the estimate worker fails.

Python API:

```python
from tensorbudget import adapter_plan, adapter_probe, adapter_run
from tensorbudget.common import read_document

reference = "adapter_demo:factory"
plan = adapter_plan(reference, read_document("examples/adapter-workload.json"))
verified = adapter_probe(reference, plan)
report = adapter_run(reference, verified)
```

Each invocation requires an explicitly specified module and factory. TensorBudget checks the adapter module file hash, reported version, Python identity, input file digests, hardware fingerprint and refreshed estimates. The hash does not capture all transitive dependency or configuration changes: maintain adapter versions and pin dependencies. Plan hashes provide integrity, not authentication.

Reproduce the example with `python benchmarks/adapter-smoke.py --out adapter-smoke-results.json`; [recorded CPU evidence](../benchmarks/adapter-smoke-results.json) includes probe and full-training metrics with observed process RSS.

## Resource and trust boundaries

External adapter Python code is trusted user code and has the same filesystem and network permissions as the calling user. This is not a sandbox. Never import unknown adapters from an untrusted plan or configuration. The explicit `--adapter` option remains mandatory for probing and execution. Metrics and estimates are adapter-reported; TensorBudget independently samples the worker's host RSS and elapsed time, not GPU VRAM or descendant-process memory. The worker peak statistic is used when available, and a timeout or measured memory overrun rejects the attempt. Sampling is not a strict resource limit. On POSIX, the subprocess session is cleaned up on exit; adapters must not detach or spawn unsupervised processes.

External adapters own their model-specific data loading, precision, checkpoint state, metrics, artifacts, and correctness. They do not automatically receive built-in MLP checkpoint recovery, calibration, or decoder GPU support. Use the built-in backends when those verified features are needed.
