# TensorBudget

**Plan, verify, train and run machine learning workloads within explicit hardware budgets.**

TensorBudget is a local-first resource planning and verification toolkit. It models the cost of a workload, evaluates supported execution configurations, runs bounded calibration probes, and records evidence in a portable plan before the full workload is launched.

TensorBudget is an early CPU-first toolkit, not a general-purpose model runtime. The development branch includes complete NumPy and optional PyTorch CPU classifier workflows, analytical decoder estimates, and a GGUF inference planning and synthetic runtime probe path.

## Why TensorBudget?

A model's weight size is not its peak memory footprint. Loading, forward execution, backward execution, optimizer updates, data conversion and evaluation can consume different amounts of memory. Available RAM can also be constrained by a container rather than the total physical memory of the machine.

TensorBudget separates analytical estimates from locally measured feasibility. It does not present an estimate as proof of execution.

## Quickstart

Install from a local checkout:

```bash
python -m pip install '.[cpu]'
tensorbudget doctor
tensorbudget plan --workload examples/train.json --out artifacts/plan.json
tensorbudget probe --plan artifacts/plan.json --out artifacts/verified.json
tensorbudget run --plan artifacts/verified.json --out artifacts/report.json --artifact artifacts/model.npz
```

The example trains a two-layer classifier on a deterministic synthetic dataset, evaluates it on a separate validation set, and writes an NPZ model containing learned weights. It uses no downloads or external model service.

For the analytical estimator, only the standard library is needed:

```bash
python -m pip install .
tensorbudget estimate --workload examples/decoder-estimate.json
```

The generic decoder estimate is intentionally marked uncertain. For local GGUF models, use the separate llama.cpp CPU verification workflow described below.

## What works today

| Capability | Support |
|---|---|
| Host RAM and CPU discovery | Implemented; Linux cgroup v2 limits when visible |
| NVIDIA GPU inventory | Optional nvidia-smi detection with physical GPU UUIDs |
| Dense decoder memory/KV estimation | Analytical, unvalidated on real decoder runtimes |
| Safetensors and GGUF metadata | Header-only inspection; no weight deserialization |
| GGUF CPU inference | Resource estimation and bounded combined prompt/generation probe with llama-bench |
| NumPy MLP inference and training | CPU, FP32/FP64, synthetic or local NPZ datasets |
| PyTorch MLP inference and training | Native CPU, FP32/FP64, autograd, SGD, momentum SGD, AdamW and phase-level telemetry |
| Gradient accumulation | Preserves logical effective batch for supported MLP |
| Planning | Strict resource constraints, deterministic candidate ordering, per-dtype Pareto annotations |
| Empirical calibration | Versioned CPU run evidence, held-out shape validation, separate MLX host/allocator admission guards |
| Transactional checkpoints | Numeric model/optimizer state, RNG and logical update count for supported backends |
| Portable checkpoint migration | Explicit same-precision NumPy/PyTorch/MLX CPU migration |
| GGUF GPU placement | Single-device and heterogeneous multi-device analytical placement; experimental single-device runtime telemetry |
| Verification | Bounded worker, empirical RSS observation, timeout |
| Execution | Requires probe-passed plan and rechecks resource/input fingerprints |
| Training artifact | Local NPZ model weight export |
| MLX MLP inference and training | Native FP32 CPU; explicit Metal path experimental |
| NVIDIA CUDA training and inference | Explicit PyTorch device admission and memory telemetry; hardware validation pending |
| Distributed training | Local Linux Gloo ranks, aggregate memory checks, portable checkpoints |
| General LLM serving and multi-GPU execution | Not implemented |

## Interfaces

| Command | Purpose |
|---|---|
| `adapter-plan / adapter-probe / adapter-run` | Explicit trusted Python adapter workflow |
| `doctor` | Inventory CPU and memory, including effective visible limits |
| `backends` | Discover built-in backend capabilities and optional dependencies |
| `distributed-plan/probe/run` | Local Linux Gloo training with aggregate rank memory admission |
| `checkpoint-migrate` | Explicit numeric CPU-runtime checkpoint migration |
| `checkpoint-info PATH` | Inspect last committed checkpoint step and metadata |
| `calibrate --evidence PLAN REPORT --out FILE` | Fit a versioned calibration snapshot from completed runs |
| `fit-multi-offload` | Contiguous GGUF placement across heterogeneous GPU budgets |
| `probe-offload` | Experimental physical NVIDIA GGUF runtime probe |
| `fit-offload --model FILE --host-gib H --gpu-gib G ...` | Estimate single-GPU GGUF block placement |
| `inspect PATH` | Inspect local model metadata, safetensors or GGUF headers |
| `estimate --workload FILE` | Produce an analytical plan |
| `plan --workload FILE --out PLAN` | Save a resource-bounded execution proposal |
| `probe --plan PLAN --out VERIFIED` | Test supported candidates in bounded subprocesses |
| `run-adaptive --plan VERIFIED --checkpoint FILE` | Checkpoint-aware fallback to smaller permitted microbatches |
| `run --plan VERIFIED --artifact MODEL` | Run a successfully probed workload |
| `fit --model FILE --prompt-tokens N --host-gib G` | Estimate local GGUF CPU inference fit |
| `probe-gguf --plan PLAN --llama-bench PATH --out RESULT` | Measure a combined CPU decoder benchmark |

Commands output JSON, including the candidate's phase-by-phase resource estimate, evidence status, observed memory and timing. File paths are local. The core package does not import NumPy or GPU libraries until an execution worker is launched.

For YAML configurations, install the optional `yaml` extra.

## PyTorch CPU training (development)

Install the [optional PyTorch CPU backend](docs/pytorch.md) and run the same evidence-backed workflow:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[torch]'
tensorbudget plan --workload examples/torch-train.json --out artifacts/torch-plan.json
tensorbudget probe --plan artifacts/torch-plan.json --out artifacts/torch-verified.json
tensorbudget run --plan artifacts/torch-verified.json --out artifacts/torch-report.json --artifact artifacts/torch-model.npz
```

The worker records phase-aware memory samples and timings for the actual autograd training path. It does not automatically switch devices; explicit CUDA training is experimental. See [the PyTorch guide](docs/pytorch.md).

## Native acceleration and portability

The [accelerator guide](docs/accelerators.md) covers actual MLX CPU execution, experimental explicit CUDA and Metal execution, and single-NVIDIA GGUF runtime telemetry. [Portable checkpoint migration](docs/migration.md) preserves numeric state between supported CPU runtimes, while [multi-device planning](docs/multidevice.md) optimizes contiguous GGUF block placement across heterogeneous GPU budgets. No CUDA or Metal performance is claimed without hardware-backed validation.

## Local GGUF inference (development)

Install a trusted llama.cpp build containing `llama-bench` separately.

```bash
tensorbudget inspect model.gguf
tensorbudget fit --model model.gguf --prompt-tokens 512 --generation-tokens 128 --host-gib 4 --out artifacts/gguf-plan.json
tensorbudget probe-gguf --plan artifacts/gguf-plan.json --llama-bench llama-bench --out artifacts/gguf-probe.json
```

The CPU planner uses file storage, model attention metadata, F16 KV cache estimates, and a runtime reserve. A valid estimate is distinct from a measured combined prompt/generation probe. See the [GGUF guide](docs/gguf.md) and [measured smoke evidence](benchmarks/gguf-smoke-results.json).

## Calibration and training recovery

Use [empirical calibration](docs/calibration.md) to learn memory predictions from completed, verified runs. Use [transactional checkpoints](docs/checkpoints.md) to resume training from a committed SGD, momentum SGD or AdamW update with a different physical microbatch or resource budget. Use [adaptive training recovery](docs/adaptive.md) to retry smaller allowed microbatches after a memory-related failure. Discover built-in backend capabilities using `tensorbudget backends`. The [GGUF guide](docs/gguf.md) also describes single-GPU analytical offload planning.

## Extend to your own model

Use the [external Python adapter SDK](docs/adapters.md) to connect a trusted training or inference implementation. Configure ordered candidates, include input file fingerprints and run resource-monitored probes before full execution. The [matrix regression example](examples/adapter_demo.py) demonstrates the interface.

## Workload specification

```json
{
  "schema_version": 1,
  "model": {"kind": "numpy_mlp", "input_dim": 24, "hidden_dim": 48, "classes": 4},
  "task": {"mode": "train", "effective_batch": 32, "steps": 120, "learning_rate": 0.08, "seed": 42},
  "dataset": {"samples": 512, "validation_samples": 256},
  "permitted": {"dtypes": ["fp32"], "micro_batches": [1, 8, 32]},
  "budget": {"host_gib": 0.5, "headroom_gib": 0.0625, "probe_seconds": 20, "run_seconds": 120}
}
```

Candidate configurations are filtered by resource budget and logical batch divisibility. Microbatches accumulate normalized gradients before a single optimizer update. A larger physical microbatch is preferred by default within the chosen precision. Opt into [measured candidate selection](docs/selection.md) with `probe --selection fastest` or `probe --selection lowest-rss` to compare successful probes.

See [the workload reference](docs/workloads.md) for local datasets, trained artifacts, decoder estimation and exit codes.

## Reproducible benchmark

```bash
python benchmarks/smoke.py
```

The included [smoke results](benchmarks/smoke-results.json) are measured on a Linux x86-64 CPU environment with NumPy 2.3.5, not a GPU speedup claim. Each of three microbatch settings was trained three times with the same effective batch and seed. Runtime and memory are machine-specific.

## Development

```bash
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
```

The core tests validate schemas, memory formulas, budget constraints, metadata parsing and plan integrity. Execution tests validate training, inference, gradient accumulation, local datasets, changed inputs, worker timeouts and observed memory enforcement.

Local Linux PyTorch CPU [distributed training](docs/distributed.md) supports two to eight Gloo ranks with measured aggregate memory admission, synchronized gradient updates, and portable rank-0 checkpoints.

## Limitations

TensorBudget's current estimator is conservative and heuristic; its intervals are not calibrated probabilities. The process RSS monitor is sampled, not a hard OS-level memory limiter; an allocation can exceed a budget between samples. A short probe cannot guarantee that a complete run succeeds. Plans are integrity-checked with SHA-256, not cryptographically authenticated. Native CUDA and Metal execution paths are experimental and require hardware validation. Multi-GPU execution, cross-host distributed training, generalized decoder serving and calibrated decoder memory predictions remain future work. CPU calibration and checkpoint recovery are limited to the supported MLP backends. External adapters have host-only single-process RSS monitoring and self-reported metrics; they are not a sandbox and must implement their own checkpoint semantics. The GGUF probe is a short CPU benchmark, not a production inference guarantee.

## Roadmap

- v0.2: GGUF CPU planning and llama.cpp probing (development); PyTorch CPU integration and phase-aware profiling (development); empirical CPU calibration, transactional CPU checkpoints and analytical GPU-offload planning (development); experimental CUDA execution and native MLX CPU (development).
- v0.3: stateful optimizer checkpoints and stronger training-equivalence validation (development); portable CPU checkpoint migration (development); more model families and accelerator verification (planned).
- v0.4: external Python adapter SDK (development); MLX CPU integration and local Gloo training (development); Apple Metal validation and additional platform support (planned).
- v0.5+: multi-device GGUF placement (development); distributed/multi-GPU execution and benchmark expansion (planned).

## License

Apache 2.0. See [LICENSE](LICENSE).
