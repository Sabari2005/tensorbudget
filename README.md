# TensorBudget

**Plan, verify, train and run machine learning workloads within explicit hardware budgets.**

TensorBudget is a local-first resource planning and verification toolkit. It models the cost of a workload, evaluates supported execution configurations, runs bounded calibration probes, and records evidence in a portable plan before the full workload is launched.

Version 0.1.0 is an early CPU-first release candidate, not a general-purpose model runtime. It implements a complete planning and execution path for a small NumPy neural classifier and analytical estimates for conventional dense decoder transformers.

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

The decoder estimate is intentionally marked uncertain because v0.1.0 does not yet execute decoder models.

## What works today

| Capability | Support |
|---|---|
| Host RAM and CPU discovery | Implemented; Linux cgroup v2 limits when visible |
| NVIDIA GPU inventory | Optional nvidia-smi detection; no execution |
| Dense decoder memory/KV estimation | Analytical, unvalidated on real decoder runtimes |
| Safetensors metadata | Header-only inspection; no weight deserialization |
| NumPy MLP inference and training | CPU, FP32/FP64, synthetic or local NPZ datasets |
| Gradient accumulation | Preserves logical effective batch for supported MLP |
| Planning | Strict resource constraints, deterministic candidate ordering, per-dtype Pareto annotations |
| Verification | Bounded worker, empirical RSS observation, timeout |
| Execution | Requires probe-passed plan and rechecks resource/input fingerprints |
| Training artifact | Local NPZ model weight export |
| Checkpoint recovery / GPU training / LLM execution | Planned, not implemented |

## Interfaces

| Command | Purpose |
|---|---|
| `doctor` | Inventory CPU and memory, including effective visible limits |
| `inspect PATH` | Inspect local model metadata or safetensors header |
| `estimate --workload FILE` | Produce an analytical plan |
| `plan --workload FILE --out PLAN` | Save a resource-bounded execution proposal |
| `probe --plan PLAN --out VERIFIED` | Test supported candidates in bounded subprocesses |
| `run --plan VERIFIED --artifact MODEL` | Run a successfully probed workload |

Commands output JSON, including the candidate's phase-by-phase resource estimate, evidence status, observed memory and timing. File paths are local. The core package does not import NumPy or GPU libraries until an execution worker is launched.

For YAML configurations, install the optional `yaml` extra.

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

Candidate configurations are filtered by resource budget and logical batch divisibility. Microbatches accumulate normalized gradients before a single optimizer update. A larger physical microbatch is preferred within the chosen precision, but runtime speed is measured rather than inferred.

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

## Limitations

TensorBudget's current estimator is conservative and heuristic; its intervals are not calibrated probabilities. The process RSS monitor is sampled, not a hard OS-level memory limiter; an allocation can exceed a budget between samples. A short probe cannot guarantee that a complete run succeeds. Plans are integrity-checked with SHA-256, not cryptographically authenticated. GPU execution, distributed training, checkpoint resume, GGUF execution and calibrated decoder memory predictions are future work.

## Roadmap

- v0.2: real PyTorch/CUDA and llama.cpp integrations, phase-aware profiling, empirical calibration.
- v0.3: transactional checkpoint recovery and stronger training-equivalence validation.
- v0.4: MLX, additional platform support and adapter SDK.
- v0.5+: multi-device planning and resource-constrained benchmark expansion.

## License

Apache 2.0. See [LICENSE](LICENSE).
