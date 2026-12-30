# PyTorch CPU adapter

TensorBudget supports a fixed two-layer tanh classifier through the optional PyTorch backend. It uses real PyTorch tensors, autograd, cross-entropy and SGD rather than substituting NumPy computation. Explicit NVIDIA CUDA training is experimental; MPS, arbitrary module loading, transformer training, mixed precision and GPU/cross-host distributed execution are not implemented. Local Linux CPU distributed execution is described in [distributed training](distributed.md).

Install a CPU build of PyTorch for your platform, then install the optional dependencies. Linux CPU example:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[torch]'
tensorbudget plan --workload examples/torch-train.json --out plan.json
tensorbudget probe --plan plan.json --out verified.json
tensorbudget run --plan verified.json --out report.json --artifact weights.npz
```

The core planning package does not import torch. The workload specifies `model.kind: torch_mlp`, `model.device: cpu`, input dimensions, hidden dimensions and class count. The model accepts FP32 and FP64. CUDA requires an explicit physical GPU index, a separate VRAM budget and successful device admission; it never silently falls back to CPU. See [accelerators](accelerators.md). Runtime identity captures installed torch and NumPy versions and Python runtime; installation or version changes require replanning.

The adapter accepts the same deterministic synthetic datasets and local numeric NPZ datasets as the NumPy implementation. The exported NPZ parameters use the existing w1, b1, w2 and b2 layout, allowing compatible inference using either backend. No pickle-based model loading is used.

## Memory and timing evidence

Planning uses explicit parameter/data/activation estimates with a 512 MiB heuristic runtime reserve. Memory estimates are not calibrated bounds. The resource planner honors workload host budget, effective visible memory and reserved headroom. A two-update probe precedes the full run.

The worker records repeated phase measurements for load (including runtime imports), forward, backward, optimizer, evaluation and export. Each phase has call count, cumulative measured wall-clock seconds, number of samples and sampled peak process RSS. Samples are collected at phase boundaries and periodically by a 5 ms monitor. They describe the entire process, not just the allocations attributable to the operation. The overall worker RSS and parent memory monitor remain the evidence for host budget verification. The monitor cannot prevent every transient operating-system-level allocation. Phase timings exclude some orchestration and profiling overhead.

## Gradient accumulation

Every logical step selects one deterministic batch. The loss for each microbatch is the sum of its sample losses divided by the complete logical batch size. Autograd accumulates gradients, and SGD commits exactly once per logical step. No learning-rate change is made when the physical microbatch changes. Floating-point order can still produce small numerical differences.

## Runtime check

```bash
python benchmarks/torch-smoke.py --out torch-smoke-results.json
```

The reproducible benchmark compares two FP64 configurations with identical seeds, logical batches, and SGD updates. Numerical regression tests compare independent PyTorch microbatch configurations and the existing NumPy implementation. The [committed smoke evidence](../benchmarks/torch-smoke-results.json) is intentionally small and CPU-only. It is not a general model performance claim.

The dedicated Linux CPU CI workflow installs an explicit PyTorch CPU wheel and executes the full suite; the standard dependency-light matrix remains independent.
