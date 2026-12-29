# Changelog

## Unreleased (0.2.0.dev1)

- Empirical memory calibration snapshots, deterministic held-out evaluation, compatible-runtime gating and non-decreasing admission guards.
- Atomic CPU SGD checkpoints, metadata inspection, RNG restoration, resume-aware probes and numerical/failure-injection regression tests.
- Built-in backend capability discovery and single-GPU GGUF analytical layer placement.

- Optional real PyTorch CPU MLP execution with autograd, SGD, phase RSS/time observations and runtime identity checks.
- Cross-backend FP64 gradient accumulation regression tests, compatible NPZ weights, and independent PyTorch CPU CI.

- Bounded metadata-only GGUF v2/v3 inspection, selected tensor storage validation and header fingerprints.
- CPU inference planning with F16 KV cache estimates, effective memory constraints and explicit context rejection.
- Combined llama.cpp prompt/generation probes with child peak RSS evidence on Linux/macOS, timeout and bounded output monitoring.
- Reproducible tiny-model runtime smoke benchmark and malformed-input regression tests.

## 0.1.0 — initial release candidate

- Hardware inventory and visible cgroup-aware memory budgeting.
- Strict workload schemas, safetensors metadata inspection and decoder memory accounting.
- Deterministic resource planning and per-precision Pareto annotations.
- Bounded CPU probing and execution for a NumPy classifier.
- Reproducible synthetic training, local dataset ingestion, weight export and validation.
- Input artifact fingerprinting, plan checksums and executable tests.
