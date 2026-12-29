# Architecture

The core is dependency-light and separates workload normalization, host discovery, inspection, estimation, planning and execution.

1. Schema validates an explicit workload and budget.
2. Device discovery computes effective available host memory from observed host and visible cgroup values.
3. The estimator computes candidate model storage and phase peaks.
4. The planner filters incompatible microbatch configurations, annotates per-precision Pareto candidates using estimated memory and accumulation count, and seals a deterministic plan.
5. Probe runs a fresh child process using permitted configuration and records measured RSS, timing and model validation.
6. Execution revalidates hardware, available budget, probe evidence and input hashes before dispatch.
7. The training backend emits a local weight artifact and reports committed updates, training samples, validation loss and accuracy.

Current architectural decisions:

- Separate estimation from GPU execution; GPU detection does not imply support.
- Keep the core importable without ML dependencies.
- Store evidence as portable JSON, with explicit status and bytes as the canonical memory unit.
- Permit microbatching only where logical effective batch divisibility is preserved.
- Never automatically change model architecture, dataset or learning objective.
- Prefer integration with established backends to implementing generic device kernels.

Next: split the adapter interface into capability manifests, probe methods and execution plugins; implement a real PyTorch workload adapter and CUDA measurement only after actual hardware validation.
