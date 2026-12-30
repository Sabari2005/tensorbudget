# Native accelerator execution

TensorBudget separates analytical estimates, observed successful probes and full runs. The native PyTorch CUDA and MLX Metal paths are experimental until actual accelerator-backed tests pass. A CPU execution is never silently substituted for an explicit accelerator request.

## PyTorch CUDA (experimental)

Use a compatible CUDA-enabled PyTorch installation, a supported NVIDIA driver and `nvidia-smi`. GPU selection uses a physical NVIDIA UUID from inventory; the worker is restricted to that UUID. If an existing CUDA visibility restriction is present, it must explicitly include the requested UUID. Do not override a scheduler's device isolation.

```bash
tensorbudget doctor
tensorbudget plan --workload examples/torch-cuda.json --out cuda-plan.json
tensorbudget probe --plan cuda-plan.json --out cuda-verified.json
tensorbudget run --plan cuda-verified.json --checkpoint cuda-state.npz --out cuda-report.json
```

The workload must explicitly select `model.device: cuda`, `model.gpu_index` and `budget.gpu_gib`. The planner admits candidates only if both host and GPU estimates fit the measured available memory after headroom. The worker uses the CUDA caching allocator fraction, records allocated and reserved memory high-water marks, and samples its own NVIDIA process memory. Missing device evidence, a memory overrun, unavailable GPU or a mismatched GPU identity prevents a passing result. No process memory measurement constitutes a hard device-memory cap; driver/context allocations and transient peaks may exceed samples.

Native CUDA checkpoint state is saved as numeric CPU arrays and tied to the physical GPU identity. The explicit checkpoint migration tool currently supports CPU runtimes only; automatic adaptive recovery currently supports CPU MLP training only. CUDA calibration is not enabled. Run the opt-in hardware test on a compatible system:

```bash
TENSORBUDGET_CUDA_TESTS=1 TENSORBUDGET_GPU_INDEX=0 python -m unittest discover -s tests -p test_cuda.py -v
```

The regular CPU CI only checks CUDA admission, telemetry contracts and refusal paths using simulated inventories.

## MLX CPU and Metal

MLX is an optional backend, installed with `pip install '.[mlx]'` on supported Python 3.11+ systems. MLX Linux CPU wheels require glibc 2.39 or newer; Apple Metal requires native arm64 Python and a compatible macOS version. The core package remains usable without MLX.

```bash
tensorbudget plan --workload examples/mlx-train.json --out mlx-plan.json
tensorbudget probe --plan mlx-plan.json --out mlx-verified.json
tensorbudget run --plan mlx-verified.json --checkpoint mlx-state.npz --out mlx-report.json
```

The native backend supports FP32 MLP training/inference, SGD, momentum SGD, AdamW, microbatch gradient accumulation, local data and numeric checkpoints. Set `model.device: metal` explicitly on Apple Silicon to request Metal. The MLX allocator allowance `budget.mlx_gib` is bounded by the effective host budget; unified memory is not a separate additive GPU budget. Host RSS and MLX allocation peaks are both checked. MLX lazily evaluates forward and backward together, so phase measurements identify the combined phase.

Linux MLX CPU behavior is exercised by actual runtime tests. [Dual memory calibration](calibration.md#mlx-cpu-allocator-calibration) independently fits the host RSS and MLX allocator observations. No Metal GPU results are asserted without an Apple Silicon execution. MLX checkpoint migration supports FP32 CPU runtimes and requires a new target probe. On an Apple Silicon Mac, opt into the physical Metal training test with `TENSORBUDGET_METAL_TESTS=1 python -m unittest discover -s tests -p test_mlx.py -v`. The test requires native Metal and refuses CPU substitution.

## GGUF NVIDIA offload probe (experimental)

```bash
tensorbudget fit-offload --model model.gguf --prompt-tokens 512 --generation-tokens 128 --host-gib 8 --gpu-gib 4 --gpu-index 0 --out gpu-plan.json
tensorbudget probe-offload --plan gpu-plan.json --llama-bench llama-bench --out gpu-report.json
```

Only a feasible physical-GPU plan can be probed. The trusted llama.cpp executable must report the requested combined workload and F16 KV cache. The runtime probe also requires positive sampled own-process GPU memory, an exact child host RSS peak when supported, and verbose logs reporting matching offloaded layers. Missing evidence yields an unverified result, never a CPU success. Layers and memory measurements are runtime observations, not independently verified tensor-by-tensor placement.

See the [multi-device planner](multidevice.md) for heterogeneous GPU capacity planning.
