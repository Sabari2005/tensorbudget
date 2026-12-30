# GGUF CPU inference planning

The development integration uses GGUF metadata for a conservative first-pass estimate, then invokes an explicitly supplied, trusted llama.cpp benchmark executable. It does not install llama.cpp or download models.

## Inspect, fit and verify

```bash
tensorbudget inspect model.gguf
tensorbudget fit --model model.gguf --prompt-tokens 512 --generation-tokens 128 --host-gib 4 --out plan.json
tensorbudget probe-gguf --plan plan.json --llama-bench /path/to/llama-bench --max-seconds 60 --out probe.json
```

The estimator supports single-file little-endian GGUF v2/v3 models with conventional dense attention metadata for llama, mistral, qwen2 and qwen3. The current runtime smoke evidence is for llama only. Other architectures, MoE and incomplete attention metadata do not receive a feasible estimate. Split models are explicitly unsupported. Model context is never silently shortened.

The estimate sums the complete GGUF file size, F16 key/value storage rounded to a 256-token context allocation, and a fixed 256 MiB heuristic runtime reserve. For supported grouped-query attention, KV storage uses the number of KV heads, not the query head count. The effective budget is capped by available system or visible cgroup memory. This can overestimate or underestimate actual runtime resident memory; it is not a calibrated upper bound.

The plan includes a digest, model header SHA-256 and file size/mtime, hardware fingerprint, original request and execution settings. The probe recomputes the estimate and validates these fields before launch. The header fingerprint is not a complete model-weight checksum or an authentication mechanism.

The benchmark explicitly requests CPU execution, F16 KV cache, one repetition, and a combined prompt/generation measurement. A result is accepted only if the runtime reports the requested combined workload and matching KV precision. Linux/macOS use child peak RSS from wait4; sampled-only observation (including Windows) is reported as unverified. Runtime errors, output limits, timeout and over-budget measurements do not pass verification.

| Status | Meaning |
|---|---|
| ESTIMATED | Analytical fit within available budget; not measured |
| INFEASIBLE | Context or estimated memory exceeds the limit |
| UNCERTAIN / UNSUPPORTED | Missing information or unsupported model configuration |
| PROBE_PASSED | Requested benchmark completed with measured child peak RSS within budget |
| UNVERIFIED | Runtime evidence is incomplete or changed inputs were detected |
| TIMEOUT / RUNTIME_FAILED / OUTPUT_LIMIT / BUDGET_EXCEEDED | Probe did not pass |

A runtime probe is not generation quality evaluation, a test of real application prompts, a hard OS-enforced memory limit, or end-to-end serving validation. Execute only trusted model files and trusted binaries. TensorBudget does not isolate a runtime from other host resources. GPU offload planning and experimental single-device telemetry are documented below.

## Reproduce the smoke benchmark

The tiny llama model used in the first CPU smoke test is available at the [pinned ggml-org model revision](https://huggingface.co/ggml-org/models-moved/resolve/7ae2acaf51ef0706af00804d8fdd6ae9e70829ae/tinyllamas/stories260K.gguf). Its SHA-256 is recorded in the benchmark results. Use llama.cpp build b13799 (commit 4855beff5), or a compatible build implementing the same benchmark interface. The model and runtime are not distributed with TensorBudget.

```bash
python benchmarks/gguf-smoke.py --model stories260K.gguf --llama-bench /path/to/llama-bench --out gguf-smoke-results.json
```

The reported throughput is a combined synthetic-token measurement on a tiny model, not a comparison to a production LLM or a claimed speedup. Results depend on hardware and software.

References: [GGUF format specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [llama-bench documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench).

## Analytical GPU offload planning

```bash
tensorbudget fit-offload --model model.gguf --prompt-tokens 512 --generation-tokens 128 --host-gib 8 --gpu-gib 4 --out offload-plan.json
```

The command scans actual layer tensor spans (including padding) from GGUF metadata and enumerates trailing transformer-block placements on one GPU. It estimates separate host and GPU weight and F16 KV-cache footprints, with heuristic 256 MiB host and 512 MiB GPU runtime reserves. Non-block tensors remain on the host. Complete contiguous block metadata is required. Supply an explicit `--gpu-index N` to cap the specified GPU budget by a detected NVIDIA device's free memory; without that flag the GPU is explicitly hypothetical.

ESTIMATE_ONLY indicates that the analytical host staging envelope and estimated device memory are within the specified budgets. HOST_LOAD_UNCERTAIN means the estimated steady-state placement fits but full-file staging is not established. INFEASIBLE means no block count fits the modeled budgets. These plans alone do not prove VRAM usage or runtime completion. The explicit experimental NVIDIA probe below can measure supported single-GPU placements. The CPU `probe-gguf` command continues to reject offload-plan schemas.

The [experimental NVIDIA runtime probe](accelerators.md#gguf-nvidia-offload-probe-experimental) requires a verified physical index and runtime telemetry. The [multi-device planner](multidevice.md) is analytical only.
