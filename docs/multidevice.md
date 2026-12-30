# Heterogeneous GPU GGUF placement

The multi-device analytical planner extends single-GPU suffix-block placement to up to 12 heterogeneous GPU budgets. It uses actual per-block tensor spans and a uniform F16 KV allocation. A bounded subset dynamic program searches device orders, maximizing contiguous suffix coverage and preferring fewer active GPUs on ties. For each fixed device order, the maximal feasible contiguous suffix segment can be assigned greedily because block weights and KV costs are positive.

```bash
tensorbudget fit-multi-offload --model model.gguf --prompt-tokens 512 --generation-tokens 128 --host-gib 16 --gpu-gib 4 --gpu-gib 6 --gpu-gib 8 --out placement.json
```

Hypothetical budgets can be supplied without a GPU. To bind each budget to an actual NVIDIA device, supply matching repeated physical indexes:

```bash
tensorbudget fit-multi-offload --model model.gguf --prompt-tokens 512 --generation-tokens 128 --host-gib 16 --gpu-gib 4 --gpu-gib 6 --gpu-index 0 --gpu-index 1 --out placement.json
```

Declared GPU budgets are clipped to available memory. Duplicate physical devices and mixed hypothetical/physical budgets are rejected. Reports include per-device contiguous layer ranges, estimated weight spans, KV bytes, reserve, available budget, active device count and host staging envelope. Host output tensors remain resident on host under this model. If the steady state fits but full-file staging may exceed host budget, the result is `HOST_LOAD_UNCERTAIN`.

The optimizer is exact under this particular contiguous suffix, positive layer-cost, fixed reserve model. It does not model topology, tensor parallelism, uneven KV per layer, shared memory, execution latency, P2P links, communication buffers or allocation fragmentation. It returns analytical estimates, not runnable multi-GPU commands or actual hardware validation.
