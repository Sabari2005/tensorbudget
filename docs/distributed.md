# Budget-aware local distributed training

The Linux PyTorch CPU MLP backend supports two to eight local Gloo ranks. It uses one CPU thread per rank, deterministic disjoint slices of each global logical batch and an all-reduce sum of gradients normalized by the global batch size. All ranks maintain identical parameters and optimizer state. A rank-0 checkpoint uses the regular numeric PyTorch checkpoint format, so it can also be resumed by the single-process CPU trainer.

```bash
tensorbudget distributed-plan --workload examples/distributed-train.json --world-size 2 --out ranks.json
tensorbudget distributed-probe --plan ranks.json --out ranks-verified.json
tensorbudget distributed-run --plan ranks-verified.json --artifact weights.npz --checkpoint state.npz --out ranks-report.json
```

The global effective batch must be divisible by world size times per-rank microbatch. Planning checks effective CPU count, multiplies each rank's memory estimate and adds a controller allowance of 64 MiB. The controller samples aggregate rank RSS, then conservatively checks the sum of each rank's individual peak RSS. A candidate is not admitted merely because its estimate fits. The controller terminates all children on a detected budget breach, rank failure or timeout. Reports include rank parameter and optimizer/RNG state digests, per-rank peak RSS, aggregate peak RSS, logical updates and validation metrics.

To resume, increase the target step count in the workload, then pass the same checkpoint to the new probe and run. Exact bitwise equivalence to a single process is not guaranteed across different gradient reduction orders; FP64 equivalence is tested with a numerical tolerance.

The implementation uses local Linux Gloo, not NCCL, GPUs or cross-host networking. It duplicates the model, optimizer and dataset on each rank; it does not implement model sharding or promise faster throughput. RSS can double-count shared memory and the sampling monitor is not an operating-system memory isolation boundary. No speedup claim is made for small workloads.
