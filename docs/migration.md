# Explicit portable checkpoint migration

CPU MLP checkpoints can move between NumPy, PyTorch and MLX CPU or to a new compatible runtime environment. The source and destination workload documents must preserve model dimensions, logical batch, learning rate, random seed, dataset dimensions, input hashes and full optimizer configuration. Steps may increase and permitted microbatches and budgets may change. Precision remains identical (MLX supports FP32 only).

```bash
tensorbudget checkpoint-migrate --source state.npz --source-workload examples/train.json --target-workload target.json --destination migrated.npz --dtype fp32
tensorbudget plan --workload target.json --out target-plan.json
tensorbudget probe --plan target-plan.json --resume migrated.npz --out target-verified.json
tensorbudget run --plan target-verified.json --resume migrated.npz --checkpoint migrated.npz --out target-report.json
```

The target workload must extend beyond the saved logical step. The migration operation validates the complete source checkpoint signature, numeric arrays, optimizer moments, RNG state, input fingerprints, shape and precision. A conservative host-memory admission check precedes array loading. It writes to a new locked destination, then reloads and verifies the new checkpoint. The original is never overwritten. A fresh target-runtime probe is mandatory before training resumes.

Migration preserves the numeric state exactly but floating-point operation order can differ after switching runtime, platform or microbatch. A checksum detects accidental alteration, not authentication. Device-to-device CUDA and Metal migration is not yet validated or supported by this tool.
