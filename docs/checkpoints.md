# Transactional training checkpoints

The CPU MLP backends support portable numeric checkpoints for plain SGD, momentum SGD and AdamW. They store model parameters, exact logical update count, NumPy PCG64 sampling state, original validation metrics, optimizer identity and numeric moment tensors where applicable, runtime identity, and an input/workload signature. The NPZ contains no pickle. Model parameter arrays, optimizer state arrays and metadata are individually integrity-checked on resume.

If a long run fails despite passing a probe, [adaptive training recovery](adaptive.md) can automatically retry a smaller permitted microbatch from the last committed state.

## Start and resume

```bash
tensorbudget plan --workload examples/train.json --out plan.json
tensorbudget probe --plan plan.json --out verified.json
tensorbudget run --plan verified.json --checkpoint state.npz --checkpoint-every 10 --out report.json
tensorbudget checkpoint-info state.npz
```

If training stops, inspect the checkpoint to see the last committed logical update. Edit the workload so its target `task.steps` exceeds the stored step, optionally changing permitted microbatches and host/time budgets. The precision, backend, model dimensions, data, effective batch, seed, learning rate, optimizer settings, and runtime versions must remain compatible. Replan and probe the actual checkpoint:

```bash
tensorbudget plan --workload examples/train.json --out resumed-plan.json
tensorbudget probe --plan resumed-plan.json --resume state.npz --out resumed-verified.json
tensorbudget run --plan resumed-verified.json --resume state.npz --checkpoint state.npz --checkpoint-every 10 --artifact final-weights.npz --out resumed-report.json
```

A successful run reports total committed updates and samples, the starting checkpoint step, and the number of newly committed updates. The previous checkpoint is never modified by a probe. Final trained weights and resumable checkpoints are distinct NPZ formats; do not use a checkpoint as `model.weights`.

Checkpoints are written to a staging file in the destination directory, flushed, then atomically replaced at a completed logical update. A checkpoint is also written at the final step. An exclusive output lock rejects concurrent TensorBudget writers and pre-existing destinations unless the destination is explicitly the resumed checkpoint. Interrupted writes can leave a staging file; a forcibly killed coordinator can leave a stale lock. Remove an orphan lock only after confirming that its owning process is no longer running. Restart from the last fully committed checkpoint.

Plain SGD retains the original version-1 format. Momentum SGD and AdamW use version 2 with individually hashed numeric arrays, respectively one and two state tensors per parameter. The committed logical update count also supplies AdamW bias-correction time. Changing optimizer settings invalidates resume. Schedulers, mixed precision and other optimizers are not implemented. Implicit backend or dtype migration is rejected. Use [explicit CPU checkpoint migration](migration.md) to transfer validated numeric state between compatible runtimes. Microbatch and resource-budget replanning remain supported. Hashes detect accidental changes, not maliciously forged files. Keep trusted inputs immutable during execution. Short probes and sampled RSS are not a guarantee of uninterrupted execution or durable storage under every filesystem/power-loss condition.

Reproduce checkpoint equivalence for both installed CPU runtimes:

```bash
python benchmarks/checkpoint-smoke.py --out checkpoint-smoke-results.json
```

See [the recorded checkpoint benchmark](../benchmarks/checkpoint-smoke-results.json) for resumed-versus-uninterrupted parameter comparisons after changing the physical microbatch. See also the [stateful optimizer benchmark](../benchmarks/optimizer-smoke.py) and [recorded results](../benchmarks/optimizer-smoke-results.json).
