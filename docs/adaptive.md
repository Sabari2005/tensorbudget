# Adaptive training recovery

A short probe can pass even when a longer training run exceeds its host-memory budget. Adaptive execution retries explicitly permitted smaller physical microbatches while preserving the logical batch size, precision, runtime, optimizer configuration and training data. It uses transactional numeric checkpoints to resume from the last committed logical update, not from an estimated progress counter.

```bash
tensorbudget plan --workload examples/adamw-train.json --out plan.json
tensorbudget probe --plan plan.json --out verified.json
tensorbudget run-adaptive --plan verified.json --checkpoint state.npz --checkpoint-every 1 --max-attempts 4 --max-seconds 120 --artifact final-weights.npz --out adaptive-report.json
```

The plan must already contain a passing probe. Include several candidate microbatches in `permitted.micro_batches` when creating the workload. For example, an effective batch of 32 may permit 32, 8 and 1. Adaptive execution never invents an unpermitted configuration or reduces precision silently.

The first attempt uses the selected candidate, provided it still fits the current analytical admission budget. On an observed memory overrun or worker-reported allocation failure, the coordinator verifies the last checkpoint and probes the next smaller feasible microbatch against that exact state. Each retry uses a refreshed hardware availability check. If no checkpoint was committed, deterministic initialization is used again. If a configuration is no longer analytically feasible, it is skipped rather than executed. Retry work is bounded by the attempt count and shared worker deadline (the lesser of the workload run deadline and `--max-seconds`); coordinator file hashing and hardware queries are not hard real-time bounded.

Memory-related failure statuses are `OOM` and `BUDGET_EXCEEDED`. Unknown errors, worker exits and timeouts stop the session rather than being assumed to be memory failures. A run that fails after committing its target step retains that checkpoint but does not claim a completed artifact. The report records each attempted configuration, observed failure, retry probe, and last committed checkpoint. Use `checkpoint-info` to inspect retained state. If recovery exhausts the allowed candidates, replan explicitly with a compatible new budget/microbatch and use `--resume`.

The destination lock is held across the entire adaptive session. By default a checkpoint is saved after every logical update for minimal lost work; increasing the interval reduces write overhead at the cost of replaying uncommitted updates after an interruption. The initial verified plan may reference an existing resume file; pass the matching `--resume`. A different destination checkpoint is allowed, leaving the original file intact.

Python API:

```python
from tensorbudget import adaptive_run

report = adaptive_run(verified, checkpoint="state.npz", artifact="final-weights.npz",
                      checkpoint_every=1, max_attempts=4, max_seconds=120)
```

Only built-in CPU MLP training supports this policy. Mixed-precision, optimizer/backend migration, GPU execution, checkpoint finalization after a post-training failure and external adapter recovery are not implemented. Monitoring is sampled process RSS, not a hard memory cap. Recovered runs may differ in floating-point rounding order. The automated tests inject a resource-failure status after real committed training updates and compare all final parameters to uninterrupted training; this tests recovery logic, not an actual host OOM incident.
