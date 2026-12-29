# Measured candidate selection

By default TensorBudget probes estimated candidates in preference order, stopping at the first one that passes. If you have enough time and want empirical evidence instead of the default larger-microbatch preference, select an objective:

```bash
tensorbudget probe --plan plan.json --selection lowest-rss --max-candidates 8 --max-seconds 60 --out verified.json
tensorbudget probe --plan plan.json --selection fastest --max-candidates 8 --max-seconds 60 --out speed-verified.json
```

- `first-fit` is the default, with the original stop-on-first-pass behavior.
- `lowest-rss` selects the smallest measured peak process RSS among passing candidates, breaking ties by shorter observed worker elapsed time and then larger microbatch.
- `fastest` selects the shortest observed worker elapsed time among passing candidates, breaking ties by smaller peak RSS and then larger microbatch.

Search remains bounded by the total probe deadline and the maximum number of attempted candidates. Candidates outside the analytical admission budget are not executed. Respecting the workload's declared dtype order, TensorBudget compares candidates only within the first precision that produces a passing probe. An explicitly permitted lower-priority dtype can be tested if all attempted candidates at the preferred dtype fail and search resources remain. Once a precision passes, search does not trade that precision away for speed or memory.

The selected candidate and all observed attempts remain in the verified plan. Full execution uses the chosen candidate, with current hardware and artifact validation still required. Checkpoint-resume probes compare candidates from the same committed state without modifying that state.

The objectives operate on short real CPU probes, not projected full-run performance. RSS sampling and worker elapsed time include runtime-specific overhead and can vary between runs; a single short probe cannot establish a statistically robust speed ranking. No universal speed or memory improvement is asserted. For reproducible performance comparisons, repeat probes and full runs under comparable hardware load.

The Python API accepts `probe(plan, max_candidates=8, max_seconds=60, selection="lowest-rss")`.

Run the [selection benchmark](../benchmarks/selection-smoke.py) and inspect [recorded CPU evidence](../benchmarks/selection-smoke-results.json).
