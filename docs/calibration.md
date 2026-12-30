# Evidence-backed memory calibration

Analytical memory estimates are useful before model execution, but fixed runtime reserves can dominate small workloads. TensorBudget optionally learns an empirical correction from successful full-run observations. The analytical admission estimate and empirical prediction are separate.

## Collect and apply evidence

Save the verified plan and its corresponding full run report for at least six distinct workload shapes per backend, precision, mode, hardware fingerprint and runtime identity. The original uncalibrated planner can produce these reports. Checkpointed and resumed runs, failed probes, failed executions, duplicate observations, incompatible runtime versions and altered report digests are rejected.

```bash
tensorbudget calibrate --evidence verified1.json report1.json --evidence verified2.json report2.json --evidence verified3.json report3.json --evidence verified4.json report4.json --evidence verified5.json report5.json --evidence verified6.json report6.json --out calibration.json
tensorbudget plan --workload examples/train.json --calibration calibration.json --out plan.json
tensorbudget probe --plan plan.json --out verified.json
```

Each group is keyed by estimator version, hardware fingerprint (including CPU model where available), Python/backend/NumPy version, model kind, precision, mode whether weights/data are local or synthetic, and the full stateful optimizer configuration when present. Original plain-SGD snapshots remain compatible; momentum and AdamW use separate groups. Exact shape vectors distinguish model dimensions, samples, microbatch, effective batch and steps. Repeated shapes are conservatively aggregated using the largest observed-to-estimated ratio. A deterministic shape-hash split holds out every third distinct shape; it does not use its error to choose the split. The median fitting ratio predicts observed RSS. The largest fitting ratio times 1.15 supplies an empirical guard, evaluated on the held-out shapes. A guard is eligible only if every held-out observation was covered.

The workload must lie within the per-feature range of the fitted shapes, and the hardware/runtime key must match. The planner reports a median predicted peak and guard, but admission always uses the larger of the original analytical peak and the empirical guard. A calibration snapshot never bypasses a local probe, and does not automatically make a previously infeasible configuration runnable. Snapshot records, derived groups and digest are validated when loaded; replay on another environment falls back to analytical estimates if the key does not match.

Statuses include MATCHED, NO_MATCH, OUT_OF_RANGE, INSUFFICIENT_DATA and HOLDOUT_MISS. A guard is not a statistical confidence interval or a formal memory upper bound. Small synthetic groups are not representative of arbitrary models. Records are unsigned local measurements; integrity checks do not establish authenticity.

## Reproduce the benchmark

```bash
python benchmarks/calibration-smoke.py --backend both --out calibration-smoke-results.json
```

The committed [VPS evidence](../benchmarks/calibration-smoke-results.json) contains six full-run configurations for each CPU backend: four fitted, two held out. It uses real CPU execution, not simulated peak values. The snapshot includes the actual measured and analytical bytes and derived metrics; no model weights or local input paths are included.

## MLX CPU allocator calibration

Actual MLX CPU run reports record both peak process RSS and native MLX allocator high-water memory. A calibration snapshot stores both observed and analytical values for MLX FP32 CPU workloads. Host RSS and allocator ratios are fitted and held out independently, selecting the worst repeated-shape ratio separately for each measurement. Each empirical guard must cover every held-out observation for that measurement. An allocator guard never lowers the original analytical allowance check; it can only tighten it. Both telemetry requirements still apply to every fresh probe and full run.

```bash
python benchmarks/calibration-smoke.py --backend mlx_mlp --out calibration-mlx-results.json
tensorbudget plan --workload examples/mlx-calibrated-train.json --calibration calibration-mlx-results.json --out mlx-calibrated.json
python benchmarks/mlx-calibration-apply.py --calibration calibration-mlx-results.json --out calibration-mlx-application-results.json
```

Calibration remains bounded to matching hardware, runtime, optimizer, precision, mode and fitted shape range. The allocator metric is not additive to process RSS. This is not Metal/CUDA calibration or a physical-memory guarantee. Legacy NumPy/PyTorch CPU snapshots retain their original schema and derived groups.
