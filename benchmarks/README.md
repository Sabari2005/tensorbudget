# TensorBudgetBench — smoke suite

Run `python benchmarks/smoke.py` after installing the CPU extra. The suite measures three microbatch configurations, each repeated three times, with a fixed synthetic dataset, seed, effective batch, optimizer and training update count. Results record estimated memory, observed process peak RSS, elapsed worker time, validation metrics and sample/update accounting.

This initial benchmark tracks the CPU backend's behavior. It is not equivalent to MLPerf, does not establish performance against other training frameworks and does not measure real LLMs or GPU inference.

Run the stateful optimizer checkpoint equivalence benchmark with:

```bash
python benchmarks/optimizer-smoke.py --out optimizer-smoke-results.json
```

It resumes five committed FP64 updates through step twelve after a physical microbatch change from 1 to 16, and compares every final parameter with an uninterrupted run. Momentum SGD and AdamW are evaluated independently on NumPy and PyTorch CPU.

Run the external adapter example with `python benchmarks/adapter-smoke.py --out adapter-smoke-results.json`. It verifies candidate selection and loss improvement on CPU, with independent process RSS observations.

Compare actual short-probe selection policies with `python benchmarks/selection-smoke.py --out selection-smoke-results.json`. The output includes all passing measurements and the selected candidate's completed full run, not a universal speed ranking.

Portable checkpoint migration benchmarks: `python benchmarks/migration-smoke.py --backend torch_mlp --out migration-torch-results.json` or `--backend mlx_mlp --out migration-mlx-results.json`. Both directions preserve optimizer state and compare resumed training to an uninterrupted target runtime.

Run `python benchmarks/distributed-smoke.py --out distributed-smoke-results.json` in the Linux PyTorch environment (at least two effective CPU cores) to compare two-rank checkpoint continuation and single-process continuation against uninterrupted single-process training. Reports include per-rank and aggregate memory evidence.

MLX CPU dual RSS/allocator calibration: `python benchmarks/calibration-smoke.py --backend mlx_mlp --out calibration-mlx-results.json`. Records contain six real full-run shapes with independently evaluated held-out metrics. Run `python benchmarks/mlx-calibration-apply.py --calibration calibration-mlx-results.json --out calibration-mlx-application-results.json` to test an additional fitted-range shape on the same hardware and runtime after both held-out guards validate.
