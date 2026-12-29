# TensorBudgetBench — smoke suite

Run `python benchmarks/smoke.py` after installing the CPU extra. The suite measures three microbatch configurations, each repeated three times, with a fixed synthetic dataset, seed, effective batch, optimizer and training update count. Results record estimated memory, observed process peak RSS, elapsed worker time, validation metrics and sample/update accounting.

This initial benchmark tracks the CPU backend's behavior. It is not equivalent to MLPerf, does not establish performance against other training frameworks and does not measure real LLMs or GPU inference.
