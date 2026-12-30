# Workload reference

## Model formats

`numpy_mlp` has integer input_dim, hidden_dim and classes. It is a two-layer dense classifier with tanh activation and softmax cross-entropy. It can initialize deterministic weights or accept a local NPZ file with w1, b1, w2 and b2. Inference should specify previously trained weights when evaluating a real model.

`torch_mlp` uses the same dimensions and optional NPZ weights, with explicit `device: cpu` (default). It supports FP32/FP64 CPU training and inference using PyTorch autograd and the supported optimizers. CUDA is explicitly experimental and requires a physical GPU index and separate GPU budget; see [accelerators](accelerators.md). Install the optional torch extra and replan after runtime dependency changes. See [PyTorch CPU adapter](pytorch.md).

The native `mlx_mlp` model supports FP32 with explicit `device: cpu` or experimental `device: metal`, and a required `budget.mlx_gib` allocator allowance.

For MLP training, `task.optimizer` accepts `{"kind":"sgd"}` (default), `{"kind":"sgd","momentum":0.9}` or `{"kind":"adamw","beta1":0.9,"beta2":0.999,"epsilon":1e-8,"weight_decay":0.01}`. Stateful settings are training-only and contribute to phase-wise memory estimates. All optimizer hyperparameters and logical batch must remain fixed during resume. The [AdamW example](../examples/adamw-train.json) is runnable on NumPy CPU.

A dataset NPZ file contains train_x and val_x with shape (samples, input_dim), plus train_y and val_y containing integer class indices. Both the declared training and validation sample counts must match the stored arrays. Unexpected keys, unsafe object arrays, invalid labels and nonfinite values are rejected. The loader limits archive-expanded storage relative to the declared dimensions.

Relative input paths are resolved against the workload document's directory. Use JSON by default; YAML requires PyYAML. The schema rejects unknown fields and incompatible types.

A `dense_decoder` model has layers, hidden_size, intermediate_size, attention_heads, kv_heads, vocab_size, optional tied_embeddings and optional parameter_count. Architecture estimates assume a typical dense gated feed-forward transformer. They are not exact for MoE, custom attention heads, sliding-window caches or runtime-specific allocation.

Task fields for dense decoders include mode, context_length, batch, dtype, cache_dtype (inference), method, lora_rank and gradient_checkpointing (training). Decoder estimates do not create a runnable plan.

## Plan status

- ESTIMATED: analytical estimate fits the available budget.
- INFEASIBLE: candidate estimate plus headroom exceeds available budget or no valid candidates exist.
- UNCERTAIN: incomplete device data or unsupported analytical architecture/execution path.
- PROBE_PASSED: a supported worker completed a short workload within the observed bound.
- PROBE_FAILED: no tested candidate produced passing evidence.
- RUN_COMPLETED: full supported workload completed within recorded checks.
- RUN_FAILED: worker failed, exceeded a monitored budget or timed out.

The default probe chooses the first passing candidate. [Measured selection policies](selection.md) optionally rank candidates by observed elapsed time or peak RSS while preserving dtype preference. Candidate identifiers are deterministic for identical parameters. A checksum detects accidental plan modifications. Verification is tied to a hardware fingerprint and input file digests. Replan if the hardware configuration changes; reprobe if input artifacts change.

## Python API

```python
from tensorbudget import DeviceProfile, Planner, Workload
from tensorbudget.execution import probe, run

work = Workload.from_file("examples/train.json")
plan = Planner(DeviceProfile.detect()).plan(work)
verified = probe(plan.data)
result = run(verified, "model.npz")
print(result)
```

## Exit codes

0: successful action or analytical estimate with incomplete evidence
1: infeasible or explicitly unsupported inspection
2: invalid request, configuration, stale plan or I/O error
3: failed probe or execution

See [external adapters](adapters.md) for custom trusted Python implementations, [calibration](calibration.md) for optional evidence-based memory prediction and [checkpoints](checkpoints.md) for resume-aware training. The `backends` command describes supported model kinds and whether optional dependencies are detected.

## Security boundary

Model metadata is treated as untrusted data, not executable code. TensorBudget does not download files, execute model repository code or load pickle. Worker subprocesses are not a sandbox for hostile native libraries. The release candidate should not be described as enforcing a strict physical memory cap. On Linux it samples process RSS; on other systems memory metrics may be unavailable and verification can refuse success.
