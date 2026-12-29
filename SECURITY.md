# Security

Do not submit secrets, private datasets or proprietary model weights in public issue reports. When the repository is published, use its private security reporting mechanism if available; otherwise contact the maintainer privately before disclosure.

TensorBudget accepts local JSON, optional YAML, safetensors metadata and NPZ artifacts with pickle disabled. Native dependencies and user code must be trusted. Process monitoring is a reliability mechanism, not a security sandbox. SHA-256 plan digests detect accidental modification and do not authenticate external plans.
