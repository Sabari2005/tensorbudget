# Local release validation

Release candidate: 0.1.0

Validation environment: Linux x86-64, Python 3.12.16, NumPy 2.3.5. CPU-only; no GPU runtime validation.

## Checks

- 31 unit and integration tests passed.
- Wheel built locally without build isolation or dependency downloads.
- Core wheel installed offline into a clean virtual environment without NumPy.
- Installed CPU wheel completed plan, probe and full training.
- Training output artifact was written as an NPZ file.
- Three microbatch settings, three repetitions each, completed the smoke suite.

## Installed-wheel example

- Committed updates: 120
- Training samples processed: 3840
- Validation accuracy before: 0.238281
- Validation accuracy after: 0.843750
- Validation loss before: 1.477423
- Validation loss after: 0.486469
- Observed peak process RSS: 26.44 MiB

## Smoke benchmark

| Microbatch | Median elapsed (s) | Median peak RSS (MiB) | Median accuracy |
|---:|---:|---:|---:|
| 1 | 0.1523 | 26.46 | 0.8438 |
| 8 | 0.0354 | 26.47 | 0.8438 |
| 32 | 0.0214 | 26.47 | 0.8438 |

These results concern a small synthetic classification workload, not real large-model or GPU performance. The estimator is deliberately conservative and is not yet calibrated to hardware. macOS and Windows CI configurations have been prepared but not executed here.
