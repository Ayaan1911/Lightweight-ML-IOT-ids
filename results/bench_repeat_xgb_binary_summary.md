# Paired repeat benchmark: binary XGBoost (3 sessions)

## Purpose
Paired repeat of the Docker benchmark for `xgb_binary` (baseline), `xgb_binary_mod` (moderate) and `xgb_binary_agg` (aggressive) in 3 separate fresh-container sessions, to see how stable the size, median-latency and throughput ratios in `results/reduced_vs_original_docker.csv` are. In each session all three models were measured together and each ratio is against the baseline measured in the same session. The existing result files (`benchmark_docker.csv`, `benchmark_native.csv` and others) were not changed.

## Settings
- `docker run --rm --cpus=1 --memory=1g --memory-swap=1g`, image `iot-bench`, one fresh container per model per session, `bench.py` with the same timing loops and thread counts as the earlier benchmarks.
- Same read-only mounts as `run_bench_docker.py` (`models/`, `results/bench_input.npy`); the input is the same `results/bench_input.npy` as every earlier benchmark (first 20,000 test-split feature rows, no labels). Timing only: nothing was scored, no labels were read and no `test_access.log` entry was added.
- Raw rows (one per model per session, with session number and order position): `results/bench_repeat_xgb_binary.csv`.

## Order of the models in each session (randomized)
- Session 1: xgb_binary_mod -> xgb_binary_agg -> xgb_binary
- Session 2: xgb_binary_mod -> xgb_binary_agg -> xgb_binary
- Session 3: xgb_binary -> xgb_binary_agg -> xgb_binary_mod
- Sessions 1 and 2 happened to get the same order (the draw is random), so session and order effects cannot be separated for those two.

## Baseline `xgb_binary` median batch-1 latency
| Session | Median latency (ms) | Throughput (rows/s, batch 1024) |
|---|---|---|
| 1 | 1.011 | 84,130 |
| 2 | 0.982 | 86,633 |
| 3 | 0.975 | 85,757 |
| stored in `benchmark_docker.csv` | 0.542 | 157,083 |

The repeats ran when the machine was about 1.8 times slower than when `benchmark_docker.csv` was written (baseline median latency 0.975-1.011 ms against 0.542 ms; throughput about 85,000 against 157,083 rows/s). The cause was not investigated. The baseline's own spread between the 3 sessions is small (about 4%).

## Ratios against the baseline of the same session

### `xgb_binary_mod`
| Ratio | Session 1 | Session 2 | Session 3 | Median | Range | Repository value |
|---|---|---|---|---|---|---|
| Size ratio | 0.1413 | 0.1413 | 0.1413 | 0.1413 | 0.1413-0.1413 | 0.141 |
| Median-latency ratio | 0.2889 | 0.3634 | 0.3028 | 0.3028 | 0.2889-0.3634 | 0.229 |
| Throughput ratio (batch 1024) | 4.306 | 3.975 | 4.131 | 4.131 | 3.975-4.306 | 4.387 |

### `xgb_binary_agg`
| Ratio | Session 1 | Session 2 | Session 3 | Median | Range | Repository value |
|---|---|---|---|---|---|---|
| Size ratio | 0.0387 | 0.0387 | 0.0387 | 0.0387 | 0.0387-0.0387 | 0.039 |
| Median-latency ratio | 0.1906 | 0.1944 | 0.1705 | 0.1906 | 0.1705-0.1944 | 0.208 |
| Throughput ratio (batch 1024) | 11.066 | 14.228 | 11.504 | 11.504 | 11.066-14.228 | 11.398 |

## Absolute values per session (ms, median batch-1 latency)
| Model | Session 1 | Session 2 | Session 3 | Stored in `benchmark_docker.csv` |
|---|---|---|---|---|
| xgb_binary | 1.011 | 0.982 | 0.975 | 0.542 |
| xgb_binary_mod | 0.292 | 0.357 | 0.295 | 0.124 |
| xgb_binary_agg | 0.193 | 0.191 | 0.166 | 0.113 |

## Reading
- Size ratios are deterministic and identical in all sessions (0.141 and 0.039).
- Latency and throughput ratios differ between sessions and from the repository values: the moderate variant's latency ratio is 0.289-0.363 in the repeats against 0.229 in the repository; its throughput ratio is 3.975-4.306 against 4.387. The aggressive variant's latency ratio is 0.171-0.194 against 0.208, and its throughput ratio 11.066-14.228 against 11.398.
- With 3 sessions on a machine in a different state from the original run, these are indications of the spread, not a replacement for the stored values; they were not used to change any table or text.
