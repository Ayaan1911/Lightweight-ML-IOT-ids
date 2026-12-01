# Table X, binary XGBoost rows (after the ranking correction)

Source: `results/reduced_vs_original_docker.csv` (Docker, `--cpus=1 --memory=1g --memory-swap=1g`), values computed from unrounded numbers. Ratios are reduced variant / unreduced `xgb_binary`. Latency is the median batch-1 latency; throughput is batch-1024 rows per second (`throughput_b1024_per_s`); peak RSS is `peak_rss_mb` of the Docker benchmark. These rows replace the earlier ones (superseded values in `ERRATA.md`).

| Model | Change in macro F1 (test) | Size ratio | Latency ratio | Throughput ratio | Peak RSS (MB) |
|---|---|---|---|---|---|
| xgb_binary_mod | -0.0072 | 0.141 | 0.229 | 4.387 | 155 |
| xgb_binary_agg | -0.0271 | 0.039 | 0.208 | 11.398 | 148 |

## Abstract values (moderate variant, `xgb_binary_mod`: top 20 features by gain, depth 8, 100 trees)
- Size ratio: **0.141**
- Latency ratio: **0.229**
- Throughput ratio: **4.387**
- Change in macro F1: -0.0072 (-0.717 points; unrounded -0.007174668939986195)

Unrounded: size ratio 0.14128517227946788, latency ratio 0.22857266796864903, throughput ratio 4.386580729805958.
