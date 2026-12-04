# Local load test (laptop -> Azure Model Serving)

Replaces the AWS app client, which cross-cloud networking blocked. It runs on
your machine and keeps the same wire path: synthetic XML manifest -> parse ->
keys + raw inputs -> `trade_risk_scorer`. The endpoint joins the online features.

```bash
uv run loadtest.py --profile azure_trade --steps 1,5,11,20 --duration 30   # TPS ramp
uv run loadtest.py --profile azure_trade --batch 500 --steps 1 --duration 15  # batch-style
```

- Open-loop: requests fire at the target TPS whatever the response time.
- Auth uses your Databricks CLI profile (OAuth). No token is stored.
- Entity keys come from real test rows whose entities exist in the feature tables.
  `--unseen-frac 0.2` mixes in brand-new entities. Model v4 failed on these
  (null features reached XGBoost as `object` dtype). v5+ wraps the booster in a
  pyfunc that casts features to float (missing values become NaN) and returns P(fraud).
- Raw per-request latencies are written to `loadtest_results.csv`.

## Results, 20261204 (model v6, 20% new entities, Small CPU endpoint, scale-to-zero on, client in Canada)

| Target TPS | Achieved | Errors | P50 ms | P95 ms | P99 ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.0 | 0 | 142 | 149 | 154 |
| 5 | 5.0 | 0 | 138 | 144 | 148 |
| 11 | 11.0 | 0 | 137 | 147 | 455 |
| 20 | 19.9 | 0 | 137 | 147 | 448 |
| 1 x 500/batch | ~528 decl/s | 0 | 159 | 167 | 169 |

Model v6 test metrics: AUC 0.743, AUPRC 0.460 (fraud base rate 21.6%). v5, trained with
label leakage, scored AUC 0.640.

Latency is client-measured and includes the network round trip and the online feature lookup.
The slides are in `../deck/index.html`.
