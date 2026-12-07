# Trade risk scoring: real-time fraud scoring with Feature Engineering and Model Serving

A reference build that scores import declarations for fraud risk in real time on
Databricks. A client sends a few entity keys and raw values per declaration. Model
Serving looks up each entity's history in a Lakebase-backed online feature store,
computes an on-demand feature, and returns P(fraud) from an XGBoost model.

- **Measured:** P95 147 ms at 11 TPS (about 1M scores a day) and at 20 TPS, zero
  errors, on a Small CPU endpoint, with 20% of requests using brand-new entities.
  Latency is client-measured from a laptop near the endpoint's region, so it
  includes the network round trip.
- **Model:** test AUC 0.743, AUPRC 0.460 against a 21.6% fraud base rate.
- **Slides:** run `python3 deck/build_standalone.py` to write two standalone files you
  can email or open offline: `deck/dist/trade_risk_technical.html` (how it works, for
  engineers) and `deck/dist/trade_risk_summary.html` (summary and results).

The data is the public, synthetic **Customs Import Declaration Dataset**
([GitHub](https://github.com/Seondong/Customs-Declaration-Datasets), MIT, generated
with CTGAN). It holds no real entities. Each row is one declaration line, the same
shape as a manifest line item. Replace it with your own declarations to adapt the
build.

## Architecture

```
 client (laptop load tester, app, or any HTTPS caller)
   │  XML manifest ──parse──▶ keys + raw inputs per declaration
   ▼
 Model Serving endpoint  trade_risk_scorer      (one Databricks workspace)
   │ 1. look up 8 aggregates by key ───────────▶ Online feature store (Lakebase)
   │ 2. price_per_kg = UC Python UDF(item_price, net_mass)       ▲ sync pipelines
   │ 3. float-cast features, XGBoost predict_proba               │ (TRIGGERED)
   ▼                                                             │
 P(fraud) per declaration           UC feature tables (Delta, CDF on) ◀─ train split
```

**Request** (`dataframe_records`): `importer_id`, `declarant_id`, `hs6_code`,
`country_of_origin` (lookup keys) and `tax_rate`, `net_mass`, `item_price` (raw
inputs). **Response:** `{"predictions": [p_fraud, ...]}`, one probability per
declaration. Pick the flag threshold downstream; the model is class-weighted, so
0.5 flags a high share of declarations.

**Features.** Four UC feature tables hold per-entity history: counts and fraud rates
per importer and declarant, counts, fraud rate and average price per HS6 code, and
fraud rate per origin country. They are published to the online store and joined by
key at request time. `price_per_kg` is computed per request by a UC Python UDF, so
the same code runs in training and serving.

**Auth.** The model is logged with `fe.log_model(training_set=...)`, so the lookup
metadata travels with it and Model Serving performs the joins itself. No credential
is stored in the model. The endpoint's service principal needs `SELECT` on the
online tables. Callers authenticate to the endpoint like any Databricks REST call;
the load tester uses your CLI profile (OAuth).

**New entities.** A key missing from the feature tables comes back as null. The
serving wrapper (`trade_risk/model.py`) casts every feature to float, so nulls become
NaN, which XGBoost routes down its learned missing-value branch. Callers always get a
probability.

**No label leakage.** Aggregates are built from the *train* split only. The model is
fit on the *valid* split (labels the aggregates never saw), early-stopped on a hashed
20% of it, and scored on *test*. The valid split also holds entities missing from the
aggregates, so the model learns the new-entity case.

## Files

| Path | What it does |
|------|--------------|
| `00_data_prep.py` | Downloads the dataset and writes `<catalog>.<schema>.declarations` with its train/valid/test split |
| `01_feature_aggregation.py` | Creates the four feature tables (merged on re-runs) and the `odf_price_per_kg` UDF |
| `02_online_store.py` | Creates the online store, publishes the tables, triggers and waits for each sync |
| `03_train_xgboost.py` | Builds one training set per split, trains XGBoost, logs it with `fe.log_model`, sets the `champion` alias |
| `04_model_serving.py` | Creates or updates the endpoint to serve the `champion` version |
| `05_batch_inference.py` | Scores the test split through the endpoint in 500-declaration manifests into `batch_scores` |
| `trade_risk/` | Shared request shape, XML helpers, and the serving wrapper |
| `loadtest/` | Open-loop load tester that runs on your machine against the endpoint |
| `app/` | Optional FastAPI client app for a second workspace |
| `tests/` | Unit tests, plus optional live endpoint tests |
| `deck/` | Slide sources (`index.html`, `technical.html`) and single-file builds in `deck/dist/` (`python3 deck/build_standalone.py`); open in Chrome, Cmd/Ctrl+P for a PDF |
| `databricks.yml` | Bundle: the pipeline job (`scoring`) and the optional app (`client_app`) |

## Prerequisites

- A Databricks workspace with Unity Catalog, serverless jobs, Model Serving and
  Lakebase online feature stores enabled.
- An existing catalog where you have `USE CATALOG` and `CREATE SCHEMA`.
- Databricks CLI authenticated with a profile:
  `databricks auth login --host https://<workspace-host> --profile <profile>`.
- For local tests and the load tester: Python 3.10+ and [uv](https://docs.astral.sh/uv/)
  (or pip).

## Deploy and run

```bash
cd notebooks/trade_risk_scoring
databricks bundle deploy -t scoring --profile <profile> --var catalog=<catalog>
databricks bundle run trade_risk_pipeline -t scoring --profile <profile> --var catalog=<catalog>
```

The job runs all six notebooks on serverless compute. Online store provisioning is
most of a first run; later runs reuse the store. Bundle variables, all optional
except `catalog`:

| Variable | Default | Notes |
|----------|---------|-------|
| `catalog` | `main` | Must already exist |
| `schema` | `trade_risk` | Created if missing |
| `endpoint_name` | `trade_risk_scorer` | |
| `online_store` | `trade-risk-online` | Capacity `CU_1`; raise in `02` for more QPS |
| `workload_size` | `Small` | Small serves 4 concurrent requests, about 25 TPS at 140 ms |
| `scale_to_zero` | `true` | Set `false` in production: capacity is not guaranteed and a cold start took about 60 s |

Re-running is safe: feature tables are merged in place, online tables are re-synced,
a new model version becomes `champion`, and the endpoint is updated to it.

## Test

```bash
cd notebooks/trade_risk_scoring
uv run --no-project --with-requirements requirements-dev.txt pytest          # unit tests
TRADE_RISK_PROFILE=<profile> uv run --no-project --with-requirements requirements-dev.txt pytest -m live
```

The unit tests cover the request shape (and that the app and package copies agree),
XML round-trips, the serving wrapper's handling of nulls and column order, the app's
flagging, and the load tester. The live tests call the deployed endpoint with unseen
entities and a missing input.

## Load test

See `loadtest/README.md`. For example:

```bash
cd notebooks/trade_risk_scoring/loadtest
uv run loadtest.py --profile <profile> --catalog <catalog> --unseen-frac 0.2 --steps 1,5,11,20 --duration 30
```

Warm the endpoint first if scale-to-zero is on; the tester's `--warmup` does this.

## Optional client app

`app/` is a FastAPI app for a second workspace that calls the endpoint over HTTPS,
for example when the caller lives in another cloud. Set `AZURE_HOST` in
`app/app.yaml`, store a token with `CAN_QUERY` on the endpoint as secret
`trade_risk/azure_token` on the client workspace, then
`databricks bundle deploy -t client_app --profile <client-profile>`. Cross-cloud
calls need network egress from the client workspace to the scoring workspace; the
laptop load tester is the simpler path when that is blocked.

## Adapting to your data

1. Point `00_data_prep.py` at your declarations with the same columns (see
   `trade_risk/schema.py`), or map yours to them.
2. Keep a time-based split: build aggregates from older data, train on newer.
3. Change the feature tables in `01` and the `FeatureLookup`s in `03` together, then
   re-run the job.

## Production notes

- Set `scale_to_zero=false` and size the endpoint from a load test at your peak TPS.
- Use `CONTINUOUS` publishing in `02` if feature freshness matters more than cost.
- Add a latency alert on the endpoint and monitor the inference table for drift.
- Choose the flag threshold from the precision you need, not 0.5.
