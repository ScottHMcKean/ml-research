# Trade Risk Scoring — cross-cloud real-time scoring demo

A reference build that scores import declarations in real time across two
Databricks workspaces, using the Databricks **Feature Engineering** client and a
Lakebase-backed **online feature store**.

- An **app on AWS** generates a synthetic shipment **manifest** (XML), parses it,
  and POSTs the declarations.
- A **tree model on Azure** scores each declaration. The serving endpoint
  **automatically joins** the aggregated historical features from the online
  store and runs an on-demand UDF, then returns a fraud-risk probability.

The data is the public, synthetic **Customs Import Declaration Dataset**
([GitHub](https://github.com/Seondong/Customs-Declaration-Datasets), MIT, CTGAN).
It is anonymized — no real entities, no company names. Each row is one
declaration line, the same shape as a manifest line item.

## Architecture

```
  AWS workspace                          Azure workspace
  ┌─────────────────────┐   records     ┌─────────────────────────────────┐
  │ trade-risk-manifest  │ ───────────▶ │ Model Serving: trade_risk_scorer  │
  │ (Databricks App)     │ /invocations │  FE auto-joins online features +  │
  │ gen XML → parse →    │ ◀─────────── │  price_per_kg UDF → xgboost score │
  │ keys + raw inputs    │   scores      └─────────────────┬───────────────┘
  └─────────────────────┘                                 │ online lookup (auto-auth)
                                                   ┌───────▼─────────────┐
                                                   │ Online Feature Store │
                                                   │ (Lakebase, managed)  │
                                                   └─────────────────────┘
```

**Feature auth:** the endpoint reaches the online store through Databricks'
managed feature-serving path — no token, no hand-rolled connection. The model is
logged with `fe.log_model(training_set=...)`, so the lookup metadata travels with
it. The **only** credential in the system is the Azure bearer token the AWS app
uses to call the remote endpoint (an app secret), because that call crosses
clouds.

The app sends **keys + raw inputs** (`importer_id, declarant_id, hs6_code,
country_of_origin, tax_rate, net_mass, item_price`); the endpoint joins the
aggregates and computes `price_per_kg` server-side.

## Files

| File | Stage | Runs on |
|------|-------|---------|
| `00_data_prep.py` | Download dataset → `shm_skunkworks_azure_can.trade_risk.declarations` | Azure |
| `01_feature_aggregation.py` | Declare per-entity feature tables + on-demand UDF (FE client) | Azure |
| `02_online_store.py` | Create online store + publish feature tables (Lakebase-backed) | Azure |
| `03_train_xgboost.py` | Training set via FeatureLookup/FeatureFunction; `fe.log_model` to UC | Azure |
| `04_model_serving.py` | Deploy the FE-logged model; endpoint auto-joins features | Azure |
| `05_batch_inference.py` | Bulk-score a 30,000-declaration run | Azure |
| `app/` | Synthetic manifest generator (FastAPI) | AWS |

Shared column, XML and request-shape definitions live in `trade_risk/schema.py`
(next to the notebooks). The app deploys on its own, so `app/manifest.py` holds
the app-side copy of the request shape, and `loadtest/` imports it.

**Training without leakage:** the per-entity aggregates are built from the *train*
split only. The model is fit on the *valid* split, early-stopped on a hashed 20% of
it, and scored on *test*, so no row ever sees its own label in its features.

## Run order

This folder is its own bundle (`databricks.yml`), so each target deploys only its
own resources.

```bash
cd notebooks/trade_risk_scoring
databricks auth login --host https://adb-7405606502924682.2.azuredatabricks.net --profile azure_trade
databricks bundle deploy -t azure_trade
databricks bundle run trade_risk_pipeline -t azure_trade
```

1. **Azure pipeline**: data, feature tables (created, then merged on re-runs),
   online store, training, the serving endpoint, then a 30,000-declaration batch.
2. **Load test from a laptop**: see `loadtest/README.md`. This replaces the AWS app
   when cross-cloud networking is blocked.
3. **Optional AWS app**: create the `trade_risk/azure_token` secret on the AWS
   workspace, then `databricks bundle deploy -t skunkworks_aws`.
4. Open the app, generate a manifest, see scores. Run `05_batch_inference.py` for
   the 30,000-declaration bulk path.

## Notes on the public → demo mapping

- `Fraud` (0/1) is the target; `Critical Fraud` (0/1/2) is kept but unused here.
- Entity ids (importer / declarant / HS6 / origin country) key the aggregated
  features — the same signals a real customs-targeting model uses.
- Unseen entities yield null features, which XGBoost handles natively, so the
  endpoint scores any manifest.
