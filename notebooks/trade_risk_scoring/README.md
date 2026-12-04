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

Shared column + XML + request-shape definitions live in `src/trade_risk/schema.py`.
The app inlines its own small XML builder to stay self-contained.

## Run order

Authenticate both workspaces first (see `databricks.yml` targets):

```bash
databricks auth login --host https://adb-7405606502924682.2.azuredatabricks.net --profile azure_trade
databricks auth login --host https://fevm-shm-skunkworks-aws.cloud.databricks.com --profile skunkworks_aws
```

1. **Azure pipeline** (creates feature tables, online store, model, endpoint):
   `databricks bundle deploy -t azure_trade --select trade_risk_pipeline --profile azure_trade`
   then `databricks bundle run trade_risk_pipeline -t azure_trade --profile azure_trade`.
   `02_online_store.py` provisions a managed Lakebase instance behind the online
   store — this supersedes the standalone `trade` Lakebase project, which the
   build no longer uses.
2. **AWS app**:
   `databricks bundle deploy -t skunkworks_aws --select trade_risk_app --profile skunkworks_aws`,
   then create the `azure_token` secret and bind it (see
   `resources/trade_risk_scoring_app.yml`).
3. Open the app, generate a manifest, see scores. Run `05_batch_inference.py` for
   the 30,000-declaration bulk path.

## Notes on the public → demo mapping

- `Fraud` (0/1) is the target; `Critical Fraud` (0/1/2) is kept but unused here.
- Entity ids (importer / declarant / HS6 / origin country) key the aggregated
  features — the same signals a real customs-targeting model uses.
- Unseen entities yield null features, which XGBoost handles natively, so the
  endpoint scores any manifest.
