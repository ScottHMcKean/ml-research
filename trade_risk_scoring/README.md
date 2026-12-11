# Trade risk scoring: real-time fraud scores with MLOps on Databricks

This example gives a fraud score for each import declaration in real time. It also
shows a full MLOps lifecycle, from a feature pipeline to a monitored production
endpoint.

The design follows
[A Pragmatic MLOps Implementation Plan on Databricks](https://community.databricks.com/t5/technical-blog/a-pragmatic-mlops-implementation-plan-on-databricks/ba-p/163033).
The documentation uses ASD-STE100 Simplified Technical English.

## Results

- **Latency:** P95 147 ms at 11 TPS and at 20 TPS, with zero errors. The endpoint is
  Small CPU. Of the requests, 20% use new entities. A laptop near the endpoint
  region measured these values, so they include the network round trip.
- **Model:** the test AUC is 0.743. The test AUPRC is 0.460. The fraud base rate is 21.6%.
- **Slides:** `deck/technical.html` (how the system works) and `deck/index.html`
  (summary). To make files that open offline, run `python3 deck/build_standalone.py`.

## Data

The data is the public, synthetic
[Customs Import Declaration Dataset](https://github.com/Seondong/Customs-Declaration-Datasets)
(MIT license, made with CTGAN). It contains no real entities. Each row is one
declaration line. To use your data, refer to "Adapt the example to your data".

## How a score is made

```
 client: XML manifest -> parse -> 4 keys + 3 raw values for each declaration
   |
   v
 Model Serving endpoint (serves the model version with the alias "champion")
   1. Get 8 aggregates by key from the online feature store (Lakebase)
   2. Calculate price_per_kg with a Unity Catalog Python function
   3. Change all features to float; XGBoost gives P(fraud)
   |
   v
 response: one P(fraud) for each declaration -> inference table in Unity Catalog
```

- **Request:** `dataframe_records` with `importer_id`, `declarant_id`, `hs6_code`,
  `country_of_origin`, `tax_rate`, `net_mass` and `item_price`.
- **Response:** `{"predictions": [p_fraud, ...]}`. Select the flag threshold in
  your application. The model uses class weights, so a threshold of 0.5 flags
  many declarations.
- **New entities:** the online store gives null for a key that it does not
  contain. The model wrapper (`trade_risk/model.py`) changes null to NaN. XGBoost
  uses NaN as a missing value, so each request gets a score.
- **Authentication:** the model contains the feature lookup data, not credentials.
  The service principal of the endpoint must have `SELECT` on the online tables.

## MLOps lifecycle

| Step | Asset | What it does |
|------|-------|--------------|
| 1. Feature pipeline | `00`, `01`, `02` | Writes the declarations, the 4 feature tables and the function. Syncs the online tables and waits for each sync. |
| 2. Training | `03` | Trains XGBoost. Registers a new version in Unity Catalog with the alias `challenger`. |
| 3. Evaluation | `04` | Scores the challenger and the champion on the same test data. Stops if the challenger fails the rules. |
| 4. Approval | `05` (`Approval_Check`) | Stops until a reviewer approves the version in Catalog Explorer. |
| 5. Deployment | `06` | Moves the alias `champion` to the version. Updates the endpoint. Turns on the inference table. |
| 6. Batch inference | `07` | Scores a run with `models:/...@champion` in Spark. Adds the rows to `batch_scores`. |
| 7. Monitoring | `08` | Data quality monitors: InferenceLog on `batch_scores`, Snapshot on the feature tables. |

Steps 3 to 5 are an MLflow 3 deployment job. A new model version starts this job.
The job keeps an audit trail: metrics, the decision and the approval are tags on the
model version.

**Training is not the same as deployment.** A training run cannot change production.
Only an approved version becomes `champion`.

### Promotion rules

The rules are in `trade_risk/promotion.py`. Unit tests cover them.

- The challenger must have a test AUPRC of at least `min_auprc` (default 0.30).
- The challenger must not be worse than the champion by more than
  `max_regression` (default 0.01).

## Files

| Path | Content |
|------|---------|
| `00_data_prep.py` to `08_monitoring.py` | Notebooks for the lifecycle steps |
| `trade_risk/` | The request shape, XML helpers, the model wrapper and the promotion rules |
| `resources/` | Job definitions: training, deployment and batch with monitoring |
| `databricks.yml` | The bundle with the environments `dev`, `stg` and `prod` |
| `requirements.txt` | Exact versions for the notebooks |
| `requirements-dev.txt` | Exact versions for tests and tools |
| `tests/` | Unit tests, bundle checks and live endpoint tests |
| `loadtest/` | Load tester that runs on your computer |
| `scripts/rollback.py` | Rollback to an earlier model version |
| `app/` | Optional client app, with its own bundle |
| `deck/` | Slides and the standalone build |

CI/CD is in `.github/workflows/trade_risk_scoring.yml` at the repository root.

## Prerequisites

- A Databricks workspace with Unity Catalog, serverless jobs, Model Serving and
  Lakebase online feature stores.
- A catalog that exists. You must have `USE CATALOG` and `CREATE SCHEMA` on it.
- The Databricks CLI with a profile. To make a profile, run
  `databricks auth login --host https://<workspace-host> --profile <profile>`.
- For tests and the load tester: Python 3.10 or later and
  [uv](https://docs.astral.sh/uv/) or pip.

## Environments

| Target | Mode | Identity | Schema | Endpoint |
|--------|------|----------|--------|----------|
| `dev` | development | your user | `trade_risk_dev` | `trade_risk_scorer_dev` |
| `stg` | production | service principal | `trade_risk_stg` | `trade_risk_scorer_stg` |
| `prod` | production | service principal | `trade_risk` | `trade_risk_scorer` |

In `stg` and `prod`, the group in `reviewers_group` can approve deployments. In
`prod`, scale-to-zero is off and the batch schedule is on.

## Deploy to dev

1. Go to the folder: `cd trade_risk_scoring`.
2. Deploy the bundle:
   `databricks bundle deploy -t dev --profile <profile> --var catalog=<catalog>`.
3. Run the training job:
   `databricks bundle run trade_risk_training -t dev --profile <profile> --var catalog=<catalog>`.
4. Wait for the deployment job. The new version starts it.
5. Open the model version in Catalog Explorer. Make sure that the evaluation passed.
6. Click **Approve** in the deployment job panel. The job deploys the version.
7. Optional: run the batch job:
   `databricks bundle run trade_risk_batch -t dev --profile <profile> --var catalog=<catalog>`.

The first run of the online store step takes the most time. Later runs use the
same store.

### Bundle variables

| Variable | Default | Note |
|----------|---------|------|
| `catalog` | `main` | The catalog must exist |
| `schema` | per target | The schema is made if it does not exist |
| `endpoint_name` | per target | |
| `online_store` | per target | Capacity `CU_1`. To get more QPS, change it in `02` |
| `workload_size` | `Small` | Small serves 4 concurrent requests, approximately 25 TPS at 140 ms |
| `scale_to_zero` | `true` (`false` in prod) | A cold start took approximately 60 s |
| `min_auprc` | `0.30` | Promotion rule |
| `max_regression` | `0.01` | Promotion rule |
| `alert_email` | your user | Gets an email when a job fails |
| `service_principal` | none | Application ID. Necessary for `stg` and `prod` |
| `reviewers_group` | none | Necessary for `stg` and `prod` |

## CI/CD

The workflow uses a service principal with OAuth. It does not use personal tokens.

| Event | Action |
|-------|--------|
| Pull request | Runs the unit tests |
| Push to `dev` | Deploys `dev` |
| Push to `main` | Deploys `stg`, runs the training job, then runs the live tests |
| Manual run | Deploys the target that you select (default `prod`) |

For each GitHub environment (`dev`, `stg`, `prod`), set:

- Secrets: `DATABRICKS_HOST`, `DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET`.
- Variables: `TRADE_RISK_CATALOG`, `TRADE_RISK_REVIEWERS_GROUP`.

Add required reviewers to the `prod` environment. Turn on branch protection for `main`.

## Test

1. Go to the folder: `cd trade_risk_scoring`.
2. Run the unit tests:
   `uv run --no-project --with-requirements requirements-dev.txt pytest`.
3. Optional: run the live tests on an endpoint:
   `TRADE_RISK_PROFILE=<profile> TRADE_RISK_ENDPOINT=<endpoint> uv run --no-project --with-requirements requirements-dev.txt pytest -m live`.

The unit tests do these checks:

- The request shape in the app and in the package is the same.
- XML data is the same after a round trip.
- The model wrapper changes null to NaN and puts columns in order.
- The promotion and approval rules work correctly.
- The deployment job agrees with the MLflow contract: the parameters, the
  `Approval_Check` task, no retries and one run at a time.
- Each job sends an alert on failure. All versions are exact.
- The standalone slides contain no external references.

## Load test

Refer to `loadtest/README.md`. Example:

```bash
cd trade_risk_scoring/loadtest
uv run loadtest.py --profile <profile> --catalog <catalog> --unseen-frac 0.2 --steps 1,5,11,20 --duration 30
```

The load tester shows the network round trip first. If scale-to-zero is on, the
warmup prevents a cold start in the results.

## Roll back

A rollback does not need a new training run.

1. Do a dry run:
   `python3 scripts/rollback.py --profile <profile> --model <catalog>.<schema>.trade_risk_xgboost --endpoint <endpoint> --dry-run`.
2. Make sure that the target version is correct.
3. Run the same command without `--dry-run`.

The script moves `champion` to the version in the `previous_champion` tag. To
select a different version, add `--version <n>`.

## Optional client app

`app/` is a FastAPI app for a second workspace. It calls the endpoint over HTTPS.
The app has its own bundle. Refer to `app/databricks.yml`. A cross-cloud call needs
network access from the client workspace to the scoring workspace. If you cannot
get this access, use the load tester.

## Adapt the example to your data

1. Change `00_data_prep.py` to read your declarations. Use the columns in
   `trade_risk/schema.py`.
2. Keep a time split. Make the aggregates from older data. Train on newer data.
3. If you change the feature tables in `01`, change the `FeatureLookup`s in `03`.
4. Run the training job again.

## Production checklist

- Code is in Git. `main` has branch protection.
- The bundle deploys all jobs for each environment.
- Models are in Unity Catalog with the aliases `challenger` and `champion`.
- The deployment job does evaluation and gets human approval before deployment.
- All versions are exact. The model logs its environment to MLflow.
- The endpoint writes an inference table. `batch_scores` keeps batch predictions.
- Data quality monitors are on `batch_scores` and on the feature tables.
- Jobs send email on failure. For drift alerts, add a SQL alert on the
  `_drift_metrics` table.
- `stg` and `prod` use a service principal. Secrets are in secret scopes.
- Reviewers have different permissions in `stg` and `prod`.
- Unit tests run on each pull request. An integration test runs on `stg`.
- A rollback needs one command.

Before production, set `scale_to_zero` to `false`. Size the endpoint with a load
test at your peak TPS. Select the flag threshold from the precision that you need.
If features must be fresh within minutes, use `CONTINUOUS` publish mode in `02`.
