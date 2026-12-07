# ml-research

This repository contains machine learning and MLOps examples for Databricks. It does
not contain time series or generative AI examples:

- Time series: https://github.com/ScottHMcKean/timeseries_research
- Generative AI: https://github.com/ScottHMcKean/genai_notebooks

## Structure

Each folder at the root is one example. A folder contains all the files for its
example: notebooks, code, job definitions (`resources/`), apps, tests and a README.

| Folder | Content |
|--------|---------|
| `anomaly_detection/` | Rare-failure anomaly detection with PCA and an autoencoder |
| `cuopt_diet_optimization/` | NVIDIA cuOpt linear programming on serverless GPU |
| `deepar_forecasting/` | DeepAR forecasting with PyTorch Lightning |
| `distributed_xgboost/` | XGBoost on one node, on Spark and on Ray |
| `endpoint_lakebase/` | Model Serving endpoints that use Lakebase |
| `feature_serving/` | Online tables for feature serving |
| `fraud_detection/` | Classic ML fraud detection, from data to streaming inference |
| `gorda_ridge/` | Ingest, processing, EDA and ML for a geoscience data set |
| `intro_to_agentic_ml/` | Hands-on workshop: ML on Databricks (own bundle) |
| `kedro_iris/` | Kedro project for the Iris data set |
| `knowledge_graphs/` | Knowledge graph example |
| `ml_lineage/` | Lineage from a prediction table back to its model in Unity Catalog |
| `mlflow_local_server/` | Local MLflow server that uses Databricks |
| `payments_realtime_featurestore/` | Real-time feature store, serving and benchmark for payments |
| `ray_on_databricks/` | Ray on Databricks for ML |
| `reinforcement_learning/` | CartPole DQN |
| `serverless_gpu_volumes/` | Load models and data sets from UC Volumes on serverless GPU |
| `serving_orchestrator/` | App that orchestrates Model Serving endpoints |
| `survival_analysis/` | Weibull survival analysis |
| `tensorflow_dataloader/` | TensorFlow data loaders on Databricks |
| `trade_risk_scoring/` | Real-time trade risk scoring with MLOps from training to production (own bundle) |
| `utils/` | Shared system checks |

## Deploy the examples

The root `databricks.yml` is a Declarative Automation Bundle. It includes the
`resources/` folder of each example. Two examples have their own bundle:
`intro_to_agentic_ml/` and `trade_risk_scoring/`. Deploy those from their folder.

```bash
databricks bundle deploy -t dev --profile <profile>
```

## Set up a local environment

This project uses Poetry for dependencies. It is not an installable package.

```bash
poetry install
poetry shell
```

## License

This project uses the MIT License. Refer to the LICENSE file.
