# Databricks notebook source

# MAGIC %md
# MAGIC # Trade Risk Scoring: data quality monitoring
# MAGIC Creates the monitors on the first run. Refreshes them on later runs.
# MAGIC
# MAGIC | Table | Profile | Gives |
# MAGIC |-------|---------|-------|
# MAGIC | `batch_scores` | InferenceLog (classification) | Drift, data quality and model performance per model version |
# MAGIC | The 4 feature tables | Snapshot | Data quality and drift of the features |
# MAGIC
# MAGIC Each monitor writes metric tables to this schema and makes a dashboard. To get an
# MAGIC alert on drift, add a SQL alert on the `_drift_metrics` table.

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound, ResourceDoesNotExist
from databricks.sdk.service.catalog import (
    MonitorInferenceLog,
    MonitorInferenceLogProblemType,
    MonitorSnapshot,
)

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "trade_risk")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")

w = WorkspaceClient()
me = w.current_user.me().user_name
ASSETS = f"/Workspace/Users/{me}/trade_risk_monitoring/{SCHEMA}"

MONITORS = {
    f"{CATALOG}.{SCHEMA}.batch_scores": {
        "inference_log": MonitorInferenceLog(
            problem_type=MonitorInferenceLogProblemType.PROBLEM_TYPE_CLASSIFICATION,
            prediction_col="flagged",
            label_col="fraud",
            model_id_col="model_version",
            timestamp_col="scored_at",
            granularities=["1 day"],
        )
    },
    **{f"{CATALOG}.{SCHEMA}.{t}": {"snapshot": MonitorSnapshot()}
       for t in ("importer_features", "declarant_features", "hs6_features", "country_features")},
}

# COMMAND ----------

for table, profile in MONITORS.items():
    try:
        w.quality_monitors.get(table_name=table)
        print(f"monitor exists: {table}")
    except (NotFound, ResourceDoesNotExist):
        w.quality_monitors.create(
            table_name=table, assets_dir=ASSETS, output_schema_name=f"{CATALOG}.{SCHEMA}", **profile
        )
        print(f"monitor created: {table}")
    try:
        refresh = w.quality_monitors.run_refresh(table_name=table)
        print(f"  refresh {refresh.refresh_id} started")
    except Exception as e:  # a new monitor runs its first refresh itself
        print(f"  refresh not started: {str(e)[:120]}")
