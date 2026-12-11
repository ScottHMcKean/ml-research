# Databricks notebook source

# MAGIC %md
# MAGIC # Trade Risk Scoring: deploy the approved version
# MAGIC Task 3 of the MLOps deployment job. It runs only after evaluation and approval.
# MAGIC
# MAGIC 1. Move the `champion` alias to the approved version. Record the old champion
# MAGIC    on the new version (tag `previous_champion`), for rollback.
# MAGIC 2. Create or update the Model Serving endpoint to serve that version.
# MAGIC 3. Turn on the inference table, so every request and response goes to Unity
# MAGIC    Catalog.
# MAGIC 4. Send a smoke test.
# MAGIC
# MAGIC The model was logged with `fe.log_model(training_set=...)`. Thus the endpoint
# MAGIC looks up the online features and runs the `price_per_kg` function itself.
# MAGIC Callers send only keys and raw inputs. The endpoint's service principal needs
# MAGIC `SELECT` on the online tables.

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    AiGatewayInferenceTableConfig,
    EndpointCoreConfigInput,
    ServedEntityInput,
)
from mlflow.exceptions import RestException
from mlflow.tracking import MlflowClient

# Job-level parameters (required by MLflow deployment jobs).
dbutils.widgets.text("model_name", "")
dbutils.widgets.text("model_version", "")
# Task-level parameters (set in resources/deployment.yml).
dbutils.widgets.text("endpoint_name", "trade_risk_scorer")
dbutils.widgets.text("workload_size", "Small")
dbutils.widgets.text("scale_to_zero", "true")

MODEL_NAME = dbutils.widgets.get("model_name")
VERSION = dbutils.widgets.get("model_version")
if not MODEL_NAME or not VERSION:
    raise ValueError(
        "model_name and model_version are empty. A new model version sets them. "
        "For a manual run or a repair, pass both as job parameters."
    )
ENDPOINT_NAME = dbutils.widgets.get("endpoint_name")
WORKLOAD_SIZE = dbutils.widgets.get("workload_size")
SCALE_TO_ZERO = dbutils.widgets.get("scale_to_zero").lower() == "true"
CATALOG, SCHEMA, _ = MODEL_NAME.split(".")

w = WorkspaceClient()
client = MlflowClient(registry_uri="databricks-uc")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Promote to champion

# COMMAND ----------

try:
    previous = client.get_model_version_by_alias(MODEL_NAME, "champion").version
except RestException:
    previous = None
if previous and previous != VERSION:
    client.set_model_version_tag(MODEL_NAME, VERSION, "previous_champion", str(previous))
client.set_registered_model_alias(MODEL_NAME, "champion", VERSION)
print(f"{MODEL_NAME}: champion v{previous} -> v{VERSION}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create or update the endpoint

# COMMAND ----------

served = ServedEntityInput(
    entity_name=MODEL_NAME,
    entity_version=VERSION,
    workload_size=WORKLOAD_SIZE,
    scale_to_zero_enabled=SCALE_TO_ZERO,
)

if ENDPOINT_NAME in [e.name for e in w.serving_endpoints.list()]:
    w.serving_endpoints.update_config_and_wait(name=ENDPOINT_NAME, served_entities=[served])
    print(f"updated endpoint {ENDPOINT_NAME} to v{VERSION}")
else:
    w.serving_endpoints.create_and_wait(
        name=ENDPOINT_NAME, config=EndpointCoreConfigInput(name=ENDPOINT_NAME, served_entities=[served])
    )
    print(f"created endpoint {ENDPOINT_NAME} with v{VERSION}")

# Inference table: payloads land in <catalog>.<schema>.<endpoint>_payload.
w.serving_endpoints.put_ai_gateway(
    name=ENDPOINT_NAME,
    inference_table_config=AiGatewayInferenceTableConfig(
        catalog_name=CATALOG, schema_name=SCHEMA, table_name_prefix=ENDPOINT_NAME, enabled=True
    ),
)
print(f"inference table on: {CATALOG}.{SCHEMA}.{ENDPOINT_NAME}_payload")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Smoke test

# COMMAND ----------

sample = (
    spark.table(f"{CATALOG}.{SCHEMA}.declarations")
    .where("split = 'test'")
    .select("importer_id", "declarant_id", "hs6_code", "country_of_origin",
            "tax_rate", "net_mass", "item_price")
    .limit(3)
    .toPandas()
)
records = sample.astype(object).where(sample.notna(), None).to_dict("records")
preds = w.serving_endpoints.query(name=ENDPOINT_NAME, dataframe_records=records).predictions
assert len(preds) == 3 and all(0.0 <= p <= 1.0 for p in preds), preds
print("smoke test predictions:", preds)
