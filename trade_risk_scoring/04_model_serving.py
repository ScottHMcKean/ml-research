# Databricks notebook source

# MAGIC %md
# MAGIC # Trade Risk Scoring — Deploy the Serving Endpoint
# MAGIC Deploys the FE-logged champion model to a Model Serving endpoint. Because it
# MAGIC was logged with `fe.log_model(training_set=...)`, the endpoint **automatically**
# MAGIC looks up the online features (from the Lakebase-backed online store) and runs
# MAGIC the on-demand `price_per_kg` UDF in-request. Databricks handles the online-store
# MAGIC auth — no token, no manual connection.
# MAGIC
# MAGIC Callers send only **keys + raw inputs**:
# MAGIC `importer_id, declarant_id, hs6_code, country_of_origin, tax_rate, net_mass, item_price`.

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput
from mlflow.tracking import MlflowClient

# Configuration: set by the bundle's job parameters, or edit the widgets.
dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "trade_risk")
dbutils.widgets.text("endpoint_name", "trade_risk_scorer")
dbutils.widgets.text("workload_size", "Small")
dbutils.widgets.text("scale_to_zero", "true")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
ENDPOINT_NAME = dbutils.widgets.get("endpoint_name")
WORKLOAD_SIZE = dbutils.widgets.get("workload_size")
SCALE_TO_ZERO = dbutils.widgets.get("scale_to_zero").lower() == "true"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.trade_risk_xgboost"

w = WorkspaceClient()
champion = MlflowClient(registry_uri="databricks-uc").get_model_version_by_alias(MODEL_NAME, "champion")
print(f"Serving {MODEL_NAME} v{champion.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create or update the endpoint

# COMMAND ----------

served = ServedEntityInput(
    entity_name=MODEL_NAME,
    entity_version=champion.version,
    workload_size=WORKLOAD_SIZE,
    scale_to_zero_enabled=SCALE_TO_ZERO,
)
config = EndpointCoreConfigInput(name=ENDPOINT_NAME, served_entities=[served])

if ENDPOINT_NAME in [e.name for e in w.serving_endpoints.list()]:
    w.serving_endpoints.update_config_and_wait(name=ENDPOINT_NAME, served_entities=[served])
    print(f"updated endpoint {ENDPOINT_NAME}")
else:
    w.serving_endpoints.create_and_wait(name=ENDPOINT_NAME, config=config)
    print(f"created endpoint {ENDPOINT_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Smoke test
# MAGIC Send a few declarations as keys + raw inputs. The endpoint joins the online
# MAGIC features and computes price_per_kg before scoring.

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

resp = w.serving_endpoints.query(name=ENDPOINT_NAME, dataframe_records=records)
print("predictions:", resp.predictions)
