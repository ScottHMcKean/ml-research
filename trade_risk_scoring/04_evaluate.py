# Databricks notebook source

# MAGIC %md
# MAGIC # Trade Risk Scoring: evaluate the challenger
# MAGIC Task 1 of the MLOps deployment job. A new model version starts the job.
# MAGIC
# MAGIC 1. Score the challenger and the current champion on the same test split.
# MAGIC 2. Write the metrics to the model version as tags, for the audit trail.
# MAGIC 3. Stop the job if the challenger fails the promotion rules
# MAGIC    (`trade_risk/promotion.py`). Then nobody is asked to approve it.

# COMMAND ----------

# MAGIC %pip install --quiet -r requirements.txt
# MAGIC %restart_python

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient
from mlflow.exceptions import RestException
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score, roc_auc_score

from trade_risk.promotion import decide

# Job-level parameters (required by MLflow deployment jobs).
dbutils.widgets.text("model_name", "")
dbutils.widgets.text("model_version", "")
# Task-level parameters (set in resources/deployment.yml).
dbutils.widgets.text("min_auprc", "0.30")
dbutils.widgets.text("max_regression", "0.01")

MODEL_NAME = dbutils.widgets.get("model_name")
VERSION = dbutils.widgets.get("model_version")
if not MODEL_NAME or not VERSION:
    raise ValueError(
        "model_name and model_version are empty. A new model version sets them. "
        "For a manual run or a repair, pass both as job parameters."
    )
MIN_AUPRC = float(dbutils.widgets.get("min_auprc"))
MAX_REGRESSION = float(dbutils.widgets.get("max_regression"))
CATALOG, SCHEMA, _ = MODEL_NAME.split(".")
LABEL = "fraud"
KEYS_AND_INPUTS = ["importer_id", "declarant_id", "hs6_code", "country_of_origin",
                   "tax_rate", "net_mass", "item_price"]

fe = FeatureEngineeringClient()
client = MlflowClient(registry_uri="databricks-uc")
test = spark.table(f"{CATALOG}.{SCHEMA}.declarations").where("split = 'test'").select(*KEYS_AND_INPUTS, LABEL)

# COMMAND ----------


def evaluate(version: str) -> dict[str, float]:
    scored = fe.score_batch(model_uri=f"models:/{MODEL_NAME}/{version}", df=test).select(LABEL, "prediction").toPandas()
    return {
        "test_auc": float(roc_auc_score(scored[LABEL], scored["prediction"])),
        "test_auprc": float(average_precision_score(scored[LABEL], scored["prediction"])),
    }


challenger = evaluate(VERSION)
try:
    champion_version = client.get_model_version_by_alias(MODEL_NAME, "champion").version
except RestException:
    champion_version = None
champion = evaluate(champion_version) if champion_version and champion_version != VERSION else None

decision = decide(challenger, champion, metric="test_auprc", min_value=MIN_AUPRC, max_regression=MAX_REGRESSION)
print(f"challenger v{VERSION}: {challenger}")
print(f"champion v{champion_version}: {champion}")
print(decision)

for k, v in challenger.items():
    client.set_model_version_tag(MODEL_NAME, VERSION, f"eval_{k}", f"{v:.4f}")
client.set_model_version_tag(MODEL_NAME, VERSION, "eval_compared_to", str(champion_version or "none"))
client.set_model_version_tag(MODEL_NAME, VERSION, "eval_result", "pass" if decision.promote else "fail")
client.set_model_version_tag(MODEL_NAME, VERSION, "eval_reason", decision.reason[:250])

if not decision.promote:
    raise RuntimeError(f"Evaluation failed for v{VERSION}: {decision.reason}")
