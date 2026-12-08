# Databricks notebook source

# MAGIC %md
# MAGIC # Trade Risk Scoring: approval gate
# MAGIC Task 2 of the MLOps deployment job. The task name is `Approval_Check`. MLflow
# MAGIC deployment jobs treat a task whose name starts with "approval" as a human gate.
# MAGIC
# MAGIC The task passes only when the model version has the tag
# MAGIC `Approval_Check = Approved`. The first run always stops here.
# MAGIC
# MAGIC **To approve:** open the model version in Catalog Explorer. In the deployment job
# MAGIC panel, click **Approve**. This sets the tag and repairs the run. You need
# MAGIC `APPLY TAG` on the model and `CAN MANAGE RUN` on the job.

# COMMAND ----------

from mlflow.tracking import MlflowClient

from trade_risk.promotion import APPROVAL_TASK, is_approved

dbutils.widgets.text("model_name", "")
dbutils.widgets.text("model_version", "")
MODEL_NAME = dbutils.widgets.get("model_name")
VERSION = dbutils.widgets.get("model_version")
if not MODEL_NAME or not VERSION:
    raise ValueError(
        "model_name and model_version are empty. A new model version sets them. "
        "For a manual run or a repair, pass both as job parameters."
    )

client = MlflowClient(registry_uri="databricks-uc")
mv = client.get_model_version(MODEL_NAME, VERSION)
print(f"v{VERSION} evaluation: {mv.tags.get('eval_result')} ({mv.tags.get('eval_reason')})")

if not is_approved(mv.tags, APPROVAL_TASK):
    raise RuntimeError(
        f"v{VERSION} is not approved. Set tag {APPROVAL_TASK}=Approved "
        "(click Approve on the model version page), then repair this run."
    )
print(f"v{VERSION} approved")
