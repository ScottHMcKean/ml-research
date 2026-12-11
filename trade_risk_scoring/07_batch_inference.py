# Databricks notebook source

# MAGIC %md
# MAGIC # Trade Risk Scoring: batch inference with the champion
# MAGIC The batch path for large runs (for example, 30,000 declarations). It does not
# MAGIC call the endpoint. `fe.score_batch` loads `models:/<model>@champion`, joins the
# MAGIC offline features in Spark, and scores in parallel.
# MAGIC
# MAGIC The results go to `batch_scores`, an inference log: one row for each prediction,
# MAGIC with the model version, a timestamp and the label when it is known.
# MAGIC `08_monitoring` monitors this table.

# COMMAND ----------

# MAGIC %pip install --quiet -r requirements.txt
# MAGIC %restart_python

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "trade_risk")
dbutils.widgets.text("flag_threshold", "0.5")
dbutils.widgets.text("run_size", "30000")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
FLAG_THRESHOLD = float(dbutils.widgets.get("flag_threshold"))
RUN_SIZE = int(dbutils.widgets.get("run_size"))
MODEL_NAME = f"{CATALOG}.{SCHEMA}.trade_risk_xgboost"
SCORES = f"{CATALOG}.{SCHEMA}.batch_scores"

fe = FeatureEngineeringClient()
champion = MlflowClient(registry_uri="databricks-uc").get_model_version_by_alias(MODEL_NAME, "champion")
print(f"scoring with {MODEL_NAME} v{champion.version} (champion)")

# COMMAND ----------

# A run of declarations. Here: the test split, which also has labels.
run = (
    spark.table(f"{CATALOG}.{SCHEMA}.declarations")
    .where("split = 'test'")
    .select("declaration_id", "importer_id", "declarant_id", "hs6_code", "country_of_origin",
            "tax_rate", "net_mass", "item_price", "fraud")
    .limit(RUN_SIZE)
)
scored = fe.score_batch(model_uri=f"models:/{MODEL_NAME}@champion", df=run)

batch = scored.select(
    F.col("declaration_id").cast("string"),
    F.col("prediction").alias("p_fraud"),
    (F.col("prediction") >= FLAG_THRESHOLD).cast("int").alias("flagged"),
    F.col("fraud").cast("int"),
    F.lit(str(champion.version)).alias("model_version"),
    F.current_timestamp().alias("scored_at"),
)
batch.write.mode("append").option("mergeSchema", "true").saveAsTable(SCORES)

summary = spark.table(SCORES).where(F.col("model_version") == str(champion.version)).agg(
    F.count("*").alias("rows"), F.avg("flagged").alias("flag_rate"), F.avg("p_fraud").alias("mean_p")
).first()
print(f"{SCORES}: {summary.rows:,} rows for v{champion.version}, flag rate {summary.flag_rate:.3f} "
      f"at P(fraud) >= {FLAG_THRESHOLD}")
