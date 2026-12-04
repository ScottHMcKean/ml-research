# Databricks notebook source

# MAGIC %md
# MAGIC # Trade Risk Scoring — Feature Engineering
# MAGIC Declares the per-entity aggregated history as **Unity Catalog feature tables**
# MAGIC with the Databricks **Feature Engineering API** (`FeatureEngineeringClient`),
# MAGIC plus one **on-demand** request-time feature as a UC Python UDF.
# MAGIC
# MAGIC | Feature table | Key | Features |
# MAGIC |---------------|-----|----------|
# MAGIC | `importer_features` | `importer_id` | decl_count, fraud_rate |
# MAGIC | `declarant_features` | `declarant_id` | decl_count, fraud_rate |
# MAGIC | `hs6_features` | `hs6_code` | decl_count, fraud_rate, avg_item_price |
# MAGIC | `country_features` | `country_of_origin` | fraud_rate |
# MAGIC
# MAGIC Aggregates use the **train split only** (no leakage). `03_train_xgboost`
# MAGIC joins them with `FeatureLookup`; the serving endpoint then joins the same
# MAGIC features automatically from the online store.

# COMMAND ----------

# MAGIC %pip install --quiet databricks-feature-engineering
# MAGIC %restart_python

# COMMAND ----------

from pyspark.sql import functions as F
from databricks.feature_engineering import FeatureEngineeringClient

CATALOG = "shm_skunkworks_azure_can"
SCHEMA = "trade_risk"
SRC = f"{CATALOG}.{SCHEMA}.declarations"

FT_IMPORTER = f"{CATALOG}.{SCHEMA}.importer_features"
FT_DECLARANT = f"{CATALOG}.{SCHEMA}.declarant_features"
FT_HS6 = f"{CATALOG}.{SCHEMA}.hs6_features"
FT_COUNTRY = f"{CATALOG}.{SCHEMA}.country_features"
ODF_PRICE_PER_KG = f"{CATALOG}.{SCHEMA}.odf_price_per_kg"

fe = FeatureEngineeringClient()
train = spark.table(SRC).where("split = 'train'")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Compute aggregates (train split only)

# COMMAND ----------

importer = train.groupBy("importer_id").agg(
    F.count("*").alias("importer_decl_count"),
    F.avg("fraud").alias("importer_fraud_rate"),
)
declarant = train.groupBy("declarant_id").agg(
    F.count("*").alias("declarant_decl_count"),
    F.avg("fraud").alias("declarant_fraud_rate"),
)
hs6 = train.groupBy("hs6_code").agg(
    F.count("*").alias("hs6_decl_count"),
    F.avg("fraud").alias("hs6_fraud_rate"),
    F.avg("item_price").alias("hs6_avg_item_price"),
)
country = train.groupBy("country_of_origin").agg(
    F.avg("fraud").alias("country_fraud_rate"),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create the feature tables
# MAGIC `fe.create_table` errors if the table exists, so drop first. Only safe
# MAGIC before the tables are published to the online store.

# COMMAND ----------

for t in (FT_IMPORTER, FT_DECLARANT, FT_HS6, FT_COUNTRY):
    spark.sql(f"DROP TABLE IF EXISTS {t}")

fe.create_table(name=FT_IMPORTER, primary_keys=["importer_id"], df=importer,
                description="Per-importer historical declaration counts and fraud rate.")
fe.create_table(name=FT_DECLARANT, primary_keys=["declarant_id"], df=declarant,
                description="Per-declarant historical declaration counts and fraud rate.")
fe.create_table(name=FT_HS6, primary_keys=["hs6_code"], df=hs6,
                description="Per-HS6 historical counts, fraud rate, and average item price.")
fe.create_table(name=FT_COUNTRY, primary_keys=["country_of_origin"], df=country,
                description="Per-origin-country historical fraud rate.")

# Publishing to the online store with TRIGGERED mode (02_online_store) needs
# Change Data Feed on the source tables.
for t in (FT_IMPORTER, FT_DECLARANT, FT_HS6, FT_COUNTRY):
    spark.sql(f"ALTER TABLE {t} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
print("feature tables created (CDF enabled)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## On-demand feature: price per kg
# MAGIC Computed in-request (training and serving) from the raw inputs, so callers
# MAGIC never pre-compute it.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE FUNCTION {ODF_PRICE_PER_KG}(item_price DOUBLE, net_mass DOUBLE)
RETURNS DOUBLE
LANGUAGE PYTHON
COMMENT 'On-demand: declared item price per kg (price-anomaly signal).'
AS $$
return float((item_price or 0.0) / max(net_mass or 0.001, 0.001))
$$
""")
print(f"created {ODF_PRICE_PER_KG}")
