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
# MAGIC Aggregates use the **train split only**. `03_train_xgboost` fits on the
# MAGIC **valid** split, whose labels never touched these aggregates, so no row sees
# MAGIC its own label in its features. The serving endpoint joins the same features
# MAGIC from the online store.

# COMMAND ----------

# MAGIC %pip install --quiet databricks-feature-engineering
# MAGIC %restart_python

# COMMAND ----------

from pyspark.sql import functions as F
from databricks.feature_engineering import FeatureEngineeringClient

# Configuration: set by the bundle's job parameters, or edit the widgets.
dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "trade_risk")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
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
# MAGIC ## Create or merge the feature tables
# MAGIC First run creates them; later runs **merge** in place, so the online-store
# MAGIC tables published from them (02_online_store) keep syncing. Never drop a
# MAGIC published source table.

# COMMAND ----------

TABLES = [
    (FT_IMPORTER, "importer_id", importer, "Per-importer historical declaration counts and fraud rate."),
    (FT_DECLARANT, "declarant_id", declarant, "Per-declarant historical declaration counts and fraud rate."),
    (FT_HS6, "hs6_code", hs6, "Per-HS6 historical counts, fraud rate, and average item price."),
    (FT_COUNTRY, "country_of_origin", country, "Per-origin-country historical fraud rate."),
]
for name, key, df, desc in TABLES:
    if spark.catalog.tableExists(name):
        fe.write_table(name=name, df=df, mode="merge")
        print(f"merged {name}")
    else:
        fe.create_table(name=name, primary_keys=[key], df=df, description=desc)
        # TRIGGERED publishing to the online store needs Change Data Feed.
        spark.sql(f"ALTER TABLE {name} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
        print(f"created {name} (CDF on)")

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
import math
def _num(x, default):
    # Online serving passes missing values as NaN, offline as None.
    return default if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)
return _num(item_price, 0.0) / max(_num(net_mass, 0.001), 0.001)
$$
""")
print(f"created {ODF_PRICE_PER_KG}")
