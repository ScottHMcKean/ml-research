# Databricks notebook source

# MAGIC %md
# MAGIC # Trade Risk Scoring — Data Preparation
# MAGIC Downloads the public, synthetic **Customs Import Declaration Dataset**
# MAGIC (MIT license) and lands it in Unity Catalog as `<catalog>.trade_risk.declarations`.
# MAGIC
# MAGIC Each row is one import declaration line — the same shape as a manifest line
# MAGIC item. The dataset is anonymized and synthetic (CTGAN); it contains no real
# MAGIC entities and no company names.
# MAGIC
# MAGIC Pipeline: **data → aggregation → lakebase → training → serving → inference**.
# MAGIC
# MAGIC Source: https://github.com/Seondong/Customs-Declaration-Datasets

# COMMAND ----------

import pandas as pd

from trade_risk.schema import RAW_COLUMNS

CATALOG = "shm_skunkworks_azure_can"
SCHEMA = "trade_risk"
TABLE = f"{CATALOG}.{SCHEMA}.declarations"

# The `en` branch ships train/valid/test splits as raw CSVs.
BASE = "https://raw.githubusercontent.com/Seondong/Customs-Declaration-Datasets/en/data"
SPLITS = {
    "train": f"{BASE}/df_syn_train_eng.csv",
    "valid": f"{BASE}/df_syn_valid_eng.csv",
    "test": f"{BASE}/df_syn_test_eng.csv",
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ensure the schema exists
# MAGIC Uses the workspace catalog `shm_skunkworks_azure_can` (creating a new
# MAGIC top-level catalog needs Default Storage via the UI on this metastore). The
# MAGIC `trade_risk` schema is created ahead of time; this is a no-op if present.

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Download and normalize
# MAGIC Snake-case the headers to match `trade_risk.schema.RAW_COLUMNS`, keep a
# MAGIC `split` column so training uses the dataset's own temporal split.

# COMMAND ----------


def _normalize(df: pd.DataFrame, split: str) -> pd.DataFrame:
    df = df.rename(columns=lambda c: c.strip().lower().replace(" ", "_"))
    # The upstream file spells it "Crifical fraud"; normalize to critical_fraud.
    df = df.rename(columns={"crifical_fraud": "critical_fraud"})
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"upstream CSV is missing expected columns: {sorted(missing)}")
    df["split"] = split
    return df


frames = [_normalize(pd.read_csv(url), split) for split, url in SPLITS.items()]
pdf = pd.concat(frames, ignore_index=True)
print(f"Loaded {len(pdf):,} declarations across {pdf['split'].nunique()} splits")
print(sorted(pdf.columns))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write to Unity Catalog

# COMMAND ----------

sdf = spark.createDataFrame(pdf)
sdf.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(TABLE)

display(spark.sql(f"SELECT split, count(*) n, avg(fraud) fraud_rate FROM {TABLE} GROUP BY split"))
