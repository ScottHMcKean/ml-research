# Databricks notebook source

# MAGIC %md
# MAGIC # Trade Risk Scoring — Batch Manifest Scoring
# MAGIC Demonstrates the **bulk path**: score a full run of up to 30,000 declarations
# MAGIC that arrives as one manifest, outside the per-transaction real-time path.
# MAGIC
# MAGIC Two modes:
# MAGIC 1. **Endpoint mode** — chunk the run into manifests and call the serving
# MAGIC    endpoint. Proves the deployed model handles the batch and measures rate.
# MAGIC 2. **In-cluster mode** (commented) — join features from Delta and score with
# MAGIC    the booster directly for the cheapest high-volume path.

# COMMAND ----------

import time

import pandas as pd
from databricks.sdk import WorkspaceClient

# trade_risk/ sits next to this notebook, so it imports directly.
from trade_risk.schema import (
    RAW_COLUMNS,
    declaration_to_record,
    declarations_to_xml,
    xml_to_declarations,
)

# Configuration: set by the bundle's job parameters, or edit the widgets.
dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "trade_risk")
dbutils.widgets.text("endpoint_name", "trade_risk_scorer")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
ENDPOINT_NAME = dbutils.widgets.get("endpoint_name")
RUN_SIZE = 30_000
CHUNK = 500  # declarations per manifest call
FLAG_THRESHOLD = 0.5

w = WorkspaceClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build a 30,000-declaration run from the test split

# COMMAND ----------

run = (
    spark.table(f"{CATALOG}.{SCHEMA}.declarations")
    .where("split = 'test'")
    .select(*RAW_COLUMNS)
    .limit(RUN_SIZE)
    .toPandas()
)
declarations = run.astype(object).where(run.notna(), None).to_dict("records")
print(f"run size: {len(declarations):,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Endpoint mode — chunk into manifests and score

# COMMAND ----------

# Each chunk travels as an XML manifest; the receiver parses it and sends only
# keys + raw inputs. The endpoint joins online features and returns P(fraud).
scores = []
start = time.time()
for i in range(0, len(declarations), CHUNK):
    chunk = declarations[i : i + CHUNK]
    manifest = declarations_to_xml(chunk, manifest_id=f"BATCH{i}")
    parsed = xml_to_declarations(manifest)
    records = [declaration_to_record(d) for d in parsed]
    resp = w.serving_endpoints.query(name=ENDPOINT_NAME, dataframe_records=records)
    scores.extend(
        {"declaration_id": d["declaration_id"], "p_fraud": float(p)}
        for d, p in zip(parsed, resp.predictions)
    )
elapsed = time.time() - start
print(f"scored {len(scores):,} declarations in {elapsed:.1f}s "
      f"({len(scores) / elapsed:,.0f} declarations/s)")

# COMMAND ----------

scored = pd.DataFrame(scores)
scored["flagged"] = (scored["p_fraud"] >= FLAG_THRESHOLD).astype(int)
n_flag = int(scored["flagged"].sum())
print(f"flagged {n_flag:,} of {len(scored):,} ({100 * n_flag / len(scored):.1f}%) "
      f"at P(fraud) >= {FLAG_THRESHOLD}")

spark.createDataFrame(scored).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
    f"{CATALOG}.{SCHEMA}.batch_scores"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## In-cluster mode (optional, cheapest at very high volume)
# MAGIC Join the aggregate tables from Delta and score with the booster directly —
# MAGIC no per-request network hop. Use when a run is far larger than 30k or must
# MAGIC finish on a fixed budget.
# MAGIC
# MAGIC ```python
# MAGIC # joined = declarations.join(importer, ...).join(hs6, ...)  # as in 03_train
# MAGIC # or: fe.score_batch(model_uri=f"models:/{MODEL}@champion", df=spine)
# MAGIC ```
