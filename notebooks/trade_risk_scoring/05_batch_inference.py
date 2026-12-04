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

# MAGIC %pip install "psycopg[binary]>=3.1"
# MAGIC %restart_python

# COMMAND ----------

import os
import sys
import time


def _add_src_to_path() -> str:
    candidates = []
    try:
        nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()  # noqa: F821
        candidates.append(os.path.abspath(os.path.join("/Workspace" + nb, "../../../src")))
    except Exception:
        pass
    candidates += ["/Workspace/Repos/ml-research/src", os.path.abspath(os.path.join(os.getcwd(), "../../src"))]
    for c in candidates:
        if os.path.isdir(os.path.join(c, "trade_risk")):
            sys.path.append(c)
            return c
    raise RuntimeError(f"trade_risk package not found in: {candidates}")


_add_src_to_path()

from databricks.sdk import WorkspaceClient

from trade_risk.schema import RAW_COLUMNS, declarations_to_xml

CATALOG = "shm_skunkworks_azure_can"
SCHEMA = "trade_risk"
ENDPOINT_NAME = "trade_risk_scorer"
RUN_SIZE = 30_000
CHUNK = 500  # declarations per manifest call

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

results = []
start = time.time()
for i in range(0, len(declarations), CHUNK):
    manifest = declarations_to_xml(declarations[i : i + CHUNK], manifest_id=f"BATCH{i}")
    resp = w.serving_endpoints.query(name=ENDPOINT_NAME, dataframe_records=[{"xml": manifest}])
    results.extend(resp.predictions)
elapsed = time.time() - start
print(f"scored {len(results):,} declarations in {elapsed:.1f}s "
      f"({len(results) / elapsed:,.0f} declarations/s)")

# COMMAND ----------

import pandas as pd

scored = pd.DataFrame(results)
flagged = scored[scored["flagged"] == 1]
print(f"flagged {len(flagged):,} of {len(scored):,} "
      f"({100 * len(flagged) / len(scored):.1f}%) for inspection")

spark.createDataFrame(scored).write.mode("overwrite").saveAsTable(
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
# MAGIC # preds = booster.predict(xgb.DMatrix(joined[MODEL_FEATURES]))
# MAGIC ```
