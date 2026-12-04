# Databricks notebook source

# MAGIC %md
# MAGIC # Trade Risk Scoring — Publish Features to the Online Store
# MAGIC Publishes the feature tables to a **Lakebase-backed Online Feature Store** for
# MAGIC low-latency point lookups at serving time. This is the current Feature
# MAGIC Engineering path — `fe.create_online_store` + `fe.publish_table` — which
# MAGIC replaces the legacy `OnlineTableSpec`/online tables and any hand-rolled
# MAGIC psycopg connection. Databricks manages the Lakebase instance behind the store
# MAGIC and handles serving-time auth automatically.

# COMMAND ----------

# MAGIC %pip install --quiet databricks-feature-engineering
# MAGIC %restart_python

# COMMAND ----------

import time

from databricks.feature_engineering import FeatureEngineeringClient

CATALOG = "shm_skunkworks_azure_can"
SCHEMA = "trade_risk"
ONLINE_STORE = "trade-risk-online"
CAPACITY = "CU_1"  # smallest; raise for higher QPS

FEATURE_TABLES = [
    f"{CATALOG}.{SCHEMA}.importer_features",
    f"{CATALOG}.{SCHEMA}.declarant_features",
    f"{CATALOG}.{SCHEMA}.hs6_features",
    f"{CATALOG}.{SCHEMA}.country_features",
]

fe = FeatureEngineeringClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create (or reuse) the online store
# MAGIC Provisioning the backing Lakebase can take several minutes; wait for AVAILABLE.

# COMMAND ----------

store = fe.get_online_store(name=ONLINE_STORE)
if store is None:
    store = fe.create_online_store(name=ONLINE_STORE, capacity=CAPACITY)
    print(f"Creating online store {ONLINE_STORE} ({CAPACITY}) — provisioning Lakebase...")
else:
    print(f"Reusing online store {ONLINE_STORE}")

deadline = time.time() + 1800
while True:
    store = fe.get_online_store(name=ONLINE_STORE)
    state = getattr(getattr(store, "state", None), "value", getattr(store, "state", None))
    print(f"  state: {state}")
    if str(state) == "AVAILABLE":
        break
    if time.time() > deadline:
        raise TimeoutError(f"Online store not AVAILABLE after 30 min (state={state})")
    time.sleep(30)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Publish each feature table
# MAGIC TRIGGERED refresh — these aggregates are recomputed on a schedule, not live.

# COMMAND ----------

for source in FEATURE_TABLES:
    online_name = f"{source}_online"
    try:
        fe.publish_table(
            online_store=store,
            source_table_name=source,
            online_table_name=online_name,
            publish_mode="TRIGGERED",
        )
        print(f"published {source} -> {online_name}")
    except Exception as e:  # re-runs: the online table already exists
        if "already exists" not in str(e).lower():
            raise
        print(f"{online_name} already published; skipping")
