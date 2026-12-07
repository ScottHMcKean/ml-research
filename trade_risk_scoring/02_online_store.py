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

# Configuration: set by the bundle's job parameters, or edit the widgets.
dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "trade_risk")
dbutils.widgets.text("online_store", "trade-risk-online")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
ONLINE_STORE = dbutils.widgets.get("online_store")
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
# MAGIC ## Publish, then sync
# MAGIC `TRIGGERED` online tables do not follow the source on their own: each sync is
# MAGIC an explicit pipeline update. The first `publish_table` call creates the online
# MAGIC table and runs the initial sync. On later runs the table already exists, so
# MAGIC this triggers its sync pipeline to pick up the merged aggregates from
# MAGIC `01_feature_aggregation`, and waits for every sync to finish so serving never
# MAGIC reads stale features. Use `CONTINUOUS` instead if features change constantly.

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()


def publish(source: str, online_name: str) -> str:
    """Publish (idempotent) and return the online table's sync pipeline id."""
    try:
        return fe.publish_table(
            online_store=store,
            source_table_name=source,
            online_table_name=online_name,
            publish_mode="TRIGGERED",
        ).pipeline_id
    except Exception as e:  # older clients raise on an existing online table
        if "already exist" not in str(e).lower():
            raise
    return w.database.get_synced_database_table(name=online_name).data_synchronization_status.pipeline_id


def start_sync(pipeline_id: str) -> str:
    """Start a sync update and return its id; join the running one if busy."""
    try:
        return w.pipelines.start_update(pipeline_id=pipeline_id).update_id
    except Exception as e:
        msg = str(e).lower()
        if "already" not in msg and "active update" not in msg:
            raise
        return w.pipelines.get(pipeline_id=pipeline_id).latest_updates[0].update_id


def wait_for(pipeline_id: str, update_id: str, timeout_s: int = 1800) -> str:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        state = w.pipelines.get_update(pipeline_id=pipeline_id, update_id=update_id).update.state
        state = str(getattr(state, "value", state))
        if state in ("COMPLETED", "FAILED", "CANCELED"):
            return state
        time.sleep(20)
    raise TimeoutError(f"sync {update_id} on pipeline {pipeline_id} did not finish in {timeout_s}s")


syncs = {}
for source in FEATURE_TABLES:
    online_name = f"{source}_online"
    pipeline_id = publish(source, online_name)
    syncs[online_name] = (pipeline_id, start_sync(pipeline_id))
    print(f"syncing {source} -> {online_name} (pipeline {pipeline_id})")

for online_name, (pipeline_id, update_id) in syncs.items():
    state = wait_for(pipeline_id, update_id)
    print(f"{online_name}: sync {state}")
    if state != "COMPLETED":
        raise RuntimeError(f"sync for {online_name} ended {state}")
