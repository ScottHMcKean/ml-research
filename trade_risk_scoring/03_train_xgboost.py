# Databricks notebook source

# MAGIC %md
# MAGIC # Trade Risk Scoring: train and register a challenger
# MAGIC Builds a training set from the feature tables with `FeatureLookup` (joined by
# MAGIC entity key) plus the on-demand `price_per_kg` `FeatureFunction`, trains an
# MAGIC **XGBoost** classifier on `fraud`, and logs it with `fe.log_model(...)` so the
# MAGIC feature metadata travels with the model. At serving time the endpoint then
# MAGIC joins the online features and runs the on-demand UDF automatically — callers
# MAGIC send only keys + raw request inputs.

# COMMAND ----------

# MAGIC %pip install --quiet -r requirements.txt
# MAGIC %restart_python

# COMMAND ----------

import cloudpickle
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from databricks.feature_engineering import (
    FeatureEngineeringClient,
    FeatureFunction,
    FeatureLookup,
)

import trade_risk.model
from trade_risk.model import TradeRiskModel, to_feature_frame

# Pickle the wrapper by value so the serving container does not need the
# trade_risk package installed.
cloudpickle.register_pickle_by_value(trade_risk.model)

# Configuration: set by the bundle's job parameters, or edit the widgets.
dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "trade_risk")
dbutils.widgets.text("deployment_job_id", "")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
DEPLOYMENT_JOB_ID = dbutils.widgets.get("deployment_job_id")
SRC = f"{CATALOG}.{SCHEMA}.declarations"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.trade_risk_xgboost"
ODF_PRICE_PER_KG = f"{CATALOG}.{SCHEMA}.odf_price_per_kg"
LABEL = "fraud"

mlflow.set_registry_uri("databricks-uc")
fe = FeatureEngineeringClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Spine + feature lookups
# MAGIC The spine carries the entity keys, the raw request inputs and the label.
# MAGIC FeatureLookups join the aggregates; the FeatureFunction derives price_per_kg.
# MAGIC
# MAGIC **No leakage:** the aggregates come from the *train* split only, so the model
# MAGIC is fit on the *valid* split (labels the aggregates never saw), early-stopped on
# MAGIC a hashed 20% of valid, and scored on *test*. Valid also contains entities that
# MAGIC are missing from the aggregates, so the model learns the new-entity case.

# COMMAND ----------

from pyspark.sql import functions as F

KEYS = ["importer_id", "declarant_id", "hs6_code", "country_of_origin"]
base = spark.table(SRC).withColumn(
    "_bucket", F.abs(F.xxhash64("declaration_id")) % 5
)
SPINES = {
    "fit": base.where("split = 'valid' AND _bucket <> 0"),
    "early_stop": base.where("split = 'valid' AND _bucket = 0"),
    "test": base.where("split = 'test'"),
}
SPINE_COLS = KEYS + ["tax_rate", "net_mass", "item_price", LABEL]

feature_lookups = [
    FeatureLookup(table_name=f"{CATALOG}.{SCHEMA}.importer_features", lookup_key="importer_id",
                  feature_names=["importer_decl_count", "importer_fraud_rate"]),
    FeatureLookup(table_name=f"{CATALOG}.{SCHEMA}.declarant_features", lookup_key="declarant_id",
                  feature_names=["declarant_decl_count", "declarant_fraud_rate"]),
    FeatureLookup(table_name=f"{CATALOG}.{SCHEMA}.hs6_features", lookup_key="hs6_code",
                  feature_names=["hs6_decl_count", "hs6_fraud_rate", "hs6_avg_item_price"]),
    FeatureLookup(table_name=f"{CATALOG}.{SCHEMA}.country_features", lookup_key="country_of_origin",
                  feature_names=["country_fraud_rate"]),
    # On-demand: computed in-request from item_price + net_mass.
    FeatureFunction(
        udf_name=ODF_PRICE_PER_KG,
        output_name="price_per_kg",
        input_bindings={"item_price": "item_price", "net_mass": "net_mass"},
    ),
]

def make_training_set(spine):
    # Each split gets its own training set, so no row is re-aligned by position
    # after Spark's joins.
    return fe.create_training_set(
        df=spine.select(*SPINE_COLS),
        feature_lookups=feature_lookups,
        label=LABEL,
        # Keys are lookup-only; every remaining column is a numeric model feature
        # (raw inputs + looked-up aggregates + price_per_kg).
        exclude_columns=KEYS,
    )


training_sets = {name: make_training_set(s) for name, s in SPINES.items()}
frames = {name: ts.load_df().toPandas() for name, ts in training_sets.items()}
feature_cols = sorted(c for c in frames["fit"].columns if c != LABEL)
for name, df in frames.items():
    # Same cast the serving wrapper applies, so training and serving match.
    frames[name] = pd.concat([to_feature_frame(df, feature_cols), df[[LABEL]]], axis=1)
train, valid, test = frames["fit"], frames["early_stop"], frames["test"]
training_set = training_sets["fit"]  # carries the lookup metadata for fe.log_model
print({k: len(v) for k, v in frames.items()})
print("features:", feature_cols)

# COMMAND ----------

pos = (train[LABEL] == 1).sum()
neg = (train[LABEL] == 0).sum()
params = dict(
    n_estimators=400, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=neg / max(pos, 1), eval_metric="aucpr", n_jobs=-1,
    early_stopping_rounds=50,
)

# Link the registered model to its MLflow 3 deployment job before the new version
# exists, so the new version starts the job: evaluation, approval, deployment.
from mlflow.exceptions import RestException
from mlflow.tracking import MlflowClient

client = MlflowClient(registry_uri="databricks-uc")
if DEPLOYMENT_JOB_ID:
    try:
        client.update_registered_model(MODEL_NAME, deployment_job_id=DEPLOYMENT_JOB_ID)
    except RestException:
        client.create_registered_model(MODEL_NAME, deployment_job_id=DEPLOYMENT_JOB_ID)
    print(f"{MODEL_NAME} -> deployment job {DEPLOYMENT_JOB_ID}")

mlflow.set_experiment(f"/Shared/{SCHEMA}_xgboost")  # change if /Shared is not writable
with mlflow.start_run(run_name="trade_risk_xgboost"):
    model = xgb.XGBClassifier(**params)
    model.fit(train[feature_cols], train[LABEL],
              eval_set=[(valid[feature_cols], valid[LABEL])], verbose=False)

    test_prob = model.predict_proba(test[feature_cols])[:, 1]
    metrics = {
        "best_iteration": model.best_iteration,
        "test_auc": roc_auc_score(test[LABEL], test_prob),
        "test_auprc": average_precision_score(test[LABEL], test_prob),
    }
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)
    print(metrics)

    # fe.log_model embeds the FeatureLookup/FeatureFunction metadata so the serving
    # endpoint joins online features and runs the UDF automatically.
    # Wrap the booster so serving (a) casts every feature to float, so an unseen
    # entity's null online features become NaN (XGBoost's native missing value)
    # instead of an `object` column that XGBoost rejects, and (b) returns the
    # fraud probability rather than a 0/1 label.
    fe.log_model(
        model=TradeRiskModel(model, feature_cols),
        artifact_path="trade_risk_xgboost",
        flavor=mlflow.pyfunc,
        training_set=training_set,
        registered_model_name=MODEL_NAME,
        extra_pip_requirements=[f"xgboost=={xgb.__version__}"],
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Mark the new version as the challenger
# MAGIC Each training run produces a challenger. Only the deployment job moves the
# MAGIC `champion` alias, after evaluation and human approval.

# COMMAND ----------

latest = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
client.set_registered_model_alias(MODEL_NAME, "challenger", latest)
for k, v in metrics.items():
    client.set_model_version_tag(MODEL_NAME, str(latest), f"train_{k}", f"{v:.4f}")
print(f"{MODEL_NAME} v{latest} -> challenger {metrics}")
