"""Serving-time model wrapper for the trade-risk XGBoost classifier.

Model Serving joins the online features before calling `predict`, so the frame
that arrives here holds the raw inputs plus the looked-up aggregates. Two things
make it robust in production:

* An entity missing from the feature tables (a new importer or declarant) comes
  back with null features. A null-only column has pandas dtype `object`, which
  XGBoost rejects. Casting every feature to float64 turns nulls into NaN, which
  XGBoost treats as missing and routes down its learned default branch.
* Callers get P(fraud) rather than a 0/1 label, so the threshold is a business
  decision made downstream.
"""

from __future__ import annotations

import mlflow
import pandas as pd


def to_feature_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Select `feature_cols` in order, coercing everything to float64 (missing -> NaN)."""
    return (
        df.reindex(columns=list(feature_cols))
        .apply(pd.to_numeric, errors="coerce")
        .astype("float64")
    )


class TradeRiskModel(mlflow.pyfunc.PythonModel):
    """Float-cast features in a fixed order and return P(fraud)."""

    def __init__(self, booster, feature_cols):
        self.booster = booster
        self.feature_cols = list(feature_cols)

    def predict(self, context, model_input, params=None):
        return self.booster.predict_proba(to_feature_frame(model_input, self.feature_cols))[:, 1]
