"""The serving wrapper must score rows whose online features are missing."""

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from trade_risk.model import TradeRiskModel, to_feature_frame

FEATURES = ["a_rate", "b_count", "net_mass"]


@pytest.fixture(scope="module")
def booster():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((200, 3)), columns=FEATURES)
    X.loc[::7, "a_rate"] = np.nan  # train with some missing values
    y = (X["b_count"] > 0.5).astype(int)
    return xgb.XGBClassifier(n_estimators=10, max_depth=2).fit(X, y)


def test_null_only_column_becomes_float_nan():
    df = pd.DataFrame({"a_rate": [None, None], "b_count": [1, 2], "net_mass": ["3.5", "4"]})
    assert df["a_rate"].dtype == object  # the dtype that broke model v4
    out = to_feature_frame(df, FEATURES)
    assert all(out.dtypes == "float64")
    assert out["a_rate"].isna().all()
    assert out["net_mass"].tolist() == [3.5, 4.0]


def test_columns_are_reordered_and_extras_dropped():
    df = pd.DataFrame({"net_mass": [1.0], "extra": ["x"], "b_count": [2.0], "a_rate": [0.1]})
    assert list(to_feature_frame(df, FEATURES).columns) == FEATURES


def test_missing_column_is_filled_with_nan():
    out = to_feature_frame(pd.DataFrame({"b_count": [1.0]}), FEATURES)
    assert out["a_rate"].isna().all() and out["net_mass"].isna().all()


def test_predict_returns_probabilities_for_unseen_entities(booster):
    model = TradeRiskModel(booster, FEATURES)
    df = pd.DataFrame({"a_rate": [None, 0.2], "b_count": [0.9, 0.1], "net_mass": [None, 5]})
    p = model.predict(None, df)
    assert p.shape == (2,)
    assert ((p >= 0) & (p <= 1)).all()
    assert p[0] > p[1]  # b_count drives the synthetic label
