"""Minimal unit tests: feature correctness and leakage protections."""
import numpy as np
import pandas as pd
import pytest
from Lab2.config import HORIZON, FEATURES
from Lab2.data.scripts.feature_engineering import build_features, regression_metrics


def make_pair():
    history = pd.DataFrame({"date": pd.date_range("2017-07-18", periods=14),
                            "store_nbr": 1, "family": "GROCERY I",
                            "sales": list(range(1, 15))})
    target = pd.DataFrame({"date": pd.date_range("2017-08-01", periods=HORIZON),
                           "store_nbr": 1, "family": "GROCERY I", "onpromotion": 0})
    return history, target


def test_features_are_complete_and_daily():
    history, target = make_pair()
    X = build_features(target, history, "2017-08-01")
    assert X.shape == (14, len(FEATURES))
    assert X["same_weekday_mean"].nunique() == 7
    assert X["mean_7"].nunique() == 1


def test_target_sales_not_used():
    history, target = make_pair()
    target["sales"] = 999999.0
    first = build_features(target, history, "2017-08-01")
    target["sales"] = -1.0
    second = build_features(target, history, "2017-08-01")
    pd.testing.assert_frame_equal(first, second)


def test_future_history_is_rejected():
    history, target = make_pair()
    history.loc[0, "date"] = pd.Timestamp("2017-08-01")
    with pytest.raises(ValueError, match="Data leakage"):
        build_features(target, history, "2017-08-01")


def test_missing_history_rejected():
    history, target = make_pair()
    with pytest.raises(ValueError, match="14 complete"):
        build_features(target, history.iloc[:-1], "2017-08-01")


def test_date_outside_horizon_rejected():
    history, target = make_pair()
    target.loc[0, "date"] = pd.Timestamp("2017-08-15")
    with pytest.raises(ValueError, match="outside"):
        build_features(target, history, "2017-08-01")


def test_metrics():
    score = regression_metrics([0, 4], [0, 2])
    assert score["rmse"] == pytest.approx(np.sqrt(2))
    assert score["mae"] == pytest.approx(1)
