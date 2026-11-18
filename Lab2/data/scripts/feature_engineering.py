"""Shared feature engineering for Train, Validation, Test and Demo.

A 14-day forecast always uses sales from the preceding 14 days only.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import r2_score
from Lab2.config import (STORES, FAMILIES, KEYS, HORIZON, TRAIN_WINDOWS,
                         NUMERIC, CATEGORICAL, FEATURES)
from Lab2.paths import PROCESSED


def load_data(split: str) -> pd.DataFrame:
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    path = PROCESSED / f"{split}_small.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run data_preprocessing first")
    data = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "store_nbr", "family", "onpromotion", "sales"}
    if required - set(data.columns):
        raise ValueError("Missing columns: " + str(required-set(data.columns)))
    if data[list(required)].isna().any().any():
        raise ValueError("Missing required values")
    if data.duplicated(["date", *KEYS]).any():
        raise ValueError("Duplicate date/store/family")
    return data.sort_values(["date", *KEYS]).reset_index(drop=True)


def build_features(target: pd.DataFrame, history: pd.DataFrame, forecast_start) -> pd.DataFrame:
    """Build model X; never look at target['sales'] or future history."""
    start = pd.Timestamp(forecast_start)
    target = target.copy().reset_index(drop=True)
    history = history.copy()
    required_target = {"date", *KEYS, "onpromotion"}
    required_history = {"date", *KEYS, "sales"}
    if required_target-set(target) or required_history-set(history):
        raise ValueError("Missing target/history input columns")
    target["date"] = pd.to_datetime(target["date"], errors="raise")
    history["date"] = pd.to_datetime(history["date"], errors="raise")
    if target.empty or history.empty:
        raise ValueError("Empty target or history")
    if history["date"].ge(start).any():
        raise ValueError("Data leakage: history contains future dates")
    if not target["date"].between(start, start+pd.Timedelta(days=HORIZON-1)).all():
        raise ValueError("Target is outside forecast horizon")
    if target.duplicated(["date", *KEYS]).any() or history.duplicated(["date", *KEYS]).any():
        raise ValueError("Duplicate keys")
    past = history.loc[history["date"].between(start-pd.Timedelta(days=14),
                                                start-pd.Timedelta(days=1))].copy()
    required_pairs = target[KEYS].drop_duplicates().set_index(KEYS).index
    days_per_pair = past.groupby(KEYS)["date"].nunique()
    if len(required_pairs.difference(days_per_pair.index)) or (days_per_pair.reindex(required_pairs) != 14).any():
        raise ValueError("Each target store-family must have 14 complete history days")
    past["day_of_week"] = past["date"].dt.dayofweek
    last7 = past.loc[past["date"] >= start-pd.Timedelta(days=7)]
    avg14 = past.groupby(KEYS)["sales"].mean().rename("mean_14").reset_index()
    avg7 = last7.groupby(KEYS)["sales"].mean().rename("mean_7").reset_index()
    weekday = past.groupby([*KEYS, "day_of_week"])["sales"].mean().rename("same_weekday_mean").reset_index()
    latest = (past.sort_values("date").groupby([*KEYS, "day_of_week"])["sales"]
              .last().rename("same_weekday_latest").reset_index())
    X = target[[*KEYS, "date", "onpromotion"]].copy()
    X["day_of_week"] = X["date"].dt.dayofweek
    X["is_weekend"] = (X["day_of_week"] >= 5).astype(int)
    for df, keys in ((avg14, KEYS), (avg7, KEYS),
                     (weekday, [*KEYS, "day_of_week"]),
                     (latest, [*KEYS, "day_of_week"])):
        X = X.merge(df, on=keys, how="left", validate="many_to_one", sort=False)
    X["trend_7"] = 2 * (X["mean_7"] - X["mean_14"])
    if len(X) != len(target) or X[FEATURES].isna().any().any():
        raise ValueError("Incomplete features")
    return X[FEATURES]


def make_preprocessor():
    # Fit only on the training portion, inside each Pipeline.fit.
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # sklearn older than 1.2
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", encoder, CATEGORICAL),
    ], sparse_threshold=0.0)


def create_window(data: pd.DataFrame, start):
    start = pd.Timestamp(start)
    target = data.loc[data["date"].between(start, start+pd.Timedelta(days=HORIZON-1))].copy()
    if len(target) != len(STORES)*len(FAMILIES)*HORIZON:
        raise ValueError(f"Incomplete target window: {start.date()}")
    past = data.loc[data["date"] < start].copy()
    X = build_features(target, past, start)
    return X, target["sales"].to_numpy(dtype=float), target, past


def make_training_data(data: pd.DataFrame, next_forecast_start):
    origin = pd.Timestamp(next_forecast_start)
    starts = [origin-pd.Timedelta(days=(TRAIN_WINDOWS-i)*HORIZON)
              for i in range(TRAIN_WINDOWS)]
    xs, ys = [], []
    for start in starts:
        X, y, _, _ = create_window(data, start)
        xs.append(X)
        ys.append(y)
    return pd.concat(xs, ignore_index=True), np.concatenate(ys)


def baseline_7d(target, history, origin):
    start = pd.Timestamp(origin)
    past7 = history.loc[history["date"].between(start-pd.Timedelta(days=7),
                                                 start-pd.Timedelta(days=1))]
    avg = past7.groupby(KEYS)["sales"].mean().rename("baseline").reset_index()
    merged = target[KEYS].merge(avg, on=KEYS, how="left", validate="many_to_one", sort=False)
    if merged["baseline"].isna().any():
        raise ValueError("Baseline missing history")
    return merged["baseline"].to_numpy(dtype=float)


def regression_metrics(actual, predicted):
    a = np.asarray(actual, dtype=float)
    p = np.maximum(0, np.asarray(predicted, dtype=float))
    if not len(a) or len(a) != len(p) or not np.isfinite(a).all() or not np.isfinite(p).all():
        raise ValueError("Invalid predicted or actual values")
    return {"mae": float(np.abs(a-p).mean()),
            "mse": float(np.square(a-p).mean()),
            "rmse": float(np.sqrt(np.square(a-p).mean())),
            "r2": float(r2_score(a, p))}
