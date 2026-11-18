"""Prepare a small, fixed, time-based subset from EXISTING Lab 2 Train/Test.

Run: python -m Lab2.data.scripts.data_preprocessing
Never modifies the original Train/Test or raw data.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from Lab2.config import STORES, FAMILIES, TRAIN_START, TRAIN_END, TEST_START, HORIZON, KEYS
from Lab2.paths import SOURCE, PROCESSED

COLUMNS = ["date", "store_nbr", "family", "onpromotion", "sales"]


def create_subset(split: str, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    source = SOURCE / f"{split}.csv"
    if not source.is_file():
        raise FileNotFoundError(f"Missing {source}. Keep the original Lab2/data/data_annotation files.")
    parts = []
    for chunk in pd.read_csv(source, usecols=COLUMNS, chunksize=150_000):
        # Original dataset stores dates as ISO YYYY-MM-DD.
        dates = pd.to_datetime(chunk["date"], errors="raise")
        mask = (dates.between(first, last) & chunk["store_nbr"].isin(STORES)
                & chunk["family"].isin(FAMILIES))
        if mask.any():
            part = chunk.loc[mask, COLUMNS].copy()
            part["date"] = dates.loc[mask]
            parts.append(part)
    if not parts:
        raise ValueError(f"No rows found for {split} in {source}")
    result = pd.concat(parts, ignore_index=True)
    if result[COLUMNS].isna().any().any():
        raise ValueError(f"Missing values in {split} subset")
    if result.duplicated(["date", *KEYS]).any():
        raise ValueError(f"Duplicate store-family-date in {split}")
    expected_days = len(pd.date_range(first, last))
    per_series = result.groupby(KEYS)["date"].nunique()
    if (len(per_series) != len(STORES)*len(FAMILIES)
            or not (per_series == expected_days).all()
            or len(result) != expected_days * len(STORES)*len(FAMILIES)):
        raise ValueError(f"{split} subset has incomplete daily series; check input split dates")
    if (result["sales"] < 0).any():
        raise ValueError("Negative target sales")
    return result.sort_values(["date", *KEYS]).reset_index(drop=True)


def main():
    train = create_subset("train", TRAIN_START, TRAIN_END)
    test_end = TEST_START + pd.Timedelta(days=HORIZON-1)
    test = create_subset("test", TEST_START, test_end)
    if train["date"].max() >= test["date"].min():
        raise ValueError("Train/Test overlap")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    # Atomic per-file write; originals in data_annotation are never touched.
    for name, frame in (("train_small", train), ("test_small", test)):
        dest = PROCESSED / f"{name}.csv"
        tmp = dest.with_suffix(".csv.tmp")
        frame.to_csv(tmp, index=False, encoding="utf-8")
        tmp.replace(dest)
    report = {"stores": STORES, "families": FAMILIES,
              "train_rows": len(train), "test_rows": len(test),
              "train_period": [str(TRAIN_START.date()), str(TRAIN_END.date())],
              "test_period": [str(TEST_START.date()), str(test_end.date())],
              "note": "Fixed subset of existing time-based split; not selected by Test performance"}
    (PROCESSED / "subset_info.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] 6 stores x 6 families = 36 time series")
    print(f"[OK] Train: {len(train):,} rows | Test: {len(test):,} rows")
    print(f"[OK] Saved: {PROCESSED}")


if __name__ == "__main__":
    main()
