
"""
LAB 3 - FEATURE ENGINEERING

1. Doc du lieu da lam sach.
2. Lua chon cac dac trung.
3. Tao ma tran X.
4. Chuan hoa bang StandardScaler.
5. Luu du lieu da chuan hoa.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from Lab3.config import FEATURE_COLUMNS
from Lab3.paths import CLEAN_DATA_PATH


def select_features(df):
    """Lua chon cac dac trung dau vao."""
    missing = set(FEATURE_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = df[list(FEATURE_COLUMNS)].to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError("Features must be finite")

    return X


def scale_features(X):
    """Chuan hoa cac dac trung."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler


def build_features(df):
    """Tao ma tran dac trung da chuan hoa."""
    X = select_features(df)
    X_scaled, scaler = scale_features(X)

    return X_scaled, scaler


def main():
    """Chay quy trinh Feature Engineering."""
    df = pd.read_csv(CLEAN_DATA_PATH)

    X_scaled, scaler = build_features(df)

    result = pd.DataFrame(
        X_scaled,
        columns=FEATURE_COLUMNS
    )

    result.insert(0, "customer_id", df["customer_id"].to_numpy())

    output_path = CLEAN_DATA_PATH.parent / "customers_scaled.csv"

    result.to_csv(output_path, index=False)

    print("===== FEATURE ENGINEERING =====")
    print("Features:", FEATURE_COLUMNS)
    print("Number of customers:", len(df))
    print("X shape:", X_scaled.shape)
    print("Mean:", X_scaled.mean(axis=0).round(6))
    print("Std:", X_scaled.std(axis=0).round(6))
    print("Saved to:", output_path)


if __name__ == "__main__":
    main()
