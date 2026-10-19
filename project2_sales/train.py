"""Huấn luyện và so sánh các mô hình hồi quy.

Chạy:  python -m project2_sales.train --data data/raw/sales.csv \
                                       --target sales --date-col date
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from common.utils import ROOT, SEED, set_seed
from project2_sales.data import clean_data, load_data, split_data
from project2_sales.evaluate import evaluate_model
from project2_sales.features import add_date_features, make_preprocessor

MODELS = {
    "linear": LinearRegression(),
    "ridge": Ridge(alpha=1.0),
    "decision_tree": DecisionTreeRegressor(max_depth=8, random_state=SEED),
    "random_forest": RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
    "gradient_boosting": GradientBoostingRegressor(random_state=SEED),
}


def main(args) -> None:
    set_seed()
    df = clean_data(load_data(args.data, args.date_col), args.target)
    if args.date_col:
        df = add_date_features(df, args.date_col)
    X_train, X_test, y_train, y_test = split_data(df, args.target, args.date_col)
    if args.date_col:  # cột ngày gốc không đưa vào mô hình
        X_train, X_test = X_train.drop(columns=[args.date_col]), X_test.drop(columns=[args.date_col])

    num_cols = X_train.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]
    if args.log_target:  # tùy chọn khi doanh số lệch phải mạnh
        y_train = np.log1p(y_train)

    rows, best = [], (None, np.inf, None)
    for name, model in MODELS.items():
        pipe = Pipeline([("pre", make_preprocessor(num_cols, cat_cols)),
                         ("model", model)]).fit(X_train, y_train)
        row = evaluate_model(name, pipe, X_test, y_test, log_target=args.log_target)
        rows.append(row)
        if row["rmse"] < best[1]:
            best = (name, row["rmse"], pipe)

    table = pd.DataFrame(rows).round(4)
    print(table.to_string(index=False))
    out = ROOT / "project2_sales" / "reports" / "model_comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    joblib.dump(best[2], ROOT / "project2_sales" / "models" / "sales_model.joblib")
    print(f"Đã lưu mô hình tốt nhất: {best[0]} (RMSE={best[1]:.4f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--target", default="sales")
    ap.add_argument("--date-col", default=None)
    ap.add_argument("--log-target", action="store_true")
    main(ap.parse_args())
