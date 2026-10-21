"""Huấn luyện và so sánh Naive Bayes, Logistic Regression, SVM.

Chạy:  python -m project1_spam.train --data data/raw/spam.csv \
                                      --text-col text --label-col label --tune
"""
import argparse

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from common.utils import ROOT, set_seed
from project1_spam.data import load_data, split_data
from project1_spam.evaluate import evaluate_model
from project1_spam.preprocess import make_vectorizer

MODELS = {
    "naive_bayes": MultinomialNB(),
    "logistic": LogisticRegression(max_iter=1000),
    "svm": LinearSVC(),
}

# Lưới tinh chỉnh siêu tham số
PARAM_GRIDS = {
    "naive_bayes": {"clf__alpha": [0.1, 0.5, 1.0]},
    "logistic": {"clf__C": [0.1, 1, 10]},
    "svm": {"clf__C": [0.1, 1, 10]},
}


def build_pipeline(model) -> Pipeline:
    return Pipeline([("tfidf", make_vectorizer()), ("clf", model)])


def main(args) -> None:
    set_seed()
    df = load_data(args.data, args.text_col, args.label_col)
    X_train, X_test, y_train, y_test = split_data(df)

    rows, best = [], (None, -1.0, None)
    
    for name, model in MODELS.items():
        # 1. Huấn luyện mô hình Baseline
        pipe = build_pipeline(model).fit(X_train, y_train)
        row = evaluate_model(name, pipe, X_test, y_test)
        rows.append(row)
        
        # 2. Tinh chỉnh bằng GridSearchCV nếu có cờ --tune
        if args.tune:
            gs = GridSearchCV(build_pipeline(model), PARAM_GRIDS[name],
                              cv=5, scoring="f1", n_jobs=-1).fit(X_train, y_train)
            pipe = gs.best_estimator_
            row = evaluate_model(name + "_tuned", pipe, X_test, y_test)
            rows.append(row)
            
        # Lưu lại mô hình có F1-score cao nhất
        if row["f1"] > best[1]:
            best = (row["model_name"] if "model_name" in row else name, row["f1"], pipe)

    # 3. Xuất bảng so sánh các mô hình
    table = pd.DataFrame(rows).round(4)
    print("\n=== BẢNG SO SÁNH CÁC MÔ HÌNH ===")
    print(table.to_string(index=False))
    
    out = ROOT / "project1_spam" / "reports" / "model_comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    # 4. Lưu mô hình tốt nhất
    joblib.dump(best[2], ROOT / "project1_spam" / "models" / "spam_model.joblib")
    print(f"\n=> Đã lưu mô hình tốt nhất: {best[0]} (F1={best[1]:.4f}) vào models/spam_model.joblib")

    best_model = best[2]
    y_pred_best = best_model.predict(X_test)
    
    error_df = pd.DataFrame({
        "text": X_test,
        "y_true": y_test,
        "y_pred": y_pred_best
    })
    
    # Lọc ra các mẫu dự đoán sai
    errors = error_df[error_df["y_true"] != error_df["y_pred"]].copy()
    errors["error_type"] = errors.apply(
        lambda r: "FP (Email thường bị đoán nhầm là Spam)" if r["y_true"] == 0 and r["y_pred"] == 1 
        else "FN (Email Spam bị bỏ sót)", axis=1
    )
    
    error_out = ROOT / "project1_spam" / "reports" / "error_analysis.csv"
    errors.to_csv(error_out, index=False)
    print(f"=> Đã xuất phân tích {len(errors)} mẫu lỗi (FP/FN) ra: {error_out}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--tune", action="store_true", help="chạy GridSearchCV")
    main(ap.parse_args())
