"""Thước đo và biểu đồ đánh giá; không in nội dung email gốc."""

import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score,
)


def evaluate_model(name, model, X_test, y_test) -> dict:
    """API đánh giá cơ bản cho code legacy; không dùng Test để chọn model."""
    pred = model.predict(X_test)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
    }


def plot_confusion(model, X_test, y_test, ax=None):
    """Confusion Matrix cho 2 lớp ham/spam."""
    return ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax)


def show_errors(X_test, y_test, pred, n: int = 5):
    """Trả FP/FN ở dạng thống kê ẩn danh, KHÔNG trả nguyên văn email."""
    safe = pd.DataFrame({
        "length_words": pd.Series(X_test).astype(str).str.split().str.len().to_numpy(),
        "y": pd.Series(y_test).to_numpy(),
        "pred": pred,
    })
    fp = safe[(safe.y == 0) & (safe.pred == 1)].head(n)
    fn = safe[(safe.y == 1) & (safe.pred == 0)].head(n)
    return fp, fn
