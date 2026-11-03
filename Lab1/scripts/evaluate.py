"""Thước đo và biểu đồ đánh giá; không in nội dung email gốc."""

import pandas as pd

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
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


def score_vector(model, X):
    """
    Lấy điểm dự đoán cho lớp Spam (nhãn 1).

    Ưu tiên predict_proba nếu mô hình hỗ trợ.
    Nếu không, sử dụng decision_function.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    if hasattr(model, "decision_function"):
        return model.decision_function(X)

    return None


def evaluate(model, X, y) -> dict:
    """
    Đánh giá mô hình trên tập dữ liệu được cung cấp.

    Trả về các chỉ số:
    Accuracy, Precision, Recall, F1 và ROC-AUC.
    """
    pred = model.predict(X)
    scores = score_vector(model, X)

    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(
            y, pred, zero_division=0
        ),
        "recall": recall_score(
            y, pred, zero_division=0
        ),
        "f1": f1_score(
            y, pred, zero_division=0
        ),
        "roc_auc": (
            roc_auc_score(y, scores)
            if scores is not None
            else float("nan")
        ),
    }
