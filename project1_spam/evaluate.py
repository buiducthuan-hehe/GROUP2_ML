"""Thước đo và biểu đồ đánh giá cho phân loại."""
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)


def evaluate_model(name, model, X_test, y_test) -> dict:
    """Trả về dict thước đo để ghép thành bảng so sánh."""
    pred = model.predict(X_test)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
    }


def plot_confusion(model, X_test, y_test, ax=None):
    """Vẽ ma trận nhầm lẫn."""
    return ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax)


def show_errors(X_test, y_test, pred, n: int = 5):
    """In vài email bị FP / FN để phân tích lỗi (bước 8)."""
    df = X_test.to_frame("text").assign(y=y_test.values, pred=pred)
    fp = df[(df.y == 0) & (df.pred == 1)].head(n)
    fn = df[(df.y == 1) & (df.pred == 0)].head(n)
    return fp, fn
