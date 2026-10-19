"""Thước đo và biểu đồ đánh giá cho hồi quy."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_model(name, model, X_test, y_test, log_target: bool = False) -> dict:
    pred = model.predict(X_test)
    if log_target:
        pred = np.expm1(pred)  # đưa về thang đo gốc
    return {
        "model": name,
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "mae": mean_absolute_error(y_test, pred),
        "r2": r2_score(y_test, pred),
    }


def plot_pred_vs_actual(y_true, y_pred):
    """Đường chéo = dự đoán hoàn hảo."""
    fig, ax = plt.subplots()
    ax.scatter(y_true, y_pred, alpha=0.4)
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lim, lim, "r--")
    ax.set(xlabel="Thực tế", ylabel="Dự đoán", title="Dự đoán so với thực tế")
    return fig


def plot_residuals(y_true, y_pred):
    """Phần dư nên phân bố quanh 0, không có hình dạng rõ rệt."""
    fig, ax = plt.subplots()
    ax.scatter(y_pred, y_true - y_pred, alpha=0.4)
    ax.axhline(0, color="r", ls="--")
    ax.set(xlabel="Dự đoán", ylabel="Phần dư", title="Biểu đồ phần dư")
    return fig
