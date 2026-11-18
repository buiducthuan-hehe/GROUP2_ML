
import numpy as np
import pytest
from scipy import sparse

from Lab2.model.algorithms.linear_regression import (
    MyLinearRegression,
)


def test_fit_predict():
    """Kiểm tra mô hình học một quan hệ tuyến tính."""

    X = np.arange(50, dtype=float).reshape(-1, 1)
    y = 3 * X.ravel() + 7

    model = MyLinearRegression(
        learning_rate=0.1,
        epochs=500,
        batch_size=16,
        random_state=42,
    )

    model.fit(X, y)
    pred = model.predict(X)

    assert np.mean(np.abs(pred - y)) < 0.1


def test_sparse_input():
    """Kiểm tra dữ liệu One-Hot dạng sparse."""

    X = sparse.csr_matrix([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ])

    y = np.array([10.0, 20.0, 30.0])

    model = MyLinearRegression(epochs=200)

    model.fit(X, y)
    pred = model.predict(X)

    assert pred.shape == (3,)
    assert np.isfinite(pred).all()


def test_predict_before_fit():
    """Chưa học thì không được dự đoán."""

    model = MyLinearRegression()

    with pytest.raises(RuntimeError):
        model.predict([[1.0, 2.0]])


def test_invalid_learning_rate():
    """Không chấp nhận learning rate âm."""

    model = MyLinearRegression(learning_rate=-0.1)

    with pytest.raises(ValueError):
        model.fit([[1.0], [2.0]], [2.0, 4.0])
