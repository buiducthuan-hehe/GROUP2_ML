
import numpy as np
import pytest
from scipy import sparse

from Lab2.model.algorithms.decision_tree import (
    MyDecisionTreeRegressor,
)


def test_fit_predict():
    """Cây phải học được dữ liệu có hai nhóm khác nhau."""

    X = np.array([
        [1.0],
        [2.0],
        [3.0],
        [8.0],
        [9.0],
        [10.0],
    ])

    y = np.array([
        10.0, 10.0, 10.0,
        100.0, 100.0, 100.0,
    ])

    model = MyDecisionTreeRegressor(
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
    )

    model.fit(X, y)
    predictions = model.predict(X)

    assert np.allclose(predictions, y)


def test_sparse_input():
    """Hỗ trợ dữ liệu sau One-Hot Encoding."""

    X = sparse.csr_matrix([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 1.0],
    ])

    y = np.array([20.0, 20.0, 80.0, 80.0])

    model = MyDecisionTreeRegressor(
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
    )

    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (4,)
    assert np.allclose(predictions, y)


def test_predict_before_fit():
    """Phải huấn luyện trước khi dự đoán."""

    model = MyDecisionTreeRegressor()

    with pytest.raises(RuntimeError):
        model.predict([[1.0, 2.0]])


def test_invalid_depth():
    """Không chấp nhận độ sâu không hợp lệ."""

    model = MyDecisionTreeRegressor(max_depth=0)

    with pytest.raises(ValueError):
        model.fit([[1.0], [2.0]], [10.0, 20.0])


def test_leaf_mean():
    """Nút lá dự đoán trung bình doanh số."""

    X = np.array([
        [1.0],
        [1.0],
        [1.0],
    ])

    y = np.array([10.0, 20.0, 30.0])

    model = MyDecisionTreeRegressor(
        max_depth=2,
        min_samples_split=2,
        min_samples_leaf=1,
    )

    model.fit(X, y)

    result = model.predict([[1.0]])

    assert result[0] == pytest.approx(20.0)


def test_reproducibility():
    """Cùng random_state phải cho cùng dự đoán."""

    X = np.array([
        [1.0, 2.0],
        [2.0, 3.0],
        [3.0, 4.0],
        [4.0, 5.0],
        [5.0, 6.0],
        [6.0, 7.0],
    ])

    y = np.array([10, 15, 20, 25, 30, 35])

    params = {
        "max_depth": 3,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "random_state": 42,
    }

    model1 = MyDecisionTreeRegressor(**params)
    model2 = MyDecisionTreeRegressor(**params)

    model1.fit(X, y)
    model2.fit(X, y)

    assert np.allclose(
        model1.predict(X),
        model2.predict(X),
    )
