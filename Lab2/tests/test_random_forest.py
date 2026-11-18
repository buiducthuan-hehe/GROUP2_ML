
import numpy as np
import pytest
from scipy import sparse

from Lab2.model.algorithms.random_forest import (
    MyRandomForestRegressor,
)


def make_data():
    """Dữ liệu hồi quy đơn giản."""

    X = np.arange(40, dtype=float).reshape(-1, 1)
    y = np.where(X.ravel() < 20, 10.0, 100.0)
    return X, y


def test_fit_predict():
    """Kiểm tra Random Forest học được hai nhóm doanh số."""

    X, y = make_data()

    model = MyRandomForestRegressor(
        n_estimators=10,
        max_depth=4,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
    )

    model.fit(X, y)
    pred = model.predict(X)

    assert pred.shape == y.shape
    assert np.mean(np.abs(pred - y)) < 15.0


def test_number_of_trees():
    """Mô hình phải tạo đúng số cây đã yêu cầu."""

    X, y = make_data()

    model = MyRandomForestRegressor(
        n_estimators=7,
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
    )

    model.fit(X, y)

    assert len(model.estimators_) == 7
    assert all(
        hasattr(tree, "tree_")
        for tree in model.estimators_
    )


def test_sparse_input():
    """Random Forest xử lý được dữ liệu sparse nhỏ."""

    X = sparse.csr_matrix([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 1.0],
    ])

    y = np.array([10., 10., 80., 80.])

    model = MyRandomForestRegressor(
        n_estimators=5,
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
    )

    model.fit(X, y)
    pred = model.predict(X)

    assert pred.shape == (4,)
    assert np.isfinite(pred).all()


def test_reproducibility():
    """Cùng random_state cho cùng kết quả."""

    X, y = make_data()

    params = dict(
        n_estimators=5,
        max_depth=4,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
    )

    model1 = MyRandomForestRegressor(**params)
    model2 = MyRandomForestRegressor(**params)

    model1.fit(X, y)
    model2.fit(X, y)

    assert np.allclose(
        model1.predict(X),
        model2.predict(X),
    )


def test_predict_before_fit():
    """Chưa fit thì không thể predict."""

    model = MyRandomForestRegressor()

    with pytest.raises(RuntimeError):
        model.predict([[1.0]])


def test_invalid_estimators():
    """Không chấp nhận số cây bằng 0."""

    X, y = make_data()

    model = MyRandomForestRegressor(n_estimators=0)

    with pytest.raises(ValueError):
        model.fit(X, y)


def test_prediction_is_average():
    """Forest phải lấy trung bình dự đoán từ từng cây."""

    X, y = make_data()

    model = MyRandomForestRegressor(
        n_estimators=5,
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
    )

    model.fit(X, y)

    individual_predictions = np.array([
        tree.predict(X)
        for tree in model.estimators_
    ])

    expected = individual_predictions.mean(axis=0)

    assert np.allclose(model.predict(X), expected)
