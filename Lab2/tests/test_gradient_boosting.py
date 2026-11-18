
import numpy as np
import pytest
from scipy import sparse

from Lab2.model.algorithms.gradient_boosting import (
    MyGradientBoostingRegressor,
)


def sample_data():
    """Dữ liệu có hai vùng doanh số khác nhau."""
    X = np.arange(40, dtype=float).reshape(-1, 1)

    y = np.where(
        X.ravel() < 20,
        20.0,
        100.0,
    )

    return X, y


def make_model(**kwargs):
    """Tạo model với cấu hình kiểm thử nhỏ."""
    params = dict(
        n_estimators=15,
        learning_rate=0.2,
        max_depth=2,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
    )
    params.update(kwargs)

    return MyGradientBoostingRegressor(**params)


def test_fit_predict():
    """Mô hình phải học được sự khác biệt doanh số."""

    X, y = sample_data()

    model = make_model()
    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == y.shape
    assert np.mean(np.abs(predictions - y)) < 5.0


def test_number_of_trees():
    """Kiểm tra số cây và lịch sử loss."""

    X, y = sample_data()

    model = make_model(n_estimators=7)
    model.fit(X, y)

    assert len(model.estimators_) == 7
    assert len(model.train_loss_) == 7


def test_loss_reduction():
    """MSE cuối phải thấp hơn dự đoán ban đầu."""

    X, y = sample_data()

    model = make_model()
    model.fit(X, y)

    initial_mse = np.mean(
        (y - np.mean(y)) ** 2
    )

    assert model.train_loss_[-1] < initial_mse


def test_prediction_formula():
    """Kiểm tra công thức cộng đóng góp của cây."""

    X, y = sample_data()

    model = make_model(n_estimators=3)
    model.fit(X, y)

    expected = np.full(
        len(X),
        model.init_prediction_,
        dtype=float,
    )

    for tree in model.estimators_:
        expected += model.learning_rate * tree.predict(X)

    assert np.allclose(model.predict(X), expected)


def test_sparse_input():
    """Kiểm tra đầu vào sparse."""

    X = sparse.csr_matrix([
        [1, 0],
        [1, 0],
        [0, 1],
        [0, 1],
    ], dtype=float)

    y = np.array([10., 10., 80., 80.])

    model = make_model(n_estimators=5)

    model.fit(X, y)
    prediction = model.predict(X)

    assert prediction.shape == (4,)
    assert np.isfinite(prediction).all()


def test_predict_before_fit():
    """Chưa huấn luyện thì không được dự đoán."""

    model = make_model()

    with pytest.raises(RuntimeError):
        model.predict([[1.0]])


def test_reproducibility():
    """Cùng seed cho cùng kết quả."""

    X, y = sample_data()

    model1 = make_model(subsample=0.8)
    model2 = make_model(subsample=0.8)

    model1.fit(X, y)
    model2.fit(X, y)

    assert np.allclose(
        model1.predict(X),
        model2.predict(X),
    )
