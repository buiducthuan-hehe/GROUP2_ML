
"""
LAB 2 - LINEAR REGRESSION FROM SCRATCH

Thuật toán: Mini-batch Gradient Descent.
Không dùng sklearn.linear_model.LinearRegression.

sklearn.base chỉ cung cấp giao diện estimator,
không thực hiện tính toán hồi quy thay cho nhóm.
"""

import numpy as np
from scipy import sparse

from sklearn.base import BaseEstimator, RegressorMixin


class MyLinearRegression(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        learning_rate=0.1,
        epochs=500,
        batch_size=512,
        l2=0.0,
        random_state=42,
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.random_state = random_state

    def _prepare_X(self, X):
        """Đưa đầu vào về dạng số, giữ sparse nếu có."""

        if sparse.issparse(X):
            X = X.tocsr().astype(np.float64)
            values = X.data
        else:
            X = np.asarray(X, dtype=np.float64)
            values = X

        if X.ndim != 2:
            raise ValueError("X phải là ma trận 2 chiều")

        if not np.isfinite(values).all():
            raise ValueError("X chứa NaN hoặc Infinity")

        return X

    def fit(self, X, y):
        """Tự học trọng số bằng Mini-batch Gradient Descent."""

        X = self._prepare_X(X)
        y = np.asarray(y, dtype=np.float64).ravel()

        n_samples, n_features = X.shape

        if n_samples == 0 or n_features == 0:
            raise ValueError("X không được rỗng")

        if len(y) != n_samples:
            raise ValueError("X và y khác số dòng")

        if not np.isfinite(y).all():
            raise ValueError("y chứa NaN hoặc Infinity")

        if self.learning_rate <= 0:
            raise ValueError("learning_rate phải > 0")

        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs và batch_size phải >= 1")

        if self.l2 < 0:
            raise ValueError("l2 không được âm")

        # 1. Chuẩn hóa tỷ lệ đặc trưng bằng max absolute
        # Không trừ mean để giữ ma trận sparse.
        if sparse.issparse(X):
            scale = np.asarray(
                abs(X).max(axis=0).toarray()
            ).ravel()
        else:
            scale = np.max(np.abs(X), axis=0)

        scale[scale == 0] = 1.0
        self.feature_scale_ = scale

        if sparse.issparse(X):
            X_scaled = X.multiply(1.0 / scale).tocsr()
        else:
            X_scaled = X / scale

        # 2. Chuẩn hóa y để tránh gradient quá lớn
        self.y_mean_ = float(y.mean())
        self.y_scale_ = float(y.std())

        if self.y_scale_ == 0:
            self.y_scale_ = 1.0

        y_scaled = (
            y - self.y_mean_
        ) / self.y_scale_

        # 3. Khởi tạo các tham số cần học
        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0

        rng = np.random.default_rng(self.random_state)

        # 4. Vòng lặp huấn luyện
        for epoch in range(self.epochs):
            indices = rng.permutation(n_samples)

            for start in range(
                0, n_samples, self.batch_size
            ):
                batch = indices[
                    start:start + self.batch_size
                ]

                X_batch = X_scaled[batch]
                y_batch = y_scaled[batch]

                # Dự đoán
                y_pred = X_batch @ w + b

                # Sai số
                error = y_pred - y_batch

                # Gradient của MSE/2 + L2/2
                grad_w = np.asarray(
                    X_batch.T @ error
                ).ravel() / len(batch)

                grad_w += self.l2 * w

                grad_b = float(error.mean())

                # Gradient Descent
                w -= self.learning_rate * grad_w
                b -= self.learning_rate * grad_b

        # 5. Lưu trọng số đã học
        self.coef_ = w
        self.intercept_ = b
        self.n_features_in_ = n_features

        return self

    def predict(self, X):
        """Dự đoán doanh số bằng trọng số đã học."""

        if not hasattr(self, "coef_"):
            raise RuntimeError("Phải gọi fit() trước predict()")

        X = self._prepare_X(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Số đặc trưng không khớp")

        if sparse.issparse(X):
            X_scaled = X.multiply(
                1.0 / self.feature_scale_
            ).tocsr()
        else:
            X_scaled = X / self.feature_scale_

        prediction_scaled = (
            X_scaled @ self.coef_ + self.intercept_
        )

        return (
            self.y_mean_
            + self.y_scale_ * prediction_scaled
        )
