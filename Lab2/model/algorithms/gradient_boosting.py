
"""
LAB 2 - GRADIENT BOOSTING REGRESSOR FROM SCRATCH

Loss: Squared Error
Base prediction: Mean(y_train)

Thuật toán:
1. Khởi tạo dự đoán bằng mean(y).
2. Tính residual = y - prediction.
3. Huấn luyện Decision Tree dự đoán residual.
4. Cập nhật prediction += learning_rate * tree_prediction.
5. Lặp qua nhiều cây.

Sử dụng MyDecisionTreeRegressor do nhóm tự viết.
Không dùng sklearn.ensemble.GradientBoostingRegressor.
"""

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin

from Lab2.model.algorithms.decision_tree import (
    MyDecisionTreeRegressor,
)


class MyGradientBoostingRegressor(
    RegressorMixin, BaseEstimator
):
    def __init__(
        self,
        n_estimators=30,
        learning_rate=0.1,
        max_depth=3,
        min_samples_split=10,
        min_samples_leaf=5,
        subsample=1.0,
        random_state=42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state

    def _prepare_X(self, X):
        """Kiểm tra và chuẩn bị dữ liệu đầu vào."""

        if sparse.issparse(X):
            X = X.tocsr().astype(np.float64)
            values = X.data
        else:
            X = np.asarray(X, dtype=np.float64)
            values = X

        if X.ndim != 2:
            raise ValueError("X phải là ma trận 2 chiều")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X không được rỗng")

        if not np.isfinite(values).all():
            raise ValueError("X chứa NaN hoặc Infinity")

        return X

    def fit(self, X, y):
        """Huấn luyện các cây theo thứ tự để giảm sai số."""

        X = self._prepare_X(X)
        y = np.asarray(y, dtype=np.float64).ravel()

        n_samples, n_features = X.shape

        if len(y) != n_samples:
            raise ValueError("X và y không cùng số mẫu")

        if not np.isfinite(y).all():
            raise ValueError("y chứa NaN hoặc Infinity")

        if (
            not isinstance(self.n_estimators, (int, np.integer))
            or self.n_estimators < 1
        ):
            raise ValueError("n_estimators phải là số nguyên >= 1")

        if not np.isfinite(self.learning_rate) or (
            self.learning_rate <= 0
        ):
            raise ValueError("learning_rate phải > 0")

        if not isinstance(self.max_depth, (int, np.integer)) or (
            self.max_depth < 1
        ):
            raise ValueError("max_depth phải >= 1")

        if self.min_samples_split < 2:
            raise ValueError("min_samples_split phải >= 2")

        if self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf phải >= 1")

        if not 0 < self.subsample <= 1:
            raise ValueError("subsample phải thuộc (0, 1]")

        rng = np.random.default_rng(self.random_state)

        # 1. Mô hình ban đầu dự đoán mean(y_train).
        self.init_prediction_ = float(np.mean(y))

        current_pred = np.full(
            n_samples,
            self.init_prediction_,
            dtype=np.float64,
        )

        self.estimators_ = []
        self.train_loss_ = []
        self.n_features_in_ = n_features

        # 2. Lần lượt tạo các cây.
        for index in range(self.n_estimators):

            # Sai số còn lại của mô hình hiện tại.
            residual = y - current_pred

            # Chọn một phần dữ liệu nếu subsample < 1.
            if self.subsample < 1.0:
                sample_count = max(
                    1,
                    int(np.ceil(n_samples * self.subsample)),
                )

                indices = rng.choice(
                    n_samples,
                    size=sample_count,
                    replace=False,
                )
            else:
                indices = np.arange(n_samples)

            # 3. Tạo cây nhỏ để học residual.
            tree = MyDecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(
                    rng.integers(0, 2**31 - 1)
                ),
            )

            # Cây học trên residual, không học trực tiếp y.
            tree.fit(
                X[indices],
                residual[indices],
            )

            # 4. Dự đoán phần điều chỉnh trên toàn bộ Train.
            correction = tree.predict(X)

            # 5. Cập nhật dự đoán hiện tại.
            current_pred += (
                self.learning_rate * correction
            )

            # Lưu cây đã huấn luyện.
            self.estimators_.append(tree)

            # Theo dõi MSE trên Train.
            mse = float(
                np.mean((y - current_pred) ** 2)
            )

            self.train_loss_.append(mse)

        return self

    def predict(self, X):
        """Dự đoán bằng tổng đóng góp từ các cây."""

        if not hasattr(self, "estimators_"):
            raise RuntimeError(
                "Phải gọi fit() trước predict()"
            )

        X = self._prepare_X(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Số đặc trưng không khớp")

        # Bắt đầu từ trung bình y_train.
        predictions = np.full(
            X.shape[0],
            self.init_prediction_,
            dtype=np.float64,
        )

        # Cộng đóng góp từng cây theo thứ tự.
        for tree in self.estimators_:
            predictions += (
                self.learning_rate * tree.predict(X)
            )

        return predictions
