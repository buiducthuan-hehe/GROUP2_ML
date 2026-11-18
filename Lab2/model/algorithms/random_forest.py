
"""
LAB 2 - RANDOM FOREST REGRESSOR FROM SCRATCH

Cách hoạt động:
1. Lấy mẫu Bootstrap từ X_train, y_train.
2. Tạo nhiều MyDecisionTreeRegressor.
3. Huấn luyện từng cây trên mẫu Bootstrap.
4. Dự đoán bằng trung bình kết quả của các cây.

Không dùng sklearn.ensemble.RandomForestRegressor.
"""

import numpy as np
from scipy import sparse

from sklearn.base import BaseEstimator, RegressorMixin

# Sử dụng Decision Tree do nhóm tự triển khai.
from Lab2.model.algorithms.decision_tree import (
    MyDecisionTreeRegressor,
)


class MyRandomForestRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        n_estimators=10,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        bootstrap=True,
        max_samples=None,
        random_state=42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.random_state = random_state

    def _validate_X(self, X):
        """Kiểm tra X và giữ dạng sparse nếu có."""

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

    def _bootstrap_size(self, n_samples):
        """Xác định số mẫu dùng huấn luyện mỗi cây."""

        if self.max_samples is None:
            return n_samples

        if isinstance(self.max_samples, (int, np.integer)):
            count = int(self.max_samples)

        elif isinstance(self.max_samples, (float, np.floating)):
            if not 0 < self.max_samples <= 1:
                raise ValueError(
                    "max_samples dạng float phải thuộc (0, 1]"
                )

            count = max(
                1,
                int(np.ceil(n_samples * self.max_samples)),
            )

        else:
            raise ValueError(
                "max_samples phải là None, int hoặc float"
            )

        if not 1 <= count <= n_samples:
            raise ValueError("max_samples không hợp lệ")

        return count

    def fit(self, X, y):
        """Huấn luyện nhiều cây từ những mẫu dữ liệu khác nhau."""

        X = self._validate_X(X)
        y = np.asarray(y, dtype=np.float64).ravel()

        n_samples, n_features = X.shape

        if len(y) != n_samples:
            raise ValueError("X và y khác số lượng mẫu")

        if not np.isfinite(y).all():
            raise ValueError("y chứa NaN hoặc Infinity")

        if (
            not isinstance(self.n_estimators, (int, np.integer))
            or self.n_estimators < 1
        ):
            raise ValueError("n_estimators phải là số nguyên >= 1")

        if not isinstance(self.bootstrap, (bool, np.bool_)):
            raise ValueError("bootstrap phải là True hoặc False")

        if self.max_samples is not None and not self.bootstrap:
            raise ValueError(
                "max_samples yêu cầu bootstrap=True"
            )

        sample_size = self._bootstrap_size(n_samples)

        # Random generator giúp tái lập kết quả.
        rng = np.random.default_rng(self.random_state)

        # Danh sách lưu những cây đã huấn luyện.
        self.estimators_ = []
        self.n_features_in_ = n_features

        # Lặp qua từng cây của Random Forest.
        for tree_index in range(self.n_estimators):

            # Bước 1: Chọn dữ liệu huấn luyện cho cây.
            if self.bootstrap:
                indices = rng.integers(
                    low=0,
                    high=n_samples,
                    size=sample_size,
                )
            else:
                indices = np.arange(n_samples)

            X_sample = X[indices]
            y_sample = y[indices]

            # Bước 2: Tạo Decision Tree tự viết.
            tree = MyDecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(
                    rng.integers(0, 2**31 - 1)
                ),
            )

            # Bước 3: Huấn luyện cây.
            tree.fit(X_sample, y_sample)

            # Bước 4: Lưu cây vừa học.
            self.estimators_.append(tree)

        return self

    def predict(self, X):
        """Dự đoán bằng trung bình của toàn bộ cây."""

        if not hasattr(self, "estimators_"):
            raise RuntimeError(
                "Phải gọi fit() trước predict()"
            )

        X = self._validate_X(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Số đặc trưng không khớp")

        # Mỗi cây trả về một vector dự đoán.
        # Cộng dồn thay vì lưu ma trận lớn.
        predictions = np.zeros(
            X.shape[0],
            dtype=np.float64,
        )

        for tree in self.estimators_:
            predictions += tree.predict(X)

        # Trung bình dự đoán của tất cả cây.
        predictions /= len(self.estimators_)

        return predictions
