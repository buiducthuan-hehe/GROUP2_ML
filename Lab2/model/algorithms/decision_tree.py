
"""
LAB 2 - DECISION TREE REGRESSOR FROM SCRATCH

Tự triển khai cây hồi quy bằng NumPy:
- Chọn điểm chia dựa trên SSE (Squared Error).
- Xây cây bằng đệ quy.
- Dự đoán bằng trung bình y ở nút lá.

Không sử dụng sklearn.tree.DecisionTreeRegressor.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse

# Chỉ sử dụng giao diện tương thích sklearn.
from sklearn.base import BaseEstimator, RegressorMixin


@dataclass
class TreeNode:
    """Lưu thông tin của một nút trong cây."""

    prediction: float
    feature: int = -1
    threshold: float = 0.0
    left: object = None
    right: object = None


class MyDecisionTreeRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features=None,
        min_impurity_decrease=0.0,
        random_state=42,
    ):
        # Siêu tham số điều khiển độ phức tạp cây
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.random_state = random_state

    def _prepare_X(self, X):
        """Chuyển dữ liệu thành ma trận số 2 chiều."""

        # Bản học thuật này dùng NumPy dense.
        # Nếu đầu vào là One-Hot sparse thì chuyển sang dense.
        if sparse.issparse(X):
            X = X.toarray()

        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError("X phải có 2 chiều")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X không được rỗng")

        if not np.isfinite(X).all():
            raise ValueError("X chứa NaN hoặc Infinity")

        return X

    @staticmethod
    def _sse(y):
        """
        SSE = sum((y_i - mean(y)) ** 2).

        Hàm đo sai số trong một nút.
        """
        if len(y) == 0:
            return 0.0

        return float(np.sum((y - np.mean(y)) ** 2))

    def _feature_indices(self, n_features):
        """Chọn các cột đặc trưng cần xét tại một nút."""

        if self.max_features is None:
            count = n_features
        elif isinstance(self.max_features, int):
            count = self.max_features
        elif self.max_features == "sqrt":
            count = max(1, int(np.sqrt(n_features)))
        else:
            raise ValueError(
                "max_features phải là None, int hoặc 'sqrt'"
            )

        if not 1 <= count <= n_features:
            raise ValueError("max_features không hợp lệ")

        return self._rng.choice(
            n_features,
            size=count,
            replace=False,
        )

    def _best_split(self, X, y):
        """
        Tìm cột và threshold tạo tổng SSE nhỏ nhất.

        Sử dụng sort + cumulative sum để tính
        SSE cho nhiều điểm chia một cách hiệu quả.
        """
        n_samples, n_features = X.shape

        parent_sse = self._sse(y)
        best_sse = parent_sse
        best_feature = None
        best_threshold = None

        for feature in self._feature_indices(n_features):
            values = X[:, feature]

            # Sắp xếp các mẫu theo giá trị đặc trưng
            order = np.argsort(values, kind="mergesort")
            x_sorted = values[order]
            y_sorted = y[order]

            # Những vị trí hai giá trị X khác nhau
            positions = np.arange(1, n_samples)

            valid = (
                (positions >= self.min_samples_leaf)
                & (n_samples - positions >= self.min_samples_leaf)
                & (x_sorted[:-1] < x_sorted[1:])
            )

            if not np.any(valid):
                continue

            # Tổng y và y^2 tích lũy bên trái
            cumulative_y = np.cumsum(y_sorted)
            cumulative_y2 = np.cumsum(y_sorted ** 2)

            total_y = cumulative_y[-1]
            total_y2 = cumulative_y2[-1]

            left_n = positions
            right_n = n_samples - positions

            left_sum = cumulative_y[:-1]
            right_sum = total_y - left_sum

            left_sum2 = cumulative_y2[:-1]
            right_sum2 = total_y2 - left_sum2

            # SSE = sum(y^2) - sum(y)^2 / n
            left_sse = (
                left_sum2 - left_sum ** 2 / left_n
            )

            right_sse = (
                right_sum2 - right_sum ** 2 / right_n
            )

            combined_sse = left_sse + right_sse

            candidate_sse = np.where(
                valid,
                combined_sse,
                np.inf,
            )

            best_position = int(np.argmin(candidate_sse))
            score = float(candidate_sse[best_position])

            if score < best_sse - 1e-10:
                best_sse = score
                best_feature = int(feature)

                # Chọn trung điểm của hai giá trị liên tiếp
                a = x_sorted[best_position]
                b = x_sorted[best_position + 1]
                best_threshold = a + (b - a) / 2.0

        improvement = (parent_sse - best_sse) / n_samples

        if improvement <= max(
            self.min_impurity_decrease, 0.0
        ):
            return None, None

        return best_feature, best_threshold

    def _build_tree(self, X, y, depth):
        """Xây dựng cây bằng đệ quy."""

        n_samples = len(y)

        # Giá trị dự đoán tại nút hiện tại
        prediction = float(np.mean(y))
        node = TreeNode(prediction=prediction)

        # Điều kiện dừng
        if (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or n_samples < 2 * self.min_samples_leaf
            or self._sse(y) <= 1e-12
        ):
            return node

        feature, threshold = self._best_split(X, y)

        # Không còn điểm chia giúp giảm sai số
        if feature is None:
            return node

        mask = X[:, feature] <= threshold

        if not mask.any() or mask.all():
            return node

        # Lưu điều kiện và tạo hai nhánh con
        node.feature = feature
        node.threshold = float(threshold)

        node.left = self._build_tree(
            X[mask], y[mask], depth + 1
        )

        node.right = self._build_tree(
            X[~mask], y[~mask], depth + 1
        )

        return node

    def fit(self, X, y):
        """Huấn luyện cây từ X_train và y_train."""

        X = self._prepare_X(X)
        y = np.asarray(y, dtype=np.float64).ravel()

        if len(y) != len(X):
            raise ValueError("X và y không cùng số mẫu")

        if not np.isfinite(y).all():
            raise ValueError("y chứa NaN hoặc Infinity")

        if self.max_depth is None or self.max_depth < 1:
            raise ValueError("max_depth phải >= 1")

        if self.min_samples_split < 2:
            raise ValueError("min_samples_split phải >= 2")

        if self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf phải >= 1")

        if self.min_impurity_decrease < 0:
            raise ValueError(
                "min_impurity_decrease không được âm"
            )

        self._rng = np.random.default_rng(self.random_state)
        self.n_features_in_ = X.shape[1]

        self.tree_ = self._build_tree(X, y, depth=0)

        return self

    def _predict_one(self, sample):
        """Đi từ nút gốc đến nút lá cho một mẫu."""

        node = self.tree_

        while node.left is not None:
            if sample[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right

        return node.prediction

    def predict(self, X):
        """Dự đoán doanh số cho nhiều mẫu."""

        if not hasattr(self, "tree_"):
            raise RuntimeError("Cần gọi fit() trước")

        X = self._prepare_X(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Số đặc trưng không khớp")

        return np.array([
            self._predict_one(sample)
            for sample in X
        ])

