"""DECISION TREE REGRESSOR FROM SCRATCH – cây hồi quy dùng SSE.
Lý thuyết: docs/ML_algorithms/decision_tree.md.
"""
import numpy as np
from Lab4.config import SEED
from Lab4.model.algorithms._validation import prepare_X, prepare_y, positive_int, require_fitted


class MyDecisionTreeRegressor:
    def __init__(self, max_depth=8, min_samples_split=10,
                 min_samples_leaf=5, max_features=None, random_state=SEED):
        # Hyperparameter kiểm soát độ phức tạp và tính ngẫu nhiên.
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.tree_ = None
        self.is_fitted_ = False

    @staticmethod
    def _sse(y):
        """SSE = tổng (y_i - mean(y))^2 tại một nút."""
        return float(np.sum((y - y.mean()) ** 2))

    def _feature_indices(self, p):
        """Chọn toàn bộ cột hoặc sqrt(p) cột ngẫu nhiên tại mỗi nút."""
        k = max(1, int(np.sqrt(p))) if self.max_features == 'sqrt' else p
        return self.rng.choice(p, k, replace=False) if k < p else range(p)

    def _candidate_splits(self, x, y):
        """Sắp xếp một đặc trưng, tìm ngưỡng hợp lệ và SSE hai nút con.

        Với nhóm n mẫu: SSE = sum(y^2) - sum(y)^2 / n.
        Tổng tích lũy giúp tính tất cả ứng viên mà không cần chia lại y.
        """
        order = np.argsort(x)
        x, t = x[order], y[order]
        n = len(t)
        i = np.arange(self.min_samples_leaf, n - self.min_samples_leaf + 1)
        # Chỉ chia giữa hai giá trị khác nhau, đủ mẫu ở mỗi lá.
        i = i[x[i-1] < x[i]]
        if not len(i):
            return np.array([]), np.array([])
        s = np.cumsum(t)
        q = np.cumsum(t * t)
        errors = q[i-1]-s[i-1]**2/i + q[-1]-q[i-1]-(s[-1]-s[i-1])**2/(n-i)
        thresholds = (x[i-1] + x[i]) / 2
        return thresholds, errors

    def _best_split(self, X, y):
        """Chọn cột và ngưỡng làm giảm SSE nhiều nhất."""
        best = None
        score = self._sse(y)
        for j in self._feature_indices(X.shape[1]):
            thresholds, errors = self._candidate_splits(X[:, j], y)
            if not len(errors):
                continue
            a = np.argmin(errors)
            if errors[a] < score - 1e-10:
                score = errors[a]
                best = (j, thresholds[a])
        return best

    def _should_stop(self, y, depth):
        """Dừng nếu đạt độ sâu hoặc không còn đủ mẫu để chia."""
        return (depth >= self.max_depth or
                len(y) < max(self.min_samples_split, 2*self.min_samples_leaf))

    def _grow(self, X, y, depth):
        """Xây cây đệ quy. Nút lá lưu mean(y); nút chia lưu tuple."""
        value = float(y.mean())
        if self._should_stop(y, depth):
            return value
        split = self._best_split(X, y)
        if split is None:
            return value
        j, threshold = split
        left = X[:, j] <= threshold
        left_node = self._grow(X[left], y[left], depth+1)
        right_node = self._grow(X[~left], y[~left], depth+1)
        return (j, threshold, left_node, right_node)

    def fit(self, X, y):
        """Training: kiểm tra dữ liệu, xây cây từ nút gốc."""
        for name in ('max_depth', 'min_samples_split', 'min_samples_leaf'):
            positive_int(getattr(self, name), name)
        if self.max_features not in (None, 'sqrt'):
            raise ValueError('max_features phải là None hoặc sqrt')
        X = prepare_X(X)
        y = prepare_y(y, len(X))
        self.rng = np.random.default_rng(self.random_state)
        self.tree_ = self._grow(X, y, 0)
        self.n_features_in_ = X.shape[1]
        self.is_fitted_ = True
        return self

    def _predict_one(self, x):
        """Inference một mẫu: duyệt trái/phải đến khi gặp lá."""
        node = self.tree_
        while isinstance(node, tuple):
            j, threshold, left, right = node
            node = left if x[j] <= threshold else right
        return node

    def predict(self, X):
        """Dự đoán mỗi dòng, trả vector giá nhà."""
        require_fitted(self)
        X = prepare_X(X, self.n_features_in_)
        return np.array([self._predict_one(x) for x in X])


def build():
    return MyDecisionTreeRegressor()
