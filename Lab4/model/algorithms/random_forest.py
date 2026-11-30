"""RANDOM FOREST REGRESSOR FROM SCRATCH – Bootstrap + Bagging.
Tái sử dụng cây quyết định tự xây dựng, không dùng sklearn.ensemble.
Lý thuyết: docs/ML_algorithms/random_forest.md.
"""
import numpy as np
from Lab4.config import SEED
from Lab4.model.algorithms.decision_tree import MyDecisionTreeRegressor
from Lab4.model.algorithms._validation import prepare_X, prepare_y, positive_int, require_fitted


class MyRandomForestRegressor:
    def __init__(self, n_estimators=100, random_state=SEED, max_depth=8,
                 min_samples_split=10, min_samples_leaf=5, max_features='sqrt'):
        # Hyperparameter: số cây, độ sâu, số mẫu tối thiểu và số cột xét.
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.trees_ = []
        self.is_fitted_ = False

    @staticmethod
    def _bootstrap_sample(X, y, rng):
        """Lấy n chỉ số có hoàn lại; cùng chỉ số cho X và y."""
        indices = rng.integers(0, len(X), len(X))
        return X[indices], y[indices]

    def _build_tree(self, X, y, rng):
        """Tạo mẫu bootstrap rồi huấn luyện một cây độc lập.

        Seed riêng giúp mỗi cây chọn đặc trưng khác nhau tại các nút.
        Không huấn luyện cây mới dựa trên sai số của cây trước.
        """
        X_sample, y_sample = self._bootstrap_sample(X, y, rng)
        tree = MyDecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=int(rng.integers(2**31)),
        )
        return tree.fit(X_sample, y_sample)

    def fit(self, X, y):
        """Training: tạo và lưu n_estimators cây hồi quy."""
        positive_int(self.n_estimators, 'n_estimators')
        X = prepare_X(X)
        y = prepare_y(y, len(X))
        rng = np.random.default_rng(self.random_state)
        trees = []
        for _ in range(self.n_estimators):
            trees.append(self._build_tree(X, y, rng))
        self.trees_ = trees
        self.n_features_in_ = X.shape[1]
        self.is_fitted_ = True
        return self

    def predict(self, X):
        """Inference: ma trận (số cây, số mẫu), lấy trung bình theo cây."""
        require_fitted(self)
        X = prepare_X(X, self.n_features_in_)
        predictions = np.array([tree.predict(X) for tree in self.trees_])
        return np.mean(predictions, axis=0)


def build():
    return MyRandomForestRegressor()
