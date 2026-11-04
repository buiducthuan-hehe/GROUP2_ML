"""Binary Logistic Regression tự cài đặt bằng mini-batch Gradient Descent.

Không dùng sklearn.linear_model.LogisticRegression. Hàm mất mát là binary
cross-entropy + L2. X hỗ trợ scipy sparse (đầu ra TF-IDF).
"""
import numpy as np
from scipy.special import expit
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class MyLogisticRegression(ClassifierMixin, BaseEstimator):
    def __init__(self, C=1.0, learning_rate=0.5, max_iter=200, batch_size=256,
                 random_state=42):
        self.C = C
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y):
        if self.C <= 0 or self.learning_rate <= 0 or self.max_iter < 1 or self.batch_size < 1:
            raise ValueError('C, learning_rate, max_iter, batch_size phải dương')
        X = sparse.csr_matrix(X, dtype=float) if sparse.issparse(X) else np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or X.shape[0] != len(y) or X.shape[0] == 0:
            raise ValueError('X/y không hợp lệ')
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError('Ví dụ này chỉ hỗ trợ phân loại nhị phân')
        target = (y == self.classes_[1]).astype(float)
        n, d = X.shape
        self.n_features_in_ = d
        self.coef_ = np.zeros((1, d), dtype=float)
        self.intercept_ = np.zeros(1, dtype=float)
        w = self.coef_[0]
        # Chính quy hóa L2 tự viết (khác tỷ lệ C của sklearn)
        reg = 1.0 / (self.C * n)
        rng = np.random.default_rng(self.random_state)
        self.loss_history_ = []
        for epoch in range(self.max_iter):
            indices = rng.permutation(n)
            rate = self.learning_rate / np.sqrt(1.0 + epoch * 0.02)
            for start in range(0, n, self.batch_size):
                ids = indices[start:start + self.batch_size]
                Xb = X[ids]
                t = target[ids]
                p = expit(np.asarray(Xb @ w).ravel() + self.intercept_[0])
                error = p - t
                dw = np.asarray(Xb.T @ error).ravel() / len(ids) + reg * w
                db = float(error.mean())
                w -= rate * dw
                self.intercept_[0] -= rate * db
            z = np.asarray(X @ w).ravel() + self.intercept_[0]
            loss = float(np.mean(np.logaddexp(0, z) - target * z) + 0.5 * reg * np.dot(w, w))
            self.loss_history_.append(loss)
        self.n_iter_ = np.array([self.max_iter])
        return self

    def decision_function(self, X):
        check_is_fitted(self, 'coef_')
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Số đặc trưng không khớp')
        return np.asarray(X @ self.coef_[0]).ravel() + self.intercept_[0]

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) >= 0).astype(int)]


def create_model():
    return MyLogisticRegression()
