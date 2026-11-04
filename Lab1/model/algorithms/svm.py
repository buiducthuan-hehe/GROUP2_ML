"""Linear SVM tự cài đặt bằng SGD trên squared hinge loss + L2.

Phân loại nhị phân, tương thích vector TF-IDF thưa. Không gọi LinearSVC.
"""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class MyLinearSVM(ClassifierMixin, BaseEstimator):
    def __init__(self, C=1.0, learning_rate=0.2, max_iter=250,
                 batch_size=256, random_state=42):
        self.C = C
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y):
        if self.C <= 0 or self.learning_rate <= 0 or self.max_iter < 1 or self.batch_size < 1:
            raise ValueError('Tham số tối ưu phải dương')
        X = sparse.csr_matrix(X, dtype=float) if sparse.issparse(X) else np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or X.shape[0] != len(y) or X.shape[0] == 0:
            raise ValueError('X/y không hợp lệ')
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError('Chỉ hỗ trợ phân loại nhị phân')
        t = np.where(y == self.classes_[1], 1.0, -1.0)
        n, d = X.shape
        self.n_features_in_ = d
        self.coef_ = np.zeros((1, d), dtype=float)
        self.intercept_ = np.zeros(1, dtype=float)
        w = self.coef_[0]
        # Mục tiêu: 0.5||w||² + C * mean(max(0, 1-y*f(x))²)
        rng = np.random.default_rng(self.random_state)
        self.loss_history_ = []
        for epoch in range(self.max_iter):
            indices = rng.permutation(n)
            rate = self.learning_rate / np.sqrt(1 + epoch)
            for start in range(0, n, self.batch_size):
                ids = indices[start:start + self.batch_size]
                Xb, tb = X[ids], t[ids]
                margins = tb * (np.asarray(Xb @ w).ravel() + self.intercept_[0])
                hinge = np.maximum(0.0, 1.0 - margins)
                grad_mult = -2 * tb * hinge
                dw = w + self.C * np.asarray(Xb.T @ grad_mult).ravel() / len(ids)
                db = self.C * float(grad_mult.mean())
                w -= rate * dw
                self.intercept_[0] -= rate * db
            margins = t * (np.asarray(X @ w).ravel() + self.intercept_[0])
            loss = 0.5 * np.dot(w, w) + self.C * np.mean(np.maximum(0, 1 - margins) ** 2)
            self.loss_history_.append(float(loss))
        self.n_iter_ = np.array([self.max_iter])
        return self

    def decision_function(self, X):
        check_is_fitted(self, 'coef_')
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Số đặc trưng không khớp')
        return np.asarray(X @ self.coef_[0]).ravel() + self.intercept_[0]

    def predict(self, X):
        return self.classes_[(self.decision_function(X) >= 0).astype(int)]


def create_model():
    return MyLinearSVM()
