"""Linear SVM nhi phan TU VIET tu squared hinge loss va gradient descent.

Doi chieu docs/ML_algorithms/Linear_SVM.md:
score = Xw + b, margin = y*score; loss = max(0, 1-margin)^2.
C dieu khien do phat loi, w L2 tao bien phan cach lon.
"""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin


class MyLinearSVM(ClassifierMixin, BaseEstimator):
    def __init__(self, C=1.0, learning_rate=0.15, max_iter=500,
                 batch_size=256, random_state=42):
        self.C = C
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y):
        X = _matrix(X)
        y = np.asarray(y).ravel()
        if X.shape[0] != len(y) or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X/y rong hoac khac so dong")
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("MyLinearSVM danh cho 2 lop")
        if self.C <= 0 or self.learning_rate <= 0 or self.max_iter < 1 or self.batch_size < 1:
            raise ValueError("C, learning_rate, max_iter, batch_size phai duong")
        t = np.where(y == self.classes_[1], 1., -1.)
        n, d = X.shape
        self.n_features_in_ = d
        self.coef_ = np.zeros((1, d), dtype=float)
        self.intercept_ = np.zeros(1, dtype=float)
        w = self.coef_[0]
        b = 0.0
        rng = np.random.default_rng(self.random_state)
        # Toi uu J = 0.5||w||^2 + C * mean(max(0, 1-y*f(x))^2)
        for epoch in range(int(self.max_iter)):
            for idx in np.array_split(rng.permutation(n), max(1, int(np.ceil(n / self.batch_size)))):
                Xi, yi = X[idx], t[idx]
                margin = yi * (np.asarray(Xi @ w).ravel() + b)
                violations = np.maximum(0., 1. - margin)
                factors = -2.0 * self.C * violations * yi / len(idx)
                dw = w + np.asarray(Xi.T @ factors).ravel()
                db = float(factors.sum())
                step = self.learning_rate / np.sqrt(1.0 + 0.02 * epoch)
                w -= step * dw
                b -= step * db
        self.intercept_[0] = b
        self.n_iter_ = np.array([self.max_iter])
        return self

    def decision_function(self, X):
        X = _matrix(X)
        if not hasattr(self, "coef_") or X.shape[1] != self.n_features_in_:
            raise ValueError("Chua fit hoac so dac trung khong khop")
        return np.asarray(X @ self.coef_[0]).ravel() + self.intercept_[0]

    def predict(self, X):
        return self.classes_[(self.decision_function(X) >= 0).astype(int)]


def _matrix(X):
    X = X.tocsr().astype(float) if sparse.issparse(X) else np.asarray(X, dtype=float)
    values = X.data if sparse.issparse(X) else X
    if X.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("X phai la ma tran 2D huu han")
    return X


def create_model(C=1.0, learning_rate=0.15, max_iter=500, batch_size=256, random_state=42):
    return MyLinearSVM(C=C, learning_rate=learning_rate, max_iter=max_iter,
                       batch_size=batch_size, random_state=random_state)
