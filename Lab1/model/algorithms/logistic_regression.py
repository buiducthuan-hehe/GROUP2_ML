"""Logistic Regression nhi phan TU VIET, SGD mini-batch voi NumPy/SciPy.

Doi chieu docs/ML_algorithms/Logistic Regression.md:
z = Xw+b; p = sigmoid(z); cross-entropy; gradient; cap nhat w,b.
C la nghich dao he so L2 (lon C => phat nhe hon).
"""
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin


class MyLogisticRegression(ClassifierMixin, BaseEstimator):
    def __init__(self, C=1.0, learning_rate=0.3, max_iter=400, batch_size=256,
                 random_state=42):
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
            raise ValueError("MyLogisticRegression danh cho 2 lop")
        if self.C <= 0 or self.learning_rate <= 0 or self.max_iter < 1 or self.batch_size < 1:
            raise ValueError("C, learning_rate, max_iter, batch_size phai duong")
        targets = (y == self.classes_[1]).astype(float)
        n, d = X.shape
        self.n_features_in_ = d
        self.coef_ = np.zeros((1, d), dtype=float)
        self.intercept_ = np.zeros(1, dtype=float)
        rng = np.random.default_rng(self.random_state)
        w = self.coef_[0]
        b = 0.0
        # lambda=1/C. Regularization KHONG ap dung cho bias.
        lam = 1.0 / float(self.C)
        for epoch in range(int(self.max_iter)):
            for idx in np.array_split(rng.permutation(n), max(1, int(np.ceil(n / self.batch_size)))):
                Xi, yi = X[idx], targets[idx]
                p = expit(np.asarray(Xi @ w).ravel() + b)
                error = p - yi
                # dao ham log-loss trung binh + L2
                dw = np.asarray(Xi.T @ error).ravel() / len(idx) + lam * w / n
                db = float(error.mean())
                # buoc nho giam dan de on dinh
                step = self.learning_rate / np.sqrt(1.0 + 0.01 * epoch)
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

    def predict_proba(self, X):
        positive = expit(self.decision_function(X))
        return np.column_stack([1 - positive, positive])

    def predict(self, X):
        p = self.predict_proba(X)[:, 1]
        return self.classes_[(p >= 0.5).astype(int)]


def _matrix(X):
    X = X.tocsr().astype(float) if sparse.issparse(X) else np.asarray(X, dtype=float)
    values = X.data if sparse.issparse(X) else X
    if X.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("X phai la ma tran 2D huu han")
    return X


def create_model(C=1.0, learning_rate=0.3, max_iter=400, batch_size=256, random_state=42):
    return MyLogisticRegression(C=C, learning_rate=learning_rate, max_iter=max_iter,
                                batch_size=batch_size, random_state=random_state)
