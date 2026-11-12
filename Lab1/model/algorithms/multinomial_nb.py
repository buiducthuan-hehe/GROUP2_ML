"""Multinomial Naive Bayes TU VIET: log prior + likelihood + smoothing.

Doi chieu docs/ML_algorithms/Muntinomial NB.md:
P(c | x) ty le P(c) * product_j P(j | c) ** x_j.
Dung log de tranh tran so. Ho tro vector TF-IDF >= 0 (sparse CSR).
"""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin


class MyMultinomialNB(ClassifierMixin, BaseEstimator):
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X = _validate_nonnegative(X)
        y = np.asarray(y).ravel()
        if len(y) != X.shape[0] or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X/y khong hop le")
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha phai > 0")
        self.classes_, positions = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        self.class_count_ = np.bincount(positions, minlength=len(self.classes_)).astype(float)
        self.class_log_prior_ = np.log(self.class_count_ / len(y))
        self.feature_count_ = np.vstack([
            np.asarray(X[positions == c].sum(axis=0)).ravel()
            for c in range(len(self.classes_))
        ])
        # Laplace / additive smoothing: P(j|c) = (count(c,j)+alpha)/(sum_j count(c,j)+alpha*V)
        smoothed = self.feature_count_ + self.alpha
        self.feature_log_prob_ = np.log(smoothed) - np.log(smoothed.sum(axis=1, keepdims=True))
        return self

    def decision_function(self, X):
        X = _validate_nonnegative(X)
        if not hasattr(self, "feature_log_prob_"):
            raise ValueError("Phai fit truoc predict")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("So cot dac trung khong khop")
        return np.asarray(X @ self.feature_log_prob_.T) + self.class_log_prior_

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def predict_proba(self, X):
        scores = self.decision_function(X)
        scores -= scores.max(axis=1, keepdims=True)
        p = np.exp(scores)
        return p / p.sum(axis=1, keepdims=True)


def _validate_nonnegative(X):
    if sparse.issparse(X):
        X = X.tocsr().astype(float)
        values = X.data
    else:
        X = np.asarray(X, dtype=float)
        values = X
    if X.ndim != 2 or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("X can la ma tran 2D khong am va huu han")
    return X


def create_model(alpha=1.0):
    return MyMultinomialNB(alpha=alpha)
