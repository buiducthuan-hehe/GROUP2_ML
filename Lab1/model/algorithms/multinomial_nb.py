"""Multinomial Naive Bayes tự cài đặt: prior, Laplace smoothing, likelihood.

Không gọi sklearn.naive_bayes. Tương thích dữ liệu TF-IDF thưa (scipy.sparse).
"""
import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class MyMultinomialNB(ClassifierMixin, BaseEstimator):
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        if self.alpha <= 0:
            raise ValueError('alpha phải > 0')
        X = sparse.csr_matrix(X) if sparse.issparse(X) else np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or len(y) != X.shape[0]:
            raise ValueError('Kích thước X/y không tương thích')
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError('X phải có dữ liệu và đặc trưng')
        if (X.data if sparse.issparse(X) else X).min(initial=0) < 0:
            raise ValueError('MultinomialNB cần đặc trưng không âm')
        self.classes_, inverse = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError('Cần ít nhất hai lớp')
        self.class_count_ = np.bincount(inverse, minlength=len(self.classes_)).astype(float)
        self.class_log_prior_ = np.log(self.class_count_ / len(y))
        counts = []
        for i in range(len(self.classes_)):
            counts.append(np.asarray(X[inverse == i].sum(axis=0)).ravel())
        self.feature_count_ = np.vstack(counts)
        smoothed = self.feature_count_ + self.alpha
        self.feature_log_prob_ = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        self.n_features_in_ = X.shape[1]
        return self

    def _log_scores(self, X):
        check_is_fitted(self, 'feature_log_prob_')
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Số đặc trưng đầu vào không đúng')
        return np.asarray(X @ self.feature_log_prob_.T) + self.class_log_prior_

    def predict(self, X):
        return self.classes_[np.argmax(self._log_scores(X), axis=1)]

    def predict_log_proba(self, X):
        scores = self._log_scores(X)
        return scores - logsumexp(scores, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))


def create_model():
    return MyMultinomialNB()
