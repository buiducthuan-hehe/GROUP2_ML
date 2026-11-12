"""Complement Naive Bayes tu hien thuc cho bai toan Spam/Ham.

Chi su dung NumPy/SciPy cho phep tinh; sklearn.base chi cung cap giao dien
(BaseEstimator, ClassifierMixin) de su dung voi Pipeline/GridSearchCV.
Khong goi sklearn.naive_bayes.ComplementNB.
"""

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin


class MyComplementNB(ClassifierMixin, BaseEstimator):
    """Complement Naive Bayes ho tro ma tran dac trung khong am, ke ca TF-IDF.

    Parameters
    ----------
    alpha : float, default=1.0
        He so lam tron (additive smoothing), phai > 0.
    norm : bool, default=False
        Co chuan hoa trong so theo tong log hay khong.
    """

    def __init__(self, alpha=1.0, norm=False):
        # Sieu tham so: sklearn GridSearchCV co the dieu chinh clf__alpha.
        self.alpha = alpha
        self.norm = norm

    @staticmethod
    def _validate_X(X):
        """Dua X ve ma tran 2 chieu; giu dang thua (sparse) neu co."""
        if sparse.issparse(X):
            X = X.tocsr().astype(np.float64)
            values = X.data
        else:
            X = np.asarray(X, dtype=np.float64)
            values = X
        if X.ndim != 2:
            raise ValueError("X phai la ma tran 2 chieu (n_samples, n_features).")
        if not np.all(np.isfinite(values)):
            raise ValueError("X chua NaN hoac vo cuc.")
        if np.any(values < 0):
            raise ValueError("ComplementNB yeu cau dac trung khong am (vi du TF-IDF).")
        return X

    def fit(self, X, y):
        """Tu hoc thong ke va trong so cua tung lop tu X_train, y_train."""
        X = self._validate_X(X)
        y = np.asarray(y).ravel()
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("Khong the huan luyen voi ma tran X rong.")
        if y.shape[0] != X.shape[0]:
            raise ValueError("So dong X va so nhan y phai bang nhau.")
        if not np.isscalar(self.alpha) or not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha phai la mot so duong.")

        # 1. Xac dinh cac lop (0=ham, 1=spam) va ma hoa vi tri lop.
        self.classes_, class_index = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("Can it nhat 2 lop de huan luyen ComplementNB.")
        n_classes = len(self.classes_)
        self.n_features_in_ = X.shape[1]

        # 2. Dem so mau va tong gia tri dac trung thuoc tung lop.
        self.class_count_ = np.bincount(class_index, minlength=n_classes).astype(float)
        self.feature_count_ = np.zeros((n_classes, self.n_features_in_), dtype=float)
        for i in range(n_classes):
            # X co the la ma tran sparse: chi tinh tong theo cot, khong bien
            # toan bo du lieu thanh ma tran dense.
            self.feature_count_[i] = np.asarray(X[class_index == i].sum(axis=0)).ravel()

        # 3. Complement cua lop c = TONG TAT CA lop - lop c.
        feature_total = self.feature_count_.sum(axis=0)
        complement_count = feature_total[np.newaxis, :] - self.feature_count_

        # 4. Smoothing de khong co xac suat dac trung bang 0.
        smoothed = complement_count + float(self.alpha)

        # 5. P(feature_j | complement(c)) = smoothed_j / sum(smoothed).
        complement_prob = smoothed / smoothed.sum(axis=1, keepdims=True)
        log_prob = np.log(complement_prob)

        # 6. Tinh trong so de so sanh: lop co bang chung complement it hon
        # se duoc diem lon hon. Norm=False phu hop sklearn ComplementNB.
        if self.norm:
            self.feature_log_prob_ = log_prob / log_prob.sum(axis=1, keepdims=True)
        else:
            self.feature_log_prob_ = -log_prob

        return self

    def _check_fitted(self):
        if not hasattr(self, "feature_log_prob_"):
            raise RuntimeError("Can goi fit(X_train, y_train) truoc khi predict().")

    def decision_function(self, X):
        """Diem quyet dinh (n_samples, n_classes), KHONG phai xac suat."""
        self._check_fitted()
        X = self._validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("So dac trung X moi khong khop tap train.")
        return np.asarray(X @ self.feature_log_prob_.T)

    def predict(self, X):
        """Chon nhan cua lop co diem complement cao nhat."""
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        """Softmax diem complement; KHONG bao dam xac suat hieu chuan."""
        scores = self.decision_function(X)
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def create_model(alpha=1.0, norm=False):
    """Giu giao dien cua source cu de model_zoo() de dang su dung lai."""
    return MyComplementNB(alpha=alpha, norm=norm)
