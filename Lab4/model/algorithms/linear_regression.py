"""LINEAR REGRESSION FROM SCRATCH – Bình phương tối thiểu.

Lý thuyết: docs/ML_algorithms/linear_regression.md.
Không sử dụng sklearn.linear_model.LinearRegression.
"""
import numpy as np
from Lab4.model.algorithms._validation import prepare_X, prepare_y, require_fitted


class MyLinearRegression:
    """Tìm w, b sao cho tổng bình phương sai số nhỏ nhất."""

    def __init__(self):
        # Parameter chỉ được xác định sau khi huấn luyện.
        self.coef_ = None
        self.intercept_ = None
        self.n_features_in_ = None
        self.is_fitted_ = False

    @staticmethod
    def _add_bias(X):
        """Thêm cột 1: A = [1, X], kích thước (n, p+1)."""
        return np.column_stack((np.ones(len(X)), X))

    @staticmethod
    def _solve_parameters(A, y):
        """Giải Least Squares: theta = A^+ @ y.

        NumPy tính giả nghịch đảo Moore-Penrose bằng SVD,
        kể cả khi các cột của A phụ thuộc tuyến tính.
        theta[0] là bias, phần còn lại là vector trọng số.
        """
        return np.linalg.pinv(A) @ y

    def fit(self, X, y):
        """Training: X (n,p), y (n,) -> học p trọng số và 1 bias."""
        X = prepare_X(X)
        y = prepare_y(y, len(X))
        A = self._add_bias(X)
        params = self._solve_parameters(A, y)
        self.intercept_ = params[0]
        self.coef_ = params[1:]
        self.n_features_in_ = X.shape[1]
        self.is_fitted_ = True
        return self

    def predict(self, X):
        """Inference: y_hat = X @ w + b, trả vector (n,)."""
        require_fitted(self)
        X = prepare_X(X, self.n_features_in_)
        return X @ self.coef_ + self.intercept_


def build():
    """Khởi tạo mô hình cho pipeline Lab4."""
    return MyLinearRegression()
