"""Kiểm tra dữ liệu dùng chung cho các mô hình hồi quy."""
import numpy as np


def prepare_X(X, n_features=None):
    """Chuyển X thành ma trận số (n_samples, n_features)."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not all(X.shape):
        raise ValueError('X phải là ma trận 2 chiều không rỗng')
    if not np.isfinite(X).all():
        raise ValueError('X chứa NaN hoặc Infinity')
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError('Số đặc trưng không khớp mô hình')
    return X


def prepare_y(y, n_samples):
    """Chấp nhận vector hoặc ma trận một cột; không nhận nhiều mục tiêu."""
    y = np.asarray(y, dtype=float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1 or len(y) != n_samples or not np.isfinite(y).all():
        raise ValueError('y phải là vector hữu hạn, cùng số mẫu với X')
    return y


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} phải là số nguyên dương')


def require_fitted(model):
    if not getattr(model, 'is_fitted_', False):
        raise RuntimeError('Cần gọi fit() trước khi predict()')
