"""MLP REGRESSOR FROM SCRATCH – NumPy, ReLU, MSE và Adam.
Kiến trúc 13 -> 32 -> 16 -> 1. Không sử dụng TensorFlow/Keras.
Lý thuyết: docs/ML_algorithms/mlp.md.
"""
import numpy as np
from Lab4.config import SEED, EPOCHS, BATCH_SIZE
from Lab4.model.algorithms._validation import prepare_X, prepare_y, positive_int, require_fitted


class MyMLPRegressor:
    def __init__(self, n_features=13, random_state=SEED, learning_rate=0.001):
        positive_int(n_features, 'n_features')
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('learning_rate phải dương và hữu hạn')
        self.n_features = n_features
        self.random_state = random_state
        self.learning_rate = learning_rate
        self.layer_sizes = [n_features, 32, 16, 1]
        self.is_fitted_ = False
        self._initialize_parameters()

    def _initialize_parameters(self):
        """Khởi tạo He: W ~ N(0, 2/fan_in), bias bằng 0."""
        rng = np.random.default_rng(self.random_state)
        self.W = []
        self.b = []
        for a, b in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            self.W.append(rng.normal(0, np.sqrt(2/a), (a, b)))
            self.b.append(np.zeros((1, b)))

    def count_params(self):
        """Đếm toàn bộ phần tử trọng số và bias (993 với 13 đầu vào)."""
        return sum(p.size for p in self.W + self.b)

    @staticmethod
    def _relu(z):
        """ReLU(z) = max(0,z)."""
        return np.maximum(z, 0)

    @staticmethod
    def _relu_gradient(z):
        """Đạo hàm ReLU: 1 nếu z > 0, ngược lại 0."""
        return z > 0

    def _forward(self, X):
        """Forward propagation: Z = A_prev @ W + b.

        Hai lớp ẩn dùng ReLU; lớp cuối dùng Linear để hồi quy.
        Lưu A và Z của từng lớp cho Backpropagation.
        """
        a, z = [X], []
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            z.append(a[-1] @ w + b)
            a.append(self._relu(z[-1]) if i < len(self.W)-1 else z[-1])
        return a, z

    def _backward(self, a, z, y):
        """Backpropagation: đạo hàm MSE rồi áp dụng chain rule.

        delta = 2*(y_hat-y)/n; dW = A_prev.T @ delta;
        db = tổng delta theo batch. Truyền ngược qua W.T và ReLU'.
        Thứ tự gradient phải khớp self.W + self.b cho Adam.
        """
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        delta = 2 * (a[-1] - y) / len(y)
        n_layers = len(self.W)
        dw, db = [None]*n_layers, [None]*n_layers
        for i in reversed(range(n_layers)):
            dw[i] = a[i].T @ delta
            db[i] = delta.sum(axis=0, keepdims=True)
            if i:
                delta = (delta @ self.W[i].T) * self._relu_gradient(z[i-1])
        return dw + db

    def _adam_step(self, params, grads, m, v, t):
        """Adam: moment bậc 1, bậc 2, hiệu chỉnh bias và cập nhật.

        beta1=0.9, beta2=0.999, epsilon=1e-8.
        t là số bước cập nhật batch, không phải số epoch.
        """
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = .9*m[i] + .1*g
            v[i] = .999*v[i] + .001*g*g
            m_hat = m[i] / (1-.9**t)
            v_hat = v[i] / (1-.999**t)
            p -= self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)

    def _predict_values(self, X):
        return self._forward(X)[0][-1].ravel()

    def _metrics(self, X, y):
        """Tính MSE và MAE trên toàn bộ tập được truyền vào."""
        err = self._predict_values(X) - y.ravel()
        return float(np.mean(err**2)), float(np.mean(abs(err)))

    def fit(self, X, y, validation_data=None, epochs=EPOCHS,
            batch_size=BATCH_SIZE, verbose=1):
        """Training: xáo trộn, chia mini-batch, forward, backward, Adam.

        Validation chỉ để theo dõi, không tham gia cập nhật trọng số.
        Mỗi lần fit bắt đầu lại từ cùng seed để tái lập thực nghiệm.
        """
        positive_int(epochs, 'epochs')
        positive_int(batch_size, 'batch_size')
        X = prepare_X(X, self.n_features)
        y = prepare_y(y, len(X)).reshape(-1, 1)
        if validation_data is not None:
            X_val = prepare_X(validation_data[0], self.n_features)
            y_val = prepare_y(validation_data[1], len(X_val))
        self.is_fitted_ = False
        self._initialize_parameters()
        rng = np.random.default_rng(self.random_state)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        self.history_ = {k: [] for k in ('loss','mae','val_loss','val_mae')}
        for epoch in range(epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), batch_size):
                idx = order[start:start+batch_size]
                a, z = self._forward(X[idx])
                grads = self._backward(a, z, y[idx])
                t += 1
                self._adam_step(params, grads, m, v, t)
            loss, mae = self._metrics(X, y)
            val_loss, val_mae = (self._metrics(X_val, y_val) if validation_data is not None
                                 else (float('nan'), float('nan')))
            if not np.isfinite(loss):
                raise FloatingPointError('Loss không hữu hạn; kiểm tra dữ liệu và learning rate')
            for key, value in zip(self.history_, (loss, mae, val_loss, val_mae)):
                self.history_[key].append(value)
            if verbose and (epoch == 0 or (epoch+1)%10 == 0):
                print(f'Epoch {epoch+1}/{epochs} - loss: {loss:.4f} - val_loss: {val_loss:.4f}')
        self.is_fitted_ = True
        return self

    def predict(self, X):
        """Forward trên dữ liệu mới; không thay đổi trọng số.
        Cho phép kiểm tra đầu ra mạng vừa khởi tạo (gradient check).
        """
        X = prepare_X(X, self.n_features)
        return self._predict_values(X)


def build(n_features=13):
    return MyMLPRegressor(n_features)
