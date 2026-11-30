# MULTILAYER PERCEPTRON REGRESSOR – MẠNG NƠ-RON ĐA LỚP

## 1. PURPOSE – MỤC ĐÍCH

- Thuật toán **Supervised Learning**, thuộc mạng nơ-ron truyền thẳng (Feedforward Neural Network).
- Dùng dự đoán giá trị số bằng cách học quan hệ phi tuyến giữa 13 đặc trưng và giá nhà.
- Bản chất: nhiều lớp biến đổi dữ liệu; lan truyền ngược tính gradient để Adam cập nhật trọng số giảm MSE.

## 2. INPUT – ĐẦU VÀO

- **X_train:** Ma trận (323, 13), mỗi hàng là một mẫu, mỗi cột là một đặc trưng đã chuẩn hóa, ví dụ RM (số phòng trung bình), TAX (thuế), NOX (ô nhiễm).
- **y_train:** Vector (323,), giá trị nhà trung vị thực tế, đơn vị nghìn USD.
- **X_new:** Ma trận (n, 13), dữ liệu mới đã chuẩn hóa bằng scaler của tập train.
- **X_test, y_test:** 102 mẫu dùng để đánh giá, không dùng để học tham số.

**Chú thích:**
- **Neuron:** Đơn vị tính tổng có trọng số rồi áp dụng hàm kích hoạt.
- **Activation:** Hàm biến đổi đầu ra neuron; ReLU tạo tính phi tuyến.
- **X_val, y_val:** 81 mẫu theo dõi sai số sau mỗi epoch, không cập nhật trọng số.

## 3. OUTPUT – ĐẦU RA

- **Training:** Học 3 ma trận trọng số W và 3 vector bias b; lưu lịch sử loss, MAE, val_loss, val_mae trong `history_`.
- **Inference:** Đầu ra lớp cuối (n, 1) được chuyển thành vector (n,) bằng `ravel()`.
- Ví dụ: Một mẫu đầu vào 13 đặc trưng cho giá dự đoán 23.5 nghìn USD.

## 4. HOW IT WORKS – CÁCH HOẠT ĐỘNG

1. Khởi tạo kiến trúc 13 → 32 → 16 → 1. Hai lớp ẩn dùng ReLU, lớp cuối tuyến tính.
2. Khởi tạo W theo phân phối chuẩn có độ lệch chuẩn $\sqrt{2/n_{in}}$ (kiểu He); bias bằng 0.
3. Xáo trộn train mỗi epoch và chia mini-batch 32 mẫu.
4. Forward Propagation: tính đầu ra từng lớp.

$$A^{(0)}=X,\quad Z^{(l)}=A^{(l-1)}W^{(l)}+b^{(l)}$$

$$A^{(l)}=\max(0,Z^{(l)}),\quad l=1,2;\qquad \hat y=Z^{(3)}$$

5. Tính MSE của dự đoán và giá thật: $L=\frac1m\sum_i(\hat y_i-y_i)^2$.
6. Backpropagation: tính đạo hàm ở lớp cuối, truyền ngược qua các lớp ẩn bằng quy tắc dây chuyền.

$$\delta^{(3)}=\frac{2}{m}(\hat y-y)$$

$$\delta^{(l)}=(\delta^{(l+1)}(W^{(l+1)})^T)\odot\mathbf{1}_{Z^{(l)}>0}$$

$$\nabla_{W^{(l)}}L=(A^{(l-1)})^T\delta^{(l)},\qquad \nabla_{b^{(l)}}L=\sum_i\delta_i^{(l)}$$

7. Adam cập nhật từng tham số $p$ với gradient $g_t$ tại bước t:

$$m_t=0.9m_{t-1}+0.1g_t,\qquad v_t=0.999v_{t-1}+0.001g_t^2$$

$$\hat m_t=\frac{m_t}{1-0.9^t},\quad \hat v_t=\frac{v_t}{1-0.999^t}$$

$$p\leftarrow p-0.001\frac{\hat m_t}{\sqrt{\hat v_t}+10^{-8}}$$

8. Sau mỗi epoch, tính lại MSE và MAE trên toàn bộ train và validation; lặp đủ 100 epoch. Khi inference chỉ chạy forward.

**Trong đó:** W là ma trận trọng số, b là bias, Z là giá trị trước kích hoạt, A là giá trị sau kích hoạt, m là số mẫu trong batch, $\delta$ là gradient theo Z, $\odot$ là nhân từng phần tử; $m_t,v_t$ là moment bậc một và hai của Adam (khác với m là kích thước batch).

**Ví dụ ReLU:** Z = -2 cho đầu ra 0; Z = 3 cho đầu ra 3. Gradient ReLU trong code bằng 1 khi Z > 0, ngược lại bằng 0.

**Kích thước tham số:** W1 (13,32), b1 (1,32); W2 (32,16), b2 (1,16); W3 (16,1), b3 (1,1). Tổng $(13+1)32+(32+1)16+(16+1)1=993$ tham số.

## 5. DATA USED – DỮ LIỆU SỬ DỤNG

- Boston Housing: 506 mẫu, 13 đặc trưng và nhãn MEDV (giá trị nhà trung vị, nghìn USD).
- Chia 323 train, 81 validation, 102 test; random seed = 42.
- StandardScaler chỉ học trung bình và độ lệch chuẩn trên train, sau đó biến đổi các tập còn lại.
- Dữ liệu lịch sử có biến B gây vấn đề đạo đức; chỉ dùng cho bài tập, không dùng định giá thực tế.

- Chuẩn hóa đầu vào đặc biệt quan trọng cho gradient; validation chỉ dùng theo dõi, bản hiện tại không early stopping.

## 6. EVALUATION – ĐÁNH GIÁ

- **MAE:** Sai số tuyệt đối trung bình, cùng đơn vị với giá nhà.

$$MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|$$

- **MSE:** Trung bình bình phương sai số, phạt mạnh sai số lớn.

$$MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2$$

- **RMSE:** Căn bậc hai của MSE, cùng đơn vị với giá nhà.

$$RMSE=\sqrt{MSE}$$

- **R²:** Mức độ giải thích biến thiên của nhãn so với dự đoán bằng trung bình.

$$R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}$$

Trong đó $n$ là số mẫu, $y_i$ là giá thật, $\hat y_i$ là giá dự đoán và $\bar y$ là trung bình giá thật. MAE, MSE, RMSE càng nhỏ càng tốt; R² càng gần 1 càng tốt (có thể âm). So sánh cả bốn mô hình trên cùng 102 mẫu test.

- Kết quả lần chạy: MAE 2.551724, MSE 14.809923, RMSE 3.848366, R² 0.798048. Train loss giảm từ 473.9964 xuống 11.4785; validation loss từ 462.0092 xuống 17.8460. Khoảng cách train/validation cần theo dõi; chưa đủ để kết luận chắc chắn về overfitting.

## 7. THÀNH PHẦN QUAN TRỌNG

- **Parameter:** 993 trọng số và bias học được (gồm cả bias).
- **Hyperparameter:** 32 và 16 neuron ẩn, `learning_rate=0.001`, `epochs=100`, `batch_size=32`, `random_state=42`.
- **Adam:** beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8; moment khởi tạo 0.
- **Epoch:** Một lượt qua toàn bộ 323 mẫu; mỗi epoch có 11 batch (batch cuối 3 mẫu).
- `__init__()`: Khởi tạo W, b; `count_params()`: Đếm số tham số.
- `_forward()`: Tính A và Z; `_backward()`: Tính gradient của MSE.
- `fit()`: Xáo trộn, chia batch, cập nhật Adam, lưu lịch sử.
- `predict()`: Forward và chuyển kết quả thành vector; `build()`: Tạo `MyMLPRegressor`.
- **Source:** [`mlp.py`](../../model/algorithms/mlp.py).


**Cấu trúc code sau chuẩn hóa:** `_initialize_parameters()`, `_relu()`, `_relu_gradient()`, `_adam_step()` và `_metrics()` tách riêng các công thức; mỗi lần fit khởi tạo lại từ seed. `predict()` cho phép đọc đầu ra mạng chưa huấn luyện để kiểm tra gradient. Các hàm `prepare_X()` và `prepare_y()` trong `_validation.py` kiểm tra shape và giá trị hữu hạn.
