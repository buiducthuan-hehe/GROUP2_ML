# LINEAR REGRESSION – HỒI QUY TUYẾN TÍNH

## 1. PURPOSE – MỤC ĐÍCH

- Thuật toán **Supervised Learning**, thuộc bài toán Regression.
- Bản chất: tìm tổ hợp tuyến tính của các đặc trưng sao cho tổng bình phương sai số nhỏ nhất.
- **Ví dụ:** Khi số phòng tăng, giá dự đoán có thể tăng nếu hệ số RM dương và các đặc trưng khác giữ nguyên.

## 2. INPUT – ĐẦU VÀO

- **X_train:** Ma trận (323, 13), mỗi hàng là một mẫu, mỗi cột là một đặc trưng đã chuẩn hóa, ví dụ RM (số phòng trung bình), TAX (thuế), NOX (ô nhiễm).
- **y_train:** Vector (323,), giá trị nhà trung vị thực tế, đơn vị nghìn USD.
- **X_new:** Ma trận (n, 13), dữ liệu mới đã chuẩn hóa bằng scaler của tập train.
- **X_test, y_test:** 102 mẫu dùng để đánh giá, không dùng để học tham số.

**Chú thích:**
- **Feature:** Đặc trưng đầu vào.
- **Weight:** Hệ số ảnh hưởng của một đặc trưng trong mô hình.
- **Bias:** Hệ số chặn, giá dự đoán khi mọi đặc trưng chuẩn hóa bằng 0.

## 3. OUTPUT – ĐẦU RA

- **Training:** Học vector trọng số `coef_` gồm 13 phần tử và hệ số `intercept_`.
- **Inference:** Trả về vector (n,) giá dự đoán; một mẫu cho một giá trị số.
- **Ví dụ:** Kết quả 24.5 tương ứng 24.500 USD theo đơn vị của dataset.

## 4. HOW IT WORKS – CÁCH HOẠT ĐỘNG

1. Nhận X và y; thêm cột 1 vào X để tạo ma trận A kích thước (323, 14).
2. Tìm vector tham số làm nhỏ nhất tổng bình phương sai số.
3. Dùng giả nghịch đảo Moore–Penrose (SVD) để giải trực tiếp.
4. Tách phần tử đầu thành bias, 13 phần tử còn lại thành trọng số.
5. Khi dự đoán, nhân X mới với trọng số rồi cộng bias.

$$\hat y_i=\sum_{j=1}^{13}w_jx_{ij}+b$$

$$\theta^*=\arg\min_\theta\|A\theta-y\|_2^2,\qquad \theta^*=A^+y$$

Trong đó $x_{ij}$ là đặc trưng j của mẫu i; $w_j$ là trọng số; $b$ là bias; $\theta=[b,w_1,\ldots,w_{13}]^T$; $A^+$ là giả nghịch đảo. Cách giải vẫn dùng được khi các cột phụ thuộc tuyến tính.

**Ví dụ:** Với hai đặc trưng chuẩn hóa 1 và 2, trọng số 3 và -1, bias 20, dự đoán là 21 (nghìn USD). Đây chỉ là minh họa.

## 5. DATA USED – DỮ LIỆU SỬ DỤNG

- Boston Housing: 506 mẫu, 13 đặc trưng và nhãn MEDV (giá trị nhà trung vị, nghìn USD).
- Chia 323 train, 81 validation, 102 test; random seed = 42.
- StandardScaler chỉ học trung bình và độ lệch chuẩn trên train, sau đó biến đổi các tập còn lại.
- Dữ liệu lịch sử có biến B gây vấn đề đạo đức; chỉ dùng cho bài tập, không dùng định giá thực tế.

- Phù hợp làm baseline; có thể underfit nếu quan hệ thực tế phi tuyến.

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

- Kết quả lần chạy đã cung cấp: MAE 3.225382, MSE 25.102077, RMSE 5.010197, R² 0.657701.

## 7. THÀNH PHẦN QUAN TRỌNG

- **Parameter:** 13 trọng số và 1 bias được học từ dữ liệu.
- **Hyperparameter:** Không có learning rate hoặc epochs trong bản giải trực tiếp này.
- `fit(X, y)`: Tạo A, tính `np.linalg.pinv(A) @ y` và lưu tham số.
- `predict(X)`: Tính `X @ coef_ + intercept_`.
- `build()`: Tạo đối tượng `MyLinearRegression`.
- **Source:** [`linear_regression.py`](../../model/algorithms/linear_regression.py).


**Cấu trúc code sau chuẩn hóa:** `_add_bias()` và `_solve_parameters()` tách riêng hai bước tính toán; `__init__()` khởi tạo trạng thái chưa huấn luyện. Các hàm `prepare_X()` và `prepare_y()` trong `_validation.py` kiểm tra shape và giá trị hữu hạn.
