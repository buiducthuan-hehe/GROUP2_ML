# RANDOM FOREST REGRESSOR – RỪNG NGẪU NHIÊN HỒI QUY

## 1. PURPOSE – MỤC ĐÍCH

- Thuật toán **Supervised Learning**, thuộc nhóm **Ensemble Learning** (học tổ hợp).
- Bản chất: xây dựng nhiều cây trên các mẫu và tập đặc trưng ngẫu nhiên, sau đó lấy trung bình dự đoán để giảm phương sai so với cây đơn.
- **Ví dụ:** Ba cây dự đoán 20, 25, 30 nghìn USD thì dự đoán trung bình là 25.

## 2. INPUT – ĐẦU VÀO

- **X_train:** Ma trận (323, 13), mỗi hàng là một mẫu, mỗi cột là một đặc trưng đã chuẩn hóa, ví dụ RM (số phòng trung bình), TAX (thuế), NOX (ô nhiễm).
- **y_train:** Vector (323,), giá trị nhà trung vị thực tế, đơn vị nghìn USD.
- **X_new:** Ma trận (n, 13), dữ liệu mới đã chuẩn hóa bằng scaler của tập train.
- **X_test, y_test:** 102 mẫu dùng để đánh giá, không dùng để học tham số.

**Chú thích:**
- **Bootstrap:** Lấy mẫu ngẫu nhiên có hoàn lại.
- **Bagging:** Huấn luyện nhiều mô hình trên các mẫu bootstrap rồi tổng hợp kết quả.
- **Feature subsampling:** Chọn ngẫu nhiên một số cột tại mỗi nút.

## 3. OUTPUT – ĐẦU RA

- **Training:** Danh sách `trees_` gồm 100 cây Decision Tree đã học.
- **Inference:** Lấy trung bình dự đoán của các cây, trả vector (n,).

## 4. HOW IT WORKS – CÁCH HOẠT ĐỘNG

1. Nhận X_train, y_train; khởi tạo bộ sinh số ngẫu nhiên.
2. Với mỗi cây, lấy 323 chỉ số có hoàn lại từ 323 mẫu train.
3. Tạo một Decision Tree tự triển khai; mỗi nút chỉ xét $\lfloor\sqrt{13}\rfloor=3$ đặc trưng ngẫu nhiên.
4. Huấn luyện cây trên mẫu bootstrap bằng tiêu chí SSE giống Decision Tree.
5. Lặp đến đủ 100 cây, lưu vào `trees_`.
6. Khi dự đoán, cho mẫu đi qua từng cây rồi tính trung bình.

$$\hat y(x)=\frac{1}{T}\sum_{t=1}^{T}h_t(x)$$

Trong đó T là số cây (100), $h_t(x)$ là giá dự đoán từ cây t, $\hat y(x)$ là dự đoán cuối cùng. Các cây không học phần sai số của cây trước như Gradient Boosting.

**Ví dụ:** Bootstrap có thể lấy các chỉ số [0, 2, 2, 3], trong đó mẫu 2 lặp lại.

## 5. DATA USED – DỮ LIỆU SỬ DỤNG

- Boston Housing: 506 mẫu, 13 đặc trưng và nhãn MEDV (giá trị nhà trung vị, nghìn USD).
- Chia 323 train, 81 validation, 102 test; random seed = 42.
- StandardScaler chỉ học trung bình và độ lệch chuẩn trên train, sau đó biến đổi các tập còn lại.
- Dữ liệu lịch sử có biến B gây vấn đề đạo đức; chỉ dùng cho bài tập, không dùng định giá thực tế.

- Phù hợp quan hệ phi tuyến; tốn tài nguyên hơn cây đơn.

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

- Kết quả lần chạy: MAE 2.240183, MSE 14.765014, RMSE 3.842527, R² 0.798660; tốt nhất trong bốn mô hình ở lần chạy này.

## 7. THÀNH PHẦN QUAN TRỌNG

- **Parameter:** Toàn bộ cấu trúc và giá trị lá của các cây đã học.
- **Hyperparameter:** `n_estimators=100`, `random_state=42`.
- Cây con dùng `max_features='sqrt'`, mặc định `max_depth=8`, `min_samples_split=10`, `min_samples_leaf=5`.
- `fit()`: Bootstrap bằng `rng.integers`, tạo và huấn luyện `MyDecisionTreeRegressor`.
- `predict()`: Dùng `np.mean(..., axis=0)` để lấy trung bình theo từng mẫu.
- `build()`: Tạo `MyRandomForestRegressor`.
- **Source:** [`random_forest.py`](../../model/algorithms/random_forest.py).


**Cấu trúc code sau chuẩn hóa:** `_bootstrap_sample()` và `_build_tree()` tách riêng lấy mẫu và huấn luyện cây. Các siêu tham số của cây có thể truyền qua constructor của rừng, mặc định giữ nguyên. Các hàm `prepare_X()` và `prepare_y()` trong `_validation.py` kiểm tra shape và giá trị hữu hạn.
