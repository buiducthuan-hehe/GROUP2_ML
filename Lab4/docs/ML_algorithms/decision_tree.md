# DECISION TREE REGRESSOR – CÂY QUYẾT ĐỊNH HỒI QUY

## 1. PURPOSE – MỤC ĐÍCH

- Thuật toán **Supervised Learning** dùng dự đoán giá trị số.
- Bản chất: chia dữ liệu bằng điều kiện IF–ELSE để giá trị trong từng nhóm ít phân tán hơn.
- **Ví dụ:** Chia theo số phòng hoặc mức ô nhiễm để tạo các nhóm có giá tương đối giống nhau.

## 2. INPUT – ĐẦU VÀO

- **X_train:** Ma trận (323, 13), mỗi hàng là một mẫu, mỗi cột là một đặc trưng đã chuẩn hóa, ví dụ RM (số phòng trung bình), TAX (thuế), NOX (ô nhiễm).
- **y_train:** Vector (323,), giá trị nhà trung vị thực tế, đơn vị nghìn USD.
- **X_new:** Ma trận (n, 13), dữ liệu mới đã chuẩn hóa bằng scaler của tập train.
- **X_test, y_test:** 102 mẫu dùng để đánh giá, không dùng để học tham số.

**Chú thích:**
- **Node:** Nút chứa tập mẫu hoặc điều kiện chia.
- **Split:** Phép chia theo đặc trưng và ngưỡng.
- **Leaf:** Nút lá chứa giá dự đoán trung bình.

## 3. OUTPUT – ĐẦU RA

- **Training:** `tree_` chứa cấu trúc cây; nút trong là tuple (cột, ngưỡng, trái, phải), nút lá là số thực.
- **Inference:** Duyệt cây từ gốc đến lá, trả vector (n,) giá dự đoán.

## 4. HOW IT WORKS – CÁCH HOẠT ĐỘNG

1. Bắt đầu với toàn bộ tập train tại nút gốc (depth = 0).
2. Sắp xếp từng đặc trưng; xét ngưỡng giữa hai giá trị khác nhau liên tiếp.
3. Chỉ xét phép chia bảo đảm mỗi nút con có ít nhất `min_samples_leaf` mẫu.
4. Chọn ngưỡng làm tổng SSE hai nút con nhỏ nhất và thực sự giảm SSE nút cha.
5. Chia trái nếu $x_j\le t$, ngược lại chia phải; đệ quy cho hai nút con.
6. Dừng khi đạt độ sâu tối đa, thiếu mẫu hoặc không có phép chia cải thiện SSE; trả trung bình y tại lá.

$$SSE(S)=\sum_{i\in S}(y_i-\bar y_S)^2$$

$$\Delta=SSE(S)-[SSE(S_L)+SSE(S_R)]$$

$$\hat y_{leaf}=\frac{1}{|S|}\sum_{i\in S}y_i$$

Trong đó S là tập mẫu tại nút; $S_L,S_R$ là hai tập con; $\bar y_S$ là trung bình giá; $t$ là ngưỡng chia. Tối đa hóa $\Delta$ tương đương tối thiểu hóa SSE hai con. Code dùng tổng tích lũy theo công thức $SSE=\sum y_i^2-(\sum y_i)^2/n$ để tính nhanh.

**Ví dụ:** Nút lá chứa giá 20, 24, 28 thì dự đoán 24 nghìn USD.

## 5. DATA USED – DỮ LIỆU SỬ DỤNG

- Boston Housing: 506 mẫu, 13 đặc trưng và nhãn MEDV (giá trị nhà trung vị, nghìn USD).
- Chia 323 train, 81 validation, 102 test; random seed = 42.
- StandardScaler chỉ học trung bình và độ lệch chuẩn trên train, sau đó biến đổi các tập còn lại.
- Dữ liệu lịch sử có biến B gây vấn đề đạo đức; chỉ dùng cho bài tập, không dùng định giá thực tế.

- Có thể học quan hệ phi tuyến; không bắt buộc chuẩn hóa nhưng dùng chung dữ liệu của Lab4.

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

- Kết quả lần chạy: MAE 2.848078, MSE 20.558324, RMSE 4.534129, R² 0.719661. Cây quá sâu có thể overfit.

## 7. THÀNH PHẦN QUAN TRỌNG

- **Parameter:** Cột chia, ngưỡng chia, cấu trúc cây và giá trị lá học từ dữ liệu.
- **Hyperparameter:** `max_depth=8`, `min_samples_split=10`, `min_samples_leaf=5`, `max_features=None` (xét mọi cột), `random_state=42`.
- `_best_split()`: Tìm cột và ngưỡng tối ưu bằng SSE.
- `_grow()`: Xây cây đệ quy, kiểm tra điều kiện dừng.
- `fit()`: Khởi tạo bộ sinh số ngẫu nhiên và lưu cây.
- `_predict_one()`: Duyệt cây cho một mẫu; `predict()`: dự đoán nhiều mẫu.
- `build()`: Tạo `MyDecisionTreeRegressor`.
- **Source:** [`decision_tree.py`](../../model/algorithms/decision_tree.py).


**Cấu trúc code sau chuẩn hóa:** `_sse()`, `_feature_indices()`, `_candidate_splits()` và `_should_stop()` tách riêng tiêu chí sai số, chọn cột, tìm ứng viên và điều kiện dừng. Các hàm `prepare_X()` và `prepare_y()` trong `_validation.py` kiểm tra shape và giá trị hữu hạn.
