# RANDOM FOREST REGRESSOR (RỪNG NGẪU NHIÊN HỒI QUY)

## 1. PURPOSE – MỤC ĐÍCH
- Là thuật toán **Supervised Learning**, thuộc nhóm **Ensemble Learning (Học tổ hợp)** cho bài toán hồi quy.
- Dùng để dự đoán **giá trị số**, ví dụ doanh số.
- **Bản chất:** Huấn luyện **nhiều Decision Tree** trên các mẫu dữ liệu được lấy ngẫu nhiên, sau đó **lấy trung bình** dự đoán của các cây để giảm sự phụ thuộc vào một cây duy nhất.

**Ví dụ:** Ba cây dự đoán 90, 100 và 110 sản phẩm → Random Forest dự đoán **100 sản phẩm**.

## 2. INPUT – ĐẦU VÀO
- **X_train:** Đặc trưng như giá bán, ngày trong tuần, mức khuyến mãi.
- **y_train:** Doanh số thực tế tương ứng.
- **X_new:** Đặc trưng của mẫu mới cần dự đoán.

**Chú thích:**
- **Decision Tree:** Mô hình cây dùng các điều kiện để đưa ra dự đoán.
- **Bootstrap:** Lấy mẫu ngẫu nhiên **có hoàn lại** từ tập train.
- **Ensemble:** Kết hợp nhiều mô hình để tạo dự đoán chung.
- **Bagging:** Huấn luyện nhiều mô hình trên các mẫu khác nhau rồi tổng hợp kết quả.

## 3. OUTPUT – ĐẦU RA
- **Training:** Tạo ra tập hợp nhiều cây quyết định đã được huấn luyện.
- **Inference:** Mỗi cây dự đoán doanh số; Random Forest trả về **trung bình các dự đoán**.

**Ví dụ:** Cây 1 = 80, cây 2 = 90, cây 3 = 100 → kết quả **90 sản phẩm**.

## 4. HOW IT WORKS – CÁCH HOẠT ĐỘNG
1. Nhận dữ liệu huấn luyện **X_train, y_train**.
2. Dùng **Bootstrap** tạo một mẫu dữ liệu riêng cho từng cây.
3. Huấn luyện một **Decision Tree Regressor** trên mỗi mẫu.
4. Có thể chọn ngẫu nhiên một tập con đặc trưng khi xét phép chia để tăng tính đa dạng giữa các cây (nếu triển khai hỗ trợ **max_features**).
5. Lặp lại cho đến khi đủ số cây **n_estimators**.
6. Khi dự đoán, cho tất cả các cây dự đoán và **lấy trung bình** kết quả.

**Công thức dự đoán:**

\[
\hat{y}=\frac{1}{T}\sum_{t=1}^{T}\hat{y}_t
\]

Trong đó:
- **T:** Số cây quyết định trong rừng.
- **ŷ_t:** Giá trị dự đoán của cây thứ t.
- **ŷ:** Giá trị dự đoán cuối cùng của toàn bộ rừng.

**Ví dụ:** `(90 + 100 + 110) / 3 = 100` sản phẩm.

## 5. DATA USED – DỮ LIỆU SỬ DỤNG
- Dữ liệu có nhãn là **giá trị số**.
- Đặc trưng có thể mô tả quan hệ **phi tuyến** và tương tác phức tạp.
- Thường không đòi hỏi chuẩn hóa tỷ lệ đặc trưng như một số thuật toán khác.
- Nhiều cây có thể giúp dự đoán ổn định hơn một cây, nhưng tốn thêm thời gian và bộ nhớ.

## 6. EVALUATION – ĐÁNH GIÁ
- **MAE:** Mức sai lệch tuyệt đối trung bình của doanh số dự đoán.
- **MSE:** Bình phương sai số trung bình, nhạy với sai số lớn.
- **RMSE:** Độ lệch dự đoán có cùng đơn vị với doanh số.
- **R²:** Đo mức độ mô hình giải thích biến thiên của doanh số.
- **MAPE:** Sai số % trung bình; không nên tính trực tiếp khi giá trị thực tế bằng 0.

**Lưu ý:** Nên so sánh kết quả với **Decision Tree đơn lẻ** để kiểm tra lợi ích của việc kết hợp nhiều cây.

## 7. THÀNH PHẦN QUAN TRỌNG
- **Parameter:** Các cây đã huấn luyện, ngưỡng chia và giá trị ở nút lá của từng cây.
- **Hyperparameter `n_estimators`:** Số cây trong rừng.
- **Hyperparameter `max_depth`:** Độ sâu tối đa của từng cây.
- **Hyperparameter `min_samples_split` / `min_samples_leaf`:** Quy định kích thước nút khi chia và dừng.
- **Hyperparameter `max_features`:** Số lượng hoặc tỷ lệ đặc trưng được xét tại phép chia (khi có hỗ trợ).
- **Random State:** Hạt giống ngẫu nhiên giúp tái lập quá trình lấy mẫu.
- **Không dùng Gradient Descent:** Mỗi cây học bằng các phép chia; mô hình cuối lấy trung bình dự đoán.
