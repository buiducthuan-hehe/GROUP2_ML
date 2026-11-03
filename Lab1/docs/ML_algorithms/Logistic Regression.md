# LOGISTIC REGRESSION – HỒI QUY LOGISTIC

## 1. PURPOSE – MỤC ĐÍCH
- Là thuật toán **Supervised Learning**, chủ yếu dùng cho Classification (phân loại).
- Dự đoán xác suất một mẫu thuộc lớp nào đó.
- **Bản chất:** Học các trọng số (Weights) và hệ số chặn (Bias) để tính xác suất, sau đó phân loại dựa trên ngưỡng quyết định.

**Ví dụ:** Dự đoán email là Spam hay Not Spam dựa trên đặc trưng của nội dung email.

## 2. INPUT – ĐẦU VÀO
- **X_train:** Email đã được chuyển thành vector số bằng TF-IDF hoặc CountVectorizer.
- **y_train:** Nhãn đúng (Spam = 1, Not Spam = 0).
- **X_new:** Vector email mới cần dự đoán.

**Chú thích:**
- **Feature:** Đặc trưng đầu vào, ví dụ giá trị TF-IDF của từ "free".
- **Weight (w):** Hệ số được mô hình học để xác định đóng góp của từng feature.
- **Bias (b):** Hệ số chặn giúp điều chỉnh kết quả tính toán.
- **TF-IDF:** Phương pháp chuyển văn bản thành vector số dựa trên tần suất và độ hiếm của từ.

## 3. OUTPUT – ĐẦU RA
- **Training:** Học bộ trọng số w và Bias b.
- **Inference:** Trả về xác suất và/hoặc nhãn Spam / Not Spam.

Ví dụ:

Email: "Win free money"

- Xác suất Spam: 85%.
- Kết quả: Spam.

*Các giá trị trên chỉ là ví dụ minh họa.*

## 4. HOW IT WORKS – CÁCH HOẠT ĐỘNG
1. Nhận các vector đặc trưng và nhãn đúng.
2. Tính tổng có trọng số của các đặc trưng.
3. Đưa kết quả qua hàm Sigmoid để chuyển thành xác suất.
4. So sánh dự đoán với nhãn thật và tính Loss.
5. Tối ưu trọng số để giảm Loss.
6. Dùng ngưỡng (Threshold) để phân loại email mới.

**Công thức tuyến tính:**

\[
z=w_1x_1+w_2x_2+\cdots+w_nx_n+b
\]

Trong đó:
- **x:** Giá trị các đặc trưng.
- **w:** Trọng số tương ứng với từng đặc trưng.
- **b:** Bias (hệ số chặn).
- **z:** Điểm số tuyến tính trước khi chuyển thành xác suất.

**Hàm Sigmoid:**

\[
P(y=1|X)=\frac{1}{1+e^{-z}}
\]

- **Sigmoid:** Hàm chuyển z thành giá trị từ 0 đến 1.
- **e:** Hằng số toán học xấp xỉ 2,718.
- **Threshold:** Ngưỡng quyết định, thường là 0,5.

Nếu xác suất Spam ≥ 0,5 → Spam.

Nếu xác suất Spam < 0,5 → Not Spam.

**Loss Function:** Hàm đo mức độ sai của dự đoán. Logistic Regression thường tối ưu Log Loss (Cross-Entropy), có thể kèm Regularization để hạn chế Overfitting.

## 5. DATA USED – DỮ LIỆU SỬ DỤNG
- Dữ liệu có nhãn (Labeled Data).
- Dữ liệu số hoặc dữ liệu đã mã hóa thành số.
- Văn bản được chuyển thành vector bằng TF-IDF hoặc CountVectorizer.

**Ví dụ:** Email được biểu diễn bằng 5.000 feature TF-IDF thì mô hình Logistic Regression nhị phân thông thường có 5.000 trọng số feature và một Bias.

## 6. EVALUATION – ĐÁNH GIÁ
- **Accuracy:** Tỷ lệ dự đoán đúng.
- **Precision:** Trong các email dự đoán Spam, bao nhiêu email thực sự Spam.
- **Recall:** Trong các email Spam thực tế, phát hiện đúng bao nhiêu.
- **F1-score:** Cân bằng Precision và Recall.
- **Confusion Matrix:** Thống kê dự đoán đúng và sai.
- **ROC-AUC:** Đánh giá khả năng phân biệt hai lớp qua nhiều ngưỡng.

## 7. THÀNH PHẦN QUAN TRỌNG
- **Parameter:** Trọng số w và Bias b được học từ dữ liệu.
- **Hyperparameter `C`:** Điều khiển mức Regularization. C nhỏ thường tương ứng với Regularization mạnh hơn.
- **`max_iter`:** Số vòng lặp tối đa của thuật toán tối ưu.
- **`solver`:** Phương pháp tối ưu các tham số.
- **Sigmoid:** Chuyển điểm tuyến tính thành xác suất.
- **Log Loss:** Đo sai lệch của xác suất dự đoán so với nhãn thực tế.
- **Regularization:** Cơ chế hạn chế mô hình quá phức tạp nhằm giảm Overfitting.
- **Overfitting:** Mô hình học quá sát dữ liệu Train nhưng dự đoán kém trên dữ liệu mới.
