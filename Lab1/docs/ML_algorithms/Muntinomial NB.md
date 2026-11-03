# MULTINOMIAL NAIVE BAYES (Multinomial NB)

## 1. PURPOSE – MỤC ĐÍCH
- Là thuật toán **Supervised Learning**, dùng để phân loại dữ liệu dựa trên xác suất.
- Phù hợp với dữ liệu văn bản, đặc biệt là **Spam / Not Spam**.
- **Bản chất:** Học xác suất xuất hiện của các từ trong từng lớp để dự đoán nhãn email mới.

## 2. INPUT – ĐẦU VÀO
- **X_train:** Dữ liệu văn bản đã chuyển thành vector số bằng CountVectorizer hoặc TF-IDF.
- **y_train:** Nhãn đúng (Spam = 1, Not Spam = 0).
- **X_new:** Vector của email mới cần phân loại.

**Chú thích:**
- **Feature:** Đặc trưng, ví dụ tần suất từ "free".
- **Vector:** Dãy số biểu diễn một email.
- **TF-IDF:** Cách biểu diễn độ nổi bật của từ bằng số, dựa trên tần suất và độ hiếm của từ trong tập tài liệu.

## 3. OUTPUT – ĐẦU RA
- **Training:** Học xác suất của từng lớp và xác suất đặc trưng theo lớp.
- **Inference:** Trả về nhãn Spam / Not Spam hoặc xác suất dự đoán.

Ví dụ: "Free money now" → Spam.

## 4. HOW IT WORKS – CÁCH HOẠT ĐỘNG
1. Nhận dữ liệu email đã gắn nhãn.
2. Đếm hoặc tổng hợp giá trị đặc trưng theo từng lớp.
3. Tính **Prior** – Xác suất ban đầu của mỗi lớp.
4. Tính **Likelihood** – Mức độ phù hợp của các từ với từng lớp.
5. Áp dụng định lý Bayes và chọn lớp có điểm cao nhất.

**Công thức Bayes:**

\[
P(C|X)=\frac{P(X|C)P(C)}{P(X)}
\]

Trong đó:
- **P(C):** Xác suất ban đầu của lớp.
- **P(X|C):** Likelihood của dữ liệu khi thuộc lớp C.
- **P(C|X):** Xác suất lớp sau khi xét dữ liệu.

**Smoothing (làm trơn):** Thêm giá trị nhỏ vào thống kê để tránh xác suất bằng 0 khi một từ chưa xuất hiện trong lớp.

## 5. DATA USED – DỮ LIỆU SỬ DỤNG
- Dữ liệu có nhãn.
- Dữ liệu đếm từ hoặc vector đặc trưng không âm.
- Thường dùng CountVectorizer hoặc TF-IDF cho email.

## 6. EVALUATION – ĐÁNH GIÁ
- **Accuracy:** Tỷ lệ phân loại đúng.
- **Precision:** Trong các email dự đoán Spam, bao nhiêu email thực sự Spam.
- **Recall:** Trong các email Spam thực tế, phát hiện đúng bao nhiêu.
- **F1-score:** Chỉ số cân bằng Precision và Recall.
- **Confusion Matrix:** Bảng thể hiện các trường hợp dự đoán đúng và sai.

## 7. THÀNH PHẦN QUAN TRỌNG
- **Parameter:** Xác suất lớp và xác suất đặc trưng được học từ dữ liệu.
- **Hyperparameter `alpha`:** Điều chỉnh mức độ smoothing.
- **Weight:** Không học trọng số bằng Gradient Descent như Logistic Regression; mô hình sử dụng log-xác suất đặc trưng để tính điểm phân loại.
