# COMPLEMENT NAIVE BAYES (Complement NB)

## 1. PURPOSE – MỤC ĐÍCH
- Là thuật toán **Supervised Learning**, thuộc nhóm Naive Bayes.
- Dùng để phân loại văn bản, đặc biệt hữu ích khi dữ liệu **mất cân bằng (Imbalanced Data)**.
- **Bản chất:** Thay vì chỉ học đặc trưng của một lớp, thuật toán sử dụng thống kê từ các lớp còn lại (Complement) để tính trọng số phân loại.

**Ví dụ:** Có 900 email Not Spam và 100 email Spam. Complement NB có thể giúp mô hình phân loại ổn định hơn trong tình huống mất cân bằng này.

## 2. INPUT – ĐẦU VÀO
- **X_train:** Email được chuyển thành vector số bằng CountVectorizer hoặc TF-IDF.
- **y_train:** Nhãn đúng (Spam = 1, Not Spam = 0).
- **X_new:** Vector của email mới cần dự đoán.

**Chú thích:**
- **Feature:** Đặc trưng, ví dụ từ "free".
- **TF-IDF:** Phương pháp biến văn bản thành vector số dựa trên tần suất và độ hiếm của từ.
- **Complement:** Phần dữ liệu không thuộc lớp đang xét.
- **Imbalanced Data:** Dữ liệu có số lượng mẫu giữa các lớp chênh lệch đáng kể.

## 3. OUTPUT – ĐẦU RA
- **Training:** Học các trọng số đặc trưng dựa trên thống kê của phần dữ liệu bổ sung cho từng lớp.
- **Inference:** Trả về nhãn Spam / Not Spam hoặc điểm và xác suất phân loại theo mô hình.

Ví dụ: "Win free money" → Spam.

## 4. HOW IT WORKS – CÁCH HOẠT ĐỘNG
1. Nhận dữ liệu email đã được gắn nhãn.
2. Với từng lớp, lấy những email **không thuộc lớp đó**.
3. Thống kê các đặc trưng trong tập Complement.
4. Áp dụng **Smoothing** để tránh xác suất bằng 0.
5. Tính trọng số từ các xác suất đặc trưng của tập Complement.
6. Dùng các trọng số để tính điểm và chọn lớp dự đoán.

**Ví dụ:**
- Khi xét lớp Spam, thuật toán sử dụng thống kê từ các email Not Spam.
- Khi xét lớp Not Spam, thuật toán sử dụng thống kê từ các email Spam.

**Công thức xác suất đặc trưng của tập Complement:**

\[
P(t|\neg C)=\frac{count(t,\neg C)+\alpha}{N_{\neg C}+\alpha V}
\]

Trong đó:
- **t:** Từ đang xét.
- **C:** Lớp đang xét.
- **¬C:** Các lớp khác C.
- **N:** Tổng số lần xuất hiện đặc trưng trong tập Complement.
- **V:** Số từ trong Vocabulary.
- **α:** Hệ số làm trơn.

Từ các giá trị này, thuật toán tính log-trọng số để phân loại theo mức độ phù hợp với phần Complement.

## 5. DATA USED – DỮ LIỆU SỬ DỤNG
- Dữ liệu có nhãn.
- Vector đặc trưng không âm.
- Thường sử dụng CountVectorizer hoặc TF-IDF.
- Đặc biệt thích hợp để thử nghiệm trên các bộ dữ liệu văn bản mất cân bằng.

## 6. EVALUATION – ĐÁNH GIÁ
- **Accuracy:** Tỷ lệ dự đoán đúng.
- **Precision:** Trong các email dự đoán Spam, bao nhiêu email thực sự Spam.
- **Recall:** Trong các email Spam thực tế, phát hiện đúng bao nhiêu.
- **F1-score:** Cân bằng Precision và Recall.
- **Confusion Matrix:** Thống kê các trường hợp dự đoán đúng và sai.

**Lưu ý:** Với dữ liệu mất cân bằng, nên chú trọng F1, Precision và Recall thay vì chỉ nhìn Accuracy.

## 7. THÀNH PHẦN QUAN TRỌNG
- **Parameter:** Các trọng số đặc trưng tính từ thống kê Complement.
- **Hyperparameter `alpha`:** Điều chỉnh Smoothing.
- **Smoothing:** Làm trơn để tránh xác suất đặc trưng bằng 0.
- **Weight:** Trọng số được tính từ log-xác suất đặc trưng trong tập Complement, không được học bằng Gradient Descent.
- **Log Probability:** Dùng logarit của xác suất để tính toán ổn định hơn.
