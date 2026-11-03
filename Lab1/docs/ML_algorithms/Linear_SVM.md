# LINEAR SUPPORT VECTOR MACHINE (LINEAR SVM)

## 1. PURPOSE – MỤC ĐÍCH
- Là thuật toán **Supervised Learning**, dùng cho Classification (phân loại).
- Tìm một **Hyperplane (siêu phẳng)** để phân chia các lớp dữ liệu.
- **Bản chất:** Học ranh giới quyết định có Margin (biên phân tách) lớn, đồng thời kiểm soát các trường hợp phân loại sai.

**Ví dụ:** Phân chia email thành hai lớp Spam và Not Spam dựa trên các đặc trưng TF-IDF.

## 2. INPUT – ĐẦU VÀO
- **X_train:** Email đã được chuyển thành vector số bằng TF-IDF hoặc CountVectorizer.
- **y_train:** Nhãn đúng (Spam = 1, Not Spam = 0).
- **X_new:** Vector của email mới cần dự đoán.

**Chú thích:**
- **Feature:** Đặc trưng đầu vào, ví dụ giá trị TF-IDF của từ "free".
- **Vector:** Dãy số biểu diễn các đặc trưng của email.
- **TF-IDF:** Phương pháp biểu diễn văn bản thành vector số dựa trên tần suất và độ hiếm của từ.
- **Hyperplane:** Siêu phẳng dùng làm ranh giới phân chia các lớp.

## 3. OUTPUT – ĐẦU RA
- **Training:** Học vector trọng số w và Bias b để xác định ranh giới phân loại.
- **Inference:** Trả về nhãn Spam / Not Spam hoặc Decision Score.

Ví dụ:

Email: "Win free money"

- Decision Score: +1.8.
- Kết quả: Spam (nếu Spam được quy ước là lớp dương).

*Các giá trị trên chỉ là ví dụ minh họa.*

**Lưu ý:** Decision Score không phải xác suất. Linear SVM không mặc định trả về xác suất như Logistic Regression.

## 4. HOW IT WORKS – CÁCH HOẠT ĐỘNG
1. Nhận các vector đặc trưng và nhãn đúng.
2. Biểu diễn mỗi email thành một điểm trong không gian nhiều chiều.
3. Tìm Hyperplane để phân chia hai lớp.
4. Xác định Margin và những điểm quan trọng đối với ranh giới.
5. Tối ưu hàm mục tiêu để cân bằng giữa Margin lớn và lỗi phân loại.
6. Sử dụng ranh giới đã học để phân loại email mới.

**Công thức siêu phẳng:**

\[
w^Tx+b=0
\]

**Hàm quyết định:**

\[
f(x)=w^Tx+b
\]

Trong đó:
- **x:** Vector đặc trưng.
- **w:** Vector trọng số được học.
- **b:** Bias (hệ số chặn).
- **f(x):** Decision Score dùng để phân loại.

Với bài toán nhị phân có lớp dương tương ứng với score dương:

- f(x) > 0 → Lớp dương.
- f(x) < 0 → Lớp âm.

**Margin:** Khoảng cách biên giữa ranh giới và các điểm dữ liệu quan trọng.

**Support Vectors:** Những mẫu dữ liệu có vai trò quyết định đối với ranh giới tối ưu của SVM.

**Hinge Loss:** Hàm phạt khi dự đoán sai hoặc điểm dữ liệu chưa đạt Margin yêu cầu.

\[
L=\max(0,1-yf(x))
\]

Trong đó \(y\) được biểu diễn là -1 hoặc +1.

**Lưu ý:** `LinearSVC` trong Scikit-learn mặc định sử dụng biến thể Squared Hinge Loss.

## 5. DATA USED – DỮ LIỆU SỬ DỤNG
- Dữ liệu có nhãn (Labeled Data).
- Dữ liệu số hoặc dữ liệu đã mã hóa thành số.
- Văn bản được chuyển thành vector bằng TF-IDF hoặc CountVectorizer.
- Phù hợp với dữ liệu văn bản nhiều chiều, chẳng hạn hàng nghìn đặc trưng từ vựng.

**Ví dụ:** Email được biểu diễn bằng 5.000 feature TF-IDF. Linear SVM nhị phân học các hệ số để xây dựng ranh giới phân loại trong không gian đặc trưng đó.

## 6. EVALUATION – ĐÁNH GIÁ
- **Accuracy:** Tỷ lệ dự đoán đúng.
- **Precision:** Trong các email dự đoán Spam, bao nhiêu email thực sự Spam.
- **Recall:** Trong các email Spam thực tế, phát hiện đúng bao nhiêu.
- **F1-score:** Cân bằng Precision và Recall.
- **Confusion Matrix:** Thống kê dự đoán đúng và sai.
- **ROC-AUC:** Đánh giá khả năng phân biệt hai lớp; có thể sử dụng Decision Score.

## 7. THÀNH PHẦN QUAN TRỌNG
- **Parameter:** Trọng số w và Bias b được học từ dữ liệu.
- **Hyperparameter `C`:** Điều chỉnh mức phạt các trường hợp vi phạm Margin. C lớn thường phạt vi phạm mạnh hơn.
- **Margin:** Biên phân tách mà SVM cố gắng tối ưu.
- **Support Vector:** Mẫu quan trọng trong việc xác định ranh giới.
- **Hinge Loss:** Hàm mất mát liên quan đến lỗi phân loại và vi phạm Margin.
- **Decision Score:** Giá trị cho biết mẫu nằm về phía nào của ranh giới quyết định.
- **Regularization:** Kiểm soát độ phức tạp của mô hình nhằm hạn chế Overfitting.
