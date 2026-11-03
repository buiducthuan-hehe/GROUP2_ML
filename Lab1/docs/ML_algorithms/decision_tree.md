# DECISION TREE – CÂY QUYẾT ĐỊNH

## 1. PURPOSE – MỤC ĐÍCH

**Decision Tree** là thuật toán Machine Learning thuộc nhóm Supervised Learning (học có giám sát).

Thuật toán sử dụng các điều kiện dạng **IF–ELSE** để chia dữ liệu thành những nhóm nhỏ, sau đó đưa ra dự đoán.

Decision Tree giải quyết hai dạng bài toán:

- **Classification (Phân loại):** Dự đoán nhãn. Ví dụ: Email là Spam hay Not Spam.
- **Regression (Hồi quy):** Dự đoán giá trị số. Ví dụ: Dự đoán giá nhà, doanh thu.

**Bản chất:** Decision Tree học cách chia dữ liệu bằng các điều kiện để những mẫu trong cùng một nhóm có kết quả càng giống nhau càng tốt.


## 2. INPUT – DỮ LIỆU ĐẦU VÀO

Trong quá trình Training, thuật toán cần hai thành phần chính:

**X – Features (Đặc trưng đầu vào)**

Là các thông tin dùng để dự đoán.

Ví dụ:

| Giờ học | Số buổi nghỉ | Điểm bài tập |
|---|---|---|
| 4 | 1 | 8 |
| 1 | 6 | 3 |
| 3 | 2 | 7 |

**y – Target/Label (Nhãn mục tiêu)**

Là đáp án đúng tương ứng với các mẫu.

Ví dụ:

- Sinh viên 1: Đậu (1).
- Sinh viên 2: Rớt (0).
- Sinh viên 3: Đậu (1).

**Đầu vào Training:** X_train và y_train.

**Đầu vào Inference:** X_new, tức dữ liệu của một sinh viên mới.


## 3. OUTPUT – KẾT QUẢ ĐẦU RA

### Trong Training

Kết quả là một cây quyết định đã được xây dựng.

Cây chứa:

- Các điều kiện phân chia.
- Những đặc trưng được lựa chọn.
- Các ngưỡng so sánh.
- Các nút lá chứa thông tin phục vụ dự đoán.

### Trong Inference

Mô hình nhận dữ liệu mới và trả về:

- **Classification:** Một nhãn, chẳng hạn Spam hoặc Not Spam.
- **Regression:** Một giá trị số, chẳng hạn giá nhà dự đoán.

Đối với Classification, mô hình cũng có thể trả về xác suất lớp bằng `predict_proba()`.

Ví dụ:

Input: Sinh viên học 4 giờ/ngày, nghỉ 1 buổi.

Output: Đậu.


## 4. HOW IT WORKS – CÁCH THỨC HOẠT ĐỘNG

Decision Tree hoạt động theo từng bước.

### Bước 1: Nhận dữ liệu huấn luyện

Thuật toán nhận tập X_train và nhãn y_train.

Ban đầu, toàn bộ dữ liệu nằm tại **Root Node (nút gốc)**.

### Bước 2: Tìm điều kiện phân chia tốt nhất

Thuật toán xem xét các feature và những giá trị ngưỡng có thể sử dụng.

Ví dụ:

- Giờ học > 2?
- Số buổi nghỉ ≤ 3?
- Điểm bài tập > 5?

Thuật toán đánh giá từng cách chia để tìm phép chia phù hợp theo tiêu chí đã chọn.

Đối với phân loại, hai tiêu chí thường gặp là:

**Gini Impurity – Độ hỗn tạp Gini**

Đo mức độ pha trộn các nhãn trong một nút.

Công thức:

\[
Gini=1-\sum_{i=1}^{K}p_i^2
\]

Trong đó:

- K: Số lớp.
- p_i: Tỷ lệ mẫu thuộc lớp i trong nút.
- ∑: Ký hiệu tính tổng.

Gini càng nhỏ, các mẫu trong nút càng đồng nhất về nhãn.

Ví dụ một nút có:

- 50% Đậu.
- 50% Rớt.

Ta có:

\[
Gini=1-(0.5^2+0.5^2)=0.5
\]

Nếu tất cả mẫu đều Đậu:

\[
Gini=1-1^2=0
\]

Nút có Gini = 0 là nút thuần nhất.

**Entropy – Độ hỗn loạn thông tin**

Entropy đo mức độ không chắc chắn của nhãn trong một nút.

Công thức:

\[
Entropy=-\sum_{i=1}^{K}p_i\log_2(p_i)
\]

Giải thích:

- p_i: Tỷ lệ của lớp i.
- log₂: Logarit cơ số 2.
- Entropy bằng 0 khi nút chỉ có một lớp.

### Bước 3: Chia dữ liệu thành các nhánh

Sau khi tìm được điều kiện tốt, thuật toán chia các mẫu theo kết quả điều kiện đó.

Ví dụ:

**Giờ học > 2?**

- Đúng: Chuyển sang nhánh phải.
- Sai: Chuyển sang nhánh trái.

### Bước 4: Tiếp tục phân chia

Tại mỗi nút con, thuật toán tiếp tục tìm điều kiện mới.

Quá trình này gọi là **Recursive Splitting (phân chia đệ quy)**.

Nó tiếp tục cho đến khi đạt điều kiện dừng.

Ví dụ:

- Đạt độ sâu tối đa.
- Số mẫu không đủ để tiếp tục chia.
- Nút đã đủ thuần nhất.
- Không còn phép chia cải thiện tiêu chí cần tối ưu.

### Bước 5: Tạo Leaf Node

**Leaf Node (nút lá)** là nút cuối, không tiếp tục chia.

Nút lá lưu thông tin dùng để đưa ra dự đoán.

Ví dụ với Classification, nút lá có 8 mẫu Đậu và 2 mẫu Rớt.

Mô hình có thể dự đoán lớp Đậu.

### Bước 6: Dự đoán dữ liệu mới

Khi có mẫu mới:

1. Bắt đầu từ Root Node.
2. Kiểm tra điều kiện.
3. Đi theo nhánh tương ứng.
4. Lặp lại đến Leaf Node.
5. Trả về kết quả dự đoán.

**Điểm quan trọng:** Khi Inference, cây thông thường không tự học thêm hoặc thay đổi các điều kiện đã huấn luyện.


## 5. DATA USED – LOẠI DỮ LIỆU SỬ DỤNG

Decision Tree sử dụng dữ liệu có nhãn đối với học có giám sát.

### Dữ liệu số

Ví dụ:

- Tuổi.
- Thu nhập.
- Số giờ học.
- Điểm kiểm tra.

### Dữ liệu phân loại

Ví dụ:

- Giới tính.
- Khu vực.
- Loại khách hàng.

Các đặc trưng phân loại dạng chữ cần được xử lý hoặc mã hóa phù hợp với thư viện triển khai.

### Dữ liệu văn bản

Decision Tree không trực tiếp xử lý câu chữ thô theo kiểu các mô hình ngôn ngữ.

Ta có thể chuyển văn bản thành vector số bằng Bag of Words hoặc TF-IDF.

Sau đó sử dụng vector làm đầu vào cho cây.

**Chú thích TF-IDF:**

TF-IDF (Term Frequency – Inverse Document Frequency) là phương pháp biến văn bản thành các đặc trưng số dựa trên mức độ xuất hiện và độ hiếm của từ trong tập tài liệu.

Ví dụ:

Email: "Nhận thưởng miễn phí".

TF-IDF có thể biểu diễn email thành một vector số, sau đó Decision Tree dùng các giá trị đó để phân loại.


## 6. EVALUATION – ĐÁNH GIÁ MÔ HÌNH

Vì Decision Tree có thể giải quyết hai loại bài toán, cách đánh giá cũng khác nhau.

### A. Đối với Classification

**Accuracy:** Tỷ lệ dự đoán đúng trên tổng số mẫu.

\[
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
\]

**Precision:** Trong những mẫu được dự đoán là Positive, có bao nhiêu mẫu thực sự Positive?

\[
Precision=\frac{TP}{TP+FP}
\]

**Recall:** Trong các mẫu thực sự Positive, mô hình phát hiện đúng bao nhiêu?

\[
Recall=\frac{TP}{TP+FN}
\]

**F1-score:** Trung bình điều hòa của Precision và Recall.

\[
F1=2\frac{Precision\times Recall}{Precision+Recall}
\]

**Confusion Matrix:** Bảng thống kê số lần dự đoán đúng và sai theo lớp.

Chú thích:

- TP: Dự đoán Positive, thực tế Positive.
- TN: Dự đoán Negative, thực tế Negative.
- FP: Dự đoán Positive, thực tế Negative.
- FN: Dự đoán Negative, thực tế Positive.

### B. Đối với Regression

**MAE:** Sai số tuyệt đối trung bình.

**MSE:** Sai số bình phương trung bình.

**RMSE:** Căn bậc hai MSE.

**R²:** Chỉ số đánh giá mức độ phù hợp của mô hình theo bình phương sai số so với dự đoán trung bình.

Không sử dụng Accuracy phân loại để đánh giá hồi quy liên tục thông thường.


## 7. MODEL PARAMETERS VÀ HYPERPARAMETERS

### Parameter – Tham số được học

Decision Tree học:

- Cấu trúc cây.
- Feature dùng ở các nút chia.
- Threshold (ngưỡng chia).
- Thông tin thống kê và dự đoán tại các nút lá.

**Threshold là gì?**

Là giá trị được dùng để phân chia dữ liệu.

Ví dụ:

`gio_hoc <= 2.5`

Giá trị 2.5 là ngưỡng chia.

### Hyperparameter – Siêu tham số

Là những cấu hình được lựa chọn trước khi học hoặc được tối ưu qua validation.

**max_depth**

Giới hạn độ sâu tối đa của cây.

- Quá nhỏ: Có thể underfitting.
- Quá lớn: Có thể overfitting.

**min_samples_split**

Số lượng mẫu tối thiểu cần có ở một nút để nút đó được xem xét chia tiếp.

**min_samples_leaf**

Số lượng mẫu tối thiểu phải tồn tại ở mỗi nút lá.

**criterion**

Tiêu chí đánh giá phép chia.

Ví dụ:

- `gini`
- `entropy`

### Overfitting là gì?

Overfitting xảy ra khi mô hình học quá sát dữ liệu train, kể cả nhiễu, nên hoạt động kém trên dữ liệu mới.

### Underfitting là gì?

Underfitting xảy ra khi mô hình quá đơn giản hoặc chưa học đủ để nắm bắt các quy luật quan trọng.

## 8. ADVANTAGES – ƯU ĐIỂM

- Dễ giải thích vì sử dụng các điều kiện dạng IF–ELSE.
- Có thể xử lý cả Classification và Regression.
- Không bắt buộc chuẩn hóa những feature số chỉ để so sánh các ngưỡng chia.
- Có thể học các mối quan hệ phi tuyến.
- Có thể biểu diễn sự tương tác giữa các feature.

## 9. DISADVANTAGES – NHƯỢC ĐIỂM

- Cây quá sâu dễ overfitting.
- Một thay đổi nhỏ trong dữ liệu có thể làm cấu trúc cây thay đổi đáng kể.
- Các phép chia tham lam không bảo đảm tìm được cây tối ưu toàn cục.
- Với dữ liệu văn bản rất nhiều chiều và thưa, có thể kém hiệu quả hơn một số mô hình tuyến tính.

## 10. VÍ DỤ TÍNH TAY ĐƠN GIẢN

Giả sử có 6 sinh viên:

| Giờ học | Kết quả |
|---|---|
| 1 | Rớt |
| 2 | Rớt |
| 3 | Đậu |
| 4 | Đậu |
| 5 | Đậu |
| 6 | Rớt |

Ban đầu có:

- 3 Đậu.
- 3 Rớt.

Gini ban đầu:

\[
Gini=1-(3/6)^2-(3/6)^2=0.5
\]

Giả sử thử điều kiện:

**Giờ học ≤ 2?**

Nhóm trái:

- 2 Rớt.
- 0 Đậu.

\[
Gini_{trai}=0
\]

Nhóm phải:

- 3 Đậu.
- 1 Rớt.

\[
Gini_{phai}=1-(3/4)^2-(1/4)^2=0.375
\]

Gini trung bình có trọng số sau khi chia:

\[
Gini_{split}=(2/6)(0)+(4/6)(0.375)=0.25
\]

Mức giảm Gini:

\[
0.5-0.25=0.25
\]

**Ý nghĩa:** Phép chia giúp giảm độ hỗn tạp từ 0.5 xuống 0.25.

Trong quá trình training thực tế, thuật toán so sánh với những cách chia khác rồi lựa chọn theo tiêu chí tối ưu.

**Lưu ý:** Trọng số 2/6 và 4/6 ở đây là tỷ lệ số mẫu của hai nhánh, không phải trọng số feature được học như Linear Regression.

## 11. CODE QUAN TRỌNG TRONG PYTHON

Thư viện:

`from sklearn.tree import DecisionTreeClassifier`

Khởi tạo:

`model = DecisionTreeClassifier(max_depth=3, random_state=42)`

Huấn luyện:

`model.fit(X_train, y_train)`

Dự đoán:

`y_pred = model.predict(X_test)`

Đánh giá:

`accuracy_score(y_test, y_pred)`

Xem cấu trúc cây:

`plot_tree(model)`

### Ý nghĩa từng hàm

**DecisionTreeClassifier():** Khởi tạo bộ phân loại cây quyết định.

**fit():** Học cấu trúc cây và các điều kiện chia từ dữ liệu train.

**predict():** Đưa dữ liệu mới qua các nút của cây để lấy nhãn dự đoán.

**accuracy_score():** So sánh nhãn dự đoán với nhãn thực tế để tính độ chính xác.

**plot_tree():** Vẽ cấu trúc cây để quan sát các điều kiện và nút lá.