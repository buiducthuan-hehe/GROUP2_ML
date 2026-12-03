# DECISION TREE REGRESSOR (CÂY QUYẾT ĐỊNH HỒI QUY)

## 1. PURPOSE – MỤC ĐÍCH
- Là thuật toán **Supervised Learning**, thuộc nhóm **Regression (Hồi quy)**.
- Dùng để dự đoán **giá trị số**, ví dụ doanh số bán hàng.
- **Bản chất:** Liên tục chia dữ liệu thành những nhóm nhỏ bằng các điều kiện **IF–ELSE**, để các mẫu trong cùng nhóm có giá trị doanh số tương đối giống nhau.

**Ví dụ:** Nếu giá bán thấp và là cuối tuần → doanh số dự đoán có thể cao hơn ngày thường.

## 2. INPUT – ĐẦU VÀO
- **X_train:** Đặc trưng như giá bán, ngày trong tuần, mức khuyến mãi.
- **y_train:** Doanh số thực tế của từng mẫu.
- **X_new:** Đặc trưng của một mẫu mới cần dự đoán.

**Chú thích:**
- **Node:** Nút trên cây, chứa điều kiện kiểm tra đặc trưng.
- **Split:** Phép chia dữ liệu thành các nhánh dựa trên một điều kiện.
- **Branch:** Nhánh ứng với kết quả của điều kiện.
- **Leaf:** Nút lá, nơi chứa giá trị dự đoán cuối cùng.

## 3. OUTPUT – ĐẦU RA
- **Training:** Tạo ra cấu trúc cây gồm các nút chia, ngưỡng điều kiện và giá trị ở nút lá.
- **Inference:** Đi theo các nhánh phù hợp của cây và trả về **một giá trị số** dự đoán.

**Ví dụ:** Giá bán = 50.000đ, cuối tuần → cây dự đoán **85 sản phẩm**.

## 4. HOW IT WORKS – CÁCH HOẠT ĐỘNG
1. Nhận dữ liệu đặc trưng **X** và doanh số **y**.
2. Xét các đặc trưng và ngưỡng chia có thể sử dụng.
3. Chọn phép chia giúp các nhóm con có doanh số ít phân tán hơn (giảm **Squared Error/MSE**).
4. Tiếp tục chia dữ liệu ở các nút con.
5. Dừng khi đạt giới hạn độ sâu hoặc không đủ số mẫu để chia tiếp.
6. Ở nút lá, lấy **trung bình doanh số** của các mẫu trong nút làm giá trị dự đoán.

**Ví dụ:**
- Nếu `discount > 20%` → đi nhánh trái.
- Nếu `discount <= 20%` → đi nhánh phải.
- Tiếp tục kiểm tra đến nút lá → dự đoán doanh số.

**Công thức dự đoán tại nút lá:**

\[
\hat{y}_{leaf}=\frac{1}{n_{leaf}}\sum_{i=1}^{n_{leaf}} y_i
\]

**Công thức sai số tại một nút (MSE):**

\[
MSE_{node}=\frac{1}{n}\sum_{i=1}^{n}(y_i-\bar{y})^2
\]

Trong đó:
- **n_leaf:** Số mẫu tại nút lá.
- **y_i:** Doanh số thực tế của mẫu thứ i.
- **ȳ:** Doanh số trung bình của các mẫu trong nút.
- **ŷ_leaf:** Giá trị cây dự đoán tại nút lá.

## 5. DATA USED – DỮ LIỆU SỬ DỤNG
- Dữ liệu có nhãn là **giá trị số**.
- Đặc trưng đầu vào cần ở dạng mà thuật toán triển khai có thể so sánh theo ngưỡng.
- Xử lý được mối quan hệ **phi tuyến** và tương tác giữa các đặc trưng.
- Cây quá sâu dễ học thuộc dữ liệu huấn luyện (**Overfitting**).

## 6. EVALUATION – ĐÁNH GIÁ
- **MAE:** Trung bình độ lệch tuyệt đối giữa doanh số thực tế và dự đoán.
- **MSE:** Phạt nặng các dự đoán sai lệch lớn.
- **RMSE:** Sai số trung bình theo cùng đơn vị với doanh số.
- **R²:** Đo khả năng giải thích biến thiên của doanh số.
- **MAPE:** Sai số tương đối tính theo %, cần chú ý khi doanh số thực tế bằng hoặc gần 0.

**Lưu ý:** Nên so sánh điểm trên **Train/Test** để xem cây có bị quá khớp hay không.

## 7. THÀNH PHẦN QUAN TRỌNG
- **Parameter:** Cấu trúc cây, đặc trưng chia, ngưỡng chia và giá trị dự đoán ở nút lá.
- **Hyperparameter `max_depth`:** Giới hạn độ sâu tối đa của cây.
- **Hyperparameter `min_samples_split`:** Số mẫu tối thiểu để một nút được xét chia.
- **Hyperparameter `min_samples_leaf`:** Số mẫu tối thiểu phải có ở mỗi nút lá.
- **Split Criterion:** Tiêu chí chọn phép chia, thường dựa trên giảm lỗi bình phương trong hồi quy.
- **Pruning / Giới hạn độ phức tạp:** Giúp hạn chế cây quá lớn và giảm nguy cơ Overfitting.
