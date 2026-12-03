# LINEAR REGRESSION (HỒI QUY TUYẾN TÍNH)

## 1. PURPOSE – MỤC ĐÍCH
- Là thuật toán **Supervised Learning**, thuộc nhóm **Regression (Hồi quy)**.
- Dùng để dự đoán **giá trị số liên tục**, ví dụ doanh số bán hàng.
- **Bản chất:** Tìm mối quan hệ tuyến tính giữa các đặc trưng đầu vào và giá trị cần dự đoán bằng cách học **trọng số (Weight)** và **hệ số chệch (Bias)**.

**Ví dụ:** Dựa vào giá bán, số lượng khuyến mãi và thời điểm bán để dự đoán số sản phẩm bán được.

## 2. INPUT – ĐẦU VÀO
- **X_train:** Các đặc trưng dùng huấn luyện, ví dụ giá bán, mức giảm giá, ngày trong tuần.
- **y_train:** Doanh số thực tế tương ứng với từng mẫu dữ liệu.
- **X_new:** Đặc trưng của ngày hoặc sản phẩm mới cần dự đoán.

**Chú thích:**
- **Feature:** Đặc trưng đầu vào giúp mô hình dự đoán.
- **Target:** Giá trị thực tế cần dự đoán, ở đây là doanh số.
- **Weight (w):** Mức ảnh hưởng của từng đặc trưng đến dự đoán.
- **Bias (b):** Hệ số chệch giúp đường dự đoán không bắt buộc đi qua gốc tọa độ.

## 3. OUTPUT – ĐẦU RA
- **Training:** Học được các trọng số **w** và hệ số chệch **b** để giảm sai số dự đoán.
- **Inference:** Trả về một **giá trị số** dự đoán, không phải nhãn phân loại.

**Ví dụ:** Dữ liệu ngày mai → mô hình dự đoán **120 sản phẩm**.

## 4. HOW IT WORKS – CÁCH HOẠT ĐỘNG
1. Nhận dữ liệu gồm các đặc trưng **X** và doanh số thực tế **y**.
2. Khởi tạo hoặc xác định các trọng số **w** và hệ số chệch **b**.
3. Tính doanh số dự đoán từ các đặc trưng đầu vào.
4. So sánh dự đoán với doanh số thực tế để tính **Loss (Sai số)**.
5. Tìm bộ trọng số làm sai số nhỏ nhất (ví dụ dùng **Gradient Descent** hoặc cách giải trực tiếp, tùy triển khai).
6. Sử dụng mô hình đã học để dự đoán doanh số cho dữ liệu mới.

**Công thức dự đoán:**

\[
\hat{y}=w_1x_1+w_2x_2+\cdots+w_nx_n+b
\]

**Công thức MSE (hàm mất mát thường dùng):**

\[
MSE=\frac{1}{m}\sum_{i=1}^{m}(y_i-\hat{y}_i)^2
\]

Trong đó:
- **x:** Giá trị đặc trưng đầu vào.
- **w:** Trọng số của từng đặc trưng.
- **b:** Hệ số chệch.
- **y:** Doanh số thực tế; **ŷ:** doanh số dự đoán.
- **m:** Số mẫu dữ liệu.

## 5. DATA USED – DỮ LIỆU SỬ DỤNG
- Dữ liệu có nhãn dạng **giá trị số** (bài toán hồi quy).
- Đầu vào phải được biểu diễn thành các đặc trưng số; biến phân loại cần mã hóa nếu sử dụng.
- Phù hợp khi quan hệ giữa đầu vào và đầu ra có thể được xấp xỉ bằng hàm tuyến tính.
- Dữ liệu có quan hệ phi tuyến phức tạp có thể khiến mô hình dự đoán chưa tốt.

## 6. EVALUATION – ĐÁNH GIÁ
- **MAE:** Sai số tuyệt đối trung bình; thấp hơn thường tốt hơn.
- **MSE:** Trung bình bình phương sai số; phạt mạnh những dự đoán sai nhiều.
- **RMSE:** Căn bậc hai của MSE, cùng đơn vị với doanh số; thấp hơn thường tốt hơn.
- **R²:** Mức độ mô hình giải thích biến thiên của doanh số; càng gần 1 thường càng tốt (có thể âm).
- **MAPE:** Sai số phần trăm tuyệt đối trung bình; không phù hợp khi giá trị thực tế bằng 0 hoặc quá gần 0.

**Lưu ý:** Đây là bài toán **Regression**, không dùng Accuracy/Precision/Recall như bài toán phân loại.

## 7. THÀNH PHẦN QUAN TRỌNG
- **Parameter:** Trọng số **w** và hệ số chệch **b** được học từ dữ liệu.
- **Loss Function:** Hàm đo mức độ dự đoán sai, thường là MSE.
- **Gradient Descent:** Một phương pháp cập nhật trọng số theo hướng giảm Loss (nếu mã nguồn dùng cách này).
- **Learning Rate:** Bước cập nhật trọng số trong Gradient Descent, không bắt buộc có ở mọi cách triển khai Linear Regression.
- **Overfitting:** Mô hình phù hợp quá mức với tập train và kém trên dữ liệu mới; cần đánh giá trên tập test.
