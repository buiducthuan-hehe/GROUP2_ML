# Linear Regression

**Mục tiêu:** Dự đoán giá trị liên tục bằng tổ hợp có trọng số của các đặc trưng: \(\hat y = w^T x+b\).

**Training:** cập nhật trọng số để giảm sai số bình phương. Trong bài Lab dùng phiên bản `MyLinearRegression` của nhóm, đầu vào qua StandardScaler.

**Ưu điểm:** đơn giản, dễ giải thích. **Hạn chế:** chỉ mô tả tốt quan hệ gần tuyến tính; có thể dự đoán âm trước khi cắt về 0.

**Kiểm tra:** MAE/RMSE và khả năng thắng Baseline trên Validation.
