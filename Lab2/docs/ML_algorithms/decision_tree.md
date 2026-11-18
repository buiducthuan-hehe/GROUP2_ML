# Decision Tree Regressor

**Mục tiêu:** chia dữ liệu theo điều kiện của các đặc trưng để dự đoán doanh số.

**Training:** ở mỗi nút chọn cách chia làm giảm sai số bình phương, lá dự đoán doanh số trung bình của các mẫu trong lá (theo logic cây tự viết của nhóm).

**Tham số:** `max_depth=6`, `min_samples_split=10`, `min_samples_leaf=5`.

**Điểm cần biết:** nhiều ngày có thể đi vào cùng nút lá và dự đoán giống nhau. Không tự vẽ đường dao động để thay đổi kết quả.
