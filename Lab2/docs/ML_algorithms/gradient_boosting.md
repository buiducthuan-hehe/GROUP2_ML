# Gradient Boosting Regressor

**Mục tiêu:** xây các mô hình nhỏ theo thứ tự, mỗi mô hình mới sửa phần sai số còn lại.

**Training:** bắt đầu từ dự báo đơn giản, thêm cây để điều chỉnh sai số theo learning rate.

**Tham số:** `n_estimators=8`, `learning_rate=0.1`, `max_depth=3`.

**Ưu điểm:** biểu diễn quan hệ phi tuyến; **hạn chế:** nhạy tham số, có thể quá khớp và chạy lâu.
