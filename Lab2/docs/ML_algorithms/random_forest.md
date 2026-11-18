# Random Forest Regressor

**Mục tiêu:** dùng tập hợp các cây quyết định để dự đoán thay vì phụ thuộc một cây.

**Training:** nhiều cây trên các mẫu con (bootstrap theo mã nguồn nhóm), kết hợp dự đoán bằng trung bình.

**Tham số:** `n_estimators=5`, `max_depth=6`.

**Ưu điểm:** thường ổn định hơn một cây; **hạn chế:** chi phí huấn luyện và giải thích cao hơn.
