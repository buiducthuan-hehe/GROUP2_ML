# Dữ liệu Lab 2

- `raw_data/`: giữ nguyên dữ liệu đầu vào (vd. stores.csv); **không xóa**.
- `data_annotation/train.csv` và `test.csv`: bản chia theo thời gian của project gốc; **không sửa**.
- `processed/train_small.csv`, `test_small.csv`: hai file được tạo từ dữ liệu gốc bằng `python -m Lab2.data.scripts.data_preprocessing`.
- `processed/subset_info.json`: thông tin 6 cửa hàng, 6 nhóm hàng và khoảng thời gian.

Chỉ dùng dữ liệu đã xuất trước ở `processed/` trong Training/Evaluation/Demo. Không sử dụng `test.csv` để chọn mô hình.
