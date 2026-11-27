# Lab 3 – Role E: Evaluation & Integration

## Phạm vi

- Nhận dữ liệu đã làm sạch từ Role A, nhãn cụm thực tế của B/C.
- Tính Silhouette cho K-Means / DBSCAN / Hierarchical khi hợp lệ.
- Báo cáo số cụm, số nhiễu và tỷ lệ khách hàng được gán cụm.
- Phân tích đặc điểm nhóm theo tuổi, thu nhập và điểm chi tiêu.
- Xuất CSV, Markdown, scatter plots và demo HTML độc lập.
- Phát hiện thiếu nhãn mô hình; **không tạo nhãn giả hoặc huấn luyện lại B/C**.

## Input cần từ B/C (định dạng bắt buộc)

Tạo các CSV trong `Lab3/report/eval_result/`:

- `kmeans_labels.csv`
- `dbscan_labels.csv` (noise có nhãn -1)
- `hierarchical_labels.csv`

Ví dụ định dạng **minh họa thôi, không phải kết quả thật**:

```csv
customer_id,cluster
1,0
2,1
3,0
```

Mỗi file phải có đúng toàn bộ customer_id trong `customers_clean.csv`, không trùng hoặc thiếu.
Các file có thể xáo trộn dòng: hệ thống tự nối đúng theo ID.

## Quan trọng: feature space

Các mô hình B/C cần cùng đặc trưng (`age`, `annual_income`, `spending_score`) và
cùng phương pháp chuẩn hóa để so sánh hợp lý. Mặc định Role E tính Silhouette
trong không gian StandardScaler vừa fit từ dữ liệu sạch **chỉ nhằm đánh giá**;
điều này không xác nhận B/C đã train theo phương pháp giống nhau.

Cách chuẩn nhất: B cung cấp file `customers_scaled.csv` có các cột
`customer_id,age,annual_income,spending_score` đã chuẩn hóa, và C cũng dùng đúng
file đó. Lúc đó Role E chạy `--scaled-features` để chấm đúng ma trận đã train.

## Chạy từ thư mục gốc GROUP2_ML

```powershell
python -m pip install numpy pandas matplotlib scikit-learn pytest
python -m Lab3.data.scripts.data_preprocessing
python -m pytest Lab3/tests/test_evaluation.py Lab3/tests/test_lab3_pipeline.py -v
python -m Lab3.main
```

Nếu có ma trận đã chuẩn hóa của nhóm:

```powershell
python -m Lab3.main --scaled-features Lab3/data/processed/customers_scaled.csv
```

## Các file xuất trong `Lab3/report/eval_result/`

- `model_comparison.csv`
- `<model>_cluster_profile.csv`
- `<model>_scatter.png`
- `silhouette_comparison.png` (nếu có kết quả hợp lệ)
- `FINAL_REPORT.md`
- `demo.html` (mở bằng trình duyệt để trình bày)

Nếu Role D xuất ảnh PNG/JPG sang `Lab3/images/output/` thì demo HTML sẽ
trưng bày các ảnh đó. Nếu chưa có, trang demo thông báo rõ phần còn thiếu.

## Giới hạn

Đây là bộ tích hợp đọc kết quả hiện có của nhóm. Chưa thể xác nhận thuật toán
B/C/D và giao diện tương tác nếu chưa có mã nguồn/đầu ra thực tế của họ. Không
nên tuyên bố toàn bộ Lab3 đã chạy thành công chỉ vì test Role E đạt.

## Bổ sung bước tiếp theo – chốt báo cáo cuối

Trước khi xuất báo cáo cuối, chạy `python -m Lab3.scripts.check_role_e` để kiểm tra các file còn thiếu. `FOUND` chỉ cho biết file tồn tại, không chứng minh thuật toán đúng.

Khi đã có đủ ba file nhãn từ B/C và một ma trận được cả B/C dùng chung, chạy chế độ đánh giá chặt chẽ:

```powershell
python -m Lab3.main --scaled-features Lab3/data/processed/customers_scaled.csv --require-scaled --require-all
```

Kết quả tổng hợp mới: `Lab3/report/eval_result/LAB3_REPORT_GENERATED.md`.
Cần xác nhận tham số và cách huấn luyện thật của B/C/D trước khi chốt `LAB3_REPORT.md`.

Nhãn được cung cấp bởi B/C có thể xuất an toàn với hàm `export_labels` trong
`Lab3.scripts.cluster_handoff`; tuyệt đối không gọi lại `fit_predict` chỉ để thay thế kết quả thật.
