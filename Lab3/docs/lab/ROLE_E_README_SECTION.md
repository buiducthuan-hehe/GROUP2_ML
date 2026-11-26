## Lab 3 – Đánh giá và tích hợp (Role E)

**Mục tiêu:** so sánh chất lượng phân cụm khách hàng của K-Means, DBSCAN và Hierarchical, phân tích các nhóm khách hàng, xuất báo cáo và demo. Đây là một phần của project Lab 3, không phải project độc lập.

**Chạy từ thư mục gốc `GROUP2_ML`** với Python 3.11+ và `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `pytest` đã cài:

```powershell
python -m Lab3.data.scripts.data_preprocessing
python -m Lab3.scripts.check_role_e
python -m pytest Lab3/tests/test_evaluation.py Lab3/tests/test_lab3_pipeline.py Lab3/tests/test_role_e_handoff.py -v
```

### Input thật từ các thành viên

- A: `Lab3/data/processed/customers_clean.csv`
- B/C: `Lab3/data/processed/customers_scaled.csv` chứa `customer_id,age,annual_income,spending_score` đúng theo phép chuẩn hóa đã dùng để huấn luyện.
- B: `Lab3/report/eval_result/kmeans_labels.csv`
- C: `Lab3/report/eval_result/dbscan_labels.csv` và `hierarchical_labels.csv`
- D: ảnh kết quả tại `Lab3/images/output/`

Mỗi CSV nhãn có `customer_id,cluster`; DBSCAN dùng `-1` cho noise. Không tạo nhãn giả để chạy báo cáo thật.

### Chạy kết quả cuối

```powershell
python -m Lab3.main --scaled-features Lab3/data/processed/customers_scaled.csv --require-scaled --require-all
```

Chương trình sẽ xuất bảng so sánh, profile từng cụm, biểu đồ và trang `demo.html` trong `Lab3/report/eval_result/` khi đầu vào hợp lệ. Mở `demo.html` bằng trình duyệt. Nếu thiếu dữ liệu, thông báo lỗi là hành vi đúng; hãy nhận đầu vào thật từ chủ phần việc.

### Tài liệu

- `Lab3/docs/lab/LAB3_REPORT.md`: báo cáo cuối cùng (phải cập nhật từ kết quả thực tế).
- `Lab3/docs/lab/ROLE_E_FINAL_CHECKLIST.md`: checklist bàn giao và GitHub.
- `Lab3/docs/design/DATA_PREPROCESSING.md`: phần dữ liệu A.
