## Role E – Evaluation & Integration

Sau khi chạy `python -m Lab3.data.scripts.data_preprocessing`, B và C cần xuất
`kmeans_labels.csv`, `dbscan_labels.csv`, `hierarchical_labels.csv` (có cột
`customer_id,cluster`) vào `Lab3/report/eval_result/`.

```powershell
python -m pytest Lab3/tests/test_evaluation.py Lab3/tests/test_lab3_pipeline.py -v
python -m Lab3.main
```

Sau đó mở `Lab3/report/eval_result/demo.html` để xem kết quả và các biểu đồ.
Đọc `Lab3/docs/lab/ROLE_E_HANDOFF.md` để biết định dạng input và các trường hợp
Silhouette không hợp lệ. Code Role E không huấn luyện lại mô hình B/C.
