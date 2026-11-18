# Thiết kế Lab 2 — Luồng dữ liệu thống nhất

```text
Lab2/data/data_annotation/train.csv + test.csv (dữ liệu gốc, giữ nguyên)
                    │
                    ▼
  data/scripts/data_preprocessing.py
       │             │
       ▼             ▼
 train_small.csv   test_small.csv             [data/processed/]
       │             │
       ├──► EDA      │
       │             │
       ▼             ▼
  data/scripts/feature_engineering.py  ◄──── sử dụng chung
       │             │
       ▼             ▼
 scripts/training.py      scripts/evaluate.py
       │                          ▲
       ├── 3-Fold CV               │
       ├── select by RMSE           │
       ├── fit final Train          │
       └── save sales_model.joblib ─┘
                            │
                            ▼
                  scripts/demo_web.py
```

## Nguyên tắc

1. `data_annotation` là dữ liệu gốc đã chia theo thời gian: không sửa hoặc ghi đè.
2. `processed` chỉ có tập con cố định **6 cửa hàng × 6 nhóm hàng**. Cấu hình ở `Lab2/config.py`.
3. **Chỉ một** hàm `build_features()` được dùng cho Train, Validation, Test và Demo.
4. Mọi đặc trưng doanh số (`mean_7`, `mean_14`, `same_weekday_*`) đều được tạo từ **14 ngày ngay trước** mốc dự báo; hàm từ chối lịch sử tương lai.
5. Bộ mã hóa và chuẩn hóa được `fit` bên trong Pipeline trên Train mỗi Fold, không fit trên Validation/Test.
6. Chọn 1 trong 4 thuật toán tự viết theo **mean CV RMSE**, sau đó fit lại trên các cửa sổ Train trước Test.
7. Evaluation mới đọc nhãn Test để chấm điểm. Demo dự báo không dùng nhãn Test.
8. Dù biểu đồ thẳng hay gợn sóng, không chỉnh số dự đoán cho đẹp. So sánh thêm Baseline 7 ngày.
