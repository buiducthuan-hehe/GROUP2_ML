# ML Supervised Learning Lab

Bài lab môn Machine Learning (Chương 2: Supervised Learning), gồm 2 project độc lập:

| Project | Loại bài toán | Mô hình | Thước đo chính |
|---|---|---|---|
| [Project 1: Phân loại email spam](project1_spam/) | Classification | Naive Bayes, Logistic Regression, SVM | Precision, Recall, F1 |
| [Project 2: Dự đoán doanh số](project2_sales/) | Regression | Linear, Ridge, Decision Tree, Random Forest, Gradient Boosting | RMSE, MAE, R² |

## Cấu trúc thư mục

```
ml-supervised-lab/
├── README.md
├── requirements.txt
├── .gitignore
├── common/                # hàm dùng chung (seed, lưu hình)
├── data/
│   ├── README.md          # hướng dẫn tải dữ liệu
│   ├── raw/               # dữ liệu gốc (KHÔNG đẩy lên git)
│   └── processed/
├── project1_spam/
│   ├── data.py  preprocess.py  train.py  evaluate.py  predict.py
│   ├── notebooks/         # 01_eda, 02_modeling
│   ├── models/            # mô hình đã lưu (không đẩy lên git)
│   └── reports/           # bảng so sánh, hình
├── project2_sales/
│   ├── data.py  features.py  train.py  evaluate.py  predict.py
│   ├── notebooks/
│   ├── models/
│   └── reports/
├── tests/                 # kiểm tra nhanh bằng dữ liệu giả
├── docs/PLAN.md           # kế hoạch và checklist từng bước
└── report/                # báo cáo cuối
```

## Cài đặt

```bash
git clone <URL-repo-cua-ban>
cd ml-supervised-lab
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Cách chạy

1. Tải dữ liệu theo [data/README.md](data/README.md) và đặt vào `data/raw/`.
2. Chạy nhanh bằng dòng lệnh (từ thư mục gốc repo):

```bash
# Project 1: thêm --tune để chạy GridSearchCV
python -m project1_spam.train --data data/raw/spam.csv --text-col text --label-col label

# Project 2: thêm --date-col nếu có cột ngày, --log-target nếu doanh số lệch phải
python -m project2_sales.train --data data/raw/sales.csv --target sales
```

3. Hoặc làm theo từng bước trong các notebook ở `projectX/notebooks/`.
4. Kiểm tra mã nguồn: `pytest`

## Nguyên tắc của repo

- **Không rò rỉ dữ liệu:** TF-IDF, scaler, encoder luôn nằm trong `Pipeline` và chỉ fit trên tập train.
- **Tái lập được:** `random_state=42` cho mọi bước ngẫu nhiên.
- **Project 2:** nếu dữ liệu có cột thời gian thì chia train/test **theo thời gian**, không chia ngẫu nhiên.
- Dữ liệu và mô hình lớn không đẩy lên git (xem `.gitignore`).

## Kết quả

_(điền bảng so sánh mô hình sau khi chạy xong)_

| Project | Mô hình tốt nhất | Thước đo |
|---|---|---|
| 1. Spam | | F1 = |
| 2. Sales | | RMSE = |

## Tác giả

_(Họ tên, MSSV, lớp)_
