# GROUP2_ML — Supervised Learning Lab

Bài lab môn Machine Learning (Chương 2: Supervised Learning), gồm 2 project độc lập:

| Project | Loại bài toán | Mô hình | Thước đo chính |
|---|---|---|---|
| [Project 1: Phân loại email spam](project1_spam/) | Classification | Multinomial/Complement NB, Logistic Regression, SVM | Precision, Recall, F1 |
| [Project 2: Dự đoán doanh số](project2_sales/) | Regression | Linear, Ridge, Decision Tree, Random Forest, Gradient Boosting | RMSE, MAE, R² |

## Cấu trúc thư mục

```
GROUP2_ML/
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
git clone https://github.com/buiducthuan-hehe/GROUP2_ML.git
cd GROUP2_ML
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
python -m pip install -r requirements.txt
```

## Cách chạy

1. Tải dữ liệu theo [data/README.md](data/README.md); riêng Project 1 dùng đúng 2 gói SpamAssassin. Dataset email không đưa lên git.
2. Chạy nhanh bằng dòng lệnh (từ thư mục gốc repo):

```bash
# Project 1: chuẩn bị dataset -> audit -> chia 80/20 -> CV + GridSearchCV -> đánh giá
python -m project1_spam.prepare_dataset
python -m project1_spam.audit_data
python -m project1_spam.export_split
## Project 1 — Email Spam Classification

Source chính của Project 1 nằm trong thư mục `Lab1/`.

### Chạy Training

```powershell
python -m Lab1.scripts.training
# Project 2: thêm --date-col nếu có cột ngày, --log-target nếu doanh số lệch phải
python -m project2_sales.train --data data/raw/sales.csv --target sales
```

3. Notebook CHÍNH của Project 1: `project1_spam/notebooks/01_eda_B.ipynb` và `02_modeling_final.ipynb`. Hai notebook `01_eda.ipynb` / `02_modeling.ipynb` là bản khung cũ.
4. Kiểm tra mã nguồn: `pytest`

**Lưu ý:** huấn luyện của Project 1 chỉ dùng một luồng `spam_experiment.py` được gọi qua `python -m project1_spam.train`; chọn theo **CV trên Train**, không chọn theo Test. Xem [README Project 1](project1_spam/README.md).

## Nguyên tắc của repo

- **Không rò rỉ dữ liệu:** TF-IDF, scaler, encoder luôn nằm trong `Pipeline` và chỉ fit trên tập train.
- **Tái lập được:** `random_state=42` cho mọi bước ngẫu nhiên.
- **Project 2:** nếu dữ liệu có cột thời gian thì chia train/test **theo thời gian**, không chia ngẫu nhiên.
- Dữ liệu và mô hình lớn không đẩy lên git (xem `.gitignore`).

## Kết quả

_(điền bảng so sánh mô hình sau khi chạy xong)_

| Project | Mô hình tốt nhất | Thước đo |
|---|---|---|
| 1. Spam | ComplementNB (kết quả đã lưu, cần tái chạy trên corpus gốc) | CV F1 ≈ 0.9711; Test F1 ≈ 0.9581 |
| 2. Sales | | RMSE = |

## Tác giả

_(Họ tên, MSSV, lớp)_
