# Dữ liệu dùng trong GROUP2_ML

## Project 1 — SpamAssassin Public Corpus

Nguồn công khai: <https://spamassassin.apache.org/old/publiccorpus/>
Mô tả/giới hạn sử dụng: <https://spamassassin.apache.org/old/publiccorpus/readme.html>

**Đúng hai gói sử dụng trong thí nghiệm:**

| Gói gốc | Nhãn |
|---|---|
| `20030228_easy_ham.tar.bz2` | ham = 0 |
| `20030228_spam.tar.bz2` | spam = 1 |

Các gói `easy_ham_2`, `hard_ham`, `spam_2` **chưa đưa vào thí nghiệm này**. Không tải 5 gói rồi ghi báo cáo như thể đã dùng cả 5.

### Đặt dữ liệu đúng chỗ (không đưa lên GitHub)

```text
data/
├── raw/
│   └── project1_spam/
│       ├── corpus_downloads/
│       │   ├── 20030228_easy_ham.tar.bz2
│       │   └── 20030228_spam.tar.bz2
│       └── spam.csv
└── processed/
    └── project1_spam/
        ├── train.csv
        └── test.csv
```

Chạy trong Terminal ở thư mục gốc repo:

```powershell
python -m project1_spam.prepare_dataset
python -m project1_spam.audit_data
python -m project1_spam.export_split
```

Dữ liệu `.csv` ban đầu có cột `text` và `label` (`ham`/`spam`). Sau `load_data()`, nhãn thành 0/1. Dữ liệu được làm sạch, loại trùng, chia 80% Train / 20% Test (stratify, seed 42).

**Lần thực nghiệm đã ghi nhận:** 2.996 mẫu ban đầu, loại 88 trùng, còn 2.908 mẫu (2.472 ham + 436 spam); train 2.326, test 582. Chỉ xác nhận con số này sau khi đã chạy lại trên nguồn cùng phiên bản. Xem `project1_spam/DATA_PREPROCESSING.md`.

### Quy định an toàn

Không commit các file `.tar.bz2`, `spam.csv`, `train.csv`, `test.csv`, email cá nhân hay model `.joblib`. Không đưa đoạn trích email gốc vào notebook, Markdown hoặc slide. Nếu dùng dữ liệu lịch sử, ghi rõ hạn chế.

## Project 2 — Online Retail (UCI)
Nguồn: Chen, D. (2015), https://doi.org/10.24432/C5BW33, CC BY 4.0.
File người dùng gửi: 541.909 dòng, 8 cột. Đơn vị mục tiêu: lượng bán gộp theo sản phẩm/tuần. Chọn 100 sản phẩm từ 8 tuần đầu; đặc trưng StockCode, lịch, lag và thống kê quá khứ. Không có marketing/tồn kho.
Xem project2_sales/reports/data_audit.json cho số loại mẫu và project2_sales/README.md cho cách xử lý.

## Nguyên tắc chung

- Mỗi Project quản lý dữ liệu riêng; không ghi đè dữ liệu Project khác.
- Không commit dữ liệu gốc hoặc dữ liệu cá nhân.
- Ghi rõ nguồn, phép chia, tiêu chí loại mẫu và các giới hạn.

