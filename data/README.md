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

## Project 2 — Sales Prediction

Project 2 sử dụng dữ liệu phục vụ dự báo doanh số, theo quy ước hiện có là `data/raw/sales.csv`.

Nguồn tham khảo: Online Retail, Walmart Sales, Rossmann Store Sales, Superstore Sales. Chỉ chọn nguồn đáp ứng đề tài và điều kiện sử dụng thực tế.

| Mục | Thông tin cần bổ sung bởi người phụ trách Project 2 |
|---|---|
| Nguồn/link | Chưa xác nhận |
| Số dòng/số cột | Chưa xác nhận |
| Cột mục tiêu | Chưa xác nhận |
| Cột ngày | Chưa xác nhận |
| Đặc trưng sử dụng | Chưa xác nhận |
| Giấy phép/giới hạn | Chưa xác nhận |

Nếu dataset không có thông tin khách hàng, marketing hoặc mùa vụ thì phải nêu rõ; không tự tạo những đặc trưng không có nguồn.

## Nguyên tắc chung

- Mỗi Project quản lý dữ liệu riêng; không ghi đè dữ liệu Project khác.
- Không commit dữ liệu gốc hoặc dữ liệu cá nhân.
- Ghi rõ nguồn, phép chia, tiêu chí loại mẫu và các giới hạn.
