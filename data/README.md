# Dữ liệu các Project

Thư mục `data/` được sử dụng để lưu trữ dữ liệu cho các project Machine Learning trong repository `GROUP2_ML`.

**Quy định:** Dữ liệu gốc và dữ liệu đã xử lý không được đẩy lên GitHub. Mỗi project có thư mục dữ liệu riêng để tránh nhầm lẫn.

## 1. Project 1 — Email Spam Classification

### Nguồn dữ liệu

Apache SpamAssassin Public Corpus:

https://spamassassin.apache.org/old/publiccorpus/

Hai gói sử dụng:

- `20030228_easy_ham.tar.bz2`
- `20030228_spam.tar.bz2`

### Cấu trúc lưu trữ

```text
data/
├── raw/
│   └── project1_spam/
│       ├── corpus_downloads/
│       │   ├── 20030228_easy_ham.tar.bz2
│       │   └── 20030228_spam.tar.bz2
│       └── spam.csv
│
└── processed/
    └── project1_spam/
        ├── train.csv
        └── test.csv
```

### Định dạng CSV

| Cột | Ý nghĩa |
|---|---|
| text | Nội dung văn bản email |
| label | Nhãn ham/spam, được chuẩn hóa thành 0/1 khi đọc dữ liệu |

### Thống kê sau làm sạch

| Thông tin | Giá trị |
|---|---:|
| Tổng mẫu | 2.908 |
| Ham | 2.472 |
| Spam | 436 |
| Train | 2.326 |
| Test | 582 |

Chi tiết về cách xử lý xem tại:

`project1_spam/DATA_PREPROCESSING.md`

## 2. Project 2 — Sales Prediction

Project 2 sử dụng dữ liệu phục vụ dự báo doanh số.

Một số dataset tham khảo:

- Online Retail
- Walmart Sales
- Rossmann Store Sales
- Superstore Sales

Dữ liệu được lưu theo quy ước riêng của Project 2. Với cấu trúc hiện tại, file dữ liệu đầu vào là:

`data/raw/sales.csv`

### Thông tin dataset cần bổ sung

| Mục | Nội dung |
|---|---|
| Nguồn / link | Chưa cập nhật |
| Số dòng / số cột | Chưa cập nhật |
| Cột mục tiêu | Chưa cập nhật |
| Cột ngày | Chưa cập nhật |
| Đặc trưng sử dụng | Chưa cập nhật |
| Giấy phép dữ liệu | Chưa cập nhật |

Lưu ý: Những bộ dữ liệu về doanh số không nhất thiết có đầy đủ thông tin về khách hàng, marketing, mùa vụ và các nhóm đặc trưng khác. Người phụ trách Project 2 cần ghi rõ những đặc trưng thực sự có trong dataset.

## 3. Quy định chung

- Không đưa dữ liệu gốc chứa thông tin email hoặc dữ liệu cá nhân lên GitHub.
- Không ghi đè dữ liệu của project khác.
- Mỗi project tự quản lý đường dẫn và quy trình xử lý dữ liệu.
- Ghi rõ nguồn, phương pháp xử lý và hạn chế của bộ dữ liệu.
- Đưa source code, tài liệu và kết quả tổng hợp phù hợp lên GitHub thay vì dữ liệu gốc.