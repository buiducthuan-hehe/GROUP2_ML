## Project 1: Spam (SpamAssassin Public Corpus)

Bộ dữ liệu email thật có nhãn spam / không spam (ham), dùng để phân loại nhị phân.

- **Nguồn:** SpamAssassin Public Corpus
- **Link tải:** https://spamassassin.apache.org/old/publiccorpus/
- **Mô tả và điều khoản của corpus:** https://spamassassin.apache.org/old/publiccorpus/readme.html
- **Giấy phép:** theo trang mô tả của corpus ở link trên (nhóm đã đọc trước khi dùng)

### Các file nén đã dùng

| File | Loại |
|---|---|
| 20030228_easy_ham.tar.bz2 | ham (email bình thường, dễ phân biệt) |
| 20030228_easy_ham_2.tar.bz2 | ham |
| 20030228_hard_ham.tar.bz2 | ham (khó phân biệt với spam) |
| 20030228_spam.tar.bz2 | spam |
| 20050311_spam_2.tar.bz2 | spam |

### Cách có dữ liệu trên máy của bạn

Dữ liệu KHÔNG được đẩy lên git. Làm lần lượt:

1. Tải 5 file nén ở trên vào thư mục `data/raw/project1_spam/corpus_downloads/`
   (giữ nguyên tên file, KHÔNG giải nén).
2. Tạo file CSV tổng hợp từ các file nén:
python -m project1_spam.prepare_dataset

3. Chia train/test và xuất file:

python -m project1_spam.export_split


Lệnh tải bằng PowerShell (chạy từ thư mục gốc repo, mỗi dòng một lệnh):

New-Item -ItemType Directory -Force -Path data\raw\project1_spam\corpus_downloads
Invoke-WebRequest -Uri “https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2” -OutFile “data\raw\project1_spam\corpus_downloads\20030228_easy_ham.tar.bz2”
Invoke-WebRequest -Uri “https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham_2.tar.bz2” -OutFile “data\raw\project1_spam\corpus_downloads\20030228_easy_ham_2.tar.bz2”
Invoke-WebRequest -Uri “https://spamassassin.apache.org/old/publiccorpus/20030228_hard_ham.tar.bz2” -OutFile “data\raw\project1_spam\corpus_downloads\20030228_hard_ham.tar.bz2”
Invoke-WebRequest -Uri “https://spamassassin.apache.org/old/publiccorpus/20030228_spam.tar.bz2” -OutFile “data\raw\project1_spam\corpus_downloads\20030228_spam.tar.bz2”
Invoke-WebRequest -Uri “https://spamassassin.apache.org/old/publiccorpus/20050311_spam_2.tar.bz2” -OutFile “data\raw\project1_spam\corpus_downloads\20050311_spam_2.tar.bz2”


### Thông tin dữ liệu sau xử lý

| Mục | Giá trị |
|---|---|
| Số email sau xử lý | (điền, ví dụ 2.996) |
| Số dòng Train / Test | (điền) / (điền) |
| Tỉ lệ spam / ham | (điền) |
| File CSV tổng hợp | `data/raw/project1_spam/spam.csv` (kiểm tra lại trong `project1_spam/paths.py`) |
| Chi tiết tiền xử lý | xem `project1_spam/DATA_PREPROCESSING.md` |

### Lưu ý
- Đây là email (có tiêu đề và nội dung), không phải tin nhắn SMS.
- Corpus gồm email từ nhiều nguồn và nhiều năm (2003 đến 2005), nên từ vựng và kiểu spam có thể không giống spam hiện nay. Nên nêu điều này ở phần hạn chế trong báo cáo.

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