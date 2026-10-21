# Project 1 — Data & Preprocessing (phần B)

## 1. Nguồn gốc

- **Bài toán:** phân loại email thành ham (0) và spam (1).
- **Nguồn:** Apache SpamAssassin Public Corpus: https://spamassassin.apache.org/old/publiccorpus/
- **Hai gói thực nghiệm:** `20030228_easy_ham.tar.bz2` và `20030228_spam.tar.bz2`.
- **Lưu ý:** bộ email lịch sử (khoảng 2002–2003), không đại diện đầy đủ cho spam hiện đại. Cần xem thông tin bản quyền và điều kiện sử dụng từ tài liệu corpus. Không đưa email gốc lên GitHub.
- **Không phải dữ liệu do nhóm tự thu thập/gán nhãn:** nhãn xuất phát từ nhóm tệp trong corpus. Nhóm tự viết script chuyển đổi và làm sạch.

## 2. Luồng xử lý dữ liệu

`corpus_downloads/*.tar.bz2` → `prepare_dataset.py` (lấy phần thân `text/plain`, gán nhãn) → `data/raw/project1_spam/spam.csv` (`text`, `label`) → `data.py:load_data()` (bỏ thiếu/rỗng, chuẩn hóa nhãn, loại văn bản trùng sau `clean_text`, từ chối nhãn mâu thuẫn) → `split_data()` (80% train / 20% test, `stratify`, `SEED=42`) → TF-IDF trong `Pipeline` **chỉ được fit trên train** → mô hình → đánh giá trên test.

> `data/processed/project1_spam/train.csv` và `test.csv` là bản xuất phục vụ kiểm tra/EDA. `train.py` vẫn chia trực tiếp từ `spam.csv` với cùng hàm `split_data()` và seed, nên cho cùng tập nếu dữ liệu gốc không đổi.

## 3. Các lệnh (chạy từ thư mục gốc GROUP2_ML với .venv)

```powershell
python -m project1_spam.prepare_dataset
python -m project1_spam.audit_data
python -m project1_spam.export_split
python -m pytest -q
python -m project1_spam.train --data data/raw/project1_spam/spam.csv --tune
```

Mở `project1_spam/notebooks/01_eda_B.ipynb`, chọn kernel `.venv`, chạy **Run All** để lưu biểu đồ vào `project1_spam/reports/figures/`.

## 4. Số liệu thực nghiệm (điền từ Terminal, KHÔNG tự ước lượng)

| Chỉ tiêu | Giá trị |
|---|---|
| Số email trích xuất ham/spam | ... / ... |
| Tổng số dòng `spam.csv` | ... |
| Số dòng thiếu/rỗng | ... |
| Số dòng trùng nội dung sau chuẩn hóa | ... |
| Số dòng hợp lệ sau load_data() | ... |
| Train / Test | ... / ... |
| Tỷ lệ spam sau làm sạch | ...% |
| Chồng lặp văn bản chuẩn hóa Train/Test | ... (kỳ vọng 0) |

**Kết quả chạy trước khi chỉnh quy trình** (để đối chiếu, không phải kết quả cuối): CSV có 2.972 dòng, trong đó 2.501 ham và 471 spam; code cũ còn 2.910 mẫu sau `drop_duplicates()` và chia 2.328/582. Sau khi thay `data.py`, **phải chạy lại audit, chia tập, huấn luyện và cập nhật số liệu thực tế** vì quy tắc bỏ trùng đã được tăng cường.

## 5. Phương pháp, bảo đảm không rò rỉ dữ liệu

- `clean_text()` là quy tắc cố định, không học từ dữ liệu.
- Loại các bản ghi tương đương theo cùng phép `clean_text()` **trước** khi chia, tránh một nội dung xuất hiện ở cả train/test. Văn bản tương đương có nhãn mâu thuẫn sẽ gây lỗi để kiểm tra nguồn.
- Tỷ lệ nhãn được giữ gần tương đương giữa hai tập bằng `stratify`.
- Từ vựng TF-IDF và các mô hình chỉ học từ train; với `GridSearchCV`, TF-IDF được fit lại trong từng fold train.
- `--tune` dùng cross-validation trong train (không có validation cố định). **Lưu ý cần trao đổi với thành viên Modeling:** `train.py` hiện so sánh/chọn mô hình tốt nhất dựa trên F1 ở tập test; cách này có thể gây thiên lệch khi chọn mô hình. Để báo cáo kết quả cuối nghiêm ngặt, nên chọn mô hình và tham số dựa trên CV trong train, chỉ dùng test để đánh giá cuối cùng một lần.
- **Giới hạn đáng lưu ý:** file CSV là phần `text/plain` của email, không có ảnh/đính kèm, không giữ metadata dưới dạng cột riêng. Corpus có thể gồm chuỗi được trích dẫn, chữ ký, liên kết và header trong chính body. Cùng một nội dung gần giống nhưng không trùng sau chuẩn hóa vẫn có thể hiện diện trong hai tập; không khẳng định đã xử lý mọi dạng near-duplicate.

## 6. Giới hạn và an toàn dữ liệu

- Corpus cũ, cách viết spam hiện nay khác; ít spam hơn ham.
- Ham từ `easy_ham` có thể tương đối dễ, nên kết quả trên test này chưa chứng minh khả năng tổng quát ở sản phẩm thực tế.
- Không công bố email gốc, địa chỉ người gửi hoặc đoạn trích có thông tin cá nhân trong ảnh chụp báo cáo.
- Tuân thủ README/bản quyền tại nguồn, không tự suy diễn giấy phép cho mọi email.

## 7. Phân công — ranh giới phần B

**Phần B phụ trách:** nguồn và schema dữ liệu, chuyển đổi corpus → CSV, kiểm kê/EDA, xử lý thiếu/rỗng/trùng/mâu thuẫn, chia Train/Test, quy tắc clean_text, giải thích TF-IDF và phòng tránh leakage.

**Phần huấn luyện/đánh giá** (`train.py`, `evaluate.py`) tiếp tục thuộc thành viên phụ trách modeling. Phần B cần giao đường dẫn dữ liệu đã thống nhất và bảng thống kê cho thành viên đó; không tự thay đổi API mô hình.
