# Project 1 — Nguồn dữ liệu, làm sạch và chia tập (phần B)

## 1. Nguồn và phạm vi

- **Bài toán:** phân loại email thành **ham (0)** và **spam (1)**.
- **Corpus gốc:** [Apache SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/). Xem thêm [hướng dẫn của nguồn](https://spamassassin.apache.org/old/publiccorpus/readme.html) về quyền và giới hạn sử dụng.
- **Đúng 2 gói được script sử dụng:** `20030228_easy_ham.tar.bz2` và `20030228_spam.tar.bz2`.
- Hai gói này thuộc tập email lịch sử (đầu những năm 2000). Nhóm không tự thu thập hay tự gán nhãn; nhãn được xác định theo gói nguồn. Không phát hành lại email gốc.

## 2. Quy trình có thể tái lập

1. Tải hai `.tar.bz2` từ nguồn trên, giữ trong `data/raw/project1_spam/corpus_downloads/`.
2. `python -m project1_spam.prepare_dataset` đọc email bên trong archive mà không giải nén lên ổ đĩa; loại tệp quản trị; ưu tiên `text/plain`, **nếu không có thì chuyển `text/html` thành text**; bỏ tệp đính kèm, script/style; tạo `data/raw/project1_spam/spam.csv` với 2 cột `text,label`.
3. `python -m project1_spam.audit_data` kiểm tra rỗng, thiếu, nhãn lạ, nhãn mâu thuẫn, trùng nội dung chuẩn hóa.
4. `python -m project1_spam.export_split` gọi `load_data` và `split_data` (`stratify`, `SEED=42`, 80/20) để xuất `data/processed/project1_spam/train.csv` và `test.csv`.
5. **Notebook EDA chuẩn:** `project1_spam/notebooks/01_eda_B.ipynb`. Đọc dữ liệu đã chia; khám phá từ/ngôn ngữ trên train để tránh ảnh hưởng lựa chọn đặc trưng bằng test.
6. **Modeling chuẩn:** `python -m project1_spam.train` (tương đương `python spam_experiment.py`), dùng CSV đã xuất. TF-IDF là bước trong Pipeline, chỉ fit trên train của từng CV fold. Chọn mô hình bằng F1 5-fold CV trên train, không chọn theo test.

## 3. Thống kê thực tế đã xác nhận trên máy nhóm

| Bước | Kết quả |
|---|---:|
| Tệp email (không tính 2 tệp quản trị) | 3.000 |
| Email trích xuất có văn bản | 2.996 |
| Ham trước làm sạch | 2.500 |
| Spam trước làm sạch | 496 |
| Email không trích xuất được nội dung | 4 |
| Dòng trùng sau `clean_text` | 88 |
| Dòng sau làm sạch | **2.908** |
| Ham sau làm sạch | **2.472** |
| Spam sau làm sạch | **436** |
| Train | **2.326** (1.977 ham, 349 spam) |
| Test | **582** (495 ham, 87 spam) |
| Trùng nội dung sau chuẩn hóa Train/Test | **0** |

**Chú ý:** những con số trên thuộc lần chạy corpus của nhóm (được ghi nhận trong đầu ra trước đó), không được tự động suy ra cho corpus khác. Chạy lại `audit_data` để kiểm tra khi thay nguồn hay tiền xử lý.

## 4. Vì sao phải chuyển HTML?

Chẩn đoán nguồn cho thấy trong gói spam có **211 email không chứa phần `text/plain` nhưng có `text/html`**. Nếu chỉ đọc plain text sẽ loại phần lớn các email đó và làm lệch tỉ lệ nhãn. Script trích xuất hiện tại dùng HTML fallback để giảm mất dữ liệu. Sau đó văn bản vẫn qua kiểm tra sạch/trùng trước khi chia.

## 5. Chống data leakage và giới hạn

- `clean_text` là quy tắc cố định, được dùng trong **phát hiện trùng** và **TfidfVectorizer**.
- Kiểm tra nội dung trùng theo `clean_text` trước khi chia; nhãn mâu thuẫn phải được xử lý ở nguồn, không tự chọn nhãn.
- `train.csv` và `test.csv` được dùng trực tiếp cho modeling; không còn thêm một đường chia khác cho luồng CLI chuẩn.
- Không fit TF-IDF trên toàn bộ dữ liệu; GridSearchCV chỉ dùng train.
- Chưa loại hết **near-duplicates**, tín hiệu nguồn dữ liệu hoặc nhiễu ngôn ngữ. Dữ liệu cũ, easy_ham tương đối dễ và spam chiếm tỷ lệ thấp, nên kết quả có thể cao hơn khi gặp email thực tế mới.
- Không công bố văn bản email/địa chỉ gửi trong notebook, bảng lỗi hoặc slide. Báo cáo chỉ hiển thị thống kê và ví dụ **tự viết**.
- Không tuyên bố toàn bộ nội dung email theo giấy phép Apache; xem quyền của corpus và chủ sở hữu nội dung email ở trang nguồn.

## 6. Ranh giới trách nhiệm và tệp liên quan

**Người B:** `prepare_dataset.py`, `data.py`, `preprocess.py`, `audit_data.py`, `export_split.py`, `01_eda_B.ipynb`, tài liệu về nguồn/trích xuất/chia dữ liệu.

**Người C:** `spam_experiment.py`, `project1_spam/train.py`, `evaluate.py`, `predict.py`, `02_modeling_final.ipynb`, kết quả và biểu đồ modeling.

**Nhóm trưởng:** kiểm thử end-to-end, review, thống nhất README, đảm bảo an toàn khi commit và tổng hợp báo cáo cuối.
