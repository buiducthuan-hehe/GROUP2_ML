# Project 1: Phân loại Email Spam

## 1. Giới thiệu

Project sử dụng các thuật toán Machine Learning để phân loại email thành hai nhóm:

- **Ham (0):** Email bình thường.
- **Spam (1):** Email rác.

Các mô hình được sử dụng gồm Naive Bayes, Logistic Regression và Support Vector Machine (SVM).

## 2. Nguồn dữ liệu

Dữ liệu được lấy từ **Apache SpamAssassin Public Corpus**.

Nguồn: https://spamassassin.apache.org/old/publiccorpus/

Hai bộ dữ liệu sử dụng:

- `20030228_easy_ham.tar.bz2`: Email bình thường.
- `20030228_spam.tar.bz2`: Email spam.

Dữ liệu gốc được lưu trong:

`data/raw/project1_spam/corpus_downloads/`

Dữ liệu sau khi trích xuất được lưu trong:

`data/raw/project1_spam/spam.csv`

**Lưu ý:** Dataset không được đưa lên GitHub. Người chạy chương trình phải tự tải dữ liệu từ nguồn được cung cấp.

## 3. Quy trình xử lý dữ liệu

### Bước 1: Thu thập và trích xuất

Đọc email từ hai gói dữ liệu SpamAssassin.

- Ưu tiên lấy nội dung `text/plain`.
- Nếu email chỉ có HTML, chuyển `text/html` thành văn bản.
- Bỏ qua file đính kèm và các thành phần không cần thiết.
- Gán nhãn `ham` hoặc `spam` theo tập nguồn.

### Bước 2: Kiểm tra và làm sạch

- Kiểm tra dữ liệu thiếu và văn bản rỗng.
- Chuẩn hóa nội dung văn bản.
- Kiểm tra nhãn không hợp lệ hoặc mâu thuẫn.
- Loại bỏ các email trùng nội dung sau chuẩn hóa.

### Bước 3: Chia Train/Test

Chia dữ liệu theo tỷ lệ:

- Train: 80%.
- Test: 20%.

Sử dụng Stratified Sampling để giữ tỷ lệ ham/spam gần tương đương giữa hai tập, với `random_state = 42`.

### Bước 4: Tiền xử lý văn bản

- Chuyển văn bản thành chữ thường.
- Loại bỏ thẻ HTML và ký tự không cần thiết.
- Chuẩn hóa khoảng trắng.
- Sử dụng TF-IDF để chuyển văn bản thành đặc trưng số.

TF-IDF được đặt trong Pipeline để chỉ học từ dữ liệu huấn luyện, giúp tránh rò rỉ thông tin từ tập Test.

## 4. Kết quả xử lý dữ liệu

| Chỉ số | Kết quả |
|---|---:|
| Tổng email trích xuất | 2.996 |
| Bản ghi trùng bị loại | 88 |
| Tổng email hợp lệ | 2.908 |
| Email ham | 2.472 |
| Email spam | 436 |
| Tập Train | 2.326 |
| Tập Test | 582 |
| Nội dung chuẩn hóa trùng giữa Train/Test | 0 |

Tỷ lệ spam sau làm sạch là khoảng 14,99%.

## 5. Hướng dẫn chạy chương trình

Mở Terminal trong VS Code tại thư mục gốc `GROUP2_ML`.

### Bước 1: Cài đặt thư viện

```bash
python -m pip install -r requirements.txt
```

### Bước 2: Chuẩn bị dữ liệu

Tải hai gói SpamAssassin và đặt trong thư mục:

`data/raw/project1_spam/corpus_downloads/`

Sau đó chạy:

```bash
python -m project1_spam.prepare_dataset
```

### Bước 3: Kiểm tra dữ liệu

```bash
python -m project1_spam.audit_data
```

### Bước 4: Xuất Train/Test

```bash
python -m project1_spam.export_split
```

Hai file được tạo tại:

- `data/processed/project1_spam/train.csv`
- `data/processed/project1_spam/test.csv`

### Bước 5: Phân tích EDA

Mở notebook:

`project1_spam/notebooks/01_eda_B.ipynb`

Chọn đúng Python Kernel và chạy toàn bộ các cell.

Các biểu đồ được lưu trong:

`project1_spam/reports/figures/`

### Bước 6: Huấn luyện mô hình

```bash
python -m project1_spam.train --data data/raw/project1_spam/spam.csv --tune
```

Chương trình huấn luyện và so sánh Naive Bayes, Logistic Regression và SVM.

**Lưu ý:** `train.py` hiện đọc CSV gốc rồi chia dữ liệu bằng cùng hàm và SEED; hai file Train/Test xuất riêng phục vụ kiểm tra và tái sử dụng.

### Bước 7: Kiểm thử

```bash
python -m pytest -q
```

Kết quả kiểm thử đã ghi nhận: `9 passed`.

## 6. Kết quả mô hình

Trong lần thực nghiệm hiện tại, SVM sau tinh chỉnh đạt F1-score bằng **0,9455** và Accuracy bằng **98,45%** trên tập kiểm tra.

Kết quả chi tiết được lưu trong:

`project1_spam/reports/model_comparison.csv`

Lưu ý về phương pháp: phiên bản huấn luyện hiện tại lựa chọn mô hình dựa trên điểm F1 của tập Test. Trong quy trình đánh giá nghiêm ngặt, nên chọn mô hình bằng cross-validation trên tập Train và chỉ dùng Test để đánh giá cuối cùng.

## 7. Các file quan trọng

| File | Chức năng |
|---|---|
| `prepare_dataset.py` | Trích xuất dữ liệu email |
| `data.py` | Làm sạch, chuẩn hóa nhãn và chia dữ liệu |
| `preprocess.py` | Làm sạch văn bản và tạo TF-IDF |
| `audit_data.py` | Kiểm tra chất lượng dataset |
| `export_split.py` | Xuất Train/Test |
| `paths.py` | Quản lý đường dẫn |
| `train.py` | Huấn luyện các mô hình |
| `evaluate.py` | Đánh giá mô hình |
| `predict.py` | Dự đoán nhãn email |
| `notebooks/01_eda_B.ipynb` | Phân tích dữ liệu EDA |
| `DATA_PREPROCESSING.md` | Tài liệu chi tiết phần Data & Preprocessing |

## 8. Hạn chế

- Dữ liệu SpamAssassin được thu thập từ giai đoạn cũ, chưa phản ánh đầy đủ email spam hiện đại.
- Dữ liệu có sự mất cân bằng giữa ham và spam.
- Việc chuyển HTML thành văn bản có thể làm mất một số thông tin về cấu trúc email.
- Kết quả thực nghiệm chưa đủ để khẳng định hiệu quả trên mọi hệ thống email thực tế.

Project phục vụ mục đích học tập, thực nghiệm và so sánh các phương pháp phân loại văn bản.