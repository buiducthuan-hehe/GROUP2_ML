# BÁO CÁO PROJECT 1 — PHÂN LOẠI EMAIL SPAM / HAM

> **Môn học:** Machine Learning — Supervised Learning  
> **Nhóm:** GROUP2_ML  
> **Vị trí:** `Lab1/docs/PROJECT1_REPORT.md`  
> **Cấu trúc source chính:** `Lab1/`  
> **Mục tiêu tài liệu:** Báo cáo trực tiếp trên VS Code/GitHub, giải thích được *bài toán → dữ liệu → thuật toán → huấn luyện → đánh giá → demo*, đồng thời chỉ được file code tương ứng.

**Phạm vi xác minh:** Tài liệu được tổng hợp từ cấu trúc, terminal và kết quả thực nghiệm nhóm đã cung cấp. Các chỉ số ghi dưới đây là **kết quả của lần chạy đã lưu**; khi trình bày, hãy đối chiếu với `Lab1/report/eval_result/run_manifest.json` và `model_results.md`. Không coi những con số này là bảo đảm hiệu quả trên mọi dữ liệu thực tế.

---

## Mục lục

1. [Giới thiệu bài toán](#1-giới-thiệu-bài-toán)
2. [Cấu trúc Lab1 và trách nhiệm từng thư mục](#2-cấu-trúc-lab1-và-trách-nhiệm-từng-thư-mục)
3. [Luồng hoạt động từ dữ liệu đến dự đoán](#3-luồng-hoạt-động-từ-dữ-liệu-đến-dự-đoán)
4. [Nguồn và thành phần dữ liệu](#4-nguồn-và-thành-phần-dữ-liệu)
5. [Tiền xử lý, chia tập và chống rò rỉ](#5-tiền-xử-lý-chia-tập-và-chống-rò-rỉ)
6. [EDA và báo cáo data.html](#6-eda-và-báo-cáo-datahtml)
7. [Biểu diễn văn bản bằng TF-IDF](#7-biểu-diễn-văn-bản-bằng-tf-idf)
8. [Bốn thuật toán được so sánh](#8-bốn-thuật-toán-được-so-sánh)
9. [Training, Pipeline và GridSearchCV](#9-training-pipeline-và-gridsearchcv)
10. [Kết quả đánh giá và phân tích lỗi](#10-kết-quả-đánh-giá-và-phân-tích-lỗi)
11. [Save model, Inference và Demo](#11-save-model-inference-và-demo)
12. [Cách chạy trực tiếp trên VS Code](#12-cách-chạy-trực-tiếp-trên-vs-code)
13. [Quy trình thuyết trình và mở file theo thứ tự](#13-quy-trình-thuyết-trình-và-mở-file-theo-thứ-tự)
14. [Bộ câu hỏi cô có thể hỏi và cách trả lời](#14-bộ-câu-hỏi-cô-có-thể-hỏi-và-cách-trả-lời)
15. [Giới hạn, hướng phát triển và kết luận](#15-giới-hạn-hướng-phát-triển-và-kết-luận)
16. [Checklist trước buổi báo cáo](#16-checklist-trước-buổi-báo-cáo)

---

## 1. Giới thiệu bài toán

### 1.1. Bối cảnh

Email được sử dụng thường xuyên trong học tập, công việc và giao tiếp. Một phần email có nội dung quảng cáo không mong muốn, lừa đảo hoặc gửi hàng loạt. Việc lọc thủ công tốn thời gian; do đó nhóm xây dựng chương trình **tự động phân loại nội dung email**.

### 1.2. Bài toán và mục tiêu

Đây là bài toán **học có giám sát (Supervised Learning) — phân loại nhị phân (Binary Classification)**.

| Thành phần | Mô tả |
|---|---|
| **Input** | Nội dung văn bản của một email (`text`) |
| **Output** | Nhãn dự đoán: `0 = ham` (bình thường), `1 = spam` (thư rác) |
| **Dữ liệu học** | Email đã có nhãn đúng `ham` / `spam` |
| **Mục tiêu** | Học quy luật từ email có nhãn để dự đoán email mới chưa biết nhãn |
| **Đánh giá** | Precision, Recall, F1-score, Accuracy, Confusion Matrix; ROC-AUC khi có điểm số phù hợp |

**Phân biệt:** Thuật toán là phương pháp học; mô hình đã huấn luyện là kết quả thu được sau khi thuật toán học từ dữ liệu. Cùng một thuật toán có thể cho ra các mô hình khác nhau nếu dữ liệu hoặc tham số thay đổi.

### 1.3. Sản phẩm nhóm tạo ra

- Pipeline: **làm sạch văn bản → TF-IDF → bộ phân loại**.
- So sánh **Multinomial Naive Bayes, Complement Naive Bayes, Logistic Regression và Linear SVM**.
- Dùng **5-fold Cross-Validation + GridSearchCV** trên tập Train để chọn cấu hình.
- Đánh giá mô hình đã chọn bằng tập Test chưa dùng để chọn mô hình.
- Lưu model `.joblib`, dự đoán email mới qua Notebook Demo.
- Báo cáo EDA, biểu đồ đánh giá, báo cáo HTML và bộ test tự động.

---

## 2. Cấu trúc Lab1 và trách nhiệm từng thư mục

```text
GROUP2_ML/
├── Lab1/
│   ├── README.md                         # Hướng dẫn riêng cho Project 1
│   ├── config.py                         # SEED, TEST_SIZE, CV_FOLDS
│   ├── paths.py                          # Đường dẫn dữ liệu, kết quả và model
│   ├── data/
│   │   ├── raw_data/                     # Dữ liệu gốc, ví dụ spam.csv (không push)
│   │   ├── data_annotation/              # train.csv, test.csv (không push)
│   │   └── scripts/
│   │       ├── data_collection.py        # Thu thập/chuyển corpus thành CSV
│   │       ├── data_preprocessing.py     # Làm sạch nội dung văn bản
│   │       ├── eda.py                    # Kiểm tra, phân tích dữ liệu
│   │       └── feature_engineering.py    # Tạo TF-IDF vectorizer
│   ├── model/
│   │   ├── algorithms/
│   │   │   ├── multinomial_nb.py
│   │   │   ├── complement_nb.py
│   │   │   ├── logistic_regression.py
│   │   │   └── svm.py
│   │   └── saved_models/
│   │       └── spam_model.joblib         # Mô hình đã huấn luyện (không push)
│   ├── scripts/
│   │   ├── data_preparation.py           # Đọc CSV, xác thực, chia Train/Test
│   │   ├── training.py                   # Training, chọn model, xuất kết quả
│   │   ├── evaluate.py                   # Hàm và thước đo đánh giá
│   │   ├── generate_data_report.py       # Sinh HTML từ dữ liệu CSV thật
│   │   └── demo.ipynb                    # Dự đoán email mới
│   ├── docs/
│   │   ├── PROJECT1_REPORT.md           # Tài liệu tổng hợp này
│   │   ├── design/
│   │   │   └── DATA_PREPROCESSING.md
│   │   ├── lab/
│   │   │   ├── 01_eda_B.ipynb
│   │   │   └── 02_modeling_final.ipynb
│   │   └── ML_algorithms/               # Ghi chú lý thuyết thuật toán
│   ├── report/
│   │   ├── data.html                    # Dashboard phân tích dữ liệu
│   │   ├── eval_result/
│   │   │   ├── model_results.md
│   │   │   ├── error_analysis.md
│   │   │   ├── run_manifest.json
│   │   │   ├── 04_confusion_matrices.png
│   │   │   ├── 05_roc_curves.png
│   │   │   └── eda/                     # Các biểu đồ khám phá dữ liệu
│   │   └── demo/                        # Kết quả/thử nghiệm demo
│   └── tests/                           # Kiểm thử Lab1
├── project2_sales/                      # Project 2 — độc lập, không sửa khi chạy Lab1
├── requirements.txt
└── README.md
```

**Lưu ý về cách đọc cây thư mục:** Một số file dữ liệu, model hoặc thư mục kết quả chỉ có trên máy đã chạy. Việc `.gitignore` không đưa CSV và `.joblib` lên GitHub là chủ ý để tránh tải dữ liệu lớn/nhạy cảm và lưu sản phẩm huấn luyện không cần thiết vào Git.

### 2.1. Liên kết nhanh tới code và báo cáo

| Muốn trình bày | Mở file |
|---|---|
| Nguồn dữ liệu | [`data/scripts/data_collection.py`](../data/scripts/data_collection.py) |
| Hàm chuẩn hóa | [`data/scripts/data_preprocessing.py`](../data/scripts/data_preprocessing.py) |
| Trích xuất đặc trưng | [`data/scripts/feature_engineering.py`](../data/scripts/feature_engineering.py) |
| Nạp và chia dữ liệu | [`scripts/data_preparation.py`](../scripts/data_preparation.py) |
| Cấu hình thuật toán | [`model/algorithms/__init__.py`](../model/algorithms/__init__.py) |
| Training | [`scripts/training.py`](../scripts/training.py) |
| Evaluation | [`scripts/evaluate.py`](../scripts/evaluate.py) |
| EDA | [`docs/lab/01_eda_B.ipynb`](lab/01_eda_B.ipynb) |
| Modeling | [`docs/lab/02_modeling_final.ipynb`](lab/02_modeling_final.ipynb) |
| Dashboard dữ liệu | [`report/data.html`](../report/data.html) |
| Kết quả model | [`report/eval_result/model_results.md`](../report/eval_result/model_results.md) |
| Thông tin lần chạy | [`report/eval_result/run_manifest.json`](../report/eval_result/run_manifest.json) |
| Demo | [`scripts/demo.ipynb`](../scripts/demo.ipynb) |
| Tests | [`tests/`](../tests/) |

---

## 3. Luồng hoạt động từ dữ liệu đến dự đoán

```text
SpamAssassin Public Corpus
      │ (easy_ham + spam; định dạng email/MIME)
      ▼
Data Collection: trích nội dung văn bản
      ▼
raw_data/spam.csv   [gồm CẢ ham và spam; có cột text, label]
      ▼
Data Preparation: nhãn hợp lệ → bỏ thiếu/rỗng/trùng
      ▼
Stratified Train/Test Split (80/20, SEED=42)
      ├── data_annotation/train.csv ──────────────────────┐
      └── data_annotation/test.csv ──────────────────┐    │
                                                   │    ▼
                                                   │  CV 5-fold
                                                   │  trong Train
                                                   │    │
                                                   │    ▼
                                                   │  Pipeline:
                                                   │  TF-IDF + thuật toán
                                                   │    │
                                                   │    ▼
                                                   │  GridSearchCV:
                                                   │  chọn F1 tốt nhất
                                                   │    │
                                                   └────┤
                                                        ▼
                                             Đánh giá một lần trên Test
                                                        │
                               ┌────────────────────────┴────────────────┐
                               ▼                                         ▼
                      Biểu đồ / báo cáo                           Model .joblib
                                                                         │
                                                                         ▼
                                                            Email mới → Spam/Ham
```

**Tư duy cốt lõi:** Dữ liệu Test là dữ liệu để *đánh giá sau cùng*, không được nhìn điểm Test để quyết định thuật toán hay tinh chỉnh TF-IDF. TF-IDF phải được `fit` trên Train / phần Train của từng fold; Test chỉ `transform`.

---

## 4. Nguồn và thành phần dữ liệu

### 4.1. Nguồn minh bạch

Nhóm sử dụng **Apache SpamAssassin Public Corpus**, với hai gói được ghi nhận:

- `20030228_easy_ham.tar.bz2`: các email bình thường (**ham**).
- `20030228_spam.tar.bz2`: các email thư rác (**spam**).

Đây là dữ liệu đã có nhãn, phù hợp bài toán học có giám sát. Khi trình bày, cần nói rõ nhóm **không tự thu thập email cá nhân của người dùng**.

**Code cần mở:** [`data_collection.py`](../data/scripts/data_collection.py).

### 4.2. Từ email MIME đến CSV

File nguồn có thể chứa phần đầu email, nhiều MIME part, `text/plain`, `text/html`, tệp đính kèm. Trong quy trình đã được mô tả, nhóm ưu tiên lấy `text/plain`, có xử lý dự phòng khi email chỉ có HTML, và bỏ phần đính kèm không phục vụ bài toán.

Đầu ra CSV dự kiến:

| text | label |
|---|---|
| `Hi team, please join our meeting...` | `ham` |
| `Congratulations! Claim your prize...` | `spam` |

Hai nội dung trên **chỉ là ví dụ minh họa**, không phải bản ghi gốc từ dataset.

> **Câu hỏi hay gặp:** “Tại sao `spam.csv` không có `ham.csv` riêng?” — Vì `spam.csv` là tên chung của bộ dữ liệu đã gộp, trong đó mỗi dòng có `label = ham` hoặc `label = spam`; không có nghĩa file chỉ gồm email spam.

### 4.3. Số liệu của lần thực nghiệm đã lưu

| Chỉ tiêu | Số lượng |
|---|---:|
| Dữ liệu ban đầu | 2.996 email |
| Sau làm sạch và loại bản ghi trùng | 2.908 email |
| Số bản ghi bị loại trong lần chuẩn bị đó | 88 |
| Train | 2.326 |
| Test | 582 |
| Train ham | 1.977 |
| Train spam | 349 |
| Test ham | 495 |
| Test spam | 87 |
| Spam trên toàn bộ tập sau chia | 436 / 2.908 ≈ 14,99% |

**Nguồn đối chiếu tại máy:** [`data.html`](../report/data.html) và [`run_manifest.json`](../report/eval_result/run_manifest.json). Những con số này phụ thuộc phiên bản CSV và quy tắc làm sạch; khi tái chạy nếu khác cần phân tích nguyên nhân thay vì ép về số cũ.

---

## 5. Tiền xử lý, chia tập và chống rò rỉ

### 5.1. Làm sạch văn bản (`clean_text`)

Code: [`data_preprocessing.py`](../data/scripts/data_preprocessing.py).

Quy trình đã được nhóm sử dụng gồm: đưa chữ về dạng thống nhất (ví dụ chữ thường), xử lý ký tự đánh dấu HTML, loại/chuẩn hóa các ký tự không cần thiết, giữ nội dung để tạo đặc trưng văn bản.

**Ví dụ minh họa:** `"<b>WIN FREE Prize!!!</b>"` → văn bản đã chuẩn hóa dạng `"win free prize!!!"` (đầu ra thực tế tùy quy tắc `clean_text` của phiên bản source đang chạy).

**Tại sao cần làm sạch?** Nếu `FREE`, `Free`, `free` được coi là nhiều đặc trưng khác nhau hoặc email có các tag HTML, mô hình có thể học những tín hiệu nhiễu thay vì nội dung.

### 5.2. Kiểm tra chất lượng và nhãn

Code: [`data_preparation.py`](../scripts/data_preparation.py).

- Bắt buộc có các cột `text` và `label` (hoặc cấu hình cột tương ứng).
- Bỏ giá trị thiếu và chuỗi trống.
- Ánh xạ `ham → 0`, `spam → 1`.
- Dùng nội dung **sau chuẩn hóa** làm khóa kiểm tra bản ghi trùng nhau.
- Nếu hai email có cùng nội dung chuẩn hóa nhưng nhãn mâu thuẫn, báo lỗi để xử lý nguồn; không tự ý chọn một nhãn.
- Loại trùng nội dung tương đương trước khi chia dữ liệu.

### 5.3. Chia dữ liệu 80/20, seed 42

| Thành phần | Giá trị đã ghi nhận | Ý nghĩa |
|---|---:|---|
| `TEST_SIZE` | 0.2 | 20% dữ liệu để đánh giá Test |
| `SEED` | 42 | Cố định yếu tố ngẫu nhiên để kết quả có thể tái lập |
| `stratify` | Theo nhãn | Duy trì tỷ lệ ham/spam tương tự giữa Train và Test |
| `CV_FOLDS` | 5 | Chia Train thành năm lượt validation nội bộ |

**Code:** [`config.py`](../config.py), [`data_preparation.py`](../scripts/data_preparation.py).

**Không nhầm:** Chia 80/20 **không có** tập Validation cố định thứ ba. Validation được hình thành *luân phiên* trong 5 fold Cross-Validation trên tập Train.

### 5.4. Ngăn data leakage

**Data leakage** là tình huống thông tin không được phép từ Test hoặc validation đi vào quá trình học/chọn mô hình, khiến điểm đánh giá bị lạc quan giả tạo.

Nhóm xử lý bằng hai nguyên tắc chính:

1. Kiểm tra không trùng văn bản đã chuẩn hóa giữa Train và Test; EDA đã ghi nhận **0 nội dung chồng lặp** trong lần chạy được báo cáo.
2. Dùng `Pipeline(TfidfVectorizer, classifier)` để mỗi fold chỉ fit TF-IDF trên dữ liệu Train của fold đó.

**Cần nói chính xác:** Điều này giảm các nguy cơ leakage đã nhận diện; không có nghĩa chắc chắn loại bỏ mọi dạng leakage có thể tồn tại trong một dataset.

---

## 6. EDA và báo cáo `data.html`

**EDA (Exploratory Data Analysis)** là bước khám phá dữ liệu trước khi xây dựng mô hình. EDA giúp nhóm hiểu phân bố nhãn, độ dài email, từ phổ biến và vấn đề chất lượng dữ liệu.

### 6.1. Những góc nhìn chính

| Hạng mục | Nội dung trình bày | File |
|---|---|---|
| Kích thước bộ dữ liệu | Trước/sau làm sạch; Train/Test | `report/data.html` |
| Phân bố nhãn | Ham nhiều hơn spam, dữ liệu mất cân bằng | `01_label_distribution.png` |
| Độ dài email | Phân bố số từ/ký tự; so sánh theo nhãn | `02_email_length.png` |
| Từ phổ biến | Nhóm từ thường gặp ở ham và spam trên Train | `03_top_words_ham.png`, `03_top_words_spam.png` |
| Chồng lặp | So sánh các khóa `clean_text` của Train/Test | Notebook EDA, HTML |

**Notebook:** [`01_eda_B.ipynb`](lab/01_eda_B.ipynb).  
**Báo cáo trình duyệt:** [`data.html`](../report/data.html).  
**Script sinh HTML:** [`generate_data_report.py`](../scripts/generate_data_report.py).

### 6.2. Ý nghĩa của mất cân bằng nhãn

Spam chiếm khoảng **15%**. Nếu mô hình chỉ dự đoán `ham`, Accuracy có thể vẫn cao, nhưng hoàn toàn không nhận diện được spam. Vì vậy, nhóm không sử dụng Accuracy làm tiêu chí lựa chọn duy nhất; **F1 cho lớp spam** hữu ích để cân bằng Precision và Recall.

### 6.3. Vai trò của `data.html`

`data.html` là **báo cáo phân tích dữ liệu**, không phải file huấn luyện và không thay thế `train.csv`. Nó giúp giảng viên mở trình duyệt để nhìn biểu đồ, các phép kiểm tra và chỉ số thay vì đọc toàn bộ Notebook.

Cách sinh lại HTML tại thư mục gốc `GROUP2_ML`:

```powershell
python -m Lab1.scripts.generate_data_report
Start-Process .\Lab1\report\data.html
```

Báo cáo đã từng được sinh từ CSV thật với tổng 2.908, Train 2.326 và Test 582. Không đưa nguyên văn nội dung email thực vào báo cáo công khai; chỉ sử dụng số liệu tổng hợp/biểu đồ an toàn.

---

## 7. Biểu diễn văn bản bằng TF-IDF

Máy học thông thường không trực tiếp hiểu câu chữ như con người. **TF-IDF** biến email thành vector số dựa vào các từ/cụm từ xuất hiện và mức độ có ý nghĩa trong tập văn bản.

### 7.1. Các khái niệm

- **TF (Term Frequency):** Mức độ xuất hiện của từ trong một email.
- **IDF (Inverse Document Frequency):** Giảm trọng số các từ quá phổ biến trong nhiều email, nhấn mạnh các từ phân biệt hơn.
- **TF-IDF:** Kết hợp hai ý tưởng trên tạo ra đặc trưng đầu vào cho classifier.
- **Unigram:** Một từ, ví dụ `free`.
- **Bigram:** Hai từ liên tiếp, ví dụ `free prize`.
- **`min_df`:** Ngưỡng số tài liệu tối thiểu chứa một đặc trưng để đặc trưng đó được giữ lại.

**Lưu ý:** TF-IDF không tự phân loại spam. Nó chỉ cung cấp vector đặc trưng để thuật toán phân loại sử dụng.

### 7.2. Pipeline

```python
Pipeline([
    ("tfidf", make_vectorizer()),
    ("clf", classifier),
])
```

Đoạn trên là **minh họa cấu trúc đã thấy trong source**; tên/chi tiết của các tham số có thể xem trực tiếp ở [`feature_engineering.py`](../data/scripts/feature_engineering.py) và [`training.py`](../scripts/training.py).

**Tại sao dùng Pipeline?** Khi `GridSearchCV` chia các fold, mọi bước `fit` (cả TF-IDF và classifier) chạy trong fold Train. Điều này tránh fit vectorizer trước trên toàn bộ dataset rồi mới chia CV.

---

## 8. Bốn thuật toán được so sánh

| Thuật toán | Ý tưởng đơn giản | Ưu điểm thường gặp | Lưu ý |
|---|---|---|---|
| **MultinomialNB** | Dùng xác suất xuất hiện đặc trưng theo từng lớp | Đơn giản, nhanh, phù hợp dữ liệu từ | Độ chính xác phụ thuộc biểu diễn và làm trơn |
| **ComplementNB** | Điều chỉnh cách ước lượng Naive Bayes bằng dữ liệu từ lớp bổ sung | Thường hữu ích khi lớp không cân bằng | Cần đánh giá/tinh chỉnh, không mặc định luôn tốt nhất |
| **Logistic Regression** | Học hàm tuyến tính phân tách hai lớp; đầu ra có thể diễn giải qua xác suất mô hình | Dễ huấn luyện, dễ điều chỉnh regularization | Mô hình tuyến tính; phải kiểm soát overfitting |
| **Linear SVM** | Tìm siêu phẳng có khoảng cách phân tách (margin) tốt | Thường mạnh với dữ liệu nhiều chiều, thưa | Điểm `decision_function` không tự động là xác suất |

**Code bốn thuật toán:** [`model/algorithms/`](../model/algorithms/).  
**Tài liệu giải thích:** [`docs/ML_algorithms/`](ML_algorithms/).

### 8.1. Hyperparameter là gì?

**Hyperparameter (siêu tham số)** là giá trị do người thiết kế cấu hình **trước/trong quá trình tìm kiếm** thay vì được tối ưu trực tiếp như tham số mô hình qua mỗi bước học. Ví dụ:

- `clf__alpha`: hệ số làm trơn trong Naive Bayes.
- `clf__C`: mức điều chỉnh regularization của Logistic Regression/SVM.
- `tfidf__min_df`: ngưỡng xuất hiện tối thiểu.
- `tfidf__ngram_range`: chọn unigram hoặc unigram + bigram.

`GridSearchCV` thử các cấu hình trong lưới và tìm cấu hình có CV F1 tốt nhất trên Train.

---

## 9. Training, Pipeline và GridSearchCV

### 9.1. Training Phase

**Input:** Văn bản `X_train`, nhãn `y_train`, Pipeline và lưới siêu tham số.  
**Quá trình:** Với mỗi cấu hình, huấn luyện/đánh giá trên 5 fold; chọn cấu hình có F1 trung bình tốt nhất; sau đó fit lại pipeline tốt nhất trên toàn bộ Train.  
**Output:** Mô hình đã học, tham số tốt nhất, điểm CV, và các file kết quả.

**File chính:** [`training.py`](../scripts/training.py).

### 9.2. Baseline và tối ưu là hai giai đoạn khác nhau

**Baseline** dùng cấu hình trước khi tối ưu. Bảng dưới đây được nhóm ghi nhận trong notebook Modeling:

| Model | F1 CV — Baseline |
|---|---:|
| MultinomialNB | 0,1696 |
| ComplementNB | 0,6964 |
| Logistic Regression | 0,7563 |
| Linear SVM | 0,9392 |

Ở giai đoạn này, **Linear SVM cao nhất**; chưa phải kết luận thuật toán cuối cùng.

**Sau GridSearchCV**, kết quả lần chạy đã lưu:

| Model | F1 CV — sau tinh chỉnh (xấp xỉ) |
|---|---:|
| MultinomialNB | 0,9552 |
| ComplementNB | **0,9711** |
| Logistic Regression | 0,9473 |
| Linear SVM | 0,9538 |

> **Điểm cần nhấn mạnh khi cô hỏi:** Không có mâu thuẫn giữa bảng baseline và việc chọn ComplementNB. Bảng đầu dùng tham số ban đầu; bảng sau dùng tham số tối ưu tìm trên Train.

### 9.3. Cấu hình tốt nhất đã ghi nhận

Với ComplementNB:

| Tham số | Giá trị |
|---|---|
| `clf__alpha` | `0.01` |
| `tfidf__min_df` | `2` |
| `tfidf__ngram_range` | `(1, 2)` |
| `CV` | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` |
| Tiêu chí lựa chọn | F1 cho lớp spam trên Train CV |

**Nguồn đối chiếu:** `run_manifest.json`, `model_results.md`, notebook Modeling Final.

### 9.4. Vì sao không chọn theo điểm Test?

Nếu cứ thử nhiều thuật toán rồi chọn cái điểm Test cao nhất, nhóm đã vô tình sử dụng Test như một tập Validation. Điểm Test khi đó không còn là đánh giá độc lập. Nhóm dùng **CV trên Train để chọn**, sau đó **chỉ đánh giá trên Test**.

### 9.5. Tính tái lập

- Cố định seed `42` và phân chia stratify.
- Lưu cấu hình, số lượng mẫu, kết quả và mã băm tập dữ liệu trong `run_manifest.json` (nếu có trong phiên bản đã sinh).
- Lưu phiên bản Python / scikit-learn ở manifest để truy vết.
- Cần tái tạo đúng nguồn, làm sạch và phiên bản thư viện để so sánh chính xác các lần chạy.

---

## 10. Kết quả đánh giá và phân tích lỗi

### 10.1. Kết quả mô hình đã chọn

Tại lần thực nghiệm đã lưu, nhóm chọn **Complement Naive Bayes** theo CV F1. Các chỉ số trên Test của mô hình được báo cáo:

| Chỉ số | Giá trị xấp xỉ | Giải thích |
|---|---:|---|
| **Accuracy** | **98,80%** | Tỷ lệ dự đoán đúng trên toàn bộ Test |
| **Precision (spam)** | **100,00%** | Trong số email bị dự đoán spam, không có ham bị báo nhầm trong lần test này |
| **Recall (spam)** | **91,95%** | Trong số spam thực tế, mô hình nhận ra khoảng 91,95% |
| **F1 (spam)** | **95,81%** | Trung bình điều hòa giữa Precision và Recall |
| **ROC-AUC** | **≈ 0,9996** | Khả năng xếp hạng các mẫu spam/ham theo score trên Test |

Những chỉ số trên **không có nghĩa mô hình hoàn hảo** hoặc xác suất dự đoán luôn được hiệu chuẩn.

### 10.2. Confusion Matrix cho lớp spam

Theo số liệu Test đã ghi nhận: **495 ham và 87 spam**; có **0 false positive và 7 false negative**.

| Nhãn thật \ Dự đoán | Ham (0) | Spam (1) |
|---|---:|---:|
| **Ham thật (0)** | **TN = 495** | **FP = 0** |
| **Spam thật (1)** | **FN = 7** | **TP = 80** |

Tổng đúng = 495 + 80 = 575 / 582 ≈ **98,80%**.

- **TP:** Spam được chặn đúng.
- **TN:** Email bình thường được giữ đúng.
- **FP:** Email bình thường bị chặn nhầm — trong lần này bằng 0.
- **FN:** Spam lọt qua hệ thống — trong lần này bằng 7.

**Biểu đồ:** [`04_confusion_matrices.png`](../report/eval_result/04_confusion_matrices.png).

### 10.3. Vì sao chú trọng F1?

Vì tỷ lệ spam thấp hơn nhiều so với ham, Accuracy có thể che giấu lỗi ở lớp spam. F1 kết hợp Precision và Recall nên phản ánh tốt hơn chất lượng phát hiện spam; tuy nhiên hệ thống thực tế còn phải cân nhắc chi phí **chặn nhầm email quan trọng (FP)** và **bỏ sót spam (FN)**.

### 10.4. Phân tích sai số

Với dữ liệu Test này, lỗi đáng chú ý là 7 email spam bị phân loại ham. Nguyên nhân cụ thể từng email phải xác minh bằng phân tích mẫu lỗi và đặc trưng, không nên khẳng định một nguyên nhân duy nhất nếu chưa có chứng cứ. Có thể nghiên cứu thêm các trường hợp spam quá ngắn, ngôn ngữ lạ, từ ngữ ít gặp, hoặc nội dung bất thường.

**Tài liệu:** [`error_analysis.md`](../report/eval_result/error_analysis.md).  
**ROC:** [`05_roc_curves.png`](../report/eval_result/05_roc_curves.png).

---

## 11. Save model, Inference và Demo

### 11.1. Lưu model để làm gì?

Kết thúc Training, nhóm dùng `joblib` lưu pipeline đã huấn luyện để sau này **không phải chạy lại GridSearchCV mỗi lần phân loại một email mới**.

**Đường dẫn model:** `Lab1/model/saved_models/spam_model.joblib` (trên máy đã huấn luyện).

### 11.2. Inference Phase

**Input:** Nội dung email chưa có nhãn.  
**Quá trình:** Tải pipeline đã lưu → dùng TF-IDF đã fit để `transform` → classifier tạo nhãn dự đoán.  
**Output:** `SPAM` hoặc `HAM`.

**Lưu ý quan trọng:** Inference không học trọng số từ email mới. `predict()` chỉ sử dụng thông tin mô hình đã học. Một `score` của SVM hoặc model khác không mặc nhiên là phần trăm xác suất chính xác.

### 11.3. Ví dụ Demo đã chạy

```text
Input:  Congratulations! You won a free prize. Claim your reward now!
Output: SPAM

Input:  Hi team, please join our project meeting tomorrow at 9 AM.
Output: HAM
```

Đây là hai ví dụ đã dùng trong Demo; chúng **không chứng minh mọi email tương tự đều được dự đoán đúng**.

**Notebook chạy:** [`demo.ipynb`](../scripts/demo.ipynb).

### 11.4. An toàn khi tải file model

`.joblib` dùng cơ chế pickle; **chỉ tải file model do chính nhóm tạo ra hoặc từ nguồn tin cậy**, vì tải file pickle/joblib không đáng tin có thể thực thi mã không an toàn.

---

## 12. Cách chạy trực tiếp trên VS Code

> **Vị trí:** Mở Terminal tại thư mục `GROUP2_ML`, đã kích hoạt `.venv` và cài các thư viện trong `requirements.txt`.

### 12.1. Kiểm tra môi trường

```powershell
python --version
python -m pip install -r requirements.txt
python -m pytest -q
```

**Kết quả gần nhất nhóm đã ghi nhận:** `21 passed`. Con số này xác nhận các test hiện có chạy qua; **không thay thế** việc kiểm tra Notebook và Training thực tế từ đầu trên máy mới.

### 12.2. Xác nhận đường dẫn

```powershell
python -c "from Lab1.paths import SPAM_CSV, TRAIN_CSV, TEST_CSV, DEFAULT_MODEL; print('RAW:', SPAM_CSV); print('TRAIN:', TRAIN_CSV); print('TEST:', TEST_CSV); print('MODEL:', DEFAULT_MODEL)"
```

### 12.3. Chạy Training thực nghiệm (chỉ khi cần)

```powershell
python -m Lab1.scripts.training --help
```

**Ví dụ lệnh đã được nhóm dùng để kiểm tra lại Training:**

```powershell
python -m Lab1.scripts.training --train Lab1/data/data_annotation/train.csv --test Lab1/data/data_annotation/test.csv --out Lab1/report/demo/training_check --model Lab1/report/demo/training_check/spam_model.joblib
```

Lệnh này có thể mất thời gian vì chạy nhiều cấu hình qua 5-fold CV. Dùng thư mục `training_check` để **không ghi đè model đang trình diễn**.

### 12.4. Sinh báo cáo dữ liệu

```powershell
python -m Lab1.scripts.generate_data_report
Start-Process .\Lab1\report\data.html
```

### 12.5. Demo email mới không cần huấn luyện lại

Mở [`Lab1/scripts/demo.ipynb`](../scripts/demo.ipynb), chọn Kernel `.venv`, chạy các cell theo thứ tự rồi thay biến `new_email`. Demo dùng model đã lưu. Hoặc kiểm tra nhanh bằng Terminal (chỉ khi model có sẵn tại `DEFAULT_MODEL`):

```powershell
python -c "import joblib; from Lab1.paths import DEFAULT_MODEL; m=joblib.load(DEFAULT_MODEL); emails=['Congratulations! You won a free prize!','Hi team, project meeting tomorrow.']; print(['SPAM' if int(x)==1 else 'HAM' for x in m.predict(emails)])"
```

**Không chạy trực tiếp `from sklearn...` trong PowerShell:** đó là lệnh Python, chỉ dùng trong file `.py`, notebook hoặc `python -c "..."`.

### 12.6. GitHub và kiểm tra bản đã merge

```powershell
git branch --show-current
git status --short
git log -1 --oneline
python -m pytest -q
```

Theo log gần nhất đã cung cấp, `main` đồng bộ với `origin/main`, commit merge `0806b80`, không có thay đổi chưa commit, và 21 bài kiểm thử đạt. Đây là **trạng thái đã quan sát tại thời điểm log đó**, không phải khẳng định về những lần sửa sau.

---

## 13. Quy trình thuyết trình và mở file theo thứ tự

> Mục tiêu: Khi cô hỏi “bài nhóm làm tới đâu?” thì mở file và cho thấy bằng chứng ngay, không phải tìm lung tung trong VS Code.

| Thứ tự | Thời lượng gợi ý | Mở file / màn hình | Nội dung nên nói |
|---|---:|---|---|
| 1 | 1 phút | `Lab1/docs/PROJECT1_REPORT.md` | Bài toán, input/output, mục tiêu |
| 2 | 1 phút | `Lab1/report/data.html` | Nguồn, số mẫu, lớp ham/spam, tỷ lệ mất cân bằng |
| 3 | 1 phút | `data/scripts/data_preprocessing.py`, `scripts/data_preparation.py` | Làm sạch, loại trùng, stratify 80/20, seed 42 |
| 4 | 1–2 phút | `data/scripts/feature_engineering.py`, `model/algorithms/` | TF-IDF và bốn thuật toán |
| 5 | 1–2 phút | `scripts/training.py`, `docs/lab/02_modeling_final.ipynb` | Pipeline, 5-fold CV, GridSearchCV, chọn ComplementNB |
| 6 | 1 phút | `report/eval_result/` | CV F1, Test F1, confusion matrix, 7 FN |
| 7 | 1 phút | `scripts/demo.ipynb` | Dự đoán email mới |
| 8 | 30 giây | Terminal `python -m pytest -q` | Kiểm thử và khả năng chạy lại |

### 13.1. Lời mở đầu gợi ý

> “Nhóm em thực hiện bài toán phân loại email bằng học máy có giám sát. Đầu vào là nội dung email, đầu ra là Spam hoặc Ham. Nhóm dùng dữ liệu SpamAssassin, tiền xử lý và TF-IDF, thử nghiệm bốn thuật toán và chọn mô hình dựa trên F1 qua 5-fold Cross-Validation trên tập Train. Sau đó nhóm đánh giá độc lập trên Test, lưu mô hình, xây dựng Demo và báo cáo trực quan dữ liệu.”

### 13.2. Cách kết thúc ngắn gọn

> “Kết quả thực nghiệm đã lưu cho thấy ComplementNB đạt CV F1 khoảng 0,9711 và Test F1 khoảng 0,9581. Test còn 7 email spam bị bỏ sót, nên mô hình vẫn có giới hạn. Nhóm đã lưu mô hình, có Demo, báo cáo và bộ kiểm thử tự động; hướng phát triển là kiểm thử trên dữ liệu mới và giảm các trường hợp bỏ sót.”

**Nếu cô muốn xem code thay vì tài liệu:** Click vào đường dẫn ở bảng phía trên và giải thích đúng hàm ở file tương ứng. Không chỉ đọc lại README/Markdown.

---

## 14. Bộ câu hỏi cô có thể hỏi và cách trả lời

### A. Về bài toán và dữ liệu

**1. Đây là Machine Learning loại nào?**  
Học có giám sát, phân loại nhị phân, vì mỗi email trong dữ liệu huấn luyện có nhãn Spam/Ham.

**2. Đầu vào/đầu ra của chương trình?**  
Đầu vào là nội dung văn bản email; đầu ra là nhãn `0 = ham`, `1 = spam`.

**3. Dữ liệu lấy ở đâu?**  
Apache SpamAssassin Public Corpus, từ hai gói easy_ham và spam; quy trình chuẩn bị chuyển email MIME sang văn bản và CSV.

**4. File `spam.csv` có cả ham không?**  
Có. Đây là CSV chung chứa hai lớp, phân biệt bằng cột `label`.

**5. Tại sao phải có `data_annotation`?**  
Trong dự án này thư mục chứa các CSV Train/Test đã được chuẩn bị và gán nhãn, giúp Training đọc lại nhanh, không phải lặp lại toàn bộ bước chuẩn bị dữ liệu; đổi lại tốn thêm dung lượng lưu trữ.

**6. Vì sao phải xóa email trùng?**  
Nếu cùng nội dung xuất hiện ở Train và Test, kết quả đánh giá có thể bị thiên lệch; làm sạch và loại trùng giảm nguy cơ đó.

**7. Vì sao cần `stratify`?**  
Để giữ tỷ lệ spam/ham tương tự khi chia Train/Test, nhất là khi tập dữ liệu mất cân bằng.

**8. `SEED = 42` có nghĩa gì? Có phải giúp F1 cao hơn?**  
Seed cố định tính ngẫu nhiên khi chia dữ liệu/CV và một số thuật toán; không phải tham số trực tiếp làm mô hình tốt hơn. Chọn số 42 chủ yếu để tái lập.

**9. Vì sao không chia ba tập Train/Validation/Test?**  
Nhóm dùng Train/Test 80/20 và tạo các lượt validation thông qua 5-fold CV **bên trong Train**, nên không cần Validation cố định riêng cho thiết kế này.

### B. Về đặc trưng và thuật toán

**10. TF-IDF là thuật toán phân loại không?**  
Không. TF-IDF chuyển văn bản thành vector số; classifier mới là thành phần dự đoán nhãn.

**11. Vì sao dùng unigram và bigram?**  
Unigram bắt các từ riêng lẻ; bigram có thể biểu diễn cụm từ hai tiếng/từ như “free prize”, mang thông tin ngữ cảnh hơn.

**12. `min_df = 2` có tác dụng gì?**  
Giữ những đặc trưng xuất hiện trong ít nhất hai văn bản của tập đang fit, loại bớt những từ/cụm quá hiếm.

**13. `alpha` trong Naive Bayes là gì?**  
Hệ số làm trơn ước lượng, giúp tránh xác suất bằng 0 do đặc trưng chưa xuất hiện ở một lớp.

**14. Tại sao chọn ComplementNB mà không phải SVM?**  
Vì sau khi tìm siêu tham số trên Train bằng 5-fold CV, ComplementNB có **F1 trung bình cao nhất trong các cấu hình được thử**; không phải vì ComplementNB luôn tốt hơn SVM ở mọi dataset.

**15. Vì sao ở Baseline SVM tốt nhất nhưng cuối cùng lại chọn ComplementNB?**  
Baseline dùng tham số ban đầu; sau GridSearchCV, điểm CV thay đổi và ComplementNB dẫn đầu.

**16. Pipeline có tác dụng gì?**  
Gom bước tạo TF-IDF và bước phân loại để fit/transform đúng quy trình, đặc biệt không cho TF-IDF học từ fold validation/Test khi CV.

**17. GridSearchCV khác Cross-Validation thế nào?**  
Cross-Validation là phương pháp đánh giá qua nhiều fold; GridSearchCV kết hợp CV với việc thử nhiều bộ siêu tham số và chọn cấu hình tốt nhất theo chỉ số định trước.

**18. Vì sao chọn F1 thay vì Accuracy?**  
Do dữ liệu mất cân bằng; F1 phản ánh sự cân bằng giữa Precision và Recall trên lớp spam, còn Accuracy có thể cao chỉ nhờ đoán ham nhiều.

### C. Về kết quả và đánh giá

**19. TP, TN, FP, FN là gì?**  
TP: spam nhận diện đúng; TN: ham nhận diện đúng; FP: ham bị đánh nhầm spam; FN: spam bị bỏ sót.

**20. Nhóm có bao nhiêu lỗi trên tập Test?**  
Trong kết quả đã lưu: 7 FN, 0 FP, tổng 7 dự đoán sai trong 582 email Test.

**21. Precision bằng 1,0 có nghĩa mô hình hoàn hảo không?**  
Không. Chỉ nghĩa trên Test đã đánh giá không có FP; vẫn có FN và chưa biết hiệu quả trên dữ liệu mới khác phân phối.

**22. Recall khác Precision thế nào?**  
Precision trả lời “trong các email bị báo spam, bao nhiêu là spam thật?”; Recall trả lời “trong tất cả spam thật, phát hiện được bao nhiêu?”.

**23. ROC-AUC gần 1 chứng minh điều gì?**  
Mô hình xếp hạng mẫu dương/âm tốt trên Test đã dùng; không có nghĩa tất cả dự đoán đều đúng hay score là xác suất hiệu chuẩn.

**24. Có dùng tập Test để chọn siêu tham số không?**  
Không. Chọn qua CV trên Train; sau khi chọn xong mới đánh giá Test.

**25. Tại sao không chỉ demo vài email rồi tuyên bố mô hình tốt?**  
Demo là ví dụ minh họa. Kết luận hiệu suất phải dựa trên bộ Test độc lập và nhiều chỉ số đánh giá.

### D. Về source, Git và bảo vệ

**26. File nào chạy Training?**  
`Lab1/scripts/training.py`, trong khi từng classifier được cấu hình ở `Lab1/model/algorithms/`.

**27. File nào dùng để dự đoán sau Training?**  
`Lab1/scripts/demo.ipynb`, tải model đã lưu bằng joblib rồi gọi `predict()`.

**28. Vì sao không push `spam.csv`, `train.csv`, `test.csv` và `.joblib`?**  
Giảm kích thước repository, bảo vệ nội dung dữ liệu và tránh quản lý nhầm các artifact được sinh ra. README cần cung cấp cách tái tạo/chuẩn bị những file đó.

**29. `data.html` và `model_results.md` khác gì?**  
`data.html` báo cáo **dữ liệu trước mô hình**; `model_results.md` báo cáo **chất lượng mô hình sau huấn luyện**.

**30. Kiểm thử 21 passed chứng minh gì?**  
Các bài kiểm thử hiện có đã đạt trên môi trường vừa chạy. Điều đó không thay thế việc đánh giá chất lượng mô hình trên dữ liệu chưa thấy hoặc kiểm tra mọi trường hợp biên.

**31. Vì sao cần `run_manifest.json`?**  
Để lưu thông tin của lần thực nghiệm: seed, số mẫu, hash dữ liệu, model chọn và kết quả; giúp truy vết khi chạy lại.

**32. Nếu giảng viên đưa email mới, nhóm cần Training lại không?**  
Không. Tải mô hình đã huấn luyện và dự đoán bằng `predict()`. Chỉ Training lại khi muốn cập nhật dữ liệu/cấu hình hoặc cải thiện mô hình.

---

## 15. Giới hạn, hướng phát triển và kết luận

### 15.1. Giới hạn

- Dữ liệu SpamAssassin tương đối cũ; email thực tế ngày nay thay đổi về ngôn ngữ, hình thức và chiến thuật spam.
- Tập dữ liệu không đại diện cho mọi người dùng, ngôn ngữ hay thời kỳ.
- Mô hình hiện dùng chủ yếu nội dung văn bản, chưa tận dụng đầy đủ metadata, URL, cấu trúc hoặc hình ảnh đính kèm.
- Kết quả trên Test hiện có không bảo đảm hiệu suất khi triển khai thật.
- Việc lưu model `.joblib` yêu cầu quản lý nguồn file đáng tin cậy.

### 15.2. Hướng phát triển

1. Thu thập bộ dữ liệu email mới, đa dạng ngôn ngữ và chủ đề; bảo vệ quyền riêng tư.
2. Theo dõi lỗi FP/FN và cập nhật mô hình định kỳ.
3. Thử threshold/hiệu chuẩn score khi bài toán yêu cầu kiểm soát số email chặn nhầm.
4. Bổ sung kiểm thử chất lượng dữ liệu, các trường hợp email HTML/không nội dung, và thử nghiệm tái lập trên máy sạch.
5. Tách quá trình nghiên cứu (Notebook) và triển khai (CLI/API hoặc giao diện) khi mở rộng hệ thống.

### 15.3. Kết luận

Nhóm đã xây dựng một quy trình Machine Learning cơ bản nhưng tương đối đầy đủ: **dữ liệu có nguồn → kiểm tra chất lượng → tiền xử lý → TF-IDF → 4 thuật toán → lựa chọn bằng CV → kiểm thử trên Test → lưu model → demo → báo cáo**.

Trong lần thực nghiệm đã ghi nhận, ComplementNB là mô hình tốt nhất theo tiêu chí CV F1 trong tập cấu hình được thử, với **Test F1 khoảng 0,9581**, vẫn còn **7 spam bị bỏ sót**. Kết quả này cho thấy mô hình có tiềm năng trong phạm vi dữ liệu thử nghiệm, song vẫn cần đánh giá thêm khi sử dụng ngoài thực tế.

---

## 16. Checklist trước buổi báo cáo

- [ ] Mở `Lab1/docs/PROJECT1_REPORT.md` ở chế độ **Markdown Preview** trong VS Code (`Ctrl + Shift + V`).
- [ ] Kiểm tra toàn bộ liên kết trong tài liệu mở được file cần trình bày.
- [ ] Xác nhận `Lab1/report/data.html` phản ánh số liệu CSV hiện tại.
- [ ] Mở `Lab1/report/eval_result/run_manifest.json`, đối chiếu model và CV/Test F1.
- [ ] Chạy `Restart → Run All` với `01_eda_B.ipynb` và `02_modeling_final.ipynb` ở đúng kernel `.venv` nếu cô yêu cầu.
- [ ] Chạy `demo.ipynb` cho ví dụ Spam và Ham từ model đã lưu.
- [ ] Chạy `python -m pytest -q` và kiểm tra kết quả thực tế.
- [ ] Kiểm tra code đã nằm trên `main` của GitHub, GitHub Actions đạt.
- [ ] Xác nhận tất cả tab cần giữ đã lưu; không có sửa đổi bất ngờ (`git status --short`).
- [ ] Chuẩn bị bản README về cách tạo dữ liệu và huấn luyện từ đầu cho máy khác.
- [ ] Điền tên thành viên, phân công cụ thể và thông tin lớp theo yêu cầu thực tế của cô (không tự bịa thông tin cá nhân).

### Lưu tài liệu này vào source và push

Tại thư mục gốc `GROUP2_ML`, sau khi chép file vào `Lab1/docs/PROJECT1_REPORT.md`:

```powershell
git status --short
git add -- Lab1/docs/PROJECT1_REPORT.md
git diff --cached --check
git commit -m "docs(lab1): add comprehensive project 1 report"
# Chỉ push trực tiếp lên main nếu đó là quy định nhóm cho phép;
# nếu nhóm review qua PR, tạo branch docs mới rồi push branch đó.
```

**Ghi nhớ:** File Markdown này là *tài liệu hỗ trợ báo cáo*. Bằng chứng thực nghiệm nằm trong code, notebook, CSV/model của lần chạy và `Lab1/report/`. Nếu cô có rubric riêng, cần đối chiếu rubric trước khi coi đây là bản nộp cuối cùng.
