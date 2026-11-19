# GROUP2_ML — Machine Learning: Supervised Learning Lab

> Repository bài thực hành Machine Learning của Group 2. Gồm hai bài toán học có giám sát độc lập: **Lab1 — phân loại email Spam/Ham** và **Project 2 — dự đoán doanh số**.
>
> **Cấu trúc hiện hành:** Project 1 sử dụng duy nhất thư mục `Lab1/`. Các đường dẫn `project1_spam/`, `spam_experiment.py` và `ket_qua_spam/` là cấu trúc cũ, không dùng để chạy Project 1 sau khi refactor.

## Mục lục

1. [Tổng quan](#1-tổng-quan)
2. [Cấu trúc repository](#2-cấu-trúc-repository)
3. [Yêu cầu môi trường và cài đặt](#3-yêu-cầu-môi-trường-và-cài-đặt)
4. [Lab1 — Bài toán phân loại email](#4-lab1--bài-toán-phân-loại-email)
5. [Dữ liệu và cách tái tạo Train/Test](#5-dữ-liệu-và-cách-tái-tạo-traintest)
6. [Tiền xử lý, thuật toán và Training](#6-tiền-xử-lý-thuật-toán-và-training)
7. [Kết quả thực nghiệm của Lab1](#7-kết-quả-thực-nghiệm-của-lab1)
8. [Cách chạy Training, Evaluation và Demo](#8-cách-chạy-training-evaluation-và-demo)
9. [Vai trò các tệp và thư mục của Lab1](#9-vai-trò-các-tệp-và-thư-mục-của-lab1)
10. [Project 2 — Dự đoán doanh số](#10-project-2--dự-đoán-doanh-số)
11. [Kiểm thử và GitHub Actions](#11-kiểm-thử-và-github-actions)
12. [Quy tắc dữ liệu, Git và cộng tác nhóm](#12-quy-tắc-dữ-liệu-git-và-cộng-tác-nhóm)
13. [Lỗi thường gặp](#13-lỗi-thường-gặp)
14. [Giới hạn, khả năng tái lập và tài liệu](#14-giới-hạn-khả-năng-tái-lập-và-tài-liệu)
15. [Quick reference — Các lệnh cần nhớ](#15-quick-reference--các-lệnh-cần-nhớ)

---

## 1. Tổng quan

| Nội dung | Lab1 — Project 1 | Project 2 |
|---|---|---|
| Bài toán | Phân loại email Spam/Ham | Dự đoán doanh số |
| Nhóm học máy | Supervised Learning — Classification | Supervised Learning — Regression |
| Đầu vào | Nội dung văn bản email | Các thuộc tính trong bộ dữ liệu bán hàng |
| Đầu ra | `spam (1)` hoặc `ham (0)` | Giá trị doanh số dự đoán |
| Thuật toán | Multinomial NB, Complement NB, Logistic Regression, Linear SVM | Các hướng tiếp cận được mô tả ở Project 2: Linear/Ridge, Decision Tree, Random Forest, Gradient Boosting |
| Đánh giá | Precision, Recall, F1, Accuracy, ROC-AUC, Confusion Matrix | RMSE, MAE, R² |
| Source chính | [`Lab1/`](Lab1/) | [`project2_sales/`](project2_sales/) |

**Phạm vi README này:** Hướng dẫn toàn bộ repository và trình bày chi tiết Lab1 theo cấu trúc đã refactor. Phần Project 2 chỉ mô tả ở mức đã xác nhận từ cấu trúc và tài liệu hiện có; cần tham khảo source Project 2 trước khi kết luận về lệnh CLI, dữ liệu hoặc điểm số thực nghiệm của Project 2.

## 2. Cấu trúc repository

```text
GROUP2_ML/
├── .github/
│   └── workflows/
│       └── project1-tests.yml               # CI kiểm thử khi chạy trên GitHub
├── common/                                  # Thành phần chung, vẫn có thể được Project 2 sử dụng
├── data/                                    # Dữ liệu/hướng dẫn dùng chung theo cấu trúc gốc
├── docs/                                    # Kế hoạch và tài liệu nhóm
│   └── TEAM_PLAN.md
├── Lab1/                                    # SOURCE CHÍNH CỦA PROJECT 1
│   ├── __init__.py
│   ├── README.md                             # Hướng dẫn riêng cho Lab1
│   ├── config.py                             # SEED=42, TEST_SIZE, CV_FOLDS
│   ├── paths.py                              # Tập trung các đường dẫn
│   ├── data/
│   │   ├── __init__.py
│   │   ├── raw_data/                         # CHỈ TRÊN MÁY: spam.csv, file nén gốc (nếu có)
│   │   ├── data_annotation/                  # CHỈ TRÊN MÁY: train.csv, test.csv
│   │   └── scripts/
│   │       ├── __init__.py
│   │       ├── data_collection.py            # Đọc/tổng hợp corpus gốc
│   │       ├── data_preprocessing.py         # Hàm clean_text
│   │       ├── eda.py                        # Kiểm tra/khám phá dữ liệu
│   │       └── feature_engineering.py        # Cấu hình TF-IDF
│   ├── docs/
│   │   ├── design/
│   │   │   └── DATA_PREPROCESSING.md
│   │   ├── lab/
│   │   │   ├── 01_eda_B.ipynb                # Notebook EDA chính
│   │   │   └── 02_modeling_final.ipynb       # Notebook Modeling chính
│   │   └── ML_algorithms/                   # Tài liệu từng thuật toán (.md)
│   ├── model/
│   │   ├── __init__.py
│   │   ├── algorithms/
│   │   │   ├── __init__.py                   # model_zoo và cấu hình tìm kiếm
│   │   │   ├── multinomial_nb.py
│   │   │   ├── complement_nb.py
│   │   │   ├── logistic_regression.py
│   │   │   └── svm.py
│   │   └── saved_models/                    # CHỈ TRÊN MÁY: spam_model.joblib
│   ├── scripts/
│   │   ├── __init__.py
│   │   ├── data_preparation.py               # load_data, split_data
│   │   ├── training.py                       # Train, CV, lựa chọn & lưu model
│   │   ├── evaluate.py                       # Các hàm đánh giá
│   │   └── demo.ipynb                        # Dự đoán email mới
│   ├── report/
│   │   ├── eval_result/                     # Kết quả được đưa vào Git
│   │   │   ├── model_results.md
│   │   │   ├── error_analysis.md
│   │   │   ├── run_manifest.json
│   │   │   ├── 04_confusion_matrices.png
│   │   │   ├── 05_roc_curves.png
│   │   │   └── eda/
│   │   │       ├── 01_label_distribution.png
│   │   │       ├── 02_email_length.png
│   │   │       ├── 03_top_words_ham.png
│   │   │       └── 03_top_words_spam.png
│   │   └── demo/
│   │       └── training_check/              # Kết quả chạy thử cục bộ; không commit
│   └── tests/
│       ├── test_data.py
│       ├── test_modeling.py
│       └── test_lab1_smoke.py
├── project2_sales/                          # Source của Project 2 — KHÔNG bị thay thế bởi Lab1
├── tests/
│   └── test_smoke.py                        # Smoke test chung cho repository
├── .gitignore
├── requirements.txt
└── README.md                                # File bạn đang đọc
```

**Lưu ý:** Git không lưu thư mục rỗng. Sau khi clone, `raw_data/`, `data_annotation/` và `saved_models/` có thể chưa tồn tại vì dữ liệu/model được bỏ qua bởi `.gitignore`. Tạo chúng khi chuẩn bị dữ liệu. Các thư mục dữ liệu chung ở root và `project2_sales/` không được xóa khi dọn Project 1.

## 3. Yêu cầu môi trường và cài đặt

### 3.1. Môi trường đã kiểm thử

- Windows + PowerShell, VS Code và Jupyter Notebook.
- Python **3.11** (kết quả thực nghiệm ghi Python 3.11.9).
- Các thư viện chính: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `joblib`, `pytest` và những phụ thuộc liệt kê trong `requirements.txt`.
- Các mô hình scikit-learn trong Lab1 có thể chạy trên **CPU**, không bắt buộc GPU.

### 3.2. Clone repository và tạo virtual environment

Chạy **từng lệnh** trong PowerShell:

```powershell
git clone https://github.com/buiducthuan-hehe/GROUP2_ML.git
cd GROUP2_ML

# Chỉ chạy dòng dưới nếu bạn muốn checkout nhánh refactor chưa được merge:
# git switch refactor/project1-lab1-structure

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu PowerShell báo lỗi Execution Policy khi kích hoạt môi trường, có thể dùng Python trực tiếp qua `.\.venv\Scripts\python.exe` thay vì thay đổi chính sách toàn máy.

**Tất cả lệnh `python -m Lab1...` ở dưới phải chạy từ thư mục gốc `GROUP2_ML`, không chạy từ bên trong `Lab1/scripts`.** Trong VS Code, chọn Interpreter/Kernel thuộc `.venv` của repository.

## 4. Lab1 — Bài toán phân loại email

### 4.1. Mục tiêu

Xây dựng hệ thống phân loại email nhị phân bằng Machine Learning:

- **Ham (`0`):** Email bình thường.
- **Spam (`1`):** Email thư rác.

Đầu vào là một chuỗi văn bản email; đầu ra là nhãn dự đoán. Hệ thống không cần Training lại mỗi lần phân loại: sau khi đã lưu mô hình `.joblib`, Demo chỉ tải mô hình và thực hiện dự đoán (Inference).

### 4.2. Luồng xử lý

```text
SpamAssassin Public Corpus (easy_ham + spam)
             |
             v
  data_collection.py  -->  raw_data/spam.csv (gồm cả ham và spam)
             |
             v
  data_preparation.py -->  kiểm tra cột/nhãn, làm sạch bản ghi,
                           phát hiện nhãn mâu thuẫn, loại trùng
             |
             v
    data_annotation/train.csv + test.csv (80/20, stratify, seed 42)
             |
             v
     TF-IDF + một trong bốn classifier (Pipeline)
             |
             v
   GridSearchCV + 5-fold Stratified Cross-Validation (trên Train)
             |
             v
    Chọn mô hình bằng CV F1 --> Đánh giá một lần trên Test
             |
             +--> model/saved_models/spam_model.joblib
             +--> report/eval_result/ (báo cáo, biểu đồ, manifest)
             +--> scripts/demo.ipynb (Inference: nhập email mới)
```

**Nguyên tắc quan trọng:** Tập Test không dùng để chọn thuật toán, chọn siêu tham số hay fit TF-IDF. TF-IDF được đặt trong Pipeline để được fit lại đúng trên dữ liệu Train của từng fold Cross-Validation, hạn chế Data Leakage.

## 5. Dữ liệu và cách tái tạo Train/Test

### 5.1. Nguồn dữ liệu

Nhóm sử dụng **Apache SpamAssassin Public Corpus**, chủ yếu từ hai gói:

| Gói nguồn | Loại email | Nhãn sau xử lý |
|---|---|---|
| `20030228_easy_ham.tar.bz2` | Email bình thường | `0` |
| `20030228_spam.tar.bz2` | Email thư rác | `1` |

`spam.csv` là **file tổng hợp chứa cả ham và spam**, không phải chỉ chứa thư rác. CSV sử dụng hai cột `text` (nội dung) và `label` (nhãn).

`Lab1/data/scripts/data_collection.py` xử lý corpus nén, ưu tiên nội dung `text/plain`, có cơ chế xử lý `text/html` khi phù hợp và bỏ qua tệp đính kèm. Không xem file CSV là nguồn gốc ban đầu của email nếu chưa ghi rõ các bước tạo ra nó.

### 5.2. Dữ liệu thực nghiệm đã sử dụng

Theo báo cáo của lần chạy hiện tại:

| Giai đoạn | Tổng | Ham | Spam |
|---|---:|---:|---:|
| Trích xuất ban đầu | 2.996 | 2.500 | 496 |
| Hợp lệ sau kiểm tra/loại trùng | 2.908 | 2.472 | 436 |
| Train | 2.326 | 1.977 | 349 |
| Test | 582 | 495 | 87 |

- Tỷ lệ chia: **80% Train / 20% Test** bằng `stratify`.
- `SEED = 42` trong [`Lab1/config.py`](Lab1/config.py).
- Thống kê trên là **snapshot của lần thực nghiệm**, không phải cam kết số liệu của mọi phiên bản corpus.
- Hash Train/Test và phiên bản thư viện được lưu trong [`run_manifest.json`](Lab1/report/eval_result/run_manifest.json) để đối chiếu kết quả.

### 5.3. Dành cho thành viên đã có dữ liệu Train/Test

Đặt các file có sẵn vào vị trí:

```text
Lab1/data/raw_data/spam.csv
Lab1/data/data_annotation/train.csv
Lab1/data/data_annotation/test.csv
```

Tạo thư mục nếu cần:

```powershell
New-Item -ItemType Directory -Force .\Lab1\data\raw_data | Out-Null
New-Item -ItemType Directory -Force .\Lab1\data\data_annotation | Out-Null
New-Item -ItemType Directory -Force .\Lab1\model\saved_models | Out-Null
```

Kiểm tra đã đủ file:

```powershell
python -c "from Lab1.paths import SPAM_CSV, TRAIN_CSV, TEST_CSV; print('Raw:', SPAM_CSV.is_file()); print('Train:', TRAIN_CSV.is_file()); print('Test:', TEST_CSV.is_file())"
```

Nếu cả ba trả về `True`, **không cần tạo lại Train/Test**. Nếu dùng bộ Train/Test đã được xác nhận, hãy giữ nguyên file để tái lập điểm số và hash.

### 5.4. Dành cho người muốn tạo dữ liệu từ corpus gốc

1. Chuẩn bị hai file nén SpamAssassin nói trên từ nguồn hợp lệ, đặt ở vị trí đầu vào được cấu hình trong `Lab1/data/scripts/data_collection.py` (bản Lab1 đang dùng `raw_data/corpus_downloads/`).
2. Mở `Lab1/data/scripts/data_collection.py` và kiểm tra đường dẫn đến hai file nén, tham số và nhánh `if __name__ == "__main__"`. **Không tự giả định `--help` là lệnh an toàn** nếu script không dùng `argparse`.
3. Nếu source có điểm vào thực thi và các tệp nén đã được đặt đúng chỗ, có thể chạy theo thiết kế script:

   ```powershell
   python -m Lab1.data.scripts.data_collection
   ```

4. Xác nhận file `Lab1/data/raw_data/spam.csv` đã được tạo và có cả hai nhãn.
5. Tạo Train/Test bằng hàm `load_data()` và `split_data()` trong `Lab1/scripts/data_preparation.py`. **File này là module hàm; đừng giả định rằng chạy `python -m Lab1.scripts.data_preparation` sẽ tự xuất CSV.**

Đoạn PowerShell dưới đây tạo hai file Train/Test **khi chưa có chúng** (không ghi đè file hiện tại):

```powershell
@'
import pandas as pd
from Lab1.paths import SPAM_CSV, TRAIN_CSV, TEST_CSV
from Lab1.scripts.data_preparation import load_data, split_data

if TRAIN_CSV.exists() or TEST_CSV.exists():
    raise SystemExit("Train/Test đã có. Không ghi đè để tránh đổi tập dữ liệu.")
if not SPAM_CSV.is_file():
    raise SystemExit(f"Không tìm thấy dữ liệu gốc: {SPAM_CSV}")

df = load_data(str(SPAM_CSV))
X_train, X_test, y_train, y_test = split_data(df)
TRAIN_CSV.parent.mkdir(parents=True, exist_ok=True)

pd.DataFrame({"text": X_train.to_numpy(), "label": y_train.to_numpy()}).to_csv(TRAIN_CSV, index=False)
pd.DataFrame({"text": X_test.to_numpy(), "label": y_test.to_numpy()}).to_csv(TEST_CSV, index=False)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")
'@ | python -
```

**Không chạy lại quy trình tạo dữ liệu nếu chỉ muốn kiểm tra hoặc Demo model đang có.** Mọi lần tái tạo cần ghi rõ nguồn, cách chọn mẫu và hash mới. Việc lưu Train/Test dùng lại giúp tiết kiệm thao tác tiền xử lý, đổi lại tốn thêm dung lượng đĩa; nó không phải là việc lưu sẵn ma trận TF-IDF đã fit trên toàn bộ dữ liệu.

## 6. Tiền xử lý, thuật toán và Training

### 6.1. Chuẩn bị dữ liệu

`load_data()` kiểm tra hai cột `text`, `label`, bỏ dòng rỗng/thiếu, ánh xạ `ham=0`, `spam=1`, kiểm tra nội dung trùng **sau chuẩn hóa**, và báo lỗi nếu hai email tương đương bị gắn nhãn mâu thuẫn. Sau đó `split_data()` chia 80/20 có phân tầng theo nhãn và dùng seed 42.

### 6.2. Biểu diễn văn bản bằng TF-IDF

Hàm `make_vectorizer()` thuộc [`Lab1/data/scripts/feature_engineering.py`](Lab1/data/scripts/feature_engineering.py). TF-IDF biến các chuỗi email thành đặc trưng số để classifier có thể học. `clean_text()` thực hiện chuẩn hóa văn bản; các thao tác cần nhất quán giữa Training và Inference.

### 6.3. Bốn thuật toán được so sánh

| Model ID | Thuật toán | Vai trò |
|---|---|---|
| `naive_bayes` | Multinomial Naive Bayes | Baseline phân loại văn bản |
| `complement_nb` | Complement Naive Bayes | Phương pháp Naive Bayes phù hợp để thử với dữ liệu mất cân bằng |
| `logistic` | Logistic Regression | Bộ phân loại tuyến tính |
| `svm` | Linear SVM / LinearSVC | Bộ phân loại theo siêu phẳng phân cách |

Các thuật toán và lưới siêu tham số được khai báo trong [`Lab1/model/algorithms/`](Lab1/model/algorithms/). Việc huấn luyện tập trung tại [`Lab1/scripts/training.py`](Lab1/scripts/training.py).

### 6.4. Chiến lược chọn mô hình

- Pipeline: `TF-IDF -> classifier`.
- Dùng **GridSearchCV** để thử siêu tham số của từng thuật toán.
- Dùng **Stratified 5-fold CV** trên tập Train.
- Tiêu chí lựa chọn: **F1-score cho lớp Spam trên CV**, không chọn theo Test.
- Sau khi chọn, đánh giá trên tập Test giữ riêng và lưu báo cáo.
- Model được lưu bằng `joblib`; Demo tải lại model mà không fit lại.

## 7. Kết quả thực nghiệm của Lab1

### 7.1. So sánh F1-score Cross-Validation

| Thuật toán | CV F1 (xấp xỉ) |
|---|---:|
| Multinomial Naive Bayes | 0,9552 |
| **Complement Naive Bayes** | **0,9711** |
| Logistic Regression | 0,9473 |
| Linear SVM | 0,9538 |

**Mô hình được chọn:** `complement_nb` (Complement Naive Bayes).

### 7.2. Kết quả trên tập Test của mô hình được chọn

| Chỉ số | Kết quả |
|---|---:|
| Accuracy | ~98,80% |
| Precision (Spam) | 100,00% |
| Recall (Spam) | ~91,95% |
| F1-score (Spam) | ~95,81% |
| Spam bị bỏ sót (False Negative) | 7 |
| Ham bị chặn nhầm (False Positive) | 0 |

Các giá trị trên là **kết quả của snapshot thực nghiệm**, không phải độ chính xác được bảo đảm cho email ngoài đời thực. Precision bằng 100% trên tập Test này không có nghĩa mô hình sẽ không bao giờ báo nhầm.

### 7.3. Đọc báo cáo chi tiết

- [Bảng kết quả và mô hình](Lab1/report/eval_result/model_results.md)
- [Phân tích lỗi](Lab1/report/eval_result/error_analysis.md)
- [Manifest tái lập thí nghiệm](Lab1/report/eval_result/run_manifest.json)
- [Confusion Matrix](Lab1/report/eval_result/04_confusion_matrices.png)
- [Đồ thị ROC](Lab1/report/eval_result/05_roc_curves.png)
- [Biểu đồ EDA](Lab1/report/eval_result/eda/)

> Báo cáo được commit để người review xem được ngay, nhưng file model `.joblib` không được đẩy lên Git. Các file báo cáo có thể được tạo lại sau khi huấn luyện với bộ dữ liệu phù hợp.

## 8. Cách chạy Training, Evaluation và Demo

### 8.1. Kiểm tra trước khi Training

```powershell
python -c "from Lab1.paths import TRAIN_CSV, TEST_CSV; print(TRAIN_CSV.is_file(), TEST_CSV.is_file())"
python -m Lab1.scripts.training --help
```

Chỉ chạy Training khi Train/Test đều đã tồn tại.

### 8.2. Huấn luyện và lưu kết quả vào đúng cấu trúc

```powershell
python -m Lab1.scripts.training `
    --train Lab1/data/data_annotation/train.csv `
    --test Lab1/data/data_annotation/test.csv `
    --out Lab1/report/eval_result `
    --model Lab1/model/saved_models/spam_model.joblib
```

*PowerShell dùng dấu backtick `` ` `` ở cuối dòng để nối lệnh. Bạn cũng có thể viết tất cả tham số trên một dòng.*

Chương trình sẽ chạy lựa chọn thuật toán/siêu tham số, đánh giá và lưu các artifact. **Lệnh trên có thể ghi đè báo cáo/model hiện có**: nếu chỉ thử nghiệm, dùng thư mục đầu ra riêng:

```powershell
python -m Lab1.scripts.training --train Lab1/data/data_annotation/train.csv --test Lab1/data/data_annotation/test.csv --out Lab1/report/demo/training_check --model Lab1/report/demo/training_check/spam_model.joblib
```

### 8.3. Dự đoán email mới trong Terminal

Sau khi đã có model chính (chỉ mở file `joblib` do chính nhóm tạo ra hoặc nguồn tin cậy):

```powershell
python -c "import joblib; from Lab1.paths import DEFAULT_MODEL; m=joblib.load(DEFAULT_MODEL); s=['Congratulations! You won a free prize!', 'Hi team, please join the meeting tomorrow.']; print(['SPAM' if x==1 else 'HAM' for x in m.predict(s)])"
```

Ví dụ kết quả lần chạy của nhóm: `['SPAM', 'HAM']`. Đây là ví dụ Demo, không phải phép đánh giá độ chính xác thống kê.

### 8.4. Demo bằng notebook

1. Mở [`Lab1/scripts/demo.ipynb`](Lab1/scripts/demo.ipynb) trong VS Code.
2. Chọn Python Kernel thuộc `.venv`.
3. Chọn **Restart → Run All**.
4. Notebook tải `Lab1/model/saved_models/spam_model.joblib` và dùng hàm `predict_email()` để dự đoán nội dung email mới.
5. Thay nội dung chuỗi `new_email` trong cell Demo để minh họa trước giảng viên.

### 8.5. EDA và Modeling notebooks

- [`01_eda_B.ipynb`](Lab1/docs/lab/01_eda_B.ipynb): kiểm tra dữ liệu, phân bố nhãn, độ dài email, từ phổ biến và chồng lặp Train/Test sau chuẩn hóa.
- [`02_modeling_final.ipynb`](Lab1/docs/lab/02_modeling_final.ipynb): tài liệu Modeling/so sánh mô hình. **Trước khi Run All trên máy clone mới, cần xác nhận các cell đã sử dụng import và đường dẫn `Lab1` hiện hành**, đồng thời kiểm soát việc huấn luyện lại/ghi đè báo cáo.

Notebook EDA sử dụng dữ liệu thực ở máy cá nhân; những file CSV này không đi cùng GitHub.

## 9. Vai trò các tệp và thư mục của Lab1

| Đường dẫn | Trách nhiệm |
|---|---|
| `config.py` | Giá trị cố định (`SEED = 42`, tỉ lệ chia, số fold) |
| `paths.py` | Nơi khai báo tập trung đường dẫn CSV, model và báo cáo |
| `data/scripts/data_collection.py` | Tập hợp email nguồn và gán nhãn |
| `data/scripts/data_preprocessing.py` | Làm sạch nội dung `text` |
| `data/scripts/feature_engineering.py` | Tạo TF-IDF vectorizer |
| `data/scripts/eda.py` | Phân tích/kiểm tra dữ liệu |
| `scripts/data_preparation.py` | Kiểm tra `text/label`, bỏ trùng, chia Train/Test |
| `model/algorithms/` | Định nghĩa 4 classifier và lưới siêu tham số |
| `scripts/training.py` | Xây Pipeline, CV, chọn model, đánh giá, lưu artifact |
| `scripts/evaluate.py` | Các hàm đánh giá và phân tích lỗi |
| `model/saved_models/` | Chứa model đã học để Inference, không commit |
| `scripts/demo.ipynb` | Trình diễn phân loại email mới |
| `report/eval_result/` | Báo cáo, manifest, biểu đồ |
| `tests/` | Kiểm thử dữ liệu, pipeline, modeling và smoke tests |

## 10. Project 2 — Dự đoán doanh số

Project 2 là bài toán **Supervised Regression** nhằm dự đoán giá trị doanh số từ các đặc trưng dữ liệu bán hàng.

Theo phần mô tả repository trước khi refactor, Project 2 xem xét các phương pháp: Linear Regression, Ridge, Decision Tree, Random Forest và Gradient Boosting; các thước đo trọng tâm là **MAE, RMSE và R²**.

Source của Project 2 vẫn ở [`project2_sales/`](project2_sales/), tách biệt với Lab1. Những tệp/module thường được dùng trong cấu trúc này gồm `data.py`, `features.py`, `train.py`, `evaluate.py`, `predict.py` và các thư mục `notebooks/`, `models/`, `reports/` (kiểm tra cây file thực tế trên nhánh đang dùng).

**Không thay đổi `project2_sales/` khi dọn source Project 1.** Do chưa có báo cáo hay CLI đã được xác minh của Project 2 trong bản README này, không ghi điểm số hoặc lệnh Training chi tiết như một kết quả đã xác nhận. Nhóm nên bổ sung hướng dẫn chạy Project 2 từ chính source của module này.

## 11. Kiểm thử và GitHub Actions

### 11.1. Chạy test cục bộ

```powershell
# Chỉ kiểm tra Lab1
python -m pytest Lab1/tests -q

# Kiểm tra toàn repository, gồm smoke test chung
python -m pytest -q

# Kiểm tra cú pháp Lab1
python -m compileall -q Lab1
```

Tại thời điểm refactor, kết quả trên môi trường nhóm là **18 tests passed (Lab1)** và **21 tests passed (toàn repository)**. Số test có thể thay đổi khi nhóm bổ sung hoặc chỉnh sửa kiểm thử.

### 11.2. Nội dung test

- `Lab1/tests/test_data.py`: làm sạch, nhãn hợp lệ, xử lý trùng và chia dữ liệu.
- `Lab1/tests/test_modeling.py`: Pipeline, cấu hình thuật toán, đánh giá và kiểm tra quá trình Modeling.
- `Lab1/tests/test_lab1_smoke.py`: import, seed, TF-IDF, Train/Test giả và lưu/tải model thử.
- `tests/test_smoke.py`: smoke test dùng chung, trong đó vẫn giữ kiểm thử Project 2.

Phần lớn kiểm thử CI sử dụng dữ liệu tổng hợp (`synthetic data`) để không cần email thực hoặc model thật trên GitHub. **Pytest đạt không chứng minh mô hình dự đoán đúng mọi email; Training/EDA với dữ liệu thật là bước kiểm tra riêng.**

### 11.3. Continuous Integration

Workflow: [`.github/workflows/project1-tests.yml`](.github/workflows/project1-tests.yml).

Khi mở Pull Request, vào tab **Checks** để xác nhận workflow chạy thành công trên GitHub. **Không chỉ dựa vào số test chạy được trên máy cá nhân** vì máy cá nhân đã có sẵn CSV và `.joblib`.

## 12. Quy tắc dữ liệu, Git và cộng tác nhóm

### 12.1. Những gì nên/không nên commit

| Nên đưa lên GitHub | Không đưa lên GitHub |
|---|---|
| `.py`, `.md`, `.ipynb`, `.yml`, `requirements.txt` | `spam.csv`, `train.csv`, `test.csv` chứa email thật |
| Các báo cáo tổng hợp, biểu đồ EDA/đánh giá | `spam_model.joblib` và model huấn luyện cục bộ |
| Tests dùng dữ liệu giả, cấu hình và docs | `.venv/`, `__pycache__/`, file backup, đầu ra tạm |

Đọc [`.gitignore`](.gitignore) để xem quy tắc chính xác. Không in nguyên văn email thật trong báo cáo lỗi; tránh công khai nội dung email và thông tin cá nhân không cần thiết.

### 12.2. Quy trình cộng tác được khuyến nghị

```powershell
git status
git branch --show-current
python -m pytest -q

# Chỉ stage đúng file bạn đã chỉnh, ví dụ README:
git add README.md
git diff --cached --check
git commit -m "docs: update repository README for Lab1 structure"
git push
```

Nhóm sử dụng Pull Request để reviewer xem thay đổi trước khi merge vào nhánh chính. Không dùng `git add .` khi thư mục làm việc có dữ liệu cục bộ hoặc bản backup chưa được kiểm soát.

### 12.3. Vị trí cũ của Project 1

Sau refactor, **`Lab1/` là nơi duy nhất chứa source chính của Project 1**. Nếu trên máy cá nhân vẫn thấy `project1_spam/`, `ket_qua_spam/`, `spam_experiment.py` hoặc `project1_spam_backup/`, đó có thể là tệp cũ còn lại trong working tree/backup. Không dùng những đường dẫn này làm tài liệu chạy chính thức và không đưa chúng trở lại commit mới.

## 13. Lỗi thường gặp

| Hiện tượng | Nguyên nhân thường gặp | Cách kiểm tra |
|---|---|---|
| `ModuleNotFoundError: Lab1` | Chạy lệnh từ sai thư mục hoặc notebook chưa nhận root | `cd GROUP2_ML`; kiểm tra kernel `.venv`; đặt repository root vào `sys.path` trong notebook |
| `FileNotFoundError: train.csv/test.csv` | Dữ liệu không đi theo Git | Tạo đúng `Lab1/data/data_annotation/`, chép CSV hoặc tái tạo từ nguồn |
| Không tìm thấy `spam_model.joblib` | Chưa Train hoặc chưa copy model chính | Kiểm tra `Lab1/model/saved_models/`, chạy Training khi đã có dữ liệu |
| Kết quả notebook còn hiện đường dẫn cũ | Kernel/output cũ chưa được làm mới | Lưu notebook, **Restart → Run All** |
| `pytest` đạt nhưng Training lỗi | Test synthetic không thay thế dữ liệu thật | Kiểm tra file CSV, cột `text/label`, môi trường và đường dẫn |
| `git diff` hiện `(END)` | Git pager đang mở | Nhấn **Q**, hoặc dùng `git --no-pager diff ...` |
| `LF will be replaced by CRLF` | Cảnh báo chuẩn xuống dòng trên Windows | Thường không ảnh hưởng logic; kiểm tra lại diff trước commit |
| `Access to path ... denied` khi đổi tên source cũ | File/folder có thể đang được chương trình giữ hoặc do quyền Windows | Không ép xóa; sao lưu, kiểm tra Git và dọn trong commit riêng |

## 14. Giới hạn, khả năng tái lập và tài liệu

### 14.1. Khả năng tái lập

Để so sánh lại với kết quả trong báo cáo, cần nhất quán:

1. Nguồn corpus và cách chuyển MIME thành văn bản.
2. Quy tắc xử lý nhãn, dòng rỗng và bản ghi trùng.
3. Tập Train/Test tương ứng với hash trong `run_manifest.json`.
4. `SEED = 42`, chia 80/20 bằng `stratify`, 5-fold CV.
5. Phiên bản Python và scikit-learn, tham số TF-IDF/thuật toán.
6. Quy tắc **chọn theo CV F1 trên Train**, không chọn theo điểm Test.

### 14.2. Giới hạn

- Bộ email thực nghiệm nhỏ và không đại diện cho mọi kiểu thư rác hiện đại.
- Tập nhãn mất cân bằng: số Ham nhiều hơn Spam.
- Kết quả Test có thể thay đổi khi nguồn email hoặc quy trình chuẩn hóa thay đổi.
- Dự đoán model không được hiểu là kết luận chắc chắn về tính an toàn của email.
- File `.joblib` chỉ nên tải từ nguồn tin cậy do quá trình deserialize có thể thực thi nội dung không an toàn.

### 14.3. Các tài liệu liên quan

- [Hướng dẫn chi tiết Lab1](Lab1/README.md)
- [Giải thích Data & Preprocessing](Lab1/docs/design/DATA_PREPROCESSING.md)
- [Notebook EDA](Lab1/docs/lab/01_eda_B.ipynb)
- [Notebook Modeling](Lab1/docs/lab/02_modeling_final.ipynb)
- [Ghi chú về các thuật toán](Lab1/docs/ML_algorithms/)
- [Báo cáo kết quả](Lab1/report/eval_result/model_results.md)
- [Kế hoạch nhóm](docs/TEAM_PLAN.md)

## 15. Quick reference — Các lệnh cần nhớ

Chạy tại thư mục gốc `GROUP2_ML` với `.venv` đã kích hoạt:

```powershell
# Kiểm tra cấu hình và dữ liệu
python -c "from Lab1.config import SEED; from Lab1.paths import TRAIN_CSV, TEST_CSV; print(SEED, TRAIN_CSV.is_file(), TEST_CSV.is_file())"

# Kiểm tra lệnh hỗ trợ của Training
python -m Lab1.scripts.training --help

# Training (cần Train/Test thật)
python -m Lab1.scripts.training --train Lab1/data/data_annotation/train.csv --test Lab1/data/data_annotation/test.csv --out Lab1/report/eval_result --model Lab1/model/saved_models/spam_model.joblib

# Kiểm thử Lab1 và toàn repo
python -m pytest Lab1/tests -q
python -m pytest -q

# Kiểm tra model có tồn tại không
python -c "from Lab1.paths import DEFAULT_MODEL; print(DEFAULT_MODEL.is_file(), DEFAULT_MODEL)"

# Git: xem thay đổi trước commit
git status --short
git diff --cached --check
```

**Quy ước ngắn gọn:** `Lab1/data` = dữ liệu; `Lab1/data/scripts` = xử lý; `Lab1/model/algorithms` = thuật toán; `Lab1/scripts/training.py` = huấn luyện; `Lab1/model/saved_models` = mô hình đã lưu; `Lab1/report/eval_result` = báo cáo; `Lab1/scripts/demo.ipynb` = dự đoán.
- [Lab 3 – Phần B của Hòa: Phân cụm khách hàng bằng K-Means](Lab3/notebooks/02_customer_clustering.ipynb)
