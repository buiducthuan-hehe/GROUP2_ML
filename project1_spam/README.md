# Project 1 — Phân loại Email Spam (Machine Learning có giám sát)

**Bài toán:** phân loại email thành ham (0, thư bình thường) và spam (1, thư rác).
**Dữ liệu:** hai gói **SpamAssassin Public Corpus** `20030228_easy_ham` và `20030228_spam`.
**Phương pháp:** `clean_text` → TF-IDF (nằm trong Pipeline) → Naive Bayes, Complement Naive Bayes, Logistic Regression, Linear SVM → 5-fold CV trên Train → chọn mô hình → đánh giá trên Test.

## 1. Lấy dữ liệu và tạo Train/Test

Bắt đầu từ thư mục gốc `GROUP2_ML`. Cài dependencies: `python -m pip install -r requirements.txt`.

Tải hai gói tại <https://spamassassin.apache.org/old/publiccorpus/> (giữ nguyên tên file):

- `20030228_easy_ham.tar.bz2`
- `20030228_spam.tar.bz2`

Đặt vào `data/raw/project1_spam/corpus_downloads/`, rồi chạy:

```powershell
python -m project1_spam.prepare_dataset
python -m project1_spam.audit_data
python -m project1_spam.export_split
python -m project1_spam.verify_project
```

Dữ liệu sạch sau bước export nằm tại:

- `data/processed/project1_spam/train.csv`
- `data/processed/project1_spam/test.csv`

Số liệu corpus nhóm ghi nhận: 2.996 email trích xuất, 88 bản ghi trùng đã loại, còn **2.908** (2.472 ham, 436 spam); **Train 2.326 / Test 582**, không trùng nội dung chuẩn hóa giữa 2 tập. Chạy audit lại để xác nhận trên máy mới.

**Dữ liệu và model `.joblib` không đưa lên Git**. Không dán nguyên văn email lên notebook, báo cáo hay slide. Giải thích nguồn và giới hạn: [DATA_PREPROCESSING.md](DATA_PREPROCESSING.md).

## 2. EDA và Modeling (chỉ dùng hai notebook chính)

| Phần | File chính | Ghi chú |
|---|---|---|
| B — EDA | `notebooks/01_eda_B.ipynb` | Đọc Train/Test đã xuất; phân bố nhãn, độ dài, từ thường gặp, trùng lặp |
| C — Modeling | `notebooks/02_modeling_final.ipynb` | Huấn luyện và so sánh các mô hình theo CV, trực quan kết quả |

Mở Jupyter trong VS Code, chọn Kernel `.venv`, **Restart → Run All**. Hai notebook `01_eda.ipynb` và `02_modeling.ipynb` là **khung cũ (legacy)**, không dùng cho bài nộp.

## 3. Chạy huấn luyện và dự đoán bằng CLI

**Một luồng mô hình hóa chính** dùng chung bởi `project1_spam/train.py`, `spam_experiment.py` và notebook phần C:

```powershell
python -m pytest -q
python -m project1_spam.train
python -m project1_spam.predict --text "Win a free prize now"
```

Tương đương `python spam_experiment.py`. Nếu cần dùng đường dẫn khác:

```powershell
python -m project1_spam.train --train data/processed/project1_spam/train.csv --test data/processed/project1_spam/test.csv --out ket_qua_spam
```

Lệnh cũ `--data ... --tune` vẫn được hỗ trợ để tương thích nhưng **luôn dùng phương pháp CV chuẩn**; quy trình nộp khuyến nghị là **export_split rồi train**.

Các kết quả được tạo tại `ket_qua_spam/`:

| Artifact | Chức năng |
|---|---|
| `model_results.md` | Bảng CV Train / Test và nhận xét tự động |
| `error_analysis.md` | Tổng hợp FN/FP, không chứa đoạn email thật |
| `04_confusion_matrices.png` | Ma trận nhầm lẫn từng mô hình |
| `05_roc_curves.png` | Đường ROC của các mô hình |
| `spam_model.joblib` | Model **được chọn bằng CV trên Train**; chỉ sử dụng model đáng tin cậy của nhóm |
| `run_manifest.json` | Checksum Train/Test, seed, phiên bản Python/scikit-learn và chỉ số lần chạy |

## 4. Quy tắc đánh giá để không làm sai phương pháp

- Chia **80% Train / 20% Test** bằng stratified split và seed 42.
- **Cross-Validation 5-fold chỉ trên Train** để chọn mô hình và GridSearchCV tham số.
- **Không chọn model theo điểm Test**, không thử nhiều cấu hình theo Test rồi báo cáo tốt nhất.
- TF-IDF chỉ fit trên các fold Train trong Pipeline (tránh data leakage).
- Báo cáo đủ Accuracy, Precision, Recall, F1, ROC/AUC, Confusion Matrix và số FN/FP.
- So sánh baseline và tuned có bảng Test *tham khảo*, nhưng quyết định cuối vẫn khóa bằng CV Train.

### Kết quả đã ghi nhận từ lần chạy trước của nhóm

Theo file `ket_qua_spam/model_results.md` trong snapshot, **ComplementNB** có CV F1 0,9711; Test F1 0,9581 và Accuracy 98,80%; 7 spam lọt (FN), không có ham chặn nhầm (FP). Đây là **số liệu báo cáo đã lưu, chưa tái lập trên máy mới nếu chưa tải dataset**. Nếu chạy lại sau sửa code, dùng **đầu ra mới thực tế** thay vì giữ nguyên số liệu cũ.

## 5. Hạn chế và vấn đề cần bảo vệ

- SpamAssassin là corpus lịch sử, không đại diện cho thư rác hiện đại; ham từ `easy_ham` có thể dễ phân biệt.
- Mất cân bằng nhãn: chỉ khoảng 15% spam sau làm sạch.
- Vẫn có nguy cơ gần-trùng, dấu vết nguồn dữ liệu và tính khác biệt ngôn ngữ; chưa thử bộ dữ liệu độc lập theo thời gian.
- Chọn và tinh chỉnh theo 5-fold CV, **chưa dùng nested CV**; điểm CV tốt nhất có thể lạc quan.
- `.joblib` sử dụng cơ chế pickle: không chạy các mô hình tải từ nguồn không tin cậy.

## 6. Phân công và cấu trúc

- **B:** `prepare_dataset.py`, `data.py`, `preprocess.py`, `audit_data.py`, `export_split.py`, `notebooks/01_eda_B.ipynb`, `DATA_PREPROCESSING.md`.
- **C:** `spam_experiment.py` (root), `project1_spam/train.py`, `predict.py`, `evaluate.py`, `notebooks/02_modeling_final.ipynb`.
- **A:** tích hợp, review PR, test end-to-end, tài liệu và báo cáo.

Cấu trúc và nguồn dữ liệu của Project 2 độc lập, **không thay đổi khi chạy Project 1**.
