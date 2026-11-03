# LAB 1 — EMAIL SPAM CLASSIFICATION

## 1. Giới thiệu

Project 1 xây dựng hệ thống phân loại email thành hai nhóm:

- **Spam (1):** Email thư rác.
- **Ham (0):** Email bình thường.

Nhóm sử dụng dữ liệu SpamAssassin Public Corpus và so sánh bốn thuật toán Machine Learning: Multinomial Naive Bayes, Complement Naive Bayes, Logistic Regression và Linear SVM.

## 2. Cấu trúc thư mục

- `data/raw_data/`: Dữ liệu email đầu vào.
- `data/data_annotation/`: Dữ liệu Train/Test đã chuẩn bị và có nhãn.
- `data/scripts/`: Thu thập, làm sạch, phân tích dữ liệu và TF-IDF.
- `model/algorithms/`: Code bốn thuật toán.
- `model/saved_models/`: Mô hình sau huấn luyện.
- `scripts/data_preparation.py`: Chuẩn bị Train/Test.
- `scripts/training.py`: Training và tối ưu mô hình.
- `scripts/evaluate.py`: Các hàm đánh giá.
- `scripts/demo.ipynb`: Demo dự đoán email mới.
- `report/eval_result/`: Báo cáo và biểu đồ đánh giá.
- `tests/`: Kiểm thử Project 1.
- `config.py`: Cấu hình chung.
- `paths.py`: Quản lý đường dẫn.

## 3. Quy trình thực hiện

Raw Data → Data Preparation → Data Annotation → TF-IDF + Model → Training → Evaluation → Save Model → Demo.

Dữ liệu Train/Test được chuẩn bị và lưu một lần để tái sử dụng. TF-IDF được fit trong Pipeline, tránh rò rỉ thông tin giữa Train và Test.

## 4. Cách chạy

Các lệnh thực hiện trong Terminal tại thư mục gốc `GROUP2_ML`.

**Cài đặt thư viện:**

```powershell
python -m pip install -r requirements.txt
```

**Chuẩn bị dữ liệu (khi chưa có Train/Test):**

```powershell
python -m Lab1.scripts.data_preparation
```

**Huấn luyện mô hình:**

```powershell
python -m Lab1.scripts.training
```

**Kiểm thử Lab1:**

```powershell
python -m pytest Lab1/tests -q
```

**Demo dự đoán:**

Mở `Lab1/scripts/demo.ipynb`, chọn Python Kernel `.venv`, sau đó chọn Run All. Notebook cần file mô hình đã huấn luyện tại `Lab1/model/saved_models/spam_model.joblib`.

## 5. Kết quả thực nghiệm

- Tập Train: 2.326 email.
- Tập Test: 582 email.
- Phương pháp lựa chọn mô hình: 5-fold Cross-Validation với GridSearchCV.
- Mô hình được chọn: Complement Naive Bayes.
- CV F1: khoảng 0,9711.
- Test F1: khoảng 0,9581.

Chi tiết kết quả được lưu trong `report/eval_result/`.

## 6. Lưu ý

Dữ liệu email và mô hình `.joblib` không được commit trực tiếp lên GitHub. Muốn tái tạo dữ liệu, cần có các nguồn SpamAssassin đầu vào phù hợp. Mô hình phải được huấn luyện và lưu trước khi chạy Demo.