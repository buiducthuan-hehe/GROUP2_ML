# Project 1: Phân loại email spam

**Bài toán:** nhận nội dung email, dự đoán `spam` hay `not spam` (phân loại nhị phân).
**Thước đo chính:** Precision và F1 (nhầm email quan trọng thành spam tệ hơn để lọt spam), kèm Recall, Accuracy.

## Quy trình

```
Dữ liệu -> chia train/test (stratify) -> [TF-IDF -> mô hình] (Pipeline) -> đánh giá -> tinh chỉnh -> lưu mô hình
```

## Tiến độ

- [ ] Chọn và tải dữ liệu (xem `../data/README.md`)
- [ ] EDA (`notebooks/01_eda.ipynb`): phân bố nhãn, độ dài email, email mẫu
- [ ] Chia dữ liệu, stratify
- [ ] Tiền xử lý văn bản và TF-IDF
- [ ] Huấn luyện Naive Bayes, Logistic Regression, SVM
- [ ] Đánh giá: classification report, confusion matrix, bảng so sánh
- [ ] Phân tích lỗi FP/FN
- [ ] Tinh chỉnh bằng GridSearchCV (`--tune`)
- [ ] Lưu mô hình và thử `predict.py`
- [ ] Mở rộng (tùy chọn): từ đẩy về spam nhất, Random Forest

## Chạy

```bash
python -m project1_spam.train --data data/raw/spam.csv --tune
python -m project1_spam.predict
```

## Kết quả

_(dán bảng `reports/model_comparison.csv` và confusion matrix vào đây)_

## Nhận xét

_(mô hình nào tốt nhất, vì sao, các lỗi điển hình, hạn chế)_
