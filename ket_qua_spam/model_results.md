# Kết quả Project 1: Spam

Train: 2326 mẫu | Test: 582 mẫu | tỉ lệ spam (train): 15.0%

## 1. Trước khi tinh chỉnh (tham số mặc định, đo trên tập test)

| model | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|
| naive_bayes | 0.8711 | 1.0000 | 0.1379 | 0.2424 | 0.9900 |
| complement_nb | 0.9467 | 1.0000 | 0.6437 | 0.7832 | 0.9900 |
| logistic | 0.9553 | 1.0000 | 0.7011 | 0.8243 | 0.9990 |
| svm | 0.9777 | 1.0000 | 0.8506 | 0.9193 | 0.9997 |

## 2. Sau khi tinh chỉnh (GridSearchCV 5-fold, tối ưu F1 trên tập train)

| model | cv_f1 | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|
| naive_bayes | 0.9552 | 0.9828 | 1.0000 | 0.8851 | 0.9390 | 0.9996 |
| complement_nb | 0.9711 | 0.9880 | 1.0000 | 0.9195 | 0.9581 | 0.9996 |
| logistic | 0.9473 | 0.9794 | 1.0000 | 0.8621 | 0.9259 | 0.9997 |
| svm | 0.9538 | 0.9845 | 1.0000 | 0.8966 | 0.9455 | 0.9999 |

### Tham số tốt nhất

- **naive_bayes**: `{'clf__alpha': 0.01, 'tfidf__min_df': 2, 'tfidf__ngram_range': (1, 2)}`
- **complement_nb**: `{'clf__alpha': 0.01, 'tfidf__min_df': 2, 'tfidf__ngram_range': (1, 2)}`
- **logistic**: `{'clf__C': 100, 'tfidf__min_df': 2, 'tfidf__ngram_range': (1, 1)}`
- **svm**: `{'clf__C': 10, 'tfidf__min_df': 2, 'tfidf__ngram_range': (1, 2)}`

## 3. Mô hình được chọn: **complement_nb**

Chọn theo điểm F1 cross-validation trên tập train (không nhìn tập test).

Cross-validation 5-fold trên train: precision = 0.9826 ± 0.0139, recall = 0.9599 ± 0.0106, f1 = 0.9711 ± 0.0090

```
              precision    recall  f1-score   support

         ham     0.9861    1.0000    0.9930       495
        spam     1.0000    0.9195    0.9581        87

    accuracy                         0.9880       582
   macro avg     0.9930    0.9598    0.9755       582
weighted avg     0.9881    0.9880    0.9878       582
```



## 4. Hình

- `04_confusion_matrices.png`
- `05_roc_curves.png`


## 5. Tóm tắt tự động để viết nhận xét

- Chọn **complement_nb** vì có F1 cross-validation cao nhất trên tập train (0.9711).
- Trên tập test: Precision = 1.0000, Recall = 0.9195, F1 = 0.9581.
- **Spam bị bỏ sót:** 7/87 email spam (8.0%).
- **Ham bị chặn nhầm:** 0/495 email thường (0.0%).
- Tinh chỉnh đổi F1 test của complement_nb từ 0.7832 thành 0.9581 (+0.1749).
- Mô hình được chọn theo cross-validation cũng là mô hình có F1 test cao nhất.
- Hạn chế cần nêu: (1) TF-IDF chỉ đếm từ, không hiểu ngữ cảnh; (2) dữ liệu chỉ vài nghìn email và cũ (2002-2005), spam hiện nay có thể khác; (3) lớp spam ít hơn ham; (4) tập test nhỏ nên chênh lệch vài email đã làm đổi điểm; (5) chưa thử mô hình sâu hơn.

## 6. Gợi ý nhận xét cho báo cáo

- So sánh Precision và Recall: spam bị lọt (FN) hay ham bị chặn nhầm (FP) nhiều hơn?
- Tinh chỉnh cải thiện được bao nhiêu F1 so với mặc định, mô hình nào cải thiện nhiều nhất?
- Vì sao Naive Bayes mặc định có thể có Recall rất thấp (mất cân bằng lớp, alpha mặc định = 1 làm mượt quá mức)?
- Xem `error_analysis.md` để nêu ví dụ lỗi điển hình và hạn chế của dữ liệu.