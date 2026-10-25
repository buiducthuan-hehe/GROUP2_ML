# Kết quả thực nghiệm Project 1 — Email Spam

- Train: 2326; Test: 582; spam trong Train: 15.00%.
- Chia 80/20 bằng stratify, seed 42. TF-IDF nằm trong Pipeline ở từng fold.
- **Chỉ dùng F1 5-fold CV trên train để chọn mô hình**. Đánh giá các mô hình khác trên test chỉ nhằm minh họa, không đổi lựa chọn cuối.

## 1. Baseline — CV F1 trên train

| model | baseline_cv_f1 |
|---|---|
| naive_bayes | 0.1696 |
| complement_nb | 0.6964 |
| logistic | 0.7563 |
| svm | 0.9392 |

## 2. Baseline — kết quả test (tham khảo, không dùng chọn model)

| model | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|
| naive_bayes | 0.8711 | 1.0000 | 0.1379 | 0.2424 | 0.9900 |
| complement_nb | 0.9467 | 1.0000 | 0.6437 | 0.7832 | 0.9900 |
| logistic | 0.9553 | 1.0000 | 0.7011 | 0.8243 | 0.9990 |
| svm | 0.9777 | 1.0000 | 0.8506 | 0.9193 | 0.9997 |

## 3. Sau GridSearchCV — kết quả test và CV train

| model | cv_f1 | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|
| naive_bayes | 0.9552 | 0.9828 | 1.0000 | 0.8851 | 0.9390 | 0.9996 |
| complement_nb | 0.9711 | 0.9880 | 1.0000 | 0.9195 | 0.9581 | 0.9996 |
| logistic | 0.9473 | 0.9794 | 1.0000 | 0.8621 | 0.9259 | 0.9997 |
| svm | 0.9538 | 0.9845 | 1.0000 | 0.8966 | 0.9455 | 0.9999 |

### Tham số được chọn qua 5-fold CV

- **naive_bayes**: `{'clf__alpha': 0.01, 'tfidf__min_df': 2, 'tfidf__ngram_range': (1, 2)}`
- **complement_nb**: `{'clf__alpha': 0.01, 'tfidf__min_df': 2, 'tfidf__ngram_range': (1, 2)}`
- **logistic**: `{'clf__C': 100, 'tfidf__min_df': 2, 'tfidf__ngram_range': (1, 1)}`
- **svm**: `{'clf__C': 10, 'tfidf__min_df': 2, 'tfidf__ngram_range': (1, 2)}`

## 4. Mô hình cuối: **complement_nb**

- CV F1 = **0.9711** (train).
- Test: Accuracy=0.9880, Precision=1.0000, Recall=0.9195, F1=0.9581.
- FN=7 / 87 spam; FP=0 / 495 ham.
- Đổi F1 Test sau tune so với baseline complement_nb: 0.7832 → 0.9581 (+0.1749).
- Tham số tốt nhất: `{'clf__alpha': 0.01, 'tfidf__min_df': 2, 'tfidf__ngram_range': (1, 2)}`.

```text
              precision    recall  f1-score   support

         ham     0.9861    1.0000    0.9930       495
        spam     1.0000    0.9195    0.9581        87

    accuracy                         0.9880       582
   macro avg     0.9930    0.9598    0.9755       582
weighted avg     0.9881    0.9880    0.9878       582
```


## Từ TF-IDF phân biệt hai lớp (đo trên tập train)

- **Nghiêng về spam:** free, click, email, receive, money, 000, information, removed, remove, mail, wish, business
- **Nghiêng về ham:** url http, url, date, www newsisfree, newsisfree com, newsisfree, 2002, spamassassin, rpm, com click, lists, date 2002

*Các từ này có thể phản ánh dấu vết nguồn dữ liệu, chưa chứng minh quan hệ nhân quả.*


## 5. Hình và phân tích lỗi

- `04_confusion_matrices.png` — Confusion Matrix từng thuật toán.
- `05_roc_curves.png` — ROC/AUC từng thuật toán.
- `error_analysis.md` — FP/FN tổng hợp, không có nội dung email.

## 6. Hạn chế và hướng cải tiến

- Dữ liệu SpamAssassin lịch sử, ham từ easy_ham; kết quả chưa phản ánh email hiện đại.
- Tập spam nhỏ hơn ham; độ chính xác riêng không đủ đánh giá.
- Có thể còn gần-trùng (near-duplicate), tín hiệu nguồn dữ liệu hoặc khác biệt ngôn ngữ.
- GridSearchCV chọn tham số bằng CV rồi báo cáo CV tốt nhất — chưa dùng nested CV.
- Cần kiểm tra dữ liệu độc lập/khác thời kỳ để đánh giá mức tổng quát thực tế.
