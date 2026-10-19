# Kế hoạch thực hiện

## Giai đoạn 0: Chuẩn bị
- [ ] Xác nhận yêu cầu nộp bài với thầy/cô (code, báo cáo, slide, hạn nộp)
- [ ] Cài môi trường và thư viện (`pip install -r requirements.txt`)
- [ ] Mọi chỗ ngẫu nhiên dùng `random_state=42`

## Project 1 (Spam): 11 bước
1. Hiểu bài toán, chốt thước đo
2. Lấy dữ liệu có nhãn spam/ham
3. EDA (phân bố nhãn, độ dài, email mẫu)
4. Chia dữ liệu TRƯỚC khi vector hóa (stratify)
5. Tiền xử lý văn bản
6. TF-IDF trong Pipeline (chỉ fit trên train)
7. Huấn luyện Naive Bayes, Logistic, SVM
8. Đánh giá + phân tích lỗi FP/FN
9. Tinh chỉnh GridSearchCV
10. Mở rộng (tùy chọn)
11. Lưu mô hình và hàm dự đoán

## Project 2 (Sales): 13 bước
1. Hiểu bài toán, chốt thước đo
2. Chọn dữ liệu, liệt kê đặc trưng thật sự có
3. EDA
4. Làm sạch (thiếu, outlier, kiểu dữ liệu)
5. Feature engineering
6. Chia dữ liệu (theo thời gian nếu có ngày)
7. Pipeline tiền xử lý (one-hot, scaler)
8. Huấn luyện nhiều mô hình
9. Đánh giá (RMSE/MAE/R², biểu đồ, overfitting)
10. Tinh chỉnh
11. Feature importance và diễn giải
12. Lưu mô hình, dự đoán kịch bản mới
13. Mở rộng (tùy chọn)

## Checklist tránh mất điểm
- [ ] Mọi bước fit (TF-IDF, scaler, encoder) chỉ trên tập train
- [ ] Spam: nhìn Precision/Recall/F1, không chỉ Accuracy
- [ ] Sales: chia theo thời gian nếu có ngày
- [ ] Có bảng so sánh ít nhất 3 mô hình mỗi project
- [ ] Có phân tích lỗi và nhận xét, không chỉ dán số
- [ ] Notebook chạy lại được từ đầu đến cuối
