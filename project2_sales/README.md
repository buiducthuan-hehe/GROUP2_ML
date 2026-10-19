# Project 2: Dự đoán doanh số sản phẩm

**Bài toán:** dự đoán doanh số (biến số liên tục) để tối ưu tồn kho và marketing (hồi quy).
**Thước đo chính:** RMSE, MAE, R².

## Quy trình

```
Dữ liệu -> làm sạch -> feature engineering -> chia (theo thời gian nếu có ngày)
        -> [tiền xử lý -> mô hình] (Pipeline) -> đánh giá -> tinh chỉnh -> diễn giải -> lưu mô hình
```

## Tiến độ

- [ ] Chọn dữ liệu, liệt kê đặc trưng thực sự có (xem `../data/README.md`)
- [ ] EDA (`notebooks/01_eda.ipynb`): phân phối mục tiêu, tương quan, outlier
- [ ] Làm sạch: giá trị thiếu, outlier (ghi lý do)
- [ ] Feature engineering: đặc trưng từ ngày, độ phổ biến, marketing...
- [ ] Chia train/test (theo thời gian nếu có ngày)
- [ ] Huấn luyện: Linear, Ridge, Decision Tree, Random Forest, Gradient Boosting
- [ ] Đánh giá: RMSE/MAE/R², dự đoán so với thực tế, phần dư, so train với test
- [ ] Tinh chỉnh mô hình tốt nhất
- [ ] Feature importance và nhận xét về kinh doanh
- [ ] Lưu mô hình và thử `predict.py` với kịch bản mới
- [ ] Mở rộng (tùy chọn): ARIMA/Prophet nếu là chuỗi thời gian

## Chạy

```bash
python -m project2_sales.train --data data/raw/sales.csv --target sales --date-col date
```

## Kết quả

_(dán bảng `reports/model_comparison.csv` và các biểu đồ vào đây)_

## Nhận xét

_(mô hình tốt nhất, yếu tố ảnh hưởng nhiều nhất, hạn chế)_
