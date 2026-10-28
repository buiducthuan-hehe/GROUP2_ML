# Project 2: Dự đoán doanh số sản phẩm — Online Retail

## Nguồn và mục tiêu
File Online Retail.xlsx do người dùng cung cấp, dữ liệu giao dịch thực 01/12/2010–09/12/2011. Nguồn: Chen, D. (2015), Online Retail, UCI, https://doi.org/10.24432/C5BW33. Trang: https://archive.ics.uci.edu/dataset/352/online+retail. Giấy phép CC BY 4.0. Ghi công nguồn khi sử dụng.
Mục tiêu sales = tổng số lượng bán dương của một sản phẩm trong một tuần (thứ Hai–Chủ nhật), cộng tất cả quốc gia. Đây là lượng bán gộp, không phải doanh thu, doanh số ròng hay nhu cầu không bị giới hạn tồn kho. Bài toán hồi quy có mục tiêu đếm nhưng mô hình trả giá trị liên tục. Mục tiêu tồn kho: ước lượng số đơn vị cần cho tuần tới.

## Chạy
Tại thư mục gốc có requirements.txt:
```bash
python -m pip install -r requirements.txt
python -m project2_sales.prepare_retail --input data/raw/online_retail.xlsx
python -m project2_sales.train --data data/raw/sales.csv --target sales --date-col date
python -m project2_sales.predict --input data/raw/scenario.csv --output project2_sales/reports/scenario_predictions.csv
```
CSV đã xử lý, model và kết quả đã có sẵn. File Excel nguồn có trong ZIP để tái lập; không commit dữ liệu thô lên GitHub theo quy định repo.

## Làm sạch và phạm vi
Bỏ hóa đơn C (hủy), Quantity không dương, UnitPrice không dương, ngày thiếu và mã không khớp dạng 5 chữ số kèm hậu tố chữ (loại phí vận chuyển/dịch vụ và mã phi hàng hóa; có thể loại cả mã hàng không chuẩn). Đếm loại tuần tự để không cộng trùng lý do. Bỏ dòng giống hệt nhau theo giả định là ghi lặp; có thể loại giao dịch trùng hợp hợp lệ. Không yêu cầu CustomerID: trường này không dùng nên không bỏ giao dịch chỉ vì thiếu khách hàng.
Chỉ giữ tuần đầy đủ trong phạm vi dữ liệu. Chọn 100 sản phẩm có tổng lượng bán cao nhất trong 8 tuần đầy đủ đầu tiên; không dùng tương lai để chọn sản phẩm. Chỉ đánh giá 100 sản phẩm này; không đại diện toàn bộ danh mục và không hỗ trợ sản phẩm mới. Tuần không có giao dịch bán dương được điền 0, có thể do hết hàng chứ không phải hết nhu cầu. Giữ ngoại lệ lượng bán dương vì có khách sỉ, không có bằng chứng lỗi. EDA và IQR trên train; RMSE nhạy với đơn lớn.

## Đặc trưng và tránh lộ dữ liệu
StockCode phân loại; lag_1/2/4 = lượng bán 1/2/4 tuần trước; rolling_mean_4 và rolling_std_4 = trung bình/độ lệch chuẩn bốn tuần trước, shift(1) trước rolling. Tháng/quý/thứ/cuối tuần từ ngày đầu tuần. Thứ/cuối tuần là hằng số cho dữ liệu tuần, nên không có sức phân biệt. Không có chi quảng cáo, khuyến mãi, tồn kho hay giá kế hoạch; không tự tạo. Không dùng số lượng/giá thực trong tuần cần dự đoán làm đầu vào.
20% tuần cuối là test, 80% trước là train. CV 3 fold mở rộng trên train; mỗi ngày chỉ thuộc một tập. Đánh giá dự báo cuốn chiếu một tuần: sau mỗi tuần, doanh số vừa quan sát có thể làm lag cho tuần kế tiếp; model giữ cố định. Đây không phải dự báo đồng thời toàn bộ 9 tuần test tại một thời điểm. CV cũng dùng cùng giả định cập nhật lịch sử. Không chọn mô hình hoặc chỉnh tham số theo test.
Pipeline chứa đặc trưng ngày, điền thiếu, chuẩn hóa/one-hot và mô hình. Cần tự tính lag hợp lệ từ lịch sử khi gọi predict; CLI không tự đọc lịch sử nguồn. scenario.csv được tạo từ 4 tuần quan sát cuối để minh họa tuần kế tiếp; không dùng kết quả dự đoán như lượng bán thực.

## Mô hình và sản phẩm
Linear, Ridge, Decision Tree, Random Forest, Gradient Boosting; GridSearchCV tham số trong train.py. Baseline trung bình và baseline lấy lượng tuần trước. Chọn theo CV RMSE thấp nhất. Báo cáo RMSE/MAE/R² cả train/test, parameters và CV. Permutation importance trên test chỉ để mô tả, không dùng chọn lại mô hình và không chứng minh nhân quả.
- notebooks/01_eda.ipynb: EDA train.
- notebooks/02_modeling.ipynb: bảng/hình và dự đoán ví dụ đã chạy.
- reports/model_comparison.csv, predictions.csv, feature_importance.csv, data_audit.json, run_manifest.json, summary.md.
- models/sales_model.joblib: mô hình đánh giá fit trên train, chưa refit bằng test để tránh trộn kết quả đánh giá. Chỉ tải joblib tin cậy; phiên bản môi trường trong reports/environment_versions.json.

## Hạn chế và kinh doanh
Khoảng một năm dữ liệu cũ, thiếu tồn kho và marketing, chỉ 100 sản phẩm phổ biến đầu kỳ. Cần kiểm tra sai số theo sản phẩm và nhóm tuần cao điểm trước áp dụng tồn kho. MAE cho biết sai lệch số đơn vị trung bình; RMSE phản ánh rủi ro đơn lớn. Không thể suy ra tác động marketing từ dữ liệu thiếu biến marketing. Dự đoán âm nếu có cần chính sách chặn về 0 khi vận hành và đánh giá lại cùng chính sách; kết quả hiện báo giá trị thô. Chưa có khoảng dự đoán/safety stock, ARIMA/Prophet là mở rộng tùy chọn.

## Kết quả thực nghiệm
Xem reports/summary.md và KET_QUA_PROJECT2.md ở gốc. Các kết quả hiện tại phải được sinh từ data/raw/sales.csv; demo cũ đã loại khỏi bản này.

|model|cv_rmse|train_rmse|test_rmse|test_mae|test_r2|
|---|---|---|---|---|---|
|ridge|243.5265|236.2551|335.9402|159.5766|0.3955|
|linear|250.5179|232.0360|369.4718|174.5965|0.2688|
|gradient_boosting|252.1009|218.3011|341.0185|168.8444|0.3771|
|random_forest|254.3280|205.7852|351.6328|168.5632|0.3377|
|decision_tree|263.3028|241.3949|377.8072|179.1529|0.2354|
|baseline|296.5063|297.1157|442.9424|222.2269|-0.0510|
|lag_1_baseline|320.5831|324.5232|398.3504|198.0033|0.1500|

![Thực tế so với dự đoán](reports/pred_vs_actual.png)
![Phần dư](reports/residuals.png)
![Importance](reports/feature_importance.png)

## Checklist
- [x] Chọn dữ liệu, ghi nguồn và đặc trưng thực sự có.
- [x] EDA: phân phối, tương quan, outlier trên train.
- [x] Làm sạch và ghi lý do trong README/audit.
- [x] Feature engineering từ lịch sử tuần và ngày.
- [x] Chia train/test theo tuần.
- [x] Huấn luyện đủ 5 mô hình và 2 baseline.
- [x] RMSE/MAE/R², biểu đồ dự đoán/phần dư, so train/test.
- [x] Tinh chỉnh bằng CV trong train.
- [x] Permutation importance và nhận xét kinh doanh.
- [x] Lưu mô hình, thử predict.py với tuần kế tiếp.
- [ ] ARIMA/Prophet: mở rộng tùy chọn, chưa thực hiện.
