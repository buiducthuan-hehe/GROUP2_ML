# Kết quả thực nghiệm Online Retail

Nguồn: Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33. CC BY 4.0. File Excel do người dùng cung cấp; hash và thống kê ở data_audit.json.

## Dữ liệu và chia tập
541.909 giao dịch gốc, 8 cột. Sau lọc điều kiện, trùng và tuần chưa đầy đủ còn 495,525 dòng giao dịch trước chọn danh mục. Chọn 100 mã hàng theo tổng lượng bán trong 8 tuần đầu (06/12/2010–30/01/2011). Mô hình dùng 4.400 sản phẩm-tuần từ 31/01/2011 đến tuần bắt đầu 28/11/2011.
Train: 3.500 dòng / 35 tuần, 31/01–26/09/2011 (ngày đầu tuần). Test: 900 dòng / 9 tuần, 03/10–28/11/2011. Chọn mô hình bằng CV 3 fold theo thời gian trên train. Các đặc trưng lag được cập nhật từ lượng bán đã quan sát mỗi tuần; không phải dự báo cả giai đoạn test từ cùng một mốc.

## Bảng so sánh
Đơn vị RMSE/MAE: số đơn vị sản phẩm/tuần; R² không có đơn vị. Mọi mô hình dùng cùng test. Các cột train giúp kiểm tra overfit; CV RMSE là tiêu chí chọn.

|model|cv_rmse|train_rmse|test_rmse|test_mae|test_r2|
|---|---|---|---|---|---|
|ridge|243.5265|236.2551|335.9402|159.5766|0.3955|
|linear|250.5179|232.0360|369.4718|174.5965|0.2688|
|gradient_boosting|252.1009|218.3011|341.0185|168.8444|0.3771|
|random_forest|254.3280|205.7852|351.6328|168.5632|0.3377|
|decision_tree|263.3028|241.3949|377.8072|179.1529|0.2354|
|baseline|296.5063|297.1157|442.9424|222.2269|-0.0510|
|lag_1_baseline|320.5831|324.5232|398.3504|198.0033|0.1500|


## Nhận xét
Ridge alpha=10 tốt nhất theo CV RMSE=243.5265. Test RMSE=335.9402, MAE=159.5766, R²=0.3955. Test RMSE cao hơn train (236.2551), cho thấy khả năng dự báo suy giảm ở giai đoạn sau; không nên mô tả độ chính xác cao. So baseline lượng bán tuần trước, RMSE giảm 15.7%; so baseline trung bình giảm 24.2%.
Random Forest có RMSE train thấp hơn Ridge nhưng test cao hơn; mô hình phức tạp chưa cải thiện tổng quát hóa ở bộ dữ liệu này.
Permutation importance cao nhất: trung bình 4 tuần trước, mã hàng, lượng bán tuần trước. Lịch sử nhu cầu hữu ích hơn các đặc trưng lịch trong lần chạy này. Biến lịch sử có tương quan, nên importance từng biến không tách được tác động độc lập. rolling_std_4 có importance âm: xáo trộn biến này còn làm RMSE tốt hơn trong mẫu test; chưa đủ căn cứ loại biến sau khi đã xem test mà không có tập kiểm tra mới.

## Ứng dụng và giới hạn
Dùng dự báo số lượng để hỗ trợ kế hoạch nhập hàng tuần, ưu tiên rà soát hàng có lượng bán lớn. MAE khoảng 160 đơn vị/sản phẩm-tuần cho thấy vẫn cần xét từng mã hàng và mức dịch vụ; dự đoán điểm không phải mức tồn kho an toàn.
Chỉ 100 sản phẩm phổ biến đầu kỳ, một doanh nghiệp và khoảng một năm lịch sử cũ. Không có tồn kho, ngân sách quảng cáo hay nhãn khuyến mãi; không kết luận tác động marketing. Lượng bán bằng 0 có thể do hết hàng. Không bao gồm hàng trả lại trong mục tiêu. Outlier dương giữ lại vì có khách sỉ; RMSE có thể chịu ảnh hưởng đơn lớn. Dữ liệu không phản ánh nhu cầu tiềm ẩn khi bị thiếu hàng.
Model lưu fit trên 35 tuần train để giữ nguyên đánh giá. scenario_predictions.csv là ví dụ cho tuần 05–11/12/2011 từ lịch sử tới hết 04/12, không có ground truth đầy đủ nên không chấm điểm; không phải dự báo thị trường năm 2026.

![Thực tế và dự đoán](pred_vs_actual.png)
![Phần dư](residuals.png)
![Permutation importance](feature_importance.png)

Biểu đồ thực tế/dự đoán cho thấy các đợt bán tăng mạnh (thực tế trên 3.000 đơn vị) thường bị dự đoán thấp; cần rà soát riêng đơn khách sỉ và cao điểm khi lập tồn kho.
