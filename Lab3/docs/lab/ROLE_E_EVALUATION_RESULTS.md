# LAB 3 – KẾT QUẢ ĐÁNH GIÁ PHÂN CỤM (ROLE E)

> **Trạng thái:** Đã có kết quả đánh giá thực tế từ pipeline nhóm; phần kiểm tra demo ảnh và nghiệm thu cuối cần được xác nhận riêng.
>
> **Nguồn số liệu:** `Lab3/report/eval_result/model_comparison.csv` và giao diện `demo.html`, theo kết quả chạy ngày 26/11/2026. Số liệu được lấy từ đầu ra người thực hiện cung cấp, không phải kết quả giả lập.

## 1. Mục tiêu

Đánh giá và so sánh ba phương pháp phân cụm khách hàng gồm K-Means, DBSCAN và Hierarchical Clustering trên bộ dữ liệu Mall Customers; diễn giải đặc điểm các nhóm khách hàng; tổng hợp kết quả phục vụ báo cáo và demo. Module E không thay thế thuật toán do các thành viên B/C viết.

## 2. Dữ liệu và quy trình

- Dataset: Mall Customers, **200 khách hàng**.
- Dữ liệu sạch do phần A tạo: `Lab3/data/processed/customers_clean.csv`.
- Các biến phân cụm: `age`, `annual_income`, `spending_score`; `customer_id` chỉ dùng để đối chiếu kết quả, không được dùng để tính khoảng cách.
- Trước khi so sánh, cần xác nhận cả ba mô hình dùng **cùng một ma trận đặc trưng đã chuẩn hóa**, có cùng thứ tự hàng/`customer_id`. Lưu cấu hình chuẩn hóa và siêu tham số thực nghiệm để tái lập.
- Nhãn cụm được xuất từ các thuật toán thật của nhóm. Chỉ số đánh giá lấy từ `model_comparison.csv`.

## 3. Bảng so sánh kết quả thực tế

| Thuật toán | Số cụm | Khách hàng gốc | Khách hàng tính Silhouette | Điểm nhiễu | Coverage | Silhouette Score | Phạm vi tính |
|---|---:|---:|---:|---:|---:|---:|---|
| K-Means | 5 | 200 | 200 | 0 | 100.0% | **0.4166** | Tất cả khách hàng |
| DBSCAN | 2 | 200 | 179 | 21 | 89.5% | **0.2646** | Không tính noise (-1) |
| Hierarchical | 5 | 200 | 200 | 0 | 100.0% | **0.3900** | Tất cả khách hàng |

### Diễn giải chỉ số

**Silhouette Score** đo mức độ một điểm gần với các điểm trong cụm của mình so với các cụm khác. Giá trị cao hơn thường phản ánh sự tách biệt cụm rõ hơn trong cấu hình được khảo sát, nhưng không tự động đồng nghĩa với phân nhóm có ích nhất trong kinh doanh.

**Coverage** thể hiện tỷ lệ mẫu được gán vào các cụm hợp lệ. DBSCAN đánh dấu **21/200 khách hàng (10.5%)** là nhiễu, chỉ còn **179/200 (89.5%)** được tính Silhouette. Do đó, không nên so sánh ba điểm Silhouette như thể chúng được tính trên cùng 200 mẫu mà không nhắc đến sự khác biệt này.

## 4. Nhận xét từng thuật toán

**K-Means:** tạo 5 cụm, phân cụm đủ 200 khách hàng và đạt Silhouette **0.4166**, cao nhất trong ba kết quả hiện có. Đây là phương án ưu tiên nếu tiêu chí chính là độ tách biệt cụm và yêu cầu phân nhóm mọi khách hàng.

**Hierarchical:** tạo 5 cụm, phân cụm đủ 200 khách hàng và đạt Silhouette **0.3900**. Kết quả khá gần với K-Means; biểu đồ dendrogram giúp nhóm giải thích cấu trúc phân cấp. Cần đối chiếu thêm thành phần từng cụm trước khi đưa ra khuyến nghị kinh doanh.

**DBSCAN:** tìm được 2 cụm và đánh dấu 21 khách hàng là nhiễu; Silhouette đạt **0.2646 trên 179 khách hàng không nhiễu**. DBSCAN phù hợp khi muốn nhận diện mẫu không thuộc các vùng mật độ chính, nhưng với cấu hình hiện tại nó chưa đạt độ tách cụm như hai phương pháp còn lại.

## 5. Phân tích khách hàng theo cụm

Đọc các bảng được tạo từ nhãn thật tại:

- `Lab3/report/eval_result/kmeans_cluster_profile.csv`
- `Lab3/report/eval_result/dbscan_cluster_profile.csv`
- `Lab3/report/eval_result/hierarchical_cluster_profile.csv`

Đối với từng cụm, trình bày **số khách hàng**, **tuổi trung bình**, **thu nhập trung bình (nghìn USD/năm)** và **điểm chi tiêu trung bình**. Có thể gợi ý cách gọi các nhóm như “thu nhập cao – chi tiêu cao” hoặc “thu nhập cao – chi tiêu thấp” sau khi kiểm tra giá trị thực tế trong bảng profile. **Không đặt tên cụm chỉ dựa trên số nhãn 0, 1, 2,...**, vì số nhãn không có ý nghĩa thứ bậc và có thể thay đổi giữa các lần chạy.

## 6. Kết luận thực nghiệm

Trong phạm vi **bộ dữ liệu và bộ tham số đã chạy**, **K-Means với 5 cụm là lựa chọn ưu tiên**: Silhouette Score cao nhất (0.4166) và không bỏ sót khách hàng. Hierarchical là phương pháp đối chiếu có kết quả tương đối gần. DBSCAN nhận diện được 21 khách hàng nhiễu, hữu ích nếu mục tiêu bổ sung là phát hiện các trường hợp khác biệt.

Đây **không phải kết luận K-Means luôn tốt hơn**. Nếu nhóm thay đổi cách chuẩn hóa, tham số (K, eps, min_samples, linkage) hoặc đặc trưng, kết quả có thể thay đổi. Nên lưu các tham số đã chạy cùng nguồn dữ liệu để bài lab tái lập được.

## 7. Demo và nghiệm thu

- Chạy pipeline tạo nhãn từ code thật của nhóm: `python -m Lab3.scripts.run_clustering`.
- Chạy đánh giá: `python -m Lab3.main --scaled-features Lab3/data/processed/customers_scaled.csv --require-scaled --require-all`.
- Mở giao diện: `Lab3/report/eval_result/demo.html`.
- Kiểm tra giao diện có: bảng so sánh ba mô hình, profile khách hàng, đồ thị trực quan và phần Image Segmentation của D nếu đã tích hợp.
- Chạy kiểm thử: `python -m pytest Lab3/tests -v`.
- Rà soát `git status --short` và chỉ stage những file đã hoàn thành, đã review; tránh commit nhầm notebook hoặc code chưa kiểm tra của người khác.

## 8. Hạn chế và công việc trước khi merge

1. Xác nhận siêu tham số thực tế của cả ba mô hình từ `role_e_run_metadata.json` hoặc log chạy; đừng tự điền tham số nếu chưa đối chiếu.
2. Đối chiếu đủ các file profile và đồ thị với `demo.html`.
3. Kiểm tra phần **K-Means Image Segmentation** (bài bổ sung) đã có kết quả ảnh thật và hiển thị đúng trong demo; chưa xác nhận chỉ bằng bảng phân cụm khách hàng.
4. Kiểm tra toàn bộ test, PR của B/C/D và khả năng tái lập trên một bản clone sạch trước khi merge bản cuối của E.
