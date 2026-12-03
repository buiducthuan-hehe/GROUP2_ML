# Lab3 – Đánh giá phân cụm khách hàng

- Dữ liệu: 200 khách hàng (từ Role A).
- Đặc trưng: age, annual_income, spending_score.
- Không gian đánh giá: Ma trận đặc trưng do B/C cung cấp (đúng cùng không gian huấn luyện nếu được xác nhận).
- Nhãn cụm được nhập từ B/C; Role E **không huấn luyện lại mô hình**.

## So sánh thuật toán

| model | n_clusters | n_samples | evaluated_samples | noise_count | coverage_pct | silhouette | score_scope |
|---|---|---|---|---|---|---|---|
| kmeans | 5 | 200 | 200 | 0 | 100.0 | 0.4166 | all customers |
| dbscan | 2 | 200 | 179 | 21 | 89.5 | 0.2646 | exclude noise (-1) |
| hierarchical | 5 | 200 | 200 | 0 | 100.0 | 0.39 | all customers |

## Cách đọc kết quả

- Silhouette gần 1 thường biểu thị cụm rõ; gần 0 là giao thoa; âm là phân nhóm có thể chưa phù hợp.
- DBSCAN: silhouette (nếu có) chỉ tính các điểm không phải noise; phải xem đồng thời coverage_pct và noise_count.
- Trường hợp ít hơn 2 cụm hoặc số cụm bằng số điểm được đánh giá: Silhouette = N/A.
- Chỉ số này không đủ để tự kết luận mô hình tốt nhất; cần xem phân bố cụm và ý nghĩa kinh doanh.
- ID cụm chỉ là ký hiệu, không có thứ tự tốt/xấu.
- File nhãn phải tương ứng đúng customer_id; các mô hình cần được train trên cùng feature space.

## Đặc điểm các nhóm khách hàng

### kmeans

| cluster | customer_count | age_mean | income_mean | spending_mean | description |
|---|---|---|---|---|---|
| 0 | 20 | 46.25 | 26.75 | 18.35 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |
| 1 | 54 | 25.19 | 41.09 | 62.24 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB trên trung vị mẫu; tuổi TB không trên trung vị mẫu |
| 2 | 40 | 32.88 | 86.1 | 81.53 | Thu nhập TB trên trung vị mẫu; chi tiêu TB trên trung vị mẫu; tuổi TB không trên trung vị mẫu |
| 3 | 39 | 39.87 | 86.1 | 19.36 | Thu nhập TB trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |
| 4 | 47 | 55.64 | 54.38 | 48.85 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |

### dbscan

| cluster | customer_count | age_mean | income_mean | spending_mean | description |
|---|---|---|---|---|---|
| 0 | 143 | 41.0 | 52.3 | 44.72 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |
| 1 | 36 | 32.72 | 83.11 | 82.42 | Thu nhập TB trên trung vị mẫu; chi tiêu TB trên trung vị mẫu; tuổi TB không trên trung vị mẫu |

### hierarchical

| cluster | customer_count | age_mean | income_mean | spending_mean | description |
|---|---|---|---|---|---|
| 0 | 66 | 26.56 | 47.36 | 56.79 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB trên trung vị mẫu; tuổi TB không trên trung vị mẫu |
| 1 | 45 | 56.4 | 55.29 | 48.36 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |
| 2 | 39 | 32.69 | 86.54 | 82.13 | Thu nhập TB trên trung vị mẫu; chi tiêu TB trên trung vị mẫu; tuổi TB không trên trung vị mẫu |
| 3 | 28 | 43.89 | 91.29 | 16.68 | Thu nhập TB trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |
| 4 | 22 | 44.32 | 25.77 | 20.27 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |

## Phạm vi

Bảng này chỉ sử dụng dữ liệu và nhãn thực tế đã cung cấp. Phần phân đoạn ảnh do Role D phụ trách được trình bày riêng trong demo.
