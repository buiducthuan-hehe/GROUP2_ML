# LAB 3 – BÁO CÁO TỔNG HỢP (TẠO TỪ KẾT QUẢ THỰC TẾ)

## 1. Bài toán

- Customer Segmentation: phân cụm khách hàng dựa trên tuổi, thu nhập và điểm chi tiêu.
- Image Segmentation: phân đoạn màu ảnh bằng K-Means (phần bổ sung).

## 2. Dữ liệu – Role A

- Số khách hàng trong tập sạch: **200**.
- Các đặc trưng phân cụm: `age`, `annual_income`, `spending_score`.
- `customer_id` chỉ để đối chiếu, không dùng để tính khoảng cách.
- Phương pháp kiểm tra thiếu/trùng/outliers: xem `Lab3/docs/design/DATA_PREPROCESSING.md`.

## 3. Phương pháp – Role B/C

- Không gian dùng để đánh giá: Ma trận đặc trưng do B/C cung cấp (đúng cùng không gian huấn luyện nếu được xác nhận).
- **Cần bổ sung sau khi xác nhận code B/C:** K của K-Means, `eps/min_samples` của DBSCAN, `linkage/n_clusters` của Hierarchical; thuật toán chuẩn hóa chính xác.
- Nhãn cụm được tải từ CSV do B/C xuất, không tạo lại hay dự đoán giả.

## 4. Bảng đánh giá – Role E

| model | n_clusters | n_samples | evaluated_samples | noise_count | coverage_pct | silhouette | score_scope |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kmeans | 5 | 200 | 200 | 0 | 100.0 | 0.4166 | all customers |
| dbscan | 2 | 200 | 179 | 21 | 89.5 | 0.2646 | exclude noise (-1) |
| hierarchical | 5 | 200 | 200 | 0 | 100.0 | 0.39 | all customers |

**Lưu ý:** Silhouette chỉ có nghĩa nếu có ít nhất 2 cụm và số cụm nhỏ hơn số mẫu. DBSCAN loại nhiễu (-1) khỏi Silhouette; vì vậy phải xem thêm số nhiễu và tỷ lệ bao phủ.

## 5. Đặc điểm các nhóm khách hàng

### kmeans

| cluster | customer_count | age_mean | income_mean | spending_mean | description |
| --- | --- | --- | --- | --- | --- |
| 0 | 20 | 46.25 | 26.75 | 18.35 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |
| 1 | 54 | 25.19 | 41.09 | 62.24 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB trên trung vị mẫu; tuổi TB không trên trung vị mẫu |
| 2 | 40 | 32.88 | 86.1 | 81.53 | Thu nhập TB trên trung vị mẫu; chi tiêu TB trên trung vị mẫu; tuổi TB không trên trung vị mẫu |
| 3 | 39 | 39.87 | 86.1 | 19.36 | Thu nhập TB trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |
| 4 | 47 | 55.64 | 54.38 | 48.85 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |

### dbscan

| cluster | customer_count | age_mean | income_mean | spending_mean | description |
| --- | --- | --- | --- | --- | --- |
| 0 | 143 | 41.0 | 52.3 | 44.72 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |
| 1 | 36 | 32.72 | 83.11 | 82.42 | Thu nhập TB trên trung vị mẫu; chi tiêu TB trên trung vị mẫu; tuổi TB không trên trung vị mẫu |

### hierarchical

| cluster | customer_count | age_mean | income_mean | spending_mean | description |
| --- | --- | --- | --- | --- | --- |
| 0 | 66 | 26.56 | 47.36 | 56.79 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB trên trung vị mẫu; tuổi TB không trên trung vị mẫu |
| 1 | 45 | 56.4 | 55.29 | 48.36 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |
| 2 | 39 | 32.69 | 86.54 | 82.13 | Thu nhập TB trên trung vị mẫu; chi tiêu TB trên trung vị mẫu; tuổi TB không trên trung vị mẫu |
| 3 | 28 | 43.89 | 91.29 | 16.68 | Thu nhập TB trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |
| 4 | 22 | 44.32 | 25.77 | 20.27 | Thu nhập TB không trên trung vị mẫu; chi tiêu TB không trên trung vị mẫu; tuổi TB trên trung vị mẫu |

## 6. Phân đoạn ảnh – Role D

Các ảnh đã được cung cấp trong `Lab3/images/output/`:

- `segmented_k2.png`
- `segmented_k3.png`
- `segmented_k5.png`

Cần bổ sung nguồn ảnh, K và kích thước resize theo thông tin người D cung cấp.

## 7. Giới hạn và kết luận

- Dataset nhỏ; không suy rộng kết quả thành kết luận kinh doanh chắc chắn.
- Không chọn mô hình tối ưu chỉ từ Silhouette, nhất là khi tỷ lệ nhiễu khác nhau.
- **Cần bổ sung kết luận cuối sau khi đối chiếu tham số và code thực tế B/C/D.**
