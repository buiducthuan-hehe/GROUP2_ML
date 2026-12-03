# HIERARCHICAL CLUSTERING – PHÂN CỤM PHÂN CẤP

## 1. PURPOSE – MỤC ĐÍCH

- **Hierarchical Clustering** là thuật toán **học không giám sát**, xây dựng cấu trúc phân cấp giữa các điểm hoặc nhóm dữ liệu.
- Trong cách **Agglomerative** phổ biến, mỗi điểm bắt đầu là một cụm rồi các cụm gần nhau được gộp dần.
- **Dendrogram** (sơ đồ cây) giúp quan sát quá trình gộp và lựa chọn số cụm hợp lý.
- Trong Lab 3, thuật toán được dùng để phân nhóm khách hàng và đối chiếu với K-Means, DBSCAN.

## 2. INPUT / OUTPUT – ĐẦU VÀO / ĐẦU RA

**Đầu vào:**
- `X`: ma trận đặc trưng số đã chuẩn hóa.
- `n_clusters`: số cụm mong muốn tại thời điểm cắt cấu trúc phân cấp.
- `linkage`: cách tính khoảng cách giữa hai cụm, ví dụ `ward`, `complete`, `average`, `single`.

**Đầu ra:** nhãn cụm cho mỗi khách hàng, cùng biểu đồ/các kết quả phân tích nếu gọi các hàm hỗ trợ. Kiểu trả về cụ thể phụ thuộc vào code hiện có.

## 3. LINKAGE – PHƯƠNG PHÁP GỘP CỤM

- **Single:** lấy khoảng cách nhỏ nhất giữa hai điểm của hai cụm; dễ tạo chuỗi dài.
- **Complete:** lấy khoảng cách lớn nhất; thường khuyến khích cụm gọn hơn.
- **Average:** dùng khoảng cách trung bình giữa các cặp điểm của hai cụm.
- **Ward:** chọn cách gộp làm tăng tổng bình phương sai lệch trong cụm ít nhất (trong ngữ cảnh khoảng cách Euclid).

## 4. WORKFLOW – LUỒNG HOẠT ĐỘNG

1. Chuẩn hóa các đặc trưng số.
2. Ban đầu, coi mỗi khách hàng là một cụm riêng.
3. Tính khoảng cách giữa các cụm theo `linkage` đã chọn.
4. Gộp hai cụm gần nhất theo quy tắc đó.
5. Lặp đến khi có cấu trúc phân cấp; cắt cây để lấy `n_clusters` cụm.
6. Trực quan bằng dendrogram, biểu đồ phân cụm, sau đó đánh giá bằng Silhouette.

## 5. MAIN FUNCTIONS – CÁC HÀM TRONG CODE NHÓM

Các chữ ký hàm dưới đây được xác nhận từ ảnh Terminal; mô tả là mục đích theo tên hàm, chưa phải phân tích từng dòng của `Lab3/model/algorithms/hierarchical.py`.

| Hàm | Vai trò |
|---|---|
| `run_hierarchical(X, n_clusters, linkage="ward")` | Chạy phân cụm phân cấp theo số cụm và linkage. |
| `compare_linkages(X, n_clusters, linkages=("ward", "complete", "average", "single"))` | So sánh các cách gộp cụm. |
| `silhouette_by_k(X, k_range=range(2, 11), linkage="ward")` | Thử nhiều số cụm và tính Silhouette tương ứng. |
| `suggest_n_clusters(X, method="ward", max_clusters=10)` | Gợi ý số cụm để xem xét. |
| `plot_dendrogram(X, method="ward", save_path=None, truncate=True, p=30)` | Vẽ sơ đồ cây; có tùy chọn rút gọn hiển thị. |
| `plot_hierarchical(X, labels, feature_idx=(1, 2), feature_names=None, save_path=None)` | Vẽ các điểm theo nhãn cụm. |
| `save_results(df, labels, params, out_dir=EVAL_RESULT_DIR)` | Lưu nhãn và tham số/kết quả theo cấu trúc báo cáo. |

## 6. ƯU ĐIỂM / HẠN CHẾ

**Ưu điểm:** trực quan cấu trúc bằng dendrogram; dễ so sánh các phương pháp linkage; không cần đặt tâm cụm ban đầu giống K-Means.

**Hạn chế:** chi phí tính toán và bộ nhớ có thể lớn trên tập dữ liệu lớn; lựa chọn linkage và số cụm ảnh hưởng kết quả; bước gộp đã thực hiện thường không được hoàn tác trong Agglomerative.

## 7. EVALUATION – KẾT QUẢ LAB 3

Theo `model_comparison.csv` do nhóm chạy:

- **Số khách hàng:** 200.
- **Số cụm:** 5.
- **Silhouette Score:** **0.3900**, tính trên cả 200 khách hàng.
- **Noise:** 0.

Hierarchical cho điểm Silhouette **thấp hơn K-Means 0.0266** trong lần thử hiện tại, nhưng biểu đồ dendrogram có giá trị để giải thích cấu trúc phân cấp giữa các khách hàng.

## 8. CÂU HỎI VẤN ĐÁP NGẮN

**Hierarchical là gì?** Thuật toán tạo cấu trúc phân cấp giữa các nhóm dữ liệu.

**Dendrogram là gì?** Biểu đồ cây thể hiện thứ tự và khoảng cách khi các cụm được gộp lại.

**Linkage là gì?** Quy tắc tính độ gần nhau giữa hai cụm để quyết định gộp.

**Khác K-Means thế nào?** K-Means lặp gán điểm vào tâm và cập nhật tâm; Hierarchical gộp dần các cụm để tạo cây phân cấp.
