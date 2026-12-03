# DBSCAN – PHÂN CỤM THEO MẬT ĐỘ

## 1. PURPOSE – MỤC ĐÍCH

- **DBSCAN** (*Density-Based Spatial Clustering of Applications with Noise*) là thuật toán **học không giám sát**, phân cụm dựa trên mật độ điểm thay vì yêu cầu chọn trước số cụm K.
- Thuật toán có thể xác định **điểm nhiễu (noise)**: điểm không thuộc cụm đủ mật độ theo bộ tham số đã chọn.
- Trong Lab 3, DBSCAN giúp khám phá nhóm khách hàng tập trung theo hành vi và nhận diện các khách hàng nằm ngoài các vùng mật độ chính.

## 2. INPUT / OUTPUT – ĐẦU VÀO / ĐẦU RA

**Đầu vào:**
- `X`: ma trận đặc trưng số đã chuẩn hóa, cùng dữ liệu dùng để so sánh với K-Means và Hierarchical.
- `eps`: bán kính lân cận.
- `min_samples`: ngưỡng tối thiểu về số điểm trong lân cận để một điểm được xem là **core point**; theo quy ước DBSCAN thông dụng, tính cả chính điểm đó.

**Đầu ra:** nhãn cụm cho mỗi khách hàng. Nhãn **`-1`** biểu thị noise. Dạng đối tượng trả về chi tiết phải được xác nhận trong code `dbscan.py`.

## 3. THÀNH PHẦN QUAN TRỌNG

- **Core point (điểm lõi):** có đủ `min_samples` điểm trong bán kính `eps`.
- **Border point (điểm biên):** không đủ mật độ để là điểm lõi, nhưng nằm trong lân cận của một điểm lõi.
- **Noise point (điểm nhiễu):** không kết nối được với cụm nào theo tham số hiện tại; không nhất thiết là dữ liệu sai.
- **`eps`:** nhỏ quá dễ tạo nhiều noise, lớn quá có thể gộp các cụm.
- **`min_samples`:** càng lớn thì điều kiện để trở thành điểm lõi càng chặt.

## 4. WORKFLOW – LUỒNG HOẠT ĐỘNG

1. Chuẩn hóa đặc trưng để khoảng cách có ý nghĩa.
2. Với mỗi điểm, tìm những điểm nằm trong bán kính `eps`.
3. Xác định các điểm lõi bằng điều kiện `min_samples`.
4. Mở rộng cụm bằng cách kết nối các điểm thuộc vùng mật độ của điểm lõi.
5. Các điểm không thuộc vùng mật độ hợp lệ được gán `-1` (noise).
6. Đánh giá số cụm, tỷ lệ noise và Silhouette trên tập điểm thích hợp.

## 5. MAIN FUNCTIONS – CÁC HÀM TRONG CODE NHÓM

Các chữ ký hàm sau được lấy từ ảnh Terminal của nhóm. Mô tả dưới đây là vai trò suy ra từ tên hàm, chưa thay thế việc đọc toàn bộ nội dung `Lab3/model/algorithms/dbscan.py`.

| Hàm | Vai trò |
|---|---|
| `load_features(path=CLEAN_DATA_PATH, cols=None, scale=True)` | Đọc và chuẩn bị đặc trưng; có tùy chọn chuẩn hóa. |
| `run_dbscan(X, eps, min_samples)` | Chạy phân cụm DBSCAN với bộ tham số chỉ định. |
| `summarize_labels(X, labels)` | Tổng hợp kết quả nhãn, số cụm/điểm nhiễu. |
| `tune_dbscan(X, eps_list, min_samples_list)` | Thử nhiều bộ `eps` và `min_samples`. |
| `select_best_params(results, max_noise_ratio=0.2, min_clusters=2, max_clusters=8)` | Chọn bộ tham số theo các ràng buộc đã đặt. |
| `_finish(fig, save_path)` | Hỗ trợ hoàn tất và lưu hình. |
| `ensure_parent(path)` | Tạo/kiểm tra thư mục cha trước khi lưu. |
| `plot_k_distance(X, k, save_path=None)` | Vẽ khoảng cách k-láng-giềng để tham khảo giá trị `eps`. |
| `plot_dbscan(X, labels, feature_idx=(1, 2), feature_names=None, save_path=None)` | Vẽ các cụm DBSCAN và noise. |
| `save_results(df, labels, params, out_dir=EVAL_RESULT_DIR)` | Xuất kết quả phân cụm và thông tin tham số. |

## 6. ƯU ĐIỂM / HẠN CHẾ

**Ưu điểm:** không cần chọn trước số cụm; phát hiện noise; có thể tìm cụm hình dạng không tròn.

**Hạn chế:** nhạy với `eps`, `min_samples`; khó xử lý dữ liệu có các vùng mật độ khác nhau; việc chuẩn hóa ảnh hưởng mạnh đến khoảng cách.

## 7. EVALUATION – KẾT QUẢ LAB 3

Theo bảng `model_comparison.csv` của nhóm:

- **Tổng số khách hàng:** 200.
- **Số cụm không tính noise:** 2.
- **Noise:** 21 khách hàng (**10.5%**).
- **Coverage:** 179/200 = **89.5%**.
- **Silhouette Score:** **0.2646** trên **179 điểm không nhiễu**.

**Chú ý:** không so Silhouette của DBSCAN với hai thuật toán còn lại mà bỏ qua phạm vi đánh giá khác nhau. Điểm DBSCAN không có nghĩa tất cả 200 khách hàng đều được phân cụm.

## 8. CÂU HỎI VẤN ĐÁP NGẮN

**DBSCAN khác K-Means ở đâu?** DBSCAN dựa vào mật độ và không bắt buộc chọn K, còn K-Means chia theo tâm cụm và phải chọn K.

**`eps` là gì?** Khoảng cách tối đa để một điểm được coi là nằm trong lân cận.

**`min_samples` là gì?** Số điểm tối thiểu trong lân cận để xác định một điểm lõi.

**Nhãn `-1` là gì?** Điểm nhiễu theo cấu hình DBSCAN đang dùng, không mặc định là dữ liệu lỗi.
