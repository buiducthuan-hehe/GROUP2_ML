# LAB 3 – UNSUPERVISED LEARNING
## Customer Segmentation & K-Means Image Segmentation

> Mẫu báo cáo dùng để tổng hợp vào `Lab3/docs/lab/LAB3_REPORT.md`.
> Những mục `[ĐIỀN KẾT QUẢ THẬT]` chưa thể xác nhận khi chưa nhận dữ liệu đầu ra của B/C/D.

## 1. Mục tiêu

- Chia khách hàng bán lẻ thành các nhóm có đặc điểm tương đồng.
- Thử nghiệm K-Means, DBSCAN, Hierarchical Clustering để so sánh kết quả.
- Phân đoạn ảnh thành K cụm màu bằng K-Means trong bài thực hành bổ sung.

## 2. Dữ liệu và EDA – Thành viên A

Nguồn: Mall Customers, 200 khách hàng, 5 cột: CustomerID, Gender, Age,
Annual Income (k$), Spending Score (1–100).

Kết quả ghi nhận từ pipeline A:

- Missing values: 0; duplicate rows: 0; duplicate CustomerID: 0.
- Độ tuổi: 18–70; thu nhập: 15–137 nghìn USD/năm; chi tiêu: 1–99 điểm.
- Outliers theo IQR: tuổi 0, thu nhập 2, điểm chi tiêu 0.
- Giữ lại 2 điểm thu nhập cao, chưa đủ căn cứ coi là lỗi dữ liệu.
- Tương quan Pearson: tuổi–chi tiêu -0.3272; thu nhập–chi tiêu 0.0099;
  tuổi–thu nhập -0.0124. Tương quan không có nghĩa là quan hệ nhân quả.
- Dữ liệu sau làm sạch: 200 dòng, 5 cột, 0 dòng loại.
- Unit tests dữ liệu: 6/6 passed tại thời điểm kiểm tra phần A.

## 3. Phương pháp – Thành viên B/C

Ba đặc trưng dùng để phân cụm: age, annual_income, spending_score.

- Chuẩn hóa: `[ĐIỀN KỸ THUẬT VÀ THÔNG SỐ DO B/C DÙNG]`.
- K-Means: `[ĐIỀN K, CÁCH CHỌN K, RANDOM_STATE, THƯ VIỆN/HÀM]`.
- DBSCAN: `[ĐIỀN eps, min_samples VÀ KHOẢNG CÁCH]`.
- Hierarchical: `[ĐIỀN linkage, metric, n_clusters]`.
- Bảo đảm cùng dữ liệu sạch, đặc trưng và thang đo khi đối chiếu kết quả.

## 4. Đánh giá – Thành viên E

Chạy `python -m Lab3.main` sau khi có các file nhãn cụm thật.
Kết quả xuất tự động tại `Lab3/report/eval_result/FINAL_REPORT.md`.

Chèn bảng từ `model_comparison.csv` vào đây: **[ĐIỀN KẾT QUẢ THẬT]**.
Chèn các hình `<model>_scatter.png`, `silhouette_comparison.png`.

Cách giải thích:

- Silhouette gần 1: cụm có độ gắn kết/tách biệt tốt hơn trong không gian đang đánh giá.
- Silhouette gần 0: các cụm giao thoa; âm: nhiều điểm có thể gần cụm khác hơn.
- Không tính Silhouette nếu dưới 2 cụm hoặc số cụm không nhỏ hơn số mẫu chấm điểm.
- DBSCAN: nhãn -1 là nhiễu; Silhouette chỉ tính trên điểm không nhiễu, cần
  xét kèm tỷ lệ bao phủ và số khách hàng bị loại khỏi việc đánh giá.
- Kết quả nên được chọn theo cả chỉ số và mức độ diễn giải được trong thực tế,
  không tự tuyên bố thuật toán tốt nhất chỉ dựa vào một điểm số.

## 5. Phân tích nhóm khách hàng – Thành viên E

Sử dụng file `<model>_cluster_profile.csv` để đánh giá từng nhóm theo:

- Quy mô: customer_count.
- Tuổi trung bình: age_mean.
- Thu nhập trung bình: income_mean (nghìn USD/năm).
- Điểm chi tiêu trung bình: spending_mean.

Mô tả nhóm bằng các giá trị tính được, không đặt tên chủ quan dựa vào ID cụm.
**[ĐIỀN BẢNG THỰC TẾ VÀ NHẬN XÉT]**.

## 6. Phân đoạn ảnh – Thành viên D

- Ảnh đầu vào: `[ĐIỀN TÊN/NGUỒN ẢNH]`.
- Không gian màu: `[RGB/HSV/LAB]`; kích thước sau resize: `[ĐIỀN]`.
- Các K thử nghiệm: `[ĐIỀN]`.
- Hiển thị ảnh gốc và các ảnh sau phân đoạn; nhận xét K ảnh hưởng số màu/tính chi tiết.
- Các ảnh kết quả lưu tại `Lab3/images/output/` để trang demo E tự hiển thị.

## 7. Tích hợp, demo và kiểm thử

- Chạy các bước A → B/C → E; chạy D như module độc lập để lấy ảnh.
- Demo tổng hợp: `Lab3/report/eval_result/demo.html`.
- Role E unit/integration tests: `[ĐIỀN SAU KHI CHẠY TRÊN REPO]`.
- Tests toàn Lab3: `[ĐIỀN SAU KHI CHẠY]`.
- GitHub PR/commit: `[ĐIỀN SAU KHI PUSH]`.

## 8. Hạn chế

- Mall Customers có 200 khách hàng; không đại diện mặc nhiên cho khách hàng thực tế.
- Kết quả phân cụm phụ thuộc đặc trưng, phương pháp chuẩn hóa và tham số.
- Chỉ số nội bộ không chứng minh hiệu quả kinh doanh hay tính nhân quả.
- Image Segmentation theo màu không đồng nghĩa nhận dạng ngữ nghĩa đối tượng.

## 9. Kết luận

`[VIẾT DỰA TRÊN CÁC KẾT QUẢ THỰC TẾ ĐÃ XÁC NHẬN]`.
