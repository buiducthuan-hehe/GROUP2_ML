# K-MEANS – PHÂN CỤM KHÁCH HÀNG

## 1. PURPOSE – MỤC ĐÍCH

- **K-Means** là thuật toán **học không giám sát (Unsupervised Learning)**, dùng để chia dữ liệu thành **K cụm** dựa trên độ tương đồng giữa các điểm.
- Trong Lab 3, K-Means nhóm khách hàng có độ tuổi, thu nhập và điểm chi tiêu tương đồng để hỗ trợ phân tích hành vi mua sắm.
- Mỗi cụm được đại diện bởi một **centroid** (tâm cụm), là trung bình các điểm thuộc cụm.

## 2. INPUT / OUTPUT – ĐẦU VÀO / ĐẦU RA

**Đầu vào:**
- `X` hoặc `features`: ma trận đặc trưng số đã chuẩn hóa; mỗi hàng là một khách hàng, mỗi cột là một đặc trưng.
- Ba đặc trưng được sử dụng trong pipeline Lab 3: `age`, `annual_income`, `spending_score`.
- `k`: số cụm cần tạo, ví dụ `k = 5` trong lần thực nghiệm đã báo cáo.

**Đầu ra:** nhãn cụm cho từng khách hàng (như 0, 1, 2, ...), các tâm cụm và/hoặc thông tin đánh giá tùy cách hàm được triển khai. Cần xem trực tiếp nội dung `kmeans.py` để xác nhận **kiểu trả về chính xác** của từng hàm.

**Lưu ý:** `customer_id` chỉ là khóa định danh để nối kết quả; không đưa vào phép tính khoảng cách.

## 3. PARAMETERS – THAM SỐ

- **`k`**: số cụm yêu cầu. K nhỏ có thể gộp các nhóm khác nhau; K lớn có thể chia quá nhỏ.
- **Khởi tạo centroid**: chọn tâm cụm ban đầu; có thể ảnh hưởng kết quả cuối.
- **Số lần lặp tối đa / ngưỡng dừng**: giúp thuật toán biết khi nào kết thúc, nếu có được khai báo trong code.
- **Random seed**: giúp tái lập kết quả, nếu code có sử dụng khởi tạo ngẫu nhiên.

## 4. WORKFLOW – LUỒNG HOẠT ĐỘNG

1. Chuẩn bị ma trận đặc trưng và **chuẩn hóa** để các cột không lấn át nhau vì khác đơn vị.
2. Chọn K tâm cụm ban đầu.
3. Gán mỗi khách hàng vào tâm cụm gần nhất, thường theo **khoảng cách Euclid**.
4. Tính lại mỗi tâm cụm bằng trung bình các điểm trong cụm.
5. Lặp lại bước gán và cập nhật cho đến khi hội tụ hoặc đạt điều kiện dừng.
6. Xuất nhãn để đánh giá và vẽ biểu đồ.

## 5. MAIN FUNCTIONS – CÁC HÀM TRONG CODE NHÓM

Các tên hàm dưới đây được đối chiếu từ **ảnh Terminal liệt kê chữ ký hàm** của nhóm. Chức năng là diễn giải theo tên và vai trò; các chi tiết nội bộ phải kiểm tra thêm trong `Lab3/model/algorithms/kmeans.py`.

| Hàm | Vai trò |
|---|---|
| `prepare_kmeans_data()` | Chuẩn bị dữ liệu đầu vào cho K-Means. |
| `fit_kmeans(features, k)` | Thực hiện phân cụm với số cụm K đã chọn. |
| `evaluate_k_values(features)` | Thử nhiều giá trị K để hỗ trợ chọn số cụm. |
| `plot_scores(scores, chosen_k)` | Trực quan kết quả đánh giá K và đánh dấu K được chọn. |
| `run_analysis()` | Điều phối quy trình K-Means của thành viên phụ trách. |

## 6. ƯU ĐIỂM / HẠN CHẾ

**Ưu điểm:** dễ hiểu, tính toán tương đối nhanh, nhãn cụm và tâm cụm dễ diễn giải.

**Hạn chế:** phải chọn K; nhạy với khởi tạo và outliers; thường phù hợp với nhóm có dạng tương đối gọn/quanh tâm cụm.

## 7. EVALUATION – KẾT QUẢ LAB 3

Theo bảng `model_comparison.csv` mà nhóm đã chạy:

- **Số khách hàng:** 200.
- **Số cụm:** 5.
- **Silhouette Score:** **0.4166** (trên 200/200 khách hàng).
- **Noise:** 0 (K-Means thông thường gán mọi điểm vào một cụm).

Đây là điểm Silhouette **cao nhất trong ba cấu hình nhóm đã thử**, không có nghĩa K-Means luôn tốt nhất trên mọi bộ dữ liệu.

## 8. CÂU HỎI VẤN ĐÁP NGẮN

**K-Means là học gì?** Học không giám sát vì đầu vào không có nhãn nhóm đúng.

**Centroid là gì?** Tâm cụm, được tính bằng giá trị trung bình các điểm trong cụm.

**Tại sao phải chuẩn hóa?** Vì khoảng cách bị chi phối bởi đặc trưng có thang đo lớn nếu không chuẩn hóa.

**Tại sao thử nhiều K?** Để tìm số cụm cân bằng giữa khả năng gom nhóm, tách nhóm và ý nghĩa thực tế.
