# LAB 3 – UNSUPERVISED LEARNING

## Customer Segmentation & K-Means Image Segmentation

> **Trạng thái:** Báo cáo tổng hợp – đã xác nhận phần A và bộ kiểm thử độc lập của E. Kết quả huấn luyện B/C và ảnh phân đoạn D đang chờ xác nhận. Không dùng các ô còn trống để kết luận mô hình tốt nhất.

## 1. Giới thiệu và mục tiêu

Lab 3 gồm hai phần trong cùng một project:

- **Customer Segmentation (bài chính):** chia khách hàng của cửa hàng bán lẻ thành các cụm dựa trên điểm tương đồng của những đặc trưng đầu vào. Nhóm lựa chọn K-Means làm mô hình trọng tâm, đồng thời thử DBSCAN và Hierarchical Clustering để so sánh.
- **K-Means Image Segmentation (bài bổ sung):** biểu diễn mỗi pixel như vector màu, phân cụm thành K nhóm và thay thế từng pixel bằng màu đại diện của cụm, sau đó so sánh với ảnh gốc.

Các mục tiêu kiểm chứng gồm: xây dựng quy trình có thể chạy lại; kiểm tra và chuẩn bị dữ liệu; chuẩn hóa thống nhất các đặc trưng; huấn luyện mô hình; đánh giá chất lượng phân cụm; trực quan hóa kết quả; diễn giải đặc điểm nhóm khách hàng; demo hai module.

## 2. Dữ liệu và tiền xử lý (Thành viên A)

**Dataset:** Mall Customers, file `Lab3/data/raw_data/Mall_Customers.csv`, 200 dòng, 5 cột.

| Cột gốc | Ý nghĩa | Vai trò |
|---|---|---|
| `CustomerID` | Mã khách hàng | Chỉ để định danh, không đưa vào phép tính khoảng cách |
| `Gender` | Giới tính | Giữ để mô tả/kiểm tra phân bố, không nằm trong bộ 3 đặc trưng ban đầu |
| `Age` | Tuổi | Đặc trưng số |
| `Annual Income (k$)` | Thu nhập năm, nghìn USD | Đặc trưng số |
| `Spending Score (1-100)` | Điểm chi tiêu | Đặc trưng số |

**Kết quả EDA được xác nhận từ Terminal của Role A:**

- 200 khách hàng, trong đó 112 nữ và 88 nam.
- Missing values: **0**; duplicate rows: **0**; duplicate `CustomerID`: **0**.
- Tuổi: min **18**, max **70**, mean **38.85**.
- Thu nhập năm (k$): min **15**, max **137**, mean **60.56**.
- Spending Score: min **1**, max **99**, mean **50.20**.
- Kiểm tra outlier bằng IQR: **0** ở tuổi, **2** ở thu nhập, **0** ở điểm chi tiêu. Hai trường hợp thu nhập cao được giữ vì không có bằng chứng là dữ liệu sai.
- Pearson: `Age`–`Spending Score` ≈ **-0.3272**; `Annual Income`–`Spending Score` ≈ **0.0099**; `Age`–`Annual Income` ≈ **-0.0124**. Đây là tương quan tuyến tính, không phải bằng chứng về nhân quả.
- Sau làm sạch: **200 dòng × 5 cột**, không loại dòng; dữ liệu được lưu tại `Lab3/data/processed/customers_clean.csv`.

Biểu đồ EDA được xuất trong `Lab3/report/figures/`: phân bố giới tính, histogram, boxplot, scatter thu nhập–chi tiêu và heatmap tương quan.

## 3. Các phương pháp và giao diện dữ liệu (Thành viên B/C)

**Đặc trưng khách hàng ban đầu:** `age`, `annual_income`, `spending_score`. Mọi thuật toán so sánh phải nhận **cùng tập 200 khách hàng, cùng 3 đặc trưng, cùng dữ liệu đã chuẩn hóa**.

| Thuật toán | Nguyên lý ngắn | Tham số cần ghi từ code nhóm |
|---|---|---|
| K-Means | Gán mỗi điểm vào centroid gần nhất, cập nhật centroid lặp lại | K, `random_state`, khởi tạo, tiêu chí dừng: **chưa xác nhận** |
| DBSCAN | Gom vùng đủ mật độ, đánh dấu điểm nhiễu là `-1` | `eps`, `min_samples`, metric: **chưa xác nhận** |
| Hierarchical | Tạo cấu trúc phân cấp bằng cách ghép cụm | `linkage`, metric, số cụm: **chưa xác nhận** |

**Hợp đồng bàn giao cho E:**

- `Lab3/data/processed/customers_scaled.csv`: `customer_id,age,annual_income,spending_score` (chính xác các giá trị chuẩn hóa B/C đã dùng).
- `Lab3/report/eval_result/kmeans_labels.csv`
- `Lab3/report/eval_result/dbscan_labels.csv`
- `Lab3/report/eval_result/hierarchical_labels.csv`

Mỗi file nhãn phải có hai cột `customer_id,cluster`, đầy đủ và không trùng ID. Nhãn phải sinh từ mô hình thật. Không đổi thứ tự điểm mà không đối chiếu `customer_id`.

## 4. Đánh giá mô hình (Thành viên E)

### 4.1. Các chỉ số

- **Silhouette Score:** thước đo gắn kết trong cụm và tách biệt giữa cụm, thường từ -1 đến 1; cao hơn thường là ranh giới cụm rõ hơn trong cùng không gian đánh giá.
- **Number of clusters:** số cụm thực tế, không tính nhãn nhiễu `-1`.
- **Noise count / Coverage (%):** riêng DBSCAN, thể hiện bao nhiêu khách hàng bị coi là nhiễu và bao nhiêu khách hàng còn được gán vào cụm.
- **Cluster profiles:** số khách hàng, tuổi trung bình, thu nhập trung bình và điểm chi tiêu trung bình của từng cụm, tính trên giá trị gốc để dễ diễn giải.

Silhouette chỉ được tính khi có ít nhất 2 cụm và số cụm ít hơn số điểm đánh giá. Với DBSCAN, Silhouette tính trên các điểm không phải nhiễu; vì vậy **không được so sánh một cách máy móc** với điểm của mô hình chấm trên cả 200 khách hàng.

### 4.2. Bảng kết quả thực nghiệm

> **Chưa có các file nhãn thật từ B/C trong lần kiểm tra ngày 26/11/2026.** Sau khi chạy `python -m Lab3.main --scaled-features Lab3/data/processed/customers_scaled.csv --require-scaled --require-all`, cập nhật bảng dưới từ `Lab3/report/eval_result/model_comparison.csv`.

| Mô hình | Số cụm | Silhouette | Số điểm nhiễu | Coverage | Ghi chú |
|---|---:|---:|---:|---:|---|
| K-Means | Chờ B | Chờ B/E | Không áp dụng | Chờ chạy | Chưa có nhãn thật |
| DBSCAN | Chờ C | Chờ C/E | Chờ C | Chờ C | Chưa có nhãn thật |
| Hierarchical | Chờ C | Chờ C/E | Không áp dụng | Chờ chạy | Chưa có nhãn thật |

### 4.3. Phân tích từng nhóm khách hàng

Đọc các file `<model>_cluster_profile.csv` sau khi đánh giá. Với mỗi cụm, trình bày `customer_count`, `age_mean`, `income_mean`, `spending_mean`; sau đó mô tả những gì dữ liệu cho thấy. **ID cụm không mang thứ tự tốt/xấu và không phải nhãn kinh doanh tự động**.

**Nhận xét theo dữ liệu thực tế:** *Chờ model outputs.*

### 4.4. Lựa chọn mô hình

Chỉ đưa ra đề xuất sau khi kiểm tra đồng thời: Silhouette, tỷ lệ nhiễu, độ cân bằng kích thước cụm, tính ổn định tham số và khả năng giải thích các nhóm. Mục tiêu là phân khúc khách hàng hợp lý, không chỉ tối đa hóa một chỉ số.

## 5. Phân đoạn ảnh (Thành viên D)

Dữ liệu ảnh độc lập với tập khách hàng. Quy trình yêu cầu: đọc ảnh → chuyển RGB/không gian màu phù hợp → resize → flatten pixels → K-Means → thay màu centroid → reshape → trình bày ảnh gốc và kết quả cạnh nhau.

**Cần điền từ kết quả thực tế của D:** nguồn/tên ảnh, không gian màu, kích thước resize, các K thử nghiệm, file ảnh kết quả, nhận xét K tác động ra sao đến màu sắc và chi tiết. K-Means phân cụm màu không tự nhận biết ngữ nghĩa đối tượng.

## 6. Tích hợp và demo (Thành viên E)

Chạy từ **thư mục gốc repository**:

```powershell
python -m Lab3.data.scripts.data_preprocessing
python -m Lab3.scripts.check_role_e
python -m pytest Lab3/tests/test_evaluation.py Lab3/tests/test_lab3_pipeline.py Lab3/tests/test_role_e_handoff.py -v
python -m Lab3.main --scaled-features Lab3/data/processed/customers_scaled.csv --require-scaled --require-all
```

**Đã xác nhận:** bộ test E đạt **17/17** trên máy thành viên E (ảnh Terminal ngày 26/11/2026). Kiểm thử độc lập không chứng minh các mô hình B/C/D đã chạy thành công.

**Chờ đủ đầu vào:** `model_comparison.csv`, `<model>_cluster_profile.csv`, biểu đồ scatter, `FINAL_REPORT.md`, `LAB3_REPORT_GENERATED.md` và `demo.html` sẽ được tạo theo quy trình E. Ảnh D để ở `Lab3/images/output/`.

## 7. Hạn chế

1. Dataset chỉ 200 mẫu; không được mặc định đại diện cho khách hàng của một hệ thống thực tế.
2. Kết quả cụm thay đổi theo bộ đặc trưng, chuẩn hóa, tham số và thuật toán.
3. Kết luận cần dựa vào nhãn mô hình thật và các bước chạy có thể tái lập.
4. Silhouette đo cấu trúc nội bộ, không trực tiếp đo lợi nhuận hay hiệu quả marketing.
5. Bài phân đoạn ảnh theo màu không phải semantic segmentation.

## 8. Kết luận

**Phần đã chứng minh được:** pipeline A đọc và làm sạch 200 khách hàng; E có công cụ đánh giá, xác thực tính nhất quán của ID, xuất báo cáo và tạo demo; các test độc lập của E đã đạt.

**Phần chờ chứng minh:** chất lượng thực nghiệm của 3 thuật toán, nhóm khách hàng cụ thể, demo ảnh thực tế và lựa chọn mô hình tốt nhất. Chỉ hoàn thiện kết luận sau khi các đầu vào đã được kiểm tra.
