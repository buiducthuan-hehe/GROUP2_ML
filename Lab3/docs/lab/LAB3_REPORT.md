# LAB 3 — CUSTOMER & IMAGE SEGMENTATION

**GROUP 2 | Machine Learning | Unsupervised Learning**

**Mục tiêu:** phân nhóm khách hàng theo hành vi và đặc điểm tương đồng; so sánh ba thuật toán phân cụm; ứng dụng K-Means để phân cụm màu ảnh.

**Kết quả thực nghiệm ngày 02/12/2026:** 200 khách hàng, 3 đặc trưng; K-Means đạt Silhouette 0.4166 với 5 cụm; 48 bài kiểm thử thành công. Đây là kết quả với cấu hình baseline đã chạy, không phải khẳng định tối ưu toàn cục.

## Mục lục

| Giai đoạn | Nội dung |
|---|---|
| 1–2 | Bài toán, kiến trúc và luồng xử lý |
| 3–6 | Data Collection → Preprocessing → EDA → Feature Engineering |
| 7–8 | Thuật toán → Training |
| 9 | Evaluation và phân tích khách hàng |
| 10 | Image Segmentation |
| 11–12 | Testing → Demo và cách tái lập kết quả |
| 13 | Kết luận, giới hạn và hướng phát triển |
| Phụ lục | Cấu trúc thư mục, phân công, tra cứu vấn đáp |

## 1. Giới thiệu bài toán

### 1.1. Bối cảnh

Một cửa hàng có nhiều khách hàng với tuổi, thu nhập và mức độ chi tiêu khác nhau. Nếu chỉ quan sát từng bản ghi, rất khó nhận ra các nhóm có hành vi tương đồng. Phân cụm giúp khám phá những nhóm này mà không cần có nhãn phân loại từ trước, từ đó hỗ trợ xây dựng các chiến lược chăm sóc khách hàng phù hợp.

### 1.2. Bài toán và mục tiêu

Customer Segmentation là bài toán **học không giám sát (Unsupervised Learning)**. Khác Lab1 (phân loại Spam/Ham) và Lab2 (hồi quy doanh số), Lab3 không có biến mục tiêu `y_train` chứa đáp án đúng. Mô hình nhận ma trận đặc trưng `X` và tự tìm cấu trúc nhóm dựa trên khoảng cách hoặc mật độ.

- Input: 200 khách hàng, mỗi khách hàng được biểu diễn bằng 3 đặc trưng số đã chuẩn hóa.
- Output: một vector nhãn cụm gồm 200 phần tử cho mỗi thuật toán.
- Mục tiêu: nhóm các khách hàng tương đồng, so sánh K-Means, DBSCAN và Hierarchical Clustering, phân tích đặc điểm từng cụm.
- Bài bổ sung: phân đoạn màu ảnh bằng K-Means.

### 1.3. Sản phẩm của nhóm

Dữ liệu sạch, biểu đồ EDA, các module phân cụm, báo cáo so sánh, hồ sơ từng cụm và giao diện HTML trình bày kết quả. Phần bổ sung phân cụm màu ảnh đã chạy thành công và xuất ba ảnh kết quả.

### 1.4. Kết quả mong muốn và phạm vi

Mỗi khách hàng nhận một nhãn cụm do thuật toán sinh ra, không phải nhãn có sẵn. Các nhãn được dùng để lập hồ sơ nhóm khách hàng. Bài toán ảnh là một ứng dụng riêng của cùng nguyên lý K-Means; không lấy mô hình khách hàng đã fit để xử lý ảnh.

## 2. Kiến trúc và luồng hoạt động

```mermaid
flowchart TD
    A[Mall_Customers.csv] --> B[Data Collection]
    B --> C[Data Preprocessing]
    B --> D[EDA]
    C --> E[customers_clean.csv]
    E --> F[Chọn 3 features và StandardScaler]
    F --> G[K-Means]
    F --> H[DBSCAN]
    F --> I[Hierarchical]
    G --> J[Nhãn cụm theo customer_id]
    H --> J
    I --> J
    F --> K[Evaluation]
    J --> K
    E --> K
    K --> L[Silhouette, Coverage, Cluster Profiles]
    L --> M[Report và demo.html]
    D --> N[Biểu đồ EDA]
```

Luồng này đã được chạy lại thành công trên máy nhóm bằng `training.py` và `main.py`. EDA đọc dữ liệu gốc và không sửa dữ liệu. Evaluation nhận nhãn đã sinh, đối chiếu ID và không tự tạo nhãn thay cho thuật toán.

### 2.1. Bảng luồng dữ liệu từ đầu đến cuối

| Bước | Input | Xử lý | Output / chuyển sang bước sau |
|---|---|---|---|
| Data Collection | CSV gốc | Đọc, kiểm tra cấu trúc | DataFrame 200 × 5 |
| Preprocessing | DataFrame gốc | Kiểm tra và làm sạch | customers_clean.csv (200 × 5) |
| EDA (nhánh phân tích) | CSV gốc | Thống kê, vẽ biểu đồ | 5 biểu đồ và bảng thống kê; không sửa CSV |
| Feature Engineering | CSV sạch | Chọn 3 cột, chuẩn hóa | X_scaled (200 × 3), scaler |
| Training | X_scaled | Fit 3 thuật toán | 3 vector nhãn (200,), mỗi thuật toán một vector |
| Evaluation | Nhãn, X_scaled, CSV sạch | Căn chỉnh ID, tính chỉ số và profile | Bảng so sánh, biểu đồ và báo cáo |
| Demo | Kết quả Evaluation | Sinh HTML tĩnh | demo.html |
| Image Segmentation (nhánh riêng) | sample.jpg | K-Means trên RGB | 3 ảnh PNG |

**Nguyên tắc:** mọi bước có đầu vào và đầu ra rõ ràng. ID đi cùng dữ liệu để nối kết quả; không đi vào tính khoảng cách.

## 3. Data Collection — Thu thập dữ liệu

### 3.1. Nguồn và Data Collection

Dataset Mall Customers, nằm tại [`Mall_Customers.csv`](../../data/raw_data/Mall_Customers.csv). Bản tài liệu không cung cấp URL nguồn tải đủ để xác nhận, vì vậy báo cáo sử dụng chính file CSV của nhóm.

### 3.2. Các cột sử dụng

| Cột gốc | Tên sau xử lý | Ý nghĩa | Dùng phân cụm? |
|---|---|---|---|
| CustomerID | customer_id | Mã khách hàng | Không |
| Gender | gender | Giới tính | Không |
| Age | age | Tuổi | Có |
| Annual Income (k$) | annual_income | Thu nhập năm (nghìn USD) | Có |
| Spending Score (1-100) | spending_score | Điểm chi tiêu | Có |

`customer_id` là khóa nối kết quả, không mang ý nghĩa khoảng cách. Gender được giữ để mô tả và EDA, không phải đặc trưng trong lần chạy này. Spending Score là điểm chi tiêu có sẵn, không phải số tiền thực tế.

### 3.3. Thống kê dữ liệu

| Đặc trưng | Min | Max | Trung bình | Trung vị |
|---|---:|---:|---:|---:|
| Age | 18 | 70 | 38.85 | 36 |
| Annual Income (k$) | 15 | 137 | 60.56 | 61.50 |
| Spending Score | 1 | 99 | 50.20 | 50 |

- Dữ liệu gốc: 200 × 5; dữ liệu sạch: 200 × 5.
- Nữ: 112 (56%); nam: 88 (44%).
- Không có giá trị thiếu, dòng trùng hay mã khách hàng trùng theo tài liệu Role A; không loại bản ghi trong lần làm sạch đã lưu.

### 3.4. Minh họa dữ liệu đầu vào (5 dòng đầu thực tế)

| CustomerID | Gender | Age | Annual Income (k$) | Spending Score |
|---:|---|---:|---:|---:|
| 1 | Male | 19 | 15 | 39 |
| 2 | Male | 21 | 15 | 81 |
| 3 | Female | 20 | 16 | 6 |
| 4 | Female | 23 | 16 | 77 |
| 5 | Female | 31 | 17 | 40 |

### 3.5. Các hàm thu thập và kiểm tra dữ liệu

`load_dataset()` kiểm tra file tồn tại, đọc bằng Pandas và từ chối dataset rỗng. `validate_columns(df)` kiểm tra đủ 5 cột bắt buộc. `inspect_dataset(df)` in shape, tên cột, kiểu dữ liệu, 5 dòng đầu, thống kê, missing, duplicates và số giá trị phân biệt.



**Đầu ra:** DataFrame 200 hàng, 5 cột đã được kiểm tra cấu trúc, sẵn sàng cho làm sạch. Source: [data_collection.py](../../data/scripts/data_collection.py).

## 4. Data Preprocessing — Tiền xử lý

### 4.1. Data Preprocessing

Hàm `clean_customer_data(df)` thực hiện tuần tự:

1. Sao chép DataFrame để không sửa dữ liệu gốc và kiểm tra cột bắt buộc.
2. Đổi tên cột bằng `COLUMN_MAPPING`.
3. Chuyển 3 đặc trưng số và ID về kiểu số; dữ liệu không chuyển được thành NaN.
4. Chuẩn hóa giới tính về Male/Female; giá trị khác được xem là thiếu theo quy ước dataset.
5. Loại dòng thiếu trường bắt buộc, dòng trùng và ID trùng (giữ dòng đầu).
6. Kiểm tra ID > 0, tuổi từ 0–120, thu nhập ≥ 0, điểm chi tiêu 1–100.
7. Loại ID hoặc tuổi không nguyên; chuyển hai cột sang kiểu int.
8. Sắp xếp cột, reset index và trả về DataFrame sạch.

`validate_clean_data(df)` kiểm tra lại cấu trúc, giá trị thiếu, tính duy nhất ID, dòng trùng và miền hợp lệ. `main()` lưu `customers_clean.csv`.

### 4.2. Outlier và dữ liệu không hợp lệ

Outlier là điểm khác biệt về mặt thống kê, không nhất thiết là lỗi. Hai trường hợp thu nhập cao vượt ngưỡng IQR được giữ lại vì vẫn hợp lệ. Đây là điểm quan trọng với bài toán phát hiện nhóm khách hàng đặc biệt.


### 4.3. Kết quả trước và sau xử lý

| Chỉ tiêu | Trước | Sau |
|---|---:|---:|
| Số hàng | 200 | 200 |
| Số cột | 5 | 5 |
| Giá trị thiếu | 0 | 0 |
| Dòng trùng | 0 | 0 |
| ID trùng | 0 | 0 |
| Số dòng bị loại | — | 0 |

Không giảm số dòng vì dữ liệu gốc đã hợp lệ. Tiền xử lý vẫn cần thiết để chuẩn hóa cấu trúc và phát hiện dữ liệu bất thường khi nguồn thay đổi.

| Input | Source | Output |
|---|---|---|
| Mall_Customers.csv | [data_preprocessing.py](../../data/scripts/data_preprocessing.py) | [customers_clean.csv](../../data/processed/customers_clean.csv) |

## 5. EDA — Phân tích dữ liệu

### 5.1. Mục đích

EDA (Exploratory Data Analysis) giúp hiểu phân bố, chất lượng và mối quan hệ giữa các biến trước khi đưa vào mô hình. EDA không phải bước đánh giá nhãn cụm.

### 5.2. Năm biểu đồ của Lab3

**Phân bố giới tính:** kiểm tra cơ cấu mẫu, nữ nhiều hơn nam.

![Gender distribution](../../report/figures/01_gender_distribution.png)

**Cách đọc:** trục ngang là giới tính, trục dọc là số khách hàng. Nữ 112 (56%), nam 88 (44%). Đây là thông tin mô tả mẫu, không phải kết quả phân cụm.

**Histogram:** quan sát hình dạng phân phối của tuổi, thu nhập và điểm chi tiêu; KDE hỗ trợ nhìn xu hướng mật độ.

![Numeric distributions](../../report/figures/02_numeric_distributions.png)

**Cách đọc:** trục ngang là giá trị đặc trưng, trục dọc là tần số; đường KDE là ước lượng mật độ. Tuổi trải từ 18–70, thu nhập từ 15–137 nghìn USD, điểm chi tiêu từ 1–99. Các thang đo và độ biến thiên khác nhau là lý do cần chuẩn hóa trước khi tính khoảng cách.

**Boxplot:** thể hiện trung vị, tứ phân vị và các điểm vượt ngưỡng thống kê.

![Boxplots](../../report/figures/03_boxplots.png)

**Cách đọc:** đường giữa hộp là trung vị, hai mép là Q1 và Q3; điểm ngoài râu là điểm ngoại lệ theo quy tắc IQR. Có 2 điểm thu nhập vượt ngưỡng 132.75; không có outlier tuổi hoặc điểm chi tiêu theo quy tắc này.

**Scatter thu nhập – chi tiêu:** mỗi điểm là một khách hàng, màu biểu thị giới tính ở bước EDA. Hai trục giúp quan sát cấu trúc dữ liệu nhưng chưa phải nhãn cụm.

![Income vs spending](../../report/figures/04_income_vs_spending.png)

**Cách đọc:** mỗi chấm là một khách hàng, trục X là thu nhập, trục Y là điểm chi tiêu. Màu ở đây là giới tính, chưa phải nhãn cụm. Khách hàng có thể có cùng thu nhập nhưng chi tiêu rất khác nhau, vì vậy không thể chỉ dùng thu nhập để phân nhóm.

**Heatmap:** biểu diễn tương quan Pearson giữa các biến số.

![Correlation heatmap](../../report/figures/05_correlation_heatmap.png)

**Cách đọc:** hệ số Pearson nằm từ -1 đến 1; gần 0 nghĩa là ít tương quan tuyến tính. Tuổi và chi tiêu có tương quan âm khoảng -0.33; hai cặp còn lại gần 0. Không kết luận rằng các biến hoàn toàn độc lập.

### 5.3. Phát hiện outlier bằng IQR

$$IQR=Q_3-Q_1$$
$$Lower=Q_1-1.5IQR,\qquad Upper=Q_3+1.5IQR$$

| Feature | Q1 | Q3 | IQR | Lower | Upper | Outlier |
|---|---:|---:|---:|---:|---:|---:|
| Age | 28.75 | 49 | 20.25 | -1.625 | 79.375 | 0 |
| Income | 41.5 | 78 | 36.5 | -13.25 | 132.75 | 2 |
| Spending | 34.75 | 73 | 38.25 | -22.625 | 130.375 | 0 |

Nguồn: [eda_outliers.csv](../../report/eval_result/eda_outliers.csv). Hàm `analyze_outliers()` chỉ thống kê, không xóa các điểm này.

### 5.4. Tương quan Pearson

| Cặp đặc trưng | Hệ số | Nhận xét |
|---|---:|---|
| Age – Income | -0.0124 | Gần như không có tương quan tuyến tính |
| Age – Spending | -0.3272 | Tương quan âm, mức độ không mạnh |
| Income – Spending | 0.0099 | Gần như không có tương quan tuyến tính |

Nguồn: [eda_correlation.csv](../../report/eval_result/eda_correlation.csv). Tương quan gần 0 không loại trừ mối quan hệ phi tuyến hoặc các nhóm tiềm ẩn; tương quan không chứng minh nhân quả.

**Kết luận EDA:** giữ các bản ghi hợp lệ, kể cả hai điểm thu nhập cao; sử dụng ba biến số và chuẩn hóa trước khi phân cụm. EDA chỉ hỗ trợ quyết định, không chứng minh trước số cụm tối ưu.

## 6. Feature Engineering — Xây dựng đặc trưng

### 6.1. Ma trận đầu vào

Từ bảng 200 × 5, chọn `age`, `annual_income`, `spending_score` theo thứ tự cố định. Mỗi hàng là một vector 3 chiều. Ma trận `X` có shape `(200, 3)`; không có `y_train`. Sau phân cụm, `labels` có shape `(200,)`, mỗi phần tử là một số nguyên biểu thị cụm.

### 6.2. Khoảng cách Euclid

$$d(x,c)=\sqrt{\sum_{j=1}^{3}(x_j-c_j)^2}$$

Khoảng cách nhỏ nghĩa là hai vector gần nhau theo các đặc trưng đã chọn. Nếu các biến khác thang đo, biến có độ biến thiên lớn có thể chi phối khoảng cách.

### 6.3. StandardScaler

$$z_j=\frac{x_j-\mu_j}{\sigma_j}$$

| Feature | Mean | Scale (độ lệch chuẩn theo scaler) |
|---|---:|---:|
| age | 38.85 | 13.9340 |
| annual_income | 60.56 | 26.1990 |
| spending_score | 50.20 | 25.7589 |

Số liệu lấy từ metadata lưu trong bản ZIP trước tích hợp; log mới xác nhận mean chuẩn hóa xấp xỉ 0 và std bằng 1. `StandardScaler.fit_transform(X)` học trung bình và độ lệch chuẩn rồi biến đổi dữ liệu; shape vẫn `(200,3)`. Ví dụ tuổi 20 có giá trị chuẩn hóa khoảng -1.35; số âm chỉ có nghĩa là dưới trung bình, không phải tuổi âm.

`customers_scaled.csv` gồm ID và ba đặc trưng chuẩn hóa (200 × 4), nhưng ID không truyền vào mô hình. Cả ba thuật toán cần dùng cùng ma trận để so sánh công bằng. Profile khách hàng vẫn dùng đơn vị gốc để dễ hiểu.

### 6.4. Các hàm Feature Engineering

| Hàm | Đầu vào và chức năng | Đầu ra |
|---|---|---|
| `select_features(df)` | Chọn `FEATURE_COLUMNS`, kiểm tra cột và giá trị hữu hạn | X (200, 3) |
| `scale_features(X)` | Fit và transform bằng StandardScaler | X_scaled và scaler |
| `build_features(df)` | Kết hợp chọn đặc trưng và chuẩn hóa | X_scaled và scaler |
| `main()` | Đọc CSV sạch, gọi build_features, gắn ID và lưu | customers_scaled.csv |

Log chạy thực tế: 200 khách hàng, X shape (200, 3), mean xấp xỉ [0, 0, 0], std [1, 1, 1]. Pipeline phân cụm sử dụng `build_features(df)`; ID được giữ để đối chiếu kết quả, không phải đặc trưng.

### 6.5. Minh họa sự thay đổi của một mẫu thực tế

Khách hàng ID 1 có tuổi 19, thu nhập 15 nghìn USD/năm, điểm chi tiêu 39. Trước chuẩn hóa, vector là [19, 15, 39]. Sau chuẩn hóa theo mean và scale ở trên, vector xấp xỉ [-1.4246, -1.7390, -0.4348]. Đây là phép tính minh họa từ metadata, không phải nhãn phân cụm.

| Dữ liệu | Kích thước | Ý nghĩa |
|---|---|---|
| Bảng sạch | (200, 5) | Toàn bộ thông tin |
| X | (200, 3) | Ba đặc trưng số |
| X_scaled | (200, 3) | Ba đặc trưng đã chuẩn hóa |
| CSV chuẩn hóa | (200, 4) | ID + ba đặc trưng |
| y_train | Không có | Không có đáp án đúng ban đầu |

**Kết quả:** X_scaled là đầu vào chung của cả ba thuật toán. Source: [feature_engineering.py](../../data/scripts/feature_engineering.py).

## 7. Algorithms — Ba thuật toán phân cụm

> **Điểm chuyển sang source code:** mở lần lượt [kmeans.py](../../model/algorithms/kmeans.py), [dbscan.py](../../model/algorithms/dbscan.py), [hierarchical.py](../../model/algorithms/hierarchical.py). Báo cáo dưới đây là bản tóm tắt nguyên lý và chức năng để người xem vẫn theo dõi được mà không cần mở code.

### 7.1. K-Means

**Purpose:** chia dữ liệu thành K cụm quanh K tâm. Centroid là vector trung bình của các điểm trong cụm.

**Input:** `X_scaled (200,3)`, `k=5` trong baseline. **Output:** 200 nhãn cụm; thuật toán K-Means nói chung còn xác định các centroid (5 × 3 ở cấu hình này).

**Nguyên lý:** tối thiểu hóa tổng bình phương khoảng cách từ điểm đến tâm cụm được gán (WCSS/inertia).

$$J=\sum_{k=1}^{K}\sum_{x_i\in C_k}\|x_i-\mu_k\|^2$$

Quy trình: khởi tạo K tâm → tính khoảng cách → gán mỗi điểm vào tâm gần nhất → cập nhật tâm bằng trung bình các điểm → lặp đến điều kiện dừng. Elbow xem WCSS giảm khi tăng K; Silhouette xem độ gắn kết và tách biệt. Hai phương pháp hỗ trợ chọn K, không đảm bảo nghiệm tối ưu toàn cục.

| Hàm | Vai trò |
|---|---|
| `prepare_kmeans_data()` | Chuẩn bị dữ liệu |
| `fit_kmeans(features, k)` | Phân cụm với K đã chọn; được gọi trong `run_clustering.py` |
| `evaluate_k_values(features)` | Thử nhiều K |
| `plot_scores(scores, chosen_k)` | Vẽ kết quả thử K |

**Triển khai thực tế:** `prepare_kmeans_data()` đọc CSV sạch, chuẩn hóa và trả về customers, features, scaler. `fit_kmeans(features, k)` trả về đối tượng sklearn KMeans đã fit, với `n_clusters=k`, `random_state=RANDOM_STATE` (42 theo config), `n_init=10`. `evaluate_k_values()` thử K từ 2 đến giới hạn nhỏ nhất của 10, N−1 và số vector khác nhau; tính Inertia và Silhouette. `plot_scores()` dùng để trực quan hóa điểm đánh giá. Nhãn lấy từ `labels_`, tâm từ `cluster_centers_`. Nhóm dùng sklearn, không tự cài đặt K-Means from scratch. Pipeline tích hợp dùng K=5 cố định, không khẳng định đã tự chọn K tối ưu.

Ưu điểm: dễ giải thích, mọi khách hàng được gán cụm. Hạn chế: phải chọn K, nhạy với tâm ban đầu/outlier, khó với cụm có hình dạng phức tạp.

### 7.2. DBSCAN (Density-Based Spatial Clustering of Applications with Noise)

**Purpose:** tìm vùng có mật độ đủ cao, nhận diện điểm không thuộc cụm là noise. Không yêu cầu nhập số cụm K.

**Input:** `X_scaled (200,3)`, `eps=0.65`, `min_samples=5` trong baseline. `eps` là bán kính lân cận trong không gian chuẩn hóa, không phải đơn vị thu nhập hoặc tuổi. `min_samples` là số mẫu tối thiểu trong lân cận (bao gồm chính điểm đang xét theo sklearn).

**Output:** vector nhãn nguyên `(200,)`, nhãn `-1` là noise.

**Nguyên lý:** tìm các điểm trong bán kính eps; nếu đủ min_samples thì là core point; mở rộng cụm qua các core point liên thông mật độ; border point thuộc lân cận core nhưng không tự đủ mật độ; các điểm không được gán vào cụm là noise. Noise có thể được gán lại nếu về sau được tìm thấy trong lân cận một core point.

| Hàm thực tế | Input / công việc / output |
|---|---|
| `load_features(path, cols, scale)` | Đọc CSV, chọn cột, tùy chọn StandardScaler → df, X |
| `run_dbscan(X, eps, min_samples)` | Gọi `sklearn.cluster.DBSCAN(...).fit_predict(X)` → labels |
| `summarize_labels(X, labels)` | Đếm cụm, noise, tỷ lệ noise, Silhouette bỏ noise |
| `tune_dbscan(X, eps_list, min_samples_list)` | Quét lưới tham số → DataFrame |
| `select_best_params(results, ...)` | Lọc 2–8 cụm, noise ≤ 20%, chọn Silhouette cao nhất theo mặc định |
| `plot_k_distance(X, k, save_path)` | Khoảng cách đến láng giềng thứ k, hỗ trợ chọn eps |
| `plot_dbscan(...)` | Vẽ scatter, noise màu xám hình x |
| `save_results(df, labels, params, out_dir)` | Xuất CSV nhãn và JSON tham số |

Script độc lập thử eps từ 0.20 đến 0.80, bước 0.05 và min_samples từ 3 đến 10. Baseline chung sử dụng 0.65/5; không có bảng tuning lưu trong ZIP để khẳng định đây là cấu hình tối ưu.

Ưu điểm: phát hiện noise, có thể tìm cụm hình dạng phức tạp. Hạn chế: nhạy với eps/min_samples và khó khi mật độ các cụm khác nhau.

### 7.3. Hierarchical Clustering (Agglomerative)

**Purpose:** xây dựng cấu trúc cụm phân cấp theo hướng từ dưới lên. Ban đầu mỗi khách hàng là một cụm, sau đó ghép dần các cụm theo tiêu chí linkage.

**Input:** `X_scaled (200,3)`, `n_clusters=5`, `linkage='ward'` trong baseline. **Output:** vector nhãn nguyên `(200,)`.

**Workflow:** khởi tạo 200 cụm đơn → chọn cặp cụm cần ghép theo linkage → ghép và cập nhật khoảng cách → lặp đến số cụm yêu cầu. Dendrogram biểu diễn lịch sử ghép; cắt cây ở độ cao phù hợp giúp xác định số cụm.

| Linkage | Tiêu chí ghép |
|---|---|
| Single | Khoảng cách nhỏ nhất giữa hai điểm thuộc hai cụm |
| Complete | Khoảng cách lớn nhất |
| Average | Khoảng cách trung bình giữa các cặp điểm |
| Ward | Mức tăng tổng bình phương sai lệch nội cụm nhỏ nhất; dùng Euclid |

$$\Delta(A,B)=\frac{|A||B|}{|A|+|B|}\|\mu_A-\mu_B\|^2$$

| Hàm thực tế | Công việc / output |
|---|---|
| `run_hierarchical(X, n_clusters, linkage)` | `AgglomerativeClustering(...).fit_predict(X)` → labels |
| `compare_linkages(X, n_clusters, linkages)` | So sánh Silhouette và kích thước cụm |
| `silhouette_by_k(X, k_range, linkage)` | Thử K từ 2 đến 10 theo mặc định |
| `suggest_n_clusters(X, method, max_clusters)` | Gợi ý K theo bước nhảy khoảng cách ghép lớn |
| `plot_dendrogram(X, ...)` | Tạo linkage matrix bằng SciPy và vẽ cây |
| `plot_hierarchical(...)` | Scatter theo nhãn |
| `save_results(...)` | Lưu nhãn và tham số |

Script độc lập chọn K theo Silhouette của Ward và đối chiếu gợi ý dendrogram; có khả năng so sánh linkage nhưng lần chạy baseline không chứng minh đã dùng cấu hình tốt nhất. Không có ảnh dendrogram trong ZIP hiện tại.

Ưu điểm: trực quan cấu trúc phân cấp, không phụ thuộc khởi tạo centroid ngẫu nhiên. Hạn chế: tốn tài nguyên hơn khi dữ liệu lớn, các phép ghép trước đó không được đảo ngược trong quy trình agglomerative thông thường.

### 7.4. So sánh bản chất

| Tiêu chí | K-Means | DBSCAN | Hierarchical |
|---|---|---|---|
| Cơ sở | Khoảng cách đến tâm | Mật độ lân cận | Tiêu chí ghép cụm |
| Tham số chính | K | eps, min_samples | n_clusters, linkage |
| Cần số cụm trước | Có | Không | Có trong hàm baseline |
| Noise riêng | Không | Có (-1) | Không |
| Đầu ra chung | Nhãn cụm | Nhãn cụm/noise | Nhãn cụm |

DBSCAN và Hierarchical hiện sử dụng sklearn, cùng các hàm hỗ trợ của nhóm; không phải triển khai thuật toán lõi from scratch. Chi tiết bổ sung: [K-Means](../ML_algorithms/kmeans.md), [DBSCAN](../ML_algorithms/dbscan.md), [Hierarchical](../ML_algorithms/hierarchical.md).

## 8. Training — Huấn luyện và tích hợp

### 8.1. Training Phase trong Unsupervised Learning

Không có nhãn đúng để tính loss dự đoán nhãn như classification. Mỗi thuật toán tìm cấu trúc cụm từ chính X. Với K-Means, tâm cụm được học từ dữ liệu; DBSCAN tìm vùng liên thông mật độ; Hierarchical ghép các nhóm theo linkage. Hyperparameter là cấu hình cung cấp trước khi fit, ví dụ K, eps, min_samples, linkage.

### 8.2. Cấu hình baseline đã lưu

| Thành phần | Giá trị |
|---|---|
| Dữ liệu | 200 mẫu, 3 features |
| Scaler | StandardScaler |
| K-Means | K = 5 |
| DBSCAN | eps = 0.65, min_samples = 5 |
| Hierarchical | K = 5, ward |

Nguồn: [role_e_run_metadata.json](../../report/verification_v3/role_e_run_metadata.json) và log Training ngày 02/12/2026. K-Means dùng `RANDOM_STATE` từ config và `n_init=10`.

### 8.3. Luồng `run_clustering.py`

- `load_data()` đọc CSV sạch, kiểm tra ID duy nhất và đặc trưng hữu hạn.
- `run()` kiểm tra K/eps/min_samples và bảo vệ file kết quả khỏi ghi đè ngoài ý muốn.
- `training.py` gọi `main()` của `run_clustering.py`; đây là điểm khởi chạy, không lặp lại logic training.
- `build_features(df)` chọn X và fit StandardScaler; gọi `fit_kmeans`, `run_dbscan`, `run_hierarchical` với cùng X đã chuẩn hóa.
- `extract_labels()` tìm vector nhãn nguyên duy nhất, đúng độ dài; hỗ trợ một số kiểu trả về như vector, object có `labels_`, dict hoặc tuple. Từ chối kết quả không rõ ràng thay vì tạo nhãn giả.
- Xuất ba file `<model>_labels.csv`, `customers_scaled.csv` và metadata.

### 8.4. Hợp đồng dữ liệu giữa các thành viên

Mỗi CSV nhãn gồm `customer_id,cluster`, đủ 200 ID duy nhất. Evaluation đối chiếu theo ID chứ không chỉ dựa vào thứ tự dòng. File chuẩn hóa cần có cùng ID và đúng ba cột đặc trưng. Nếu thiếu nhãn, `main.py` báo lỗi; `--require-all` yêu cầu đủ ba mô hình, `--require-scaled` yêu cầu file đặc trưng đã chuẩn hóa.

### 8.5. Vì sao không chia Train/Test?

Trong thực nghiệm phân cụm khám phá này, toàn bộ 200 khách hàng được dùng để tìm nhóm và đánh giá nội bộ; không có nhãn đúng để tính Accuracy trên tập test. Đây không phải thiết lập đánh giá khả năng tổng quát hóa trên khách hàng mới. Nếu triển khai dự đoán nhóm cho khách hàng mới, cần thiết kế đánh giá riêng và chỉ fit scaler trên dữ liệu huấn luyện.

### 8.6. Kết quả chạy Training

```text
Real data: 200 customers; shared matrix (200, 3)
kmeans: 5 clusters; 0 noise
dbscan: 2 clusters; 21 noise
hierarchical: 5 clusters; 0 noise
```

| Đầu ra | Kích thước / nội dung |
|---|---|
| kmeans_labels.csv | 200 ID + 200 nhãn |
| dbscan_labels.csv | 200 ID + 200 nhãn (21 nhãn -1) |
| hierarchical_labels.csv | 200 ID + 200 nhãn |
| customers_scaled.csv | 200 ID và 3 đặc trưng đã chuẩn hóa |
| role_e_run_metadata.json | Cấu hình, feature, scaler và thông tin dữ liệu |

Tất cả được lưu trong [verification_v3](../../report/verification_v3/). Training tạo nhãn thật; Evaluation chỉ đọc và đánh giá.

## 9. Evaluation — Đánh giá và phân tích cụm

> **Điểm chuyển sang Evaluation:** [bảng kết quả tự động](../../report/final_evaluation/LAB3_REPORT_GENERATED.md) và [giao diện HTML](../../report/final_evaluation/demo.html). Các bảng dưới đây chứa cùng kết quả đã kiểm chứng.

### 9.1. Cách đánh giá

`evaluate.py` có các hàm:

| Hàm | Chức năng |
|---|---|
| `load_customers()` | Kiểm tra dữ liệu sạch |
| `load_labels()` | Đọc nhãn, đối chiếu chính xác ID, kiểm tra nhãn nguyên |
| `load_scaled_features()` | Đọc ma trận chuẩn hóa và căn chỉnh ID |
| `evaluate_assignments()` | Tính số cụm, noise, coverage, Silhouette và profile |
| `save_report()` | Lưu bảng, báo cáo và biểu đồ |

Không dùng Accuracy, Precision, Recall, F1, MAE hoặc R² vì đây không phải bài phân loại/hồi quy có đáp án thật. Lab sử dụng đánh giá nội bộ.

### 9.2. Silhouette Score

Với một điểm i, `a(i)` là khoảng cách trung bình đến các điểm khác trong cùng cụm; `b(i)` là khoảng cách trung bình nhỏ nhất đến các điểm của một cụm khác.

$$s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}$$

$$Silhouette=\frac{1}{N}\sum_{i=1}^{N}s(i)$$

- Gần 1: điểm thường nằm gần cụm mình và xa cụm khác.
- Gần 0: các cụm giao thoa hoặc điểm nằm ở ranh giới.
- Âm: điểm có thể gần cụm khác hơn cụm hiện tại.
- Điểm thuộc cụm đơn được quy ước silhouette bằng 0 trong sklearn.
- Chỉ tính khi có ít nhất 2 cụm và số cụm nhỏ hơn số mẫu được đánh giá.

Đây không phải phần trăm dự đoán đúng. DBSCAN bỏ noise trước khi tính, vì vậy không thể coi điểm của cả ba mô hình được tính trên chính xác cùng tập mẫu.

### 9.3. Noise và Coverage

$$Coverage=\frac{N-N_{noise}}{N}\times100\%$$

DBSCAN có 21 noise → 179 mẫu hợp lệ → coverage 89.5%. Noise không phải là một cụm thứ ba và không nhất thiết là dữ liệu sai. K-Means và Hierarchical gán đủ 200 mẫu.

### 9.4. Bảng kết quả thực nghiệm đã kiểm chứng

| Model | Số cụm | Tổng mẫu | Mẫu đánh giá | Noise | Coverage | Silhouette |
|---|---:|---:|---:|---:|---:|---:|
| K-Means | 5 | 200 | 200 | 0 | 100% | **0.4166** |
| DBSCAN | 2 | 200 | 179 | 21 | 89.5% | 0.2646 |
| Hierarchical | 5 | 200 | 200 | 0 | 100% | 0.3900 |

Mẫu đánh giá là số điểm thực sự tham gia tính Silhouette, không phải số mẫu test. K-Means và Hierarchical tính trên toàn bộ 200 khách hàng; DBSCAN tính trên 179 khách hàng không nhiễu.

Nguồn: log Evaluation ngày 02/12/2026, [model_comparison.csv](../../report/final_evaluation/model_comparison.csv), [LAB3_REPORT_GENERATED.md](../../report/final_evaluation/LAB3_REPORT_GENERATED.md), [FINAL_REPORT.md](../../report/final_evaluation/FINAL_REPORT.md) và [demo.html](../../report/final_evaluation/demo.html). Kết quả chạy lại trên máy nhóm khớp bảng số liệu trước đó; các nhãn được tạo bằng Training thực tế, không phải nhãn giả.

![Silhouette comparison](../../report/final_evaluation/silhouette_comparison.png)

K-Means đạt điểm cao nhất và phân nhóm đầy đủ. Hierarchical đạt điểm khá gần. DBSCAN đạt điểm thấp hơn trong cấu hình khảo sát, nhưng có khả năng phát hiện noise mà hai phương pháp kia không có. Không nên diễn giải 0.4166 là độ chính xác 41.66%.

### 9.5. Cluster Profiles — phân tích đặc điểm khách hàng

Profile được tính bằng cách groupby nhãn và lấy số lượng, tuổi trung bình, thu nhập trung bình, điểm chi tiêu trung bình trên dữ liệu gốc. Mô tả tự động so sánh với trung vị toàn mẫu, không phải tên phân khúc được huấn luyện sẵn.

#### K-Means

| Cụm | Số KH | Tuổi TB | Thu nhập TB (k$) | Chi tiêu TB | Nhận xét tương đối |
|---|---:|---:|---:|---:|---|
| 0 | 20 | 46.25 | 26.75 | 18.35 | Thu nhập và chi tiêu thấp |
| 1 | 54 | 25.19 | 41.09 | 62.24 | Trẻ, chi tiêu cao hơn trung vị |
| 2 | 40 | 32.88 | 86.10 | 81.53 | Thu nhập và chi tiêu cao |
| 3 | 39 | 39.87 | 86.10 | 19.36 | Thu nhập cao, chi tiêu thấp |
| 4 | 47 | 55.64 | 54.38 | 48.85 | Lớn tuổi, chi tiêu gần trung vị |

![K-Means scatter](../../report/final_evaluation/kmeans_scatter.png)

**Cách đọc scatter:** trục X là thu nhập, trục Y là điểm chi tiêu; màu là nhãn cụm. Tuổi vẫn là đặc trưng thứ ba của mô hình nhưng không được thể hiện trên đồ thị 2D.

Gợi ý ứng dụng: cụm 2 có thể được khảo sát về chương trình khách hàng thân thiết; cụm 3 có thể được nghiên cứu lý do chi tiêu thấp dù thu nhập cao. Đây là giả thuyết kinh doanh, chưa có bằng chứng về phản ứng thực tế với chiến dịch. Cụm 1 đông nhất (54 khách hàng), không mặc nhiên là nhóm lợi nhuận cao nhất.

#### DBSCAN

| Cụm | Số KH | Tuổi TB | Thu nhập TB (k$) | Chi tiêu TB |
|---|---:|---:|---:|---:|
| 0 | 143 | 41.00 | 52.30 | 44.72 |
| 1 | 36 | 32.72 | 83.11 | 82.42 |

![DBSCAN scatter](../../report/final_evaluation/dbscan_scatter.png)

Mỗi điểm trên scatter là một khách hàng, màu biểu thị cụm; dấu nhiễu biểu thị nhãn -1 nếu có. DBSCAN tạo một cụm lớn và một cụm có thu nhập/chi tiêu cao; còn 21 điểm noise không xuất hiện trong profile cụm hợp lệ. Điều này hữu ích để phát hiện khách hàng khác biệt nhưng làm phân khúc ít chi tiết hơn K-Means trong lần chạy này.

#### Hierarchical

| Cụm | Số KH | Tuổi TB | Thu nhập TB (k$) | Chi tiêu TB |
|---|---:|---:|---:|---:|
| 0 | 66 | 26.56 | 47.36 | 56.79 |
| 1 | 45 | 56.40 | 55.29 | 48.36 |
| 2 | 39 | 32.69 | 86.54 | 82.13 |
| 3 | 28 | 43.89 | 91.29 | 16.68 |
| 4 | 22 | 44.32 | 25.77 | 20.27 |

![Hierarchical scatter](../../report/final_evaluation/hierarchical_scatter.png)

Có các nhóm tương tự về trung bình với K-Means, nhưng kích thước và thành phần có thể khác. Nhãn số chỉ là ID, không phải thứ hạng và không bảo đảm nhãn cùng số giữa hai thuật toán chỉ cùng một nhóm. Scatter chỉ thể hiện hai chiều thu nhập và chi tiêu; mô hình còn dùng tuổi nên không kết luận mọi điểm chồng nhau trên biểu đồ là bị gán sai.

### 9.6. Lựa chọn mô hình

Ưu tiên K-Means với 5 cụm **trong phạm vi baseline đã báo cáo** vì Silhouette cao nhất, coverage 100% và các profile dễ diễn giải. Không khẳng định đây là mô hình tối ưu toàn cục. Cần xác nhận tham số của B/C, độ ổn định qua nhiều lần chạy và ý nghĩa kinh doanh trước khi triển khai.

## 10. Image Segmentation — Phân cụm màu ảnh

Nguyên lý triển khai của Role D: ảnh RGB kích thước H × W × 3 được chuyển thành ma trận (H·W, 3), mỗi hàng là màu một pixel. K-Means phân nhóm pixel theo màu, sau đó thay màu pixel bằng centroid của cụm và reshape thành ảnh H × W × 3.

```text
Ảnh RGB → Flatten pixels → K-Means → Thay màu centroid → Reshape → Ảnh kết quả
```

Ví dụ minh họa lý thuyết: ảnh 100 × 100 có 10.000 vector màu; K=4 cho tối đa 4 màu đại diện. K nhỏ thường làm ảnh đơn giản hơn, K lớn giữ nhiều màu hơn. Phân cụm màu không tự hiểu đối tượng như người, xe hay cây; nếu chỉ dùng RGB thì các pixel giống màu ở xa nhau vẫn có thể thuộc cùng cụm.

**Kết quả thực tế:** ảnh logo UTH `sample.jpg`, resize (400, 400, 3), ma trận pixel (160000, 3). Chạy K = 2, 3, 5 thành công.

| Hàm | Chức năng |
|---|---|
| `load_and_preprocess_image()` | OpenCV đọc ảnh, đổi BGR sang RGB, resize và reshape thành ma trận pixel |
| `segment_image_kmeans()` | sklearn KMeans (seed 42, n_init='auto') fit pixel RGB, thay màu theo centroid uint8 và reshape ảnh |
| `plot_segmentation_results()` | Hiển thị ảnh gốc và các ảnh phân cụm |
| `main()` | Đọc ảnh mẫu, chạy ba giá trị K, lưu PNG và hiển thị kết quả |

![Ảnh gốc](../../images/input/sample.jpg)

**K = 2 — hai nhóm màu:** nền đen và chữ được gom thành màu đại diện chung.

![K=2](../../images/output/segmented_k2.png)

**K = 3 — ba nhóm màu:** phân biệt rõ hơn nền, chữ xanh và chữ đỏ.

![K=3](../../images/output/segmented_k3.png)

**K = 5 — năm nhóm màu:** giữ thêm chi tiết viền và sắc độ.

![K=5](../../images/output/segmented_k5.png)

K=2 đơn giản hóa màu mạnh; K=3 tách rõ các màu chính; K=5 giữ thêm chi tiết màu và viền. Đây là phân cụm màu, không phải nhận dạng đối tượng.

| So sánh | Customer Segmentation | Image Segmentation |
|---|---|---|
| Mỗi mẫu | Một khách hàng | Một pixel |
| Đặc trưng | Tuổi, thu nhập, chi tiêu | R, G, B |
| X | (200, 3) | (160000, 3) |
| Tâm cụm | Vector đặc trưng trung bình | Màu đại diện |
| Đầu ra | Nhãn khách hàng | Ảnh đã gom màu |

## 11. Testing — Kiểm thử

```powershell
python -m pytest Lab3/tests -v
```

Kết quả chạy trên máy nhóm ngày 02/12/2026: **48 passed in 3.97s**. Các test bao gồm dữ liệu (6), DBSCAN (8), Evaluation (9), Hierarchical (12), Image Segmentation (4), K-Means (1), pipeline (2) và Role E handoff (6). Bốn test ảnh kiểm tra đọc và resize, ảnh không tồn tại, shape/dtype kết quả và số màu. Test K-Means kiểm tra xuất và căn chỉnh nhãn. Kết quả 48/48 chỉ xác nhận các trường hợp được kiểm thử, không đảm bảo mọi trường hợp biên.

| Nhóm kiểm thử | Số test |
|---|---:|
| Data | 6 |
| DBSCAN | 8 |
| Evaluation | 9 |
| Hierarchical | 12 |
| Image Segmentation | 4 |
| K-Means | 1 |
| Pipeline | 2 |
| Role E handoff | 6 |
| **Tổng** | 48 |

```text
48 passed in 3.97s
```

Kết quả kiểm tra file rỗng sau tích hợp: không có file Python rỗng ngoài các `__init__.py` được bỏ qua.

## 12. Demo và hướng dẫn tái lập

> **Điểm chuyển sang Demo:** mở HTML đã sinh, sau đó chạy Image Segmentation nếu cần trình diễn trực tiếp.

### 12.1. Demo HTML

Mở giao diện đã lưu (không cần chạy web server):

```powershell
Invoke-Item "Lab3/report/final_evaluation/demo.html"
```

[Liên kết demo](../../report/final_evaluation/demo.html)

Thứ tự thuyết trình:

1. Model comparison: giới thiệu số cụm, số mẫu, noise, coverage và Silhouette; nêu vì sao ưu tiên K-Means.
2. Customer profiles: giải thích mỗi hàng là một cụm, các giá trị là trung bình trên dữ liệu gốc.
3. Scatter: màu biểu thị nhãn cụm; trục thu nhập và điểm chi tiêu, chỉ là hình chiếu 2D.
4. Silhouette scores: so sánh độ tách biệt; nhắc DBSCAN bỏ noise khi tính.
5. Image segmentation: trình bày ảnh đầu ra K=2, 3, 5; nếu HTML không hiển thị ảnh thì mở trực tiếp các PNG trong images/output.

`build_demo()` nhận bảng comparison, dict profiles, thư mục output và thư mục ảnh, tạo HTML tĩnh có bảng và liên kết ảnh tương đối. Đây là giao diện đọc báo cáo, không phải ứng dụng nhập khách hàng mới để dự đoán trực tiếp.

### 12.2. Lệnh chạy lại từ đầu

Chạy từ thư mục gốc `GROUP2_ML` bằng PowerShell, trong môi trường Python của project.

```powershell
python -m pip install -r Lab3/requirements-lab3.txt
python -m Lab3.data.scripts.data_collection
python -m Lab3.data.scripts.data_preprocessing
python -m Lab3.data.scripts.eda
```

Tiếp tục chạy Feature Engineering, Training và Evaluation từ thư mục gốc:

```powershell
python -m Lab3.data.scripts.feature_engineering
python -m Lab3.scripts.training --output Lab3/report/demo_run --scaled-output Lab3/report/demo_run/customers_scaled.csv
python -m Lab3.main --labels-dir Lab3/report/demo_run --scaled-features Lab3/report/demo_run/customers_scaled.csv --output Lab3/report/demo_evaluation --require-all --require-scaled
python -m Lab3.scripts.image_segmentation
python -m pytest Lab3/tests -v
```

Nếu kết quả Training đã tồn tại, dùng thư mục chạy mới hoặc thêm `--overwrite` chỉ khi được phép ghi đè. Evaluation xuất báo cáo vào thư mục chỉ định; nên đổi thư mục output nếu muốn giữ bản cũ. Đóng cửa sổ ảnh để chương trình tiếp tục. OpenCV đã được cài và bổ sung vào requirements trên máy nhóm.

Mở bản demo vừa tái lập: `Invoke-Item Lab3/report/demo_evaluation/demo.html`. Các đường dẫn trong báo cáo chính vẫn trỏ tới kết quả đã xác nhận ở `final_evaluation`.

### 12.3. File kết quả

| File | Vị trí / trạng thái đã xác nhận qua log |
|---|---|
| customers_clean.csv | data/processed/ |
| customers_scaled.csv | report/verification_v3/ |
| kmeans_labels.csv, dbscan_labels.csv, hierarchical_labels.csv | report/verification_v3/ |
| role_e_run_metadata.json | report/verification_v3/ |
| model_comparison.csv và 3 cluster_profile.csv | report/final_evaluation/ |
| FINAL_REPORT.md, LAB3_REPORT_GENERATED.md, demo.html | report/final_evaluation/ |
| 3 scatter và silhouette_comparison.png | report/final_evaluation/ |
| segmented_k2.png, segmented_k3.png, segmented_k5.png | images/output/ |

Báo cáo tổng này được cập nhật dựa trên log chạy và code đã trao đổi; chưa có bản ZIP mới để kiểm tra độc lập toàn bộ source sau tích hợp.

### 12.4. Phạm vi inference

Training/fit tìm cấu trúc cụm từ X. Nếu dùng K-Means đã fit, về lý thuyết có thể chuẩn hóa khách hàng mới bằng scaler đã học rồi gán vào tâm gần nhất. DBSCAN và AgglomerativeClustering của sklearn không có giao diện `predict` cho mẫu mới như K-Means. Bản Lab3 kiểm tra chưa có artifact mô hình đã lưu và chưa xác minh pipeline inference; demo không chứng minh có chức năng này.

## 13. Kết luận, giới hạn và hướng phát triển

Lab3 tiếp cận bài toán phân khúc khách hàng bằng học không giám sát. Dữ liệu 200 khách hàng được làm sạch, chọn 3 đặc trưng và chuẩn hóa thống nhất theo cấu hình baseline đã lưu. Ba phương pháp được so sánh bằng Silhouette, coverage và đặc điểm cụm. Theo kết quả thực nghiệm lưu trong project, K-Means 5 cụm đạt Silhouette 0.4166, Hierarchical 0.3900 và DBSCAN 0.2646 (trên 179 điểm không nhiễu).

Hạn chế: mẫu nhỏ, chỉ dùng ba đặc trưng, điểm đánh giá nội bộ không phản ánh trực tiếp hiệu quả kinh doanh, DBSCAN có phạm vi tính khác, chưa xác nhận bộ tham số tối ưu và chưa đánh giá khả năng tổng quát trên dữ liệu mới. Image Segmentation chỉ phân cụm theo màu RGB. Pipeline đã chạy thành công trên máy nhóm.

Hướng phát triển: thử thêm K/eps/linkage và đánh giá độ ổn định; cân nhắc chỉ số nội bộ bổ sung; bổ sung dữ liệu hành vi thực tế; lưu scaler và mô hình K-Means nếu cần gán cụm khách hàng mới; mở rộng kiểm thử Feature Engineering và phân đoạn ảnh; đồng bộ source và kết quả từ các thành viên lên Git.

## Phụ lục — Tra cứu source code 

### A.1. Cây thư mục chính

```text
Lab3/
├── config.py
├── paths.py
├── main.py
├── data/
│   ├── raw_data/Mall_Customers.csv
│   ├── processed/customers_clean.csv
│   └── scripts/
│       ├── data_collection.py
│       ├── data_preprocessing.py
│       ├── eda.py
│       └── feature_engineering.py
├── model/algorithms/
│   ├── kmeans.py
│   ├── dbscan.py
│   └── hierarchical.py
├── scripts/
│   ├── run_clustering.py
│   ├── training.py
│   ├── evaluate.py
│   ├── cluster_handoff.py
│   ├── check_role_e.py
│   ├── final_report.py
│   ├── demo_web.py
│   └── image_segmentation.py
├── report/
│   ├── figures/
│   ├── eval_result/
│   ├── verification_v3/
│   └── final_evaluation/
├── images/{input,output}/
├── tests/
└── docs/
    ├── design/
    ├── ML_algorithms/
    └── lab/LAB3_REPORT.md
```

### A.2. Trách nhiệm các file quan trọng

| File | Chức năng |
|---|---|
| [config.py](../../config.py) | Khai báo tên cột, đặc trưng, seed cấu hình 42 |
| [paths.py](../../paths.py) | Quản lý đường dẫn |
| [data_collection.py](../../data/scripts/data_collection.py) | Đọc và kiểm tra dữ liệu gốc |
| [data_preprocessing.py](../../data/scripts/data_preprocessing.py) | Làm sạch, kiểm tra và lưu CSV |
| [eda.py](../../data/scripts/eda.py) | Thống kê, IQR, tương quan và biểu đồ |
| [feature_engineering.py](../../data/scripts/feature_engineering.py) | Chọn đặc trưng, chuẩn hóa và xuất CSV |
| [kmeans.py](../../model/algorithms/kmeans.py) | K-Means bằng sklearn, thử K và phân tích kết quả |
| [dbscan.py](../../model/algorithms/dbscan.py) | Phân cụm mật độ, thử tham số, vẽ đồ thị |
| [hierarchical.py](../../model/algorithms/hierarchical.py) | Phân cụm phân cấp, thử K/linkage, dendrogram |
| [training.py](../../scripts/training.py) | Điểm khởi chạy pipeline training |
| [run_clustering.py](../../scripts/run_clustering.py) | Gọi Feature Engineering, ba thuật toán và xuất nhãn |
| [image_segmentation.py](../../scripts/image_segmentation.py) | Phân cụm màu RGB và xuất ảnh |
| [evaluate.py](../../scripts/evaluate.py) | Kiểm tra nhãn, tính Silhouette, coverage và profile |
| [main.py](../../main.py) | Điều phối đánh giá và tạo báo cáo/demo |
| [demo_web.py](../../scripts/demo_web.py) | Sinh HTML tĩnh từ kết quả đánh giá |
| [final_report.py](../../scripts/final_report.py) | Sinh báo cáo tổng hợp tự động |

K-Means được khôi phục từ commit `114dded`, Image Segmentation từ `681456f`. Feature Engineering, điểm khởi chạy Training và kiểm thử ảnh được bổ sung trong đợt tích hợp cuối. Kết quả kiểm tra trên máy nhóm không còn file Python rỗng ngoài các `__init__.py` được loại khỏi phép kiểm tra.

