
# LAB 3 – DATA PREPROCESSING REPORT

## 1. Tổng quan

- Project: Customer Segmentation
- Dataset: Mall Customer Segmentation
- Nguồn: Kaggle – vjchoudhary7
- Số lượng: 200 khách hàng
- Số cột: 5
- Vai trò: A – Data Collection, EDA & Preprocessing

## 2. Đặc trưng dữ liệu

| Feature | Description |
|---|---|
| CustomerID | Mã khách hàng |
| Gender | Giới tính |
| Age | Tuổi |
| Annual Income (k$) | Thu nhập năm (nghìn USD) |
| Spending Score (1-100) | Điểm chi tiêu |

## 3. Kết quả Data Exploration

- Missing values: 0
- Duplicate rows: 0
- Duplicate CustomerID: 0
- Age: 18–70
- Annual Income: 15–137 k$
- Spending Score: 1–99

### Outlier Detection (IQR)

- Age: 0 outliers
- Annual Income: 2 outliers
- Spending Score: 0 outliers

Quyết định: Giữ lại 2 outliers thu nhập vì chưa
có bằng chứng đây là dữ liệu sai. Chúng có thể
đại diện cho khách hàng thu nhập cao.

### Correlation

- Age vs Annual Income: -0.0124
- Age vs Spending Score: -0.3272
- Annual Income vs Spending Score: 0.0099

Nhận xét:
Tuổi có tương quan âm với điểm chi tiêu.
Thu nhập và điểm chi tiêu gần như không
có tương quan tuyến tính trong dữ liệu này.

## 4. Data Preprocessing

Các bước xử lý:
1. Kiểm tra cấu trúc dataset.
2. Chuẩn hóa tên cột sang snake_case.
3. Chuyển các đặc trưng số về kiểu phù hợp.
4. Chuẩn hóa giá trị Gender.
5. Xử lý missing values.
6. Loại bỏ bản ghi trùng và giá trị không hợp lệ.
7. Giữ lại outliers thu nhập hợp lệ.
8. Xuất customers_clean.csv.

Kết quả:
- Dữ liệu đầu vào: 200 dòng, 5 cột
- Dữ liệu sau xử lý: 200 dòng, 5 cột
- Số dòng bị loại: 0
- Missing values sau xử lý: 0

## 5. Unit Testing

Kiểm thử bằng pytest:

- Valid data: PASSED
- Missing values: PASSED
- Duplicate customers: PASSED
- Invalid age: PASSED
- Invalid spending score: PASSED
- High income preservation: PASSED

Tổng cộng: 6/6 tests passed.

## 6. Bàn giao cho thành viên B

Input:
Lab3/data/processed/customers_clean.csv

Các cột:
- customer_id
- gender
- age
- annual_income
- spending_score

Đặc trưng phân cụm ban đầu:
- age
- annual_income
- spending_score

CustomerID chỉ dùng để định danh,
không được đưa vào thuật toán tính khoảng cách.

Gender được giữ lại để phục vụ phân tích,
chưa được sử dụng làm đặc trưng phân cụm.

Thành viên B chịu trách nhiệm:
- Feature Scaling
- K-Means Clustering
- Elbow Method
- Lựa chọn K
- Xuất kết quả phân cụm

## 7. Cách chạy

Từ thư mục gốc GROUP2_ML:

python -m Lab3.data.scripts.data_collection
python -m Lab3.data.scripts.eda
python -m Lab3.data.scripts.data_preprocessing
python -m pytest Lab3/tests/test_data.py -v
