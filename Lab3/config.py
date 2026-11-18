
# Cấu hình chung cho Lab3

DATASET_NAME = "Mall Customers"
RANDOM_STATE = 42

# Các cột bắt buộc trong dataset gốc
REQUIRED_COLUMNS = [
    "CustomerID",
    "Gender",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)",
]

# Tên các đặc trưng sau tiền xử lý
FEATURE_COLUMNS = [
    "age",
    "annual_income",
    "spending_score",
]

# Ánh xạ tên cột sang tên thống nhất
COLUMN_MAPPING = {
    "CustomerID": "customer_id",
    "Gender": "gender",
    "Age": "age",
    "Annual Income (k$)": "annual_income",
    "Spending Score (1-100)": "spending_score",
}
