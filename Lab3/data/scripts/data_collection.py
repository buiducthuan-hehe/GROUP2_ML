
"""
LAB 3 - DATA COLLECTION
Role A: Data Engineer

Mục tiêu:
1. Đọc Mall_Customers.csv.
2. Kiểm tra cấu trúc dữ liệu.
3. Kiểm tra các cột bắt buộc.
4. Thống kê dữ liệu ban đầu.
5. Phát hiện missing values và duplicates.

Lưu ý:
File này không chỉnh sửa dữ liệu gốc.
"""

import pandas as pd

from Lab3.config import REQUIRED_COLUMNS
from Lab3.paths import RAW_DATA_PATH


def load_dataset(path=RAW_DATA_PATH):
    """
    Đọc dữ liệu khách hàng từ CSV.

    Input:
        path: đường dẫn CSV

    Output:
        DataFrame chứa dữ liệu gốc
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy dataset: {path}"
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Dataset đang trống.")

    return df


def validate_columns(df):
    """
    Kiểm tra các cột bắt buộc có tồn tại.
    """
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Thiếu các cột: {missing_columns}"
        )

    return True


def inspect_dataset(df):
    """
    Khám phá cấu trúc dữ liệu ban đầu.
    """
    print("\n========== DATASET OVERVIEW ==========")

    print("\n[1] Kích thước dataset:")
    print(f"Số dòng: {df.shape[0]}")
    print(f"Số cột: {df.shape[1]}")

    print("\n[2] Danh sách các cột:")
    print(df.columns.tolist())

    print("\n[3] Năm dòng dữ liệu đầu tiên:")
    print(df.head())

    print("\n[4] Kiểu dữ liệu:")
    print(df.dtypes)

    print("\n[5] Thống kê mô tả:")
    print(df.describe(include="all"))

    print("\n[6] Missing values:")
    print(df.isnull().sum())

    print("\n[7] Duplicate rows:")
    print(df.duplicated().sum())

    print("\n[8] Duplicate CustomerID:")
    print(df["CustomerID"].duplicated().sum())

    print("\n[9] Số giá trị khác nhau:")
    print(df.nunique())

    print("\n========== END OF REPORT ==========")


def main():
    print("LAB 3 - CUSTOMER DATA COLLECTION")

    # Bước 1: Đọc dữ liệu
    df = load_dataset()

    # Bước 2: Kiểm tra cấu trúc
    validate_columns(df)

    # Bước 3: Phân tích ban đầu
    inspect_dataset(df)

    print("\nDataset đã được đọc và kiểm tra cấu trúc.")


if __name__ == "__main__":
    main()
