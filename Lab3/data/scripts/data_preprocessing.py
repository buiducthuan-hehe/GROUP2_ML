
"""
LAB 3 - DATA PREPROCESSING
Role A: Data Engineer

Mục tiêu:
- Chuẩn hóa tên cột.
- Kiểm tra và chuyển kiểu dữ liệu.
- Xử lý giá trị thiếu và dữ liệu không hợp lệ.
- Loại bỏ các bản ghi trùng lặp.
- Giữ lại outliers thu nhập hợp lệ.
- Xuất dữ liệu sạch cho người B.

Lưu ý:
Không áp dụng StandardScaler, MinMaxScaler
hoặc huấn luyện mô hình tại bước này.
"""

import pandas as pd

from Lab3.config import COLUMN_MAPPING, FEATURE_COLUMNS
from Lab3.paths import CLEAN_DATA_PATH
from Lab3.data.scripts.data_collection import (
    load_dataset,
    validate_columns,
)


def clean_customer_data(df):
    """
    Input: DataFrame dữ liệu khách hàng gốc.
    Output: DataFrame đã làm sạch.
    """
    df = df.copy()

    # 1. Kiểm tra cấu trúc dữ liệu đầu vào
    validate_columns(df)

    # 2. Đổi tên cột theo quy ước chung
    df = df.rename(columns=COLUMN_MAPPING)

    # 3. Chuyển các đặc trưng thành kiểu số
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 4. Chuẩn hóa giá trị giới tính
    df["gender"] = (
        df["gender"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    df["gender"] = df["gender"].replace({
        "male": "Male",
        "female": "Female",
    })

    # Giá trị giới tính khác Male/Female được xem
    # là không hợp lệ trong dataset này.
    df.loc[
        ~df["gender"].isin(["Male", "Female"]),
        "gender"
    ] = pd.NA

    # 5. Kiểm tra mã khách hàng
    df["customer_id"] = pd.to_numeric(
        df["customer_id"],
        errors="coerce"
    )

    # 6. Loại những dòng thiếu dữ liệu bắt buộc
    required = ["customer_id", "gender"] + FEATURE_COLUMNS
    df = df.dropna(subset=required)

    # 7. Loại dòng trùng và ID trùng
    df = df.drop_duplicates()
    df = df.drop_duplicates(
        subset=["customer_id"],
        keep="first"
    )

    # 8. Kiểm tra miền giá trị hợp lệ
    df = df[
        (df["customer_id"] > 0)
        & df["age"].between(0, 120)
        & (df["annual_income"] >= 0)
        & df["spending_score"].between(1, 100)
    ]

    # 9. Loại ID, tuổi không nguyên
    df = df[
        (df["customer_id"] % 1 == 0)
        & (df["age"] % 1 == 0)
    ]

    df["customer_id"] = df["customer_id"].astype(int)
    df["age"] = df["age"].astype(int)

    # 10. Sắp xếp cột thống nhất
    columns = [
        "customer_id",
        "gender",
        "age",
        "annual_income",
        "spending_score",
    ]

    df = df[columns].reset_index(drop=True)

    return df


def validate_clean_data(df):
    """Kiểm tra dữ liệu sau làm sạch."""
    required = ["customer_id", "gender"] + FEATURE_COLUMNS

    assert list(df.columns) == required
    assert not df.empty, "Dataset sau xử lý bị rỗng"
    assert df[required].isnull().sum().sum() == 0
    assert df["customer_id"].is_unique
    assert not df.duplicated().any()

    assert df["age"].between(0, 120).all()
    assert (df["annual_income"] >= 0).all()
    assert df["spending_score"].between(1, 100).all()
    assert df["gender"].isin(["Male", "Female"]).all()

    return True


def main():
    print("LAB 3 - DATA PREPROCESSING")

    # Đọc dữ liệu gốc
    raw_df = load_dataset()
    print("\nOriginal shape:", raw_df.shape)

    # Làm sạch dữ liệu
    clean_df = clean_customer_data(raw_df)
    print("Cleaned shape:", clean_df.shape)

    removed = len(raw_df) - len(clean_df)
    print("Removed records:", removed)

    # Kiểm tra chất lượng
    validate_clean_data(clean_df)

    # Xuất dữ liệu sạch
    CLEAN_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    clean_df.to_csv(
        CLEAN_DATA_PATH,
        index=False
    )

    print("\nCleaned data preview:")
    print(clean_df.head())

    print("\nMissing values:")
    print(clean_df.isnull().sum())

    print("\nSaved to:", CLEAN_DATA_PATH)
    print("DATA PREPROCESSING COMPLETED")


if __name__ == "__main__":
    main()
