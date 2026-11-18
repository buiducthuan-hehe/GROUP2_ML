
"""
LAB 2 - DATA COLLECTION
Đọc và kiểm tra dataset Store Sales từ Kaggle.
Chưa làm sạch hoặc thay đổi dữ liệu gốc.
"""

from pathlib import Path
import pandas as pd

# Xác định vị trí thư mục dữ liệu gốc
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw_data"

# Danh sách các file dữ liệu bắt buộc
REQUIRED_FILES = {
    "train": ["id", "date", "store_nbr", "family", "sales", "onpromotion"],
    "test": ["id", "date", "store_nbr", "family", "onpromotion"],
    "stores": ["store_nbr", "city", "state", "type", "cluster"],
    "transactions": ["date", "store_nbr", "transactions"],
    "holidays_events": ["date", "type", "locale", "locale_name", "description", "transferred"],
    "oil": ["date", "dcoilwtico"],
}


def check_files():
    """Kiểm tra các file CSV đã được tải đầy đủ chưa."""
    print("\n=== 1. KIỂM TRA FILE ===")

    for name in REQUIRED_FILES:
        path = RAW_DIR / f"{name}.csv"

        if not path.is_file():
            raise FileNotFoundError(f"Thiếu file: {path}")

        print(f"[OK] {name}.csv")

    print("Đã tìm thấy tất cả file bắt buộc.")


def load_dataset(name, nrows=None):
    """Đọc dữ liệu CSV và kiểm tra các cột cần thiết."""
    if name not in REQUIRED_FILES:
        raise ValueError(f"Dataset không hợp lệ: {name}")

    path = RAW_DIR / f"{name}.csv"

    df = pd.read_csv(path, nrows=nrows)

    missing_columns = [
        col for col in REQUIRED_FILES[name]
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name}.csv thiếu cột: {missing_columns}"
        )

    return df


def inspect_dataset(df, name):
    """Thống kê sơ bộ về chất lượng dữ liệu."""
    print(f"\n=== 2. PHÂN TÍCH: {name.upper()} ===")

    print("Số dòng:", df.shape[0])
    print("Số cột:", df.shape[1])
    print("Tên cột:", df.columns.tolist())

    print("\nKiểu dữ liệu:")
    print(df.dtypes.to_string())

    print("\nGiá trị thiếu:")
    print(df.isna().sum().to_string())

    print("\nSố dòng trùng:", df.duplicated().sum())

    print("\n5 dòng đầu:")
    print(df.head().to_string(index=False))


def main():
    """Điểm bắt đầu của chương trình kiểm tra dữ liệu."""
    print("LAB 2 - STORE SALES DATA AUDIT")
    print("Thư mục dữ liệu:", RAW_DIR)

    check_files()

    # Đọc mẫu trước để tránh tốn RAM
    train = load_dataset("train", nrows=10000)
    inspect_dataset(train, "train (10.000 dòng đầu)")

    # Các bảng phụ nhỏ hơn
    for name in ["stores", "oil", "holidays_events"]:
        df = load_dataset(name)
        inspect_dataset(df, name)

    print("\n[OK] Hoàn thành kiểm tra sơ bộ.")


if __name__ == "__main__":
    main()
