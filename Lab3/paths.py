
from pathlib import Path

# Thư mục gốc của Lab3
LAB3_ROOT = Path(__file__).resolve().parent

# Đường dẫn dữ liệu
DATA_DIR = LAB3_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw_data"
PROCESSED_DIR = DATA_DIR / "processed"

# Đường dẫn dataset
RAW_DATA_PATH = RAW_DATA_DIR / "Mall_Customers.csv"
CLEAN_DATA_PATH = PROCESSED_DIR / "customers_clean.csv"

# Đường dẫn kết quả
REPORT_DIR = LAB3_ROOT / "report"
FIGURES_DIR = REPORT_DIR / "figures"
EVAL_RESULT_DIR = REPORT_DIR / "eval_result"
