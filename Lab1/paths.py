
"""Quản lý tất cả đường dẫn của Project 1 - Lab1."""

from pathlib import Path

# Thư mục chính của Lab1
ROOT = Path(__file__).resolve().parent

# Dữ liệu
RAW_DIR = ROOT / "data" / "raw_data"
ANNOTATION_DIR = ROOT / "data" / "data_annotation"

SPAM_CSV = RAW_DIR / "spam.csv"
TRAIN_CSV = ANNOTATION_DIR / "train.csv"
TEST_CSV = ANNOTATION_DIR / "test.csv"

# Mô hình đã huấn luyện
MODEL_DIR = ROOT / "model" / "saved_models"
DEFAULT_MODEL = ROOT / "model" / "saved_models" / "spam_model.joblib"

# Báo cáo và kết quả
DEFAULT_OUT = ROOT / "report" / "eval_result"

# Notebook và tài liệu
DOCS_DIR = ROOT / "docs"
