"""Đường dẫn thống nhất, tách dữ liệu của Project 1 khỏi các project khác."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "project1_spam"
PROCESSED_DIR = ROOT / "data" / "processed" / "project1_spam"
SPAM_CSV = RAW_DIR / "spam.csv"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
