"""Kiểm tra nguồn dữ liệu và Train/Test có còn khớp sau khi sửa corpus không.

Chạy: python -m project1_spam.verify_project
Không cần mô hình hoặc nội dung email nhạy cảm trong output.
"""
import pandas as pd

from project1_spam.data import load_data, split_data
from project1_spam.paths import SPAM_CSV, TRAIN_CSV, TEST_CSV
from project1_spam.preprocess import clean_text
from spam_experiment import load_split, validate_splits


def main():
    files = [SPAM_CSV, TRAIN_CSV, TEST_CSV]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(
            "Thiếu file dữ liệu: " + ", ".join(missing) +
            ". Chạy prepare_dataset và export_split trước."
        )

    X_train, y_train = load_split(TRAIN_CSV)
    X_test, y_test = load_split(TEST_CSV)
    validate_splits(X_train, y_train, X_test, y_test)

    df = load_data(str(SPAM_CSV))
    expected = split_data(df)
    observed = (X_train, X_test, y_train, y_test)
    for exp, obs, title in zip(expected, observed,
                               ("X_train", "X_test", "y_train", "y_test")):
        if exp.reset_index(drop=True).tolist() != obs.reset_index(drop=True).tolist():
            raise ValueError(f"{title} KHÔNG khớp dữ liệu nguồn. Chạy lại export_split.")
    print("PASS: CSV nguồn và Train/Test khớp tuyệt đối theo cùng seed và thứ tự.")
    print(f"Tổng: {len(df)}; Train: {len(X_train)}; Test: {len(X_test)}")
    print(f"Train ham/spam: {(y_train == 0).sum()}/{(y_train == 1).sum()}")
    print(f"Test ham/spam: {(y_test == 0).sum()}/{(y_test == 1).sum()}")
    print("Không có nội dung trùng giữa Train/Test sau clean_text.")


if __name__ == "__main__":
    main()
