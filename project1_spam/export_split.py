"""Xuất cùng phép chia train/test với train.py để phục vụ EDA và kiểm tra."""
import pandas as pd

from project1_spam.data import load_data, split_data
from project1_spam.paths import SPAM_CSV, PROCESSED_DIR, TRAIN_CSV, TEST_CSV


def main():
    df = load_data(str(SPAM_CSV))
    X_train, X_test, y_train, y_test = split_data(df)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.DataFrame({"text": X_train.to_numpy(), "label": y_train.to_numpy()})
    test = pd.DataFrame({"text": X_test.to_numpy(), "label": y_test.to_numpy()})
    train.to_csv(TRAIN_CSV, index=False, encoding="utf-8-sig")
    test.to_csv(TEST_CSV, index=False, encoding="utf-8-sig")
    print(f"Train: {len(train)} mẫu -> {TRAIN_CSV}")
    print(f"Test:  {len(test)} mẫu -> {TEST_CSV}")
    print(f"Tổng: {len(train) + len(test)} mẫu")
    print("Lưu ý: train.py vẫn đọc CSV gốc rồi chia theo cùng SEED.")


if __name__ == "__main__":
    main()
