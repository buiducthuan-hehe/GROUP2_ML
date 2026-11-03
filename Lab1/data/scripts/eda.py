"""Kiểm kê chất lượng dữ liệu và kiểm tra phép chia Train/Test."""
import pandas as pd

from Lab1.scripts.data_preparation import LABEL_MAP, load_data, split_data
from Lab1.paths import SPAM_CSV
from Lab1.data.scripts.data_preprocessing import clean_text


def main():
    raw = pd.read_csv(SPAM_CSV)
    print("=== NGUỒN DỮ LIỆU ===")
    print(f"Đường dẫn: {SPAM_CSV}")
    print(f"Số dòng ban đầu: {len(raw)}; cột: {raw.columns.tolist()}")

    df = raw[["text", "label"]].copy()
    missing = int(df.isna().any(axis=1).sum())
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    blank = int(df["text"].eq("").sum())
    df = df[df["text"].ne("")].copy()

    labels = df["label"].astype(str).str.strip().str.lower()
    unknown_labels = sorted(set(labels) - set(LABEL_MAP))
    df["key"] = df["text"].map(clean_text)
    blank_after_cleaning = int(df["key"].eq("").sum())
    df = df[df["key"].ne("")].copy()
    repeated_after_normalizing = int(df.duplicated(subset=["key"]).sum())
    conflicts = int(df.assign(label=labels.reindex(df.index).map(LABEL_MAP))
                    .groupby("key")["label"].nunique().gt(1).sum())

    print("\n=== KIỂM TRA CHẤT LƯỢNG ===")
    print(f"Dòng có ô thiếu: {missing}")
    print(f"Văn bản rỗng/chỉ có khoảng trắng: {blank}")
    print(f"Văn bản rỗng sau clean_text: {blank_after_cleaning}")
    print(f"Dòng trùng theo văn bản đã chuẩn hóa: {repeated_after_normalizing}")
    print(f"Nhãn lạ: {unknown_labels}")
    print(f"Văn bản có nhãn mâu thuẫn: {conflicts}")

    if unknown_labels or conflicts:
        print("CẦN SỬA DỮ LIỆU: Không tự động tiếp tục chia Train/Test.")
        return

    clean = load_data(str(SPAM_CSV))
    X_train, X_test, y_train, y_test = split_data(clean)
    train_keys = set(X_train.map(clean_text))
    test_keys = set(X_test.map(clean_text))

    print("\n=== SAU LỌC & CHIA TRAIN/TEST ===")
    print(f"Số mẫu hợp lệ: {len(clean)}; số mẫu giảm: {len(raw) - len(clean)}")
    print(f"Tỷ lệ nhãn toàn bộ: {clean['label'].value_counts(normalize=True).sort_index().round(4).to_dict()}")
    print(f"Train: {len(X_train)}, nhãn: {y_train.value_counts().sort_index().to_dict()}")
    print(f"Test:  {len(X_test)}, nhãn: {y_test.value_counts().sort_index().to_dict()}")
    print(f"Nội dung chuẩn hóa bị lặp giữa Train/Test: {len(train_keys & test_keys)}")
    assert not (train_keys & test_keys), "Cảnh báo: rò rỉ văn bản giữa train và test!"


if __name__ == "__main__":
    main()
