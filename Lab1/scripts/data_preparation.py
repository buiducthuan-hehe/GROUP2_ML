"""Nạp dữ liệu spam và chia Train/Test (80/20). API giữ nguyên cho train.py."""
import pandas as pd
from sklearn.model_selection import train_test_split

from Lab1.config import SEED
from Lab1.data.scripts.data_preprocessing import clean_text

LABEL_MAP = {"spam": 1, "ham": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}


def load_data(path: str, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    """Đọc CSV, kiểm tra nhãn, loại thiếu/rỗng và bản ghi tương đương.

    Dùng cùng clean_text với TF-IDF để tránh cùng một văn bản sau chuẩn hóa
    xuất hiện ở cả Train và Test. Nếu một văn bản có nhãn mâu thuẫn, báo lỗi
    để người thực hiện kiểm tra nguồn thay vì âm thầm chọn nhãn.
    """
    source = pd.read_csv(path)
    if text_col == label_col:
        raise ValueError("Cột văn bản và cột nhãn phải khác nhau.")
    missing_cols = [c for c in (text_col, label_col) if c not in source.columns]
    if missing_cols:
        raise ValueError(f"Thiếu cột trong CSV: {missing_cols}. Có: {source.columns.tolist()}")

    df = source[[text_col, label_col]].copy()
    df.columns = ["text", "label"]
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].ne("")].copy()

    labels = df["label"].astype(str).str.strip().str.lower()
    df["label"] = labels.map(LABEL_MAP)
    if df["label"].isna().any():
        bad = sorted(labels[df["label"].isna()].unique().tolist())
        raise ValueError(f"Nhãn không hợp lệ {bad[:10]}. Chỉ chấp nhận spam/ham hoặc 1/0.")
    df["label"] = df["label"].astype(int)

    df["_text_key"] = df["text"].map(clean_text)
    df = df[df["_text_key"].ne("")].copy()
    conflicts = df.groupby("_text_key")["label"].nunique()
    n_conflicts = int(conflicts.gt(1).sum())
    if n_conflicts:
        raise ValueError(
            f"Có {n_conflicts} nội dung email tương đương nhưng gán hai nhãn khác nhau. "
            "Hãy kiểm tra/giải quyết dữ liệu gốc trước khi huấn luyện."
        )
    df = df.drop_duplicates(subset=["_text_key"]).drop(columns=["_text_key"])
    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame, test_size: float = 0.2):
    """Chia phân tầng (stratify), cố định seed để tái lập kết quả."""
    return train_test_split(
        df["text"], df["label"],
        test_size=test_size, stratify=df["label"], random_state=SEED,
    )
