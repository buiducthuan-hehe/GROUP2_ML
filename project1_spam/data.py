"""Nạp và chia dữ liệu cho bài phân loại spam."""
import pandas as pd
from sklearn.model_selection import train_test_split

from common.utils import SEED


def load_data(path: str, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    """Đọc CSV, giữ 2 cột văn bản/nhãn, bỏ dòng thiếu và trùng.

    Nhãn nên là 0/1 (1 = spam). Nếu nhãn là chữ 'spam'/'ham' thì đổi tại đây.
    """
    df = pd.read_csv(path)[[text_col, label_col]].rename(
        columns={text_col: "text", label_col: "label"}
    )
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    if not pd.api.types.is_numeric_dtype(df["label"]):  # nhãn dạng chữ -> 0/1
        # TODO: chỉnh bảng ánh xạ nếu dữ liệu của bạn dùng tên nhãn khác
        df["label"] = df["label"].astype(str).str.strip().str.lower().map({"spam": 1, "ham": 0})
        if df["label"].isna().any():
            raise ValueError("Có nhãn không phải 'spam'/'ham'. Hãy sửa ánh xạ trong load_data().")
    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2):
    """Chia train/test, giữ nguyên tỉ lệ spam/ham (stratify)."""
    return train_test_split(
        df["text"], df["label"],
        test_size=test_size, stratify=df["label"], random_state=SEED,
    )
