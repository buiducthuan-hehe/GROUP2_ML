"""Nạp, làm sạch và chia dữ liệu cho bài dự đoán doanh số."""
import pandas as pd
from sklearn.model_selection import train_test_split

from common.utils import SEED


def load_data(path: str, date_col: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col])
    return df


def clean_data(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Bỏ dòng thiếu mục tiêu, bỏ trùng. TODO: xử lý outlier theo dữ liệu thật
    và GHI LẠI lý do trong báo cáo."""
    df = df.dropna(subset=[target]).drop_duplicates()
    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame, target: str, date_col: str | None = None,
               test_size: float = 0.2):
    """Có cột ngày -> chia THEO THỜI GIAN. Không có -> chia ngẫu nhiên."""
    if date_col:
        df = df.sort_values(date_col)
        cut = int(len(df) * (1 - test_size))
        train, test = df.iloc[:cut], df.iloc[cut:]
    else:
        train, test = train_test_split(df, test_size=test_size, random_state=SEED)
    return (train.drop(columns=[target]), test.drop(columns=[target]),
            train[target], test[target])
