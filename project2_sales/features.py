"""Feature engineering và pipeline tiền xử lý."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def add_date_features(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Tạo đặc trưng từ ngày: tháng, quý, thứ, cuối tuần."""
    d = df[date_col]
    return df.assign(
        month=d.dt.month, quarter=d.dt.quarter,
        dayofweek=d.dt.dayofweek, is_weekend=(d.dt.dayofweek >= 5).astype(int),
    )  # TODO: thêm cờ ngày lễ, độ phổ biến sản phẩm, chi quảng cáo... nếu có dữ liệu


def make_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    """Số: điền trung vị + chuẩn hóa. Phân loại: điền mode + one-hot.
    Đặt trong Pipeline để chỉ fit trên train (tránh data leakage)."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])

from sklearn.base import BaseEstimator, TransformerMixin
class DateFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, date_col=None): self.date_col=date_col
    def fit(self, X, y=None): return self
    def transform(self, X):
        X=X.copy()
        if self.date_col:
            X[self.date_col]=pd.to_datetime(X[self.date_col],errors='raise')
            X=add_date_features(X,self.date_col).drop(columns=self.date_col)
        return X

from sklearn.base import RegressorMixin
class LagBaseline(RegressorMixin, BaseEstimator):
    def fit(self,X,y=None): return self
    def predict(self,X): return X['lag_1'].to_numpy(dtype=float)
