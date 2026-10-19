"""Dự đoán doanh số cho kịch bản mới bằng mô hình đã lưu."""
import joblib
import pandas as pd

from common.utils import ROOT

MODEL_PATH = ROOT / "project2_sales" / "models" / "sales_model.joblib"


def predict_sales(scenario: dict, model_path=MODEL_PATH) -> float:
    """scenario: dict các đặc trưng, ví dụ {'price': 20, 'category': 'toys', ...}"""
    model = joblib.load(model_path)
    return float(model.predict(pd.DataFrame([scenario]))[0])
