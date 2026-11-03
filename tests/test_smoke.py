"""Kiểm tra nhanh: mã nguồn chạy được trên dữ liệu giả (không cần dataset thật)."""
import numpy as np
import pandas as pd

from Lab1.data.scripts.data_preprocessing import clean_text
from Lab1.scripts.training import make_pipeline
from Lab1.model.algorithms import model_zoo
from project2_sales.features import make_preprocessor


def test_clean_text():
    assert clean_text("<b>FREE</b> Win $$$!!") == "free win $$$!!"


def test_spam_pipeline_fits():
    X = pd.Series(
        ["win free money now", "meeting at 3pm tomorrow"] * 20
    )
    y = pd.Series([1, 0] * 20)

    for name, (model, grid) in model_zoo().items():
        pipeline = make_pipeline(model)
        pipeline.fit(X, y)

        predictions = pipeline.predict(X)

        assert len(predictions) == len(X)
        

def test_sales_preprocessor():
    df = pd.DataFrame({"price": [1.0, 2.0, np.nan], "cat": ["a", "b", "a"]})
    out = make_preprocessor(["price"], ["cat"]).fit_transform(df)
    assert out.shape[0] == 3
