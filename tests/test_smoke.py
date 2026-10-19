"""Kiểm tra nhanh: mã nguồn chạy được trên dữ liệu giả (không cần dataset thật)."""
import numpy as np
import pandas as pd

from project1_spam.preprocess import clean_text
from project1_spam.train import build_pipeline, MODELS as M1
from project2_sales.features import make_preprocessor


def test_clean_text():
    assert clean_text("<b>FREE</b> Win $$$!!") == "free win $$$!!"


def test_spam_pipeline_fits():
    X = pd.Series(["win free money now", "meeting at 3pm tomorrow"] * 20)
    y = pd.Series([1, 0] * 20)
    for model in M1.values():
        pipe = build_pipeline(model).fit(X, y)
        assert len(pipe.predict(X)) == len(X)


def test_sales_preprocessor():
    df = pd.DataFrame({"price": [1.0, 2.0, np.nan], "cat": ["a", "b", "a"]})
    out = make_preprocessor(["price"], ["cat"]).fit_transform(df)
    assert out.shape[0] == 3
