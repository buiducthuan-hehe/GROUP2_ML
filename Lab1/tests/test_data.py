"""Kiểm tra riêng Data & Preprocessing của Project 1."""
import pandas as pd
import pytest

from Lab1.scripts.data_preparation import load_data, split_data
from Lab1.data.scripts.data_preprocessing import clean_text
from Lab1.data.scripts.feature_engineering import make_vectorizer


def test_clean_text_keeps_symbols_in_cleaned_string():
    assert clean_text("<b>FREE</b> Win $$$!!") == "free win $$$!!"


def test_load_data_validates_and_deduplicates(tmp_path):
    raw = pd.DataFrame({
        "content": ["BUY NOW", "buy now", "Meeting tomorrow", "Project update", "", None],
        "target": ["spam", "SPAM", "ham", "ham", "ham", "spam"],
    })
    path = tmp_path / "toy.csv"
    raw.to_csv(path, index=False)
    out = load_data(str(path), "content", "target")
    assert len(out) == 3
    assert sorted(out["label"].tolist()) == [0, 0, 1]
    assert out["text"].notna().all()


def test_conflicting_labels_are_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["WIN free", "win FREE"], "label": ["spam", "ham"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="hai nhãn"):
        load_data(str(path))


def test_invalid_numeric_labels_are_rejected(tmp_path):
    path = tmp_path / "bad_labels.csv"
    pd.DataFrame({"text": ["one", "two"], "label": [0, 2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Nhãn không hợp lệ"):
        load_data(str(path))


def test_split_is_stratified_and_reproducible():
    df = pd.DataFrame({
        "text": [f"ham email {i}" for i in range(40)] + [f"spam email {i}" for i in range(20)],
        "label": [0] * 40 + [1] * 20,
    })
    Xtr, Xte, ytr, yte = split_data(df)
    Xtr2, Xte2, _, _ = split_data(df)
    assert (len(Xtr), len(Xte)) == (48, 12)
    assert (int(ytr.sum()), int(yte.sum())) == (16, 4)
    assert Xtr.index.equals(Xtr2.index) and Xte.index.equals(Xte2.index)
    assert set(Xtr) & set(Xte) == set()


def test_vectorizer_can_fit_on_train_only():
    vectorizer = make_vectorizer()
    X = vectorizer.fit_transform(["free money today", "meeting on monday"])
    assert X.shape[0] == 2
