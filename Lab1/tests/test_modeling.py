"""Kiểm thử end-to-end phần C trên dữ liệu GIẢ (không cần email corpus)."""
from pathlib import Path
import os
from types import SimpleNamespace
import subprocess
import sys

import joblib
import pandas as pd
import pytest
from sklearn.naive_bayes import ComplementNB

from Lab1.scripts import training as exp
from Lab1.data.scripts.data_preprocessing import clean_text


def synthetic_splits(tmp_path):
    """Hai lớp riêng, câu khác nhau, không trùng clean_text giữa train/test."""
    train_rows, test_rows = [], []
    for label in (0, 1):
        for i in range(30):
            token = f"unique{i}"
            text = (f"weekly office agenda normal meeting project {token}" if label == 0 else
                    f"free cash reward winning bonus promotion {token}")
            train_rows.append((text, label))
        for i in range(10):
            token = f"testcase{i}"
            text = (f"business meeting summary office weekly {token}" if label == 0 else
                    f"cash giveaway free lottery promotion bonus {token}")
            test_rows.append((text, label))
    train, test = tmp_path / "train.csv", tmp_path / "test.csv"
    pd.DataFrame(train_rows, columns=["text", "label"]).to_csv(train, index=False)
    pd.DataFrame(test_rows, columns=["text", "label"]).to_csv(test, index=False)
    return train, test


def small_zoo():
    return {"complement_nb": (
        ComplementNB(),
        {"clf__alpha": [0.1], "tfidf__ngram_range": [(1, 1)], "tfidf__min_df": [1]},
    )}


def test_same_clean_text_used_by_modeling_and_data():
    assert exp.clean_text is clean_text
    assert exp.make_pipeline(ComplementNB()).named_steps["tfidf"].preprocessor is clean_text


def test_load_split_rejects_invalid_label(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["legitimate email", "spam email"], "label": [0, 2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="nhãn không hợp lệ"):
        exp.load_split(path)


def test_validate_splits_blocks_overlap(tmp_path):
    train, test = synthetic_splits(tmp_path)
    X_train, y_train = exp.load_split(train)
    X_test, y_test = exp.load_split(test)
    exp.validate_splits(X_train, y_train, X_test, y_test)
    X_test.iloc[0] = X_train.iloc[0]
    with pytest.raises(ValueError, match="trùng"):
        exp.validate_splits(X_train, y_train, X_test, y_test)


def test_end_to_end_modeling_reports_and_predict(tmp_path, monkeypatch):
    train, test = synthetic_splits(tmp_path)
    monkeypatch.setattr(exp, "model_zoo", small_zoo)
    out = tmp_path / "result"
    chosen, model, table = exp.run(SimpleNamespace(train=str(train), test=str(test),
                                                   out=str(out), jobs=1, model=str(out / "spam_model.joblib")))
    assert chosen == "complement_nb"
    assert len(table) == 1
    for name in ("model_results.md", "error_analysis.md", "spam_model.joblib",
                 "04_confusion_matrices.png", "05_roc_curves.png", "run_manifest.json"):
        assert (out / name).is_file(), f"Thiếu {name}"
    assert not "weekly office agenda" in (out / "error_analysis.md").read_text(encoding="utf-8")
    loaded = joblib.load(out / "spam_model.joblib")
    assert loaded.predict(["free reward and a cash bonus"])[0] in (0, 1)

    # Dự đoán ở tiến trình Python MỚI: kiểm tra model không bị pickle __main__.clean_text.
    command = [
    sys.executable,
    "-c",
    (
        "import sys, joblib; "
        "model = joblib.load(sys.argv[1]); "
        "print('Kết quả:', model.predict([sys.argv[2]])[0])"
    ),
    str(out / "spam_model.joblib"),
    "free reward cash bonus",
]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, f"Predict CLI error:\n{completed.stderr}"
    assert "Kết quả:" in completed.stdout


def test_project1_train_uses_same_zoo():
    from Lab1.scripts.training import model_zoo, make_pipeline

    models = model_zoo()

    assert {
        "naive_bayes",
        "complement_nb",
        "logistic",
        "svm",
    }.issubset(models)

    pipeline = make_pipeline(ComplementNB())

    assert pipeline.named_steps["tfidf"].preprocessor is clean_text

def test_show_errors_never_exposes_message_body():
    from Lab1.scripts.evaluate import show_errors
    text = pd.Series(["confidential secret address@example.com", "spam free cash now"])
    actual = pd.Series([0, 1])
    predicted = [1, 0]
    fp, fn = show_errors(text, actual, predicted)
    assert len(fp) == 1 and len(fn) == 1
    assert "text" not in fp.columns and "text" not in fn.columns
    assert {"length_words", "y", "pred"}.issubset(fp.columns)
