
"""Kiểm thử cơ bản các thành phần của Lab1."""

import joblib

from Lab1.config import SEED
from Lab1.paths import TRAIN_CSV, TEST_CSV, DEFAULT_MODEL
from Lab1.data.scripts.data_preprocessing import clean_text
from Lab1.data.scripts.feature_engineering import make_vectorizer
from Lab1.model.algorithms import model_zoo
from Lab1.scripts.training import make_pipeline, load_split


def test_config():
    """Kiểm tra cấu hình SEED."""
    assert SEED == 42


def test_preprocessing():
    """Kiểm tra làm sạch nội dung email."""
    text = "<b>FREE PRIZE!!!</b>"
    assert clean_text(text) == "free prize!!!"


def test_model_zoo():
    """Kiểm tra đủ bốn thuật toán."""
    models = model_zoo()

    assert set(models.keys()) == {
        "naive_bayes",
        "complement_nb",
        "logistic",
        "svm",
    }


def test_pipeline():
    """Kiểm tra Pipeline có TF-IDF và classifier."""
    clf = model_zoo()["complement_nb"][0]
    pipeline = make_pipeline(clf)

    assert list(pipeline.named_steps.keys()) == [
        "tfidf",
        "clf",
    ]


def test_train_test_data(tmp_path):
    import pandas as pd
    from Lab1.scripts.data_preparation import load_data, split_data

    rows = pd.DataFrame({
        "text": (
            [f"normal office message {i}" for i in range(20)]
            + [f"free prize promotion {i}" for i in range(20)]
        ),
        "label": [0] * 20 + [1] * 20,
    })

    path = tmp_path / "emails.csv"
    rows.to_csv(path, index=False)

    df = load_data(str(path))
    X_train, X_test, y_train, y_test = split_data(df)

    assert len(X_train) == 32
    assert len(X_test) == 8
    assert len(y_train) == 32
    assert len(y_test) == 8
    assert len(X_test) > 0


def test_saved_model_predict(tmp_path):
    import pandas as pd
    import joblib

    from Lab1.scripts.training import make_pipeline
    from Lab1.model.algorithms import model_zoo

    X = pd.Series(
        [
            "free cash prize winner",
            "office meeting tomorrow",
        ] * 10
    )
    y = pd.Series([1, 0] * 10)

    model = make_pipeline(
        model_zoo()["complement_nb"][0]
    )

    model.fit(X, y)

    model_path = tmp_path / "test_model.joblib"
    joblib.dump(model, model_path)

    loaded = joblib.load(model_path)

    predictions = loaded.predict([
        "Congratulations you won a prize",
        "Please join the office meeting",
    ])

    assert len(predictions) == 2
    assert set(predictions).issubset({0, 1})
