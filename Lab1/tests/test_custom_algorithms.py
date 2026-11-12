"""Tests bang du lieu gia lap; khong can spam.csv / joblib."""
import numpy as np
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from Lab1.model.algorithms import model_zoo
from Lab1.model.algorithms.multinomial_nb import MyMultinomialNB
from Lab1.model.algorithms.complement_nb import MyComplementNB
from Lab1.model.algorithms.logistic_regression import MyLogisticRegression
from Lab1.model.algorithms.svm import MyLinearSVM


@pytest.fixture
def toy():
    X = sparse.csr_matrix([[2, 0, 0], [3, 0, 1], [1, 0, 0],
                           [0, 2, 0], [0, 3, 1], [0, 1, 0]], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1])
    return X, y


@pytest.mark.parametrize("est", [MyMultinomialNB(), MyComplementNB(),
    MyLogisticRegression(max_iter=500), MyLinearSVM(max_iter=500)])
def test_fit_predict_and_clone(toy, est):
    X, y = toy
    est = clone(est).fit(X, y)
    assert np.array_equal(est.predict(X), y)
    assert est.predict(X).shape == (6,)


def test_model_zoo_gridsearch():
    texts = (["great meeting tomorrow", "team project notes", "project discussion today",
              "please meet the team", "meeting report attached", "review work notes"] +
             ["claim free prize now", "win free cash prize", "urgent reward cash",
              "claim your reward", "free prize winner", "cash offer today"])
    y = np.array([0] * 6 + [1] * 6)
    for name, (clf, _) in model_zoo().items():
        grid = {"clf__alpha": [0.1, 1.0]} if name in {"naive_bayes", "complement_nb"} else {"clf__C": [0.5, 1.0]}
        model = Pipeline([("tfidf", TfidfVectorizer()), ("clf", clf)])
        search = GridSearchCV(model, grid, cv=StratifiedKFold(3, shuffle=True, random_state=42), scoring="f1")
        search.fit(texts, y)
        assert search.predict(texts).shape == (12,)


def test_negative_nb_features_rejected(toy):
    X, y = toy
    bad = X.toarray()
    bad[0, 0] = -1
    for est in (MyMultinomialNB(), MyComplementNB()):
        with pytest.raises(ValueError):
            est.fit(bad, y)


def test_different_feature_dimensions_rejected(toy):
    X, y = toy
    for est in (MyMultinomialNB(), MyComplementNB(), MyLogisticRegression(), MyLinearSVM()):
        est.fit(X, y)
        with pytest.raises(ValueError):
            est.predict(sparse.csr_matrix(np.zeros((2, 2))))
