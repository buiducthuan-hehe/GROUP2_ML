"""Kiểm tra triển khai thuật toán nội bộ trên dữ liệu nhỏ, không cần spam.csv."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from Lab1.model.algorithms import (
    MyMultinomialNB, MyComplementNB, MyLogisticRegression, MyLinearSVM, model_zoo
)


@pytest.fixture()
def toy():
    X = csr_matrix(np.array([
        [4., 0., 0., 0.], [3., 0., 0., 1.], [2., 0., 0., 0.],
        [0., 3., 0., 0.], [0., 4., 0., 1.], [0., 2., 0., 0.]
    ]))
    y = np.array([1, 1, 1, 0, 0, 0])
    return X, y


@pytest.mark.parametrize('model', [
    MyMultinomialNB(alpha=0.2), MyComplementNB(alpha=0.2),
    MyLogisticRegression(max_iter=250, learning_rate=0.8),
    MyLinearSVM(max_iter=350, learning_rate=0.1)
])
def test_fit_predict_sparse_and_clone(model, toy):
    X, y = toy
    cloned = clone(model)
    cloned.fit(X, y)
    pred = cloned.predict(X)
    assert pred.shape == y.shape
    assert set(pred).issubset({0, 1})
    assert (pred == y).mean() >= 0.80


def test_nb_probabilities_sum_to_one(toy):
    X, y = toy
    probabilities = MyMultinomialNB().fit(X, y).predict_proba(X)
    assert np.allclose(probabilities.sum(axis=1), 1)


def test_model_zoo_grid_pipeline():
    texts = ['win prize free now', 'free reward bonus', 'cash win big prize',
             'reward free cash', 'project schedule meeting', 'team meeting notes',
             'project report review', 'team review tomorrow']
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    zoo = model_zoo()
    assert set(zoo) == {'naive_bayes', 'complement_nb', 'logistic', 'svm'}
    for name, (clf, _) in zoo.items():
        pipe = Pipeline([('tfidf', TfidfVectorizer()), ('clf', clf)])
        gs = GridSearchCV(pipe, {'tfidf__min_df': [1], 'clf__C' if name in ['logistic', 'svm'] else 'clf__alpha': [0.1, 1]},
                          cv=StratifiedKFold(2, shuffle=True, random_state=42), scoring='f1')
        gs.fit(texts, y)
        assert len(gs.predict(['free bonus'])) == 1
