"""Kiểm thử bổ sung cho các thuật toán tự triển khai."""
import numpy as np
import pytest
from Lab4.model.algorithms import linear_regression, decision_tree, random_forest, mlp

@pytest.mark.parametrize('module', [linear_regression, decision_tree, random_forest, mlp])
def test_invalid_input(module):
    model = module.build(2) if module is mlp else module.build()
    with pytest.raises(ValueError):
        model.fit([[1, np.nan]], [1])
    with pytest.raises(ValueError):
        model.fit([[1, 2]], [1, 2])

@pytest.mark.parametrize('module', [linear_regression, decision_tree, random_forest])
def test_predict_before_fit(module):
    with pytest.raises(RuntimeError):
        module.build().predict([[1, 2]])

def test_linear_known_solution():
    X = np.arange(10).reshape(-1, 1)
    model = linear_regression.build().fit(X, 3*X[:, 0]+2)
    np.testing.assert_allclose(model.coef_, [3])
    assert model.intercept_ == pytest.approx(2)

def test_forest_average():
    X = np.arange(40).reshape(20, 2)
    model = random_forest.MyRandomForestRegressor(n_estimators=3).fit(X, np.arange(20))
    assert len(model.trees_) == 3
    np.testing.assert_allclose(model.predict(X), np.mean([t.predict(X) for t in model.trees_], axis=0))

def test_mlp_repeat_fit():
    X = np.arange(20).reshape(10, 2)/20
    y = X[:, 0]
    model = mlp.build(2).fit(X, y, epochs=2, verbose=0)
    first = model.predict(X).copy()
    model.fit(X, y, epochs=2, verbose=0)
    np.testing.assert_allclose(first, model.predict(X))
