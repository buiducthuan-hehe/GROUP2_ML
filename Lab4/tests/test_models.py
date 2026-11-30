import numpy as np
import pytest
from Lab4.model.algorithms import linear_regression, decision_tree, random_forest, mlp

@pytest.mark.parametrize('module',[linear_regression,decision_tree,random_forest])
def test_regressors(module):
    X=np.arange(40).reshape(20,2); y=np.arange(20)
    model=module.build().fit(X,y)
    assert model.predict(X[:3]).shape==(3,)
    assert np.mean((model.predict(X)-y)**2)<np.var(y)

def test_mlp():
    model=mlp.build(13); assert model.count_params()==993
    X=np.random.default_rng(42).normal(size=(64,13)); y=2*X[:,0]+3
    model.fit(X,y,validation_data=(X,y),epochs=40,verbose=0)
    assert model.predict(X).shape==(64,)
    assert model.history_['loss'][-1]<model.history_['loss'][0]

def test_gradient():
    model=mlp.build(3); X=np.random.default_rng(1).normal(size=(5,3)); y=np.ones((5,1))
    a,z=model._forward(X); g=model._backward(a,z,y)[0][0,0]
    w=model.W[0]; old=w[0,0]; eps=1e-5
    w[0,0]=old+eps; plus=np.mean((model.predict(X)-y.ravel())**2)
    w[0,0]=old-eps; minus=np.mean((model.predict(X)-y.ravel())**2); w[0,0]=old
    assert np.isclose(g,(plus-minus)/(2*eps),atol=1e-6)
