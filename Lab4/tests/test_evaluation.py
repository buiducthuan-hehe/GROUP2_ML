from Lab4.scripts.evaluate import metrics

def test_perfect_prediction():
    m = metrics([1,2,3],[1,2,3])
    assert m == {'MAE':0,'MSE':0,'RMSE':0,'R2':1}

def test_known_errors():
    m = metrics([1,2],[2,3])
    assert m['MAE']==1 and m['MSE']==1 and m['RMSE']==1 and m['R2']==-3
