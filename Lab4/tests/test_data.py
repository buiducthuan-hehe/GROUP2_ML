import numpy as np
import pandas as pd
from Lab4.data.scripts.data_preprocessing import split_scale

def test_split_and_scaling():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.normal(size=(506,13)))
    df.columns = [f'x{i}' for i in range(13)]
    df['MEDV'] = rng.normal(size=506)
    d, scaler = split_scale(df)
    assert d['X_train'].shape == (323,13)
    assert d['X_val'].shape == (81,13)
    assert d['X_test'].shape == (102,13)
    assert np.allclose(d['X_train'].mean(axis=0),0)
    assert scaler.n_samples_seen_ == 323
