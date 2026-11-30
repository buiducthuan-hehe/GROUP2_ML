import pandas as pd
from sklearn.datasets import fetch_openml
from Lab4.paths import RAW, setup

def collect():
    setup()
    path = RAW / 'boston.csv'
    if not path.exists():
        dataset = fetch_openml(name='boston', version=1, as_frame=True)
        X = dataset.data.apply(pd.to_numeric)
        X['MEDV'] = pd.to_numeric(dataset.target)
        X.to_csv(path, index=False)
    df = pd.read_csv(path)
    if df.shape != (506, 14) or df.isna().any().any() or 'MEDV' not in df:
        raise ValueError('Expected complete Boston Housing data: 506 rows, 14 columns.')
    print('Dataset:', df.shape)
    return df

if __name__ == '__main__':
    collect()
