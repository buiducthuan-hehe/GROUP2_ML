import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from Lab4.config import SEED, TEST_SIZE, VAL_SIZE
from Lab4.paths import PROCESSED, MODELS, setup
from Lab4.data.scripts.data_collection import collect

def split_scale(df):
    X = df.drop(columns='MEDV')
    y = df['MEDV'].to_numpy(dtype=float)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=VAL_SIZE, random_state=SEED)
    scaler = StandardScaler().fit(X_train)
    arrays = dict(X_train=scaler.transform(X_train), X_val=scaler.transform(X_val), X_test=scaler.transform(X_test), y_train=y_train, y_val=y_val, y_test=y_test)
    return arrays, scaler

def prepare():
    setup()
    arrays, scaler = split_scale(collect())
    np.savez(PROCESSED / 'split.npz', **arrays)
    joblib.dump(scaler, MODELS / 'scaler.joblib')
    print({k:v.shape for k,v in arrays.items()})
    return arrays

if __name__ == '__main__':
    prepare()
