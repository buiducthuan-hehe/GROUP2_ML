import numpy as np
import pandas as pd
import joblib
from Lab4.config import SEED, EPOCHS, BATCH_SIZE
from Lab4.paths import PROCESSED, MODELS, RESULT
from Lab4.model.algorithms import linear_regression, decision_tree, random_forest, mlp

def train():
    with np.load(PROCESSED/'split.npz') as data:
        d = dict(data)
    for name, module in [('linear_regression',linear_regression),('decision_tree',decision_tree),('random_forest',random_forest)]:
        model = module.build()
        model.fit(d['X_train'], d['y_train'])
        joblib.dump(model, MODELS/f'{name}.joblib')
    model = mlp.build(d['X_train'].shape[1])
    model.fit(d['X_train'], d['y_train'], validation_data=(d['X_val'],d['y_val']), epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=2)
    joblib.dump(model, MODELS/'mlp.joblib')
    pd.DataFrame(model.history_).to_csv(RESULT/'training_history.csv',index=False)

if __name__ == '__main__':
    train()
