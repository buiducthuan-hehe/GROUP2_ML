import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from Lab4.paths import PROCESSED, MODELS, RESULT, IMAGES, REPORT

def metrics(y, pred):
    mse = mean_squared_error(y,pred)
    return dict(MAE=mean_absolute_error(y,pred), MSE=mse, RMSE=np.sqrt(mse), R2=r2_score(y,pred))

def evaluate():
    with np.load(PROCESSED/'split.npz') as d:
        X, y = d['X_test'], d['y_test']
    predictions = pd.DataFrame({'actual':y})
    rows = []
    for name in ['linear_regression','decision_tree','random_forest','mlp']:
        model = joblib.load(MODELS/f'{name}.joblib')
        pred = np.asarray(model.predict(X)).ravel()
        predictions[name] = pred
        rows.append(dict(Model=name, **metrics(y,pred)))
        fig, ax = plt.subplots(); ax.scatter(y,pred,alpha=.7)
        lo,hi = min(y.min(),pred.min()),max(y.max(),pred.max())
        ax.plot([lo,hi],[lo,hi],'r--'); ax.set(xlabel='Actual prices',ylabel='Predicted prices',title=name)
        fig.tight_layout(); fig.savefig(IMAGES/f'{name}_scatter.png'); plt.close(fig)
    scores = pd.DataFrame(rows).sort_values('MSE')
    scores.to_csv(RESULT/'metrics.csv',index=False); predictions.to_csv(RESULT/'predictions.csv',index=False)
    hist = pd.read_csv(RESULT/'training_history.csv')
    for metric in ['loss','mae']:
        ax = hist[[metric,'val_'+metric]].plot(); ax.set(xlabel='Epoch (zero-based)',ylabel=metric,title='MLP '+metric); ax.figure.tight_layout(); ax.figure.savefig(IMAGES/f'{metric}_history.png'); plt.close(ax.figure)
    for metric in ['MSE','R2']:
        ax = scores.plot.bar(x='Model',y=metric,legend=False); ax.figure.tight_layout(); ax.figure.savefig(IMAGES/f'{metric}_comparison.png'); plt.close(ax.figure)
    pictures = ''.join(f'<img width="420" src="../images/output/{p}.png">' for p in ['loss_history','mae_history','MSE_comparison','R2_comparison']+[n+'_scatter' for n in predictions.columns[1:]])
    best = scores.iloc[0]['Model']
    (REPORT/'evaluation.html').write_text(f'<!doctype html><meta charset="utf-8"><title>Lab4 Evaluation</title><style>body{{font:16px Arial;margin:40px}}td,th{{padding:10px}}img{{max-width:100%}}</style><h1>Model comparison — Lab4</h1><p>Lowest test MSE: {best}. On the same test set, this also yields highest R². Results are specific to this split.</p>{scores.round(4).to_html(index=False)}{pictures}<p>MAE and RMSE are in thousand USD; MSE is in squared units; R² is unitless.</p>',encoding='utf-8')
    print(scores.to_string(index=False))

if __name__ == '__main__':
    evaluate()
