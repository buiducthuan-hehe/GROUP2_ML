import argparse, json
import joblib
import pandas as pd
from common.utils import ROOT
MODEL_PATH=ROOT/'project2_sales'/'models'/'sales_model.joblib'
def predict_sales(scenario, model_path=MODEL_PATH):
    return float(joblib.load(model_path).predict(pd.DataFrame([scenario]))[0])
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True,help='CSV with raw features'); ap.add_argument('--output',default='predictions_new.csv'); ap.add_argument('--model',default=str(MODEL_PATH)); a=ap.parse_args()
    df=pd.read_csv(a.input,dtype={'StockCode':str}); df['predicted_sales']=joblib.load(a.model).predict(df); df.to_csv(a.output,index=False); print(df.to_string(index=False))
