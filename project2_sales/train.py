"""Train/validation/test evaluation; never select using test scores."""
import argparse, json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, KFold
from sklearn.inspection import permutation_importance
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from common.utils import ROOT, SEED
from project2_sales.features import make_preprocessor, DateFeatures, LagBaseline
from project2_sales.evaluate import evaluate_model, plot_pred_vs_actual, plot_residuals

def main(args):
    out=ROOT/'project2_sales'/'reports'; out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.data, dtype={'StockCode':str}); original=len(df)
    df[args.target]=pd.to_numeric(df[args.target],errors='coerce')
    df=df.replace([np.inf,-np.inf],np.nan).dropna(subset=[args.target]).drop_duplicates()
    if args.date_col:
        df[args.date_col]=pd.to_datetime(df[args.date_col],errors='raise')
        if df[args.date_col].isna().any(): raise ValueError('Missing dates')
        df=df.sort_values(args.date_col).reset_index(drop=True)
        dates=df[args.date_col].drop_duplicates().to_numpy()
        if len(dates)<15: raise ValueError('Need at least 15 distinct dates')
        boundary=dates[int(len(dates)*.8)]
        train=df[df[args.date_col]<boundary]; test=df[df[args.date_col]>=boundary]
        td=train[args.date_col].drop_duplicates().to_numpy()
        cv=[(np.flatnonzero(train[args.date_col].isin(td[a])),np.flatnonzero(train[args.date_col].isin(td[b]))) for a,b in TimeSeriesSplit(3).split(td)]
    else:
        from sklearn.model_selection import train_test_split
        train,test=train_test_split(df,test_size=.2,random_state=SEED)
        cv=KFold(3,shuffle=True,random_state=SEED)
    if len(train)<12 or len(test)<2: raise ValueError('Too few rows')
    X,y=train.drop(columns=args.target),train[args.target]
    Xt,yt=test.drop(columns=args.target),test[args.target]
    if args.log_target and (df[args.target]<0).any(): raise ValueError('log-target requires nonnegative target')
    features=DateFeatures(args.date_col)
    xf=features.fit_transform(X)
    num=xf.select_dtypes(include=np.number).columns.tolist(); cat=[c for c in xf if c not in num]
    models={'baseline':(DummyRegressor(),{}),'linear':(LinearRegression(),{}),'ridge':(Ridge(),{'alpha':[.1,1,10]}),'decision_tree':(DecisionTreeRegressor(random_state=SEED),{'max_depth':[4,8,None],'min_samples_leaf':[2,5]}),'random_forest':(RandomForestRegressor(n_estimators=100,random_state=SEED,n_jobs=-1),{'max_depth':[8,None],'min_samples_leaf':[1,3]}),'gradient_boosting':(GradientBoostingRegressor(random_state=SEED),{'n_estimators':[100,200],'max_depth':[2,3]})}
    rows=[]; fitted={}
    for name,(model,grid) in models.items():
        pipe=Pipeline([('dates',features),('pre',make_preprocessor(num,cat)),('model',model)])
        estimator=TransformedTargetRegressor(regressor=pipe,func=np.log1p,inverse_func=np.expm1) if args.log_target else pipe
        prefix='regressor__model__' if args.log_target else 'model__'
        search=GridSearchCV(estimator,{prefix+k:v for k,v in grid.items()},cv=cv,scoring='neg_root_mean_squared_error',error_score='raise',n_jobs=1).fit(X,y)
        fitted[name]=search.best_estimator_
        row={'model':name,'cv_rmse':-search.best_score_,'params':str(search.best_params_)}
        for split,xx,yy in [('train',X,y),('test',Xt,yt)]:
            row.update({split+'_'+k:v for k,v in evaluate_model(name,search.best_estimator_,xx,yy).items() if k!='model'})
        rows.append(row)
    if 'lag_1' in X and not args.log_target:
        from sklearn.model_selection import cross_val_score
        lag=LagBaseline().fit(X,y)
        row={'model':'lag_1_baseline','cv_rmse':-cross_val_score(lag,X,y,cv=cv,scoring='neg_root_mean_squared_error').mean(),'params':'{}'}
        for split,xx,yy in [('train',X,y),('test',Xt,yt)]:
            row.update({split+'_'+k:v for k,v in evaluate_model('lag_1_baseline',lag,xx,yy).items() if k!='model'})
        rows.append(row); fitted['lag_1_baseline']=lag
    table=pd.DataFrame(rows).sort_values('cv_rmse'); table.to_csv(out/'model_comparison.csv',index=False)
    best=table.iloc[0]['model']; model=fitted[best]
    dest=ROOT/'project2_sales'/'models'; dest.mkdir(exist_ok=True)
    joblib.dump(model,dest/'sales_model.joblib')
    pred=model.predict(Xt)
    Xt.reset_index(drop=True).assign(actual=yt.to_numpy(),predicted=pred,residual=yt.to_numpy()-pred).to_csv(out/'predictions.csv',index=False)
    for name,fig in [('pred_vs_actual',plot_pred_vs_actual(yt,pred)),('residuals',plot_residuals(yt,pred))]:
        fig.savefig(out/(name+'.png'),bbox_inches='tight'); plt.close(fig)
    imp=permutation_importance(model,Xt,yt,scoring='neg_root_mean_squared_error',n_repeats=5,random_state=SEED)
    importance=pd.DataFrame({'feature':Xt.columns,'importance':imp.importances_mean,'std':imp.importances_std}).sort_values('importance',ascending=False)
    importance.to_csv(out/'feature_importance.csv',index=False)
    importance.plot.barh(x='feature',y='importance'); plt.tight_layout(); plt.savefig(out/'feature_importance.png'); plt.close()
    manifest={'data':str(args.data),'target':args.target,'date_col':args.date_col,'original_rows':original,'clean_rows':len(df),'train_rows':len(train),'test_rows':len(test),'best_model':best,'selection':'3-fold CV on train only','log_target':args.log_target,'seed':SEED,'test_start':str(test[args.date_col].min()) if args.date_col else None,'test_end':str(test[args.date_col].max()) if args.date_col else None,'outliers':'Retained: extreme sales may be valid; no arbitrary clipping.'}
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'summary.md').write_text('# Kết quả chạy\n\nNguồn: '+str(args.data)+'\n\nMô hình chọn theo CV: '+best+'\n\n'+table.to_string(index=False)+'\n\nĐặc trưng ảnh hưởng dự đoán nhiều nhất: '+str(importance.iloc[0]['feature'])+'. Importance không chứng minh quan hệ nhân quả. Kiểm tra chênh lệch train/test; doanh số bất thường được giữ vì có thể là khuyến mãi hợp lệ. Xem data_audit.json và README để biết nguồn, phạm vi và giới hạn đánh giá.\n')
    print(table.to_string(index=False)); print('Best by CV:',best)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--target',default='sales'); ap.add_argument('--date-col'); ap.add_argument('--log-target',action='store_true'); main(ap.parse_args())
