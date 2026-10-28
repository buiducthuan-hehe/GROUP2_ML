"""Create weekly observed gross unit sales; features use past weeks only."""
import argparse,json,hashlib
from pathlib import Path
import pandas as pd
from common.utils import ROOT

def main(path):
 d=pd.read_excel(path,dtype={'StockCode':str,'InvoiceNo':str})
 audit={'source_rows':len(d),'source_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'source_date_min':str(d.InvoiceDate.min()),'source_date_max':str(d.InvoiceDate.max())}
 masks=[('cancelled_invoice',d.InvoiceNo.str.startswith('C',na=False)),('nonpositive_quantity',d.Quantity.le(0)|d.Quantity.isna()),('nonpositive_price',d.UnitPrice.le(0)|d.UnitPrice.isna()),('non_product_code',~d.StockCode.str.match(r'^\d{5}[A-Za-z]*$',na=False)),('missing_date',d.InvoiceDate.isna())]
 keep=pd.Series(True,index=d.index)
 for name,mask in masks:audit[name]=int((keep&mask).sum());keep&=~mask
 d=d[keep].copy();audit['duplicates_removed']=int(d.duplicated().sum());d=d.drop_duplicates()
 d['date']=d.InvoiceDate.dt.to_period('W-SUN').dt.start_time
 lo=pd.Timestamp(audit['source_date_min']).normalize();hi=pd.Timestamp(audit['source_date_max']).normalize()
 d=d[(d.date>=lo)&(d.date+pd.Timedelta(days=6)<=hi)]
 audit['clean_full_week_transaction_rows']=len(d)
 dates=pd.date_range(d.date.min(),d.date.max(),freq='W-MON');cut=dates[8]
 selected=d[d.date<cut].groupby('StockCode').Quantity.sum().sort_values(ascending=False).head(100).index
 sub=d[d.StockCode.isin(selected)];weekly=sub.groupby(['StockCode','date']).Quantity.sum()
 panel=weekly.reindex(pd.MultiIndex.from_product([selected,dates],names=['StockCode','date']),fill_value=0).rename('sales').reset_index().sort_values(['StockCode','date'])
 g=panel.groupby('StockCode').sales
 for k in [1,2,4]:panel[f'lag_{k}']=g.shift(k)
 panel['rolling_mean_4']=g.transform(lambda s:s.shift(1).rolling(4).mean());panel['rolling_std_4']=g.transform(lambda s:s.shift(1).rolling(4).std())
 panel=panel[panel.date>=cut].copy();scenarios=[]
 for sku in selected:
  s=weekly.loc[sku].reindex(dates,fill_value=0)
  scenarios.append({'StockCode':sku,'date':dates[-1]+pd.Timedelta(days=7),'lag_1':s.iloc[-1],'lag_2':s.iloc[-2],'lag_4':s.iloc[-4],'rolling_mean_4':s.iloc[-4:].mean(),'rolling_std_4':s.iloc[-4:].std()})
 raw=ROOT/'data/raw';raw.mkdir(exist_ok=True,parents=True);panel.to_csv(raw/'sales.csv',index=False);pd.DataFrame(scenarios).to_csv(raw/'scenario.csv',index=False)
 report=ROOT/'project2_sales/reports';report.mkdir(exist_ok=True,parents=True)
 audit.update({'weekly_rows':len(panel),'products':len(selected),'complete_weeks':len(dates),'calibration_end_exclusive':str(cut),'model_weeks':panel.date.nunique(),'weekly_start':str(panel.date.min()),'weekly_end':str(panel.date.max()),'product_selection':'Top 100 units in first 8 complete weeks only','target':'Gross positive units/product/week, not revenue or latent demand','zero_assumption':'No recorded positive sales = zero; stock availability unknown'})
 (report/'data_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);main(ap.parse_args().input)
