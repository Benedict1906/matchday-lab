"""Run in the project folder: python evaluate.py (requires scikit-learn)."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from engine import History,predict,LABELS

def adjusted(p,b):
 q=p.copy();q[:,1]*=np.exp(b);return q/q.sum(axis=1,keepdims=True)
def metrics(p,y):
 idx=np.array([LABELS.index(k) for k in y]);return dict(matches=len(y),correct=int((p.argmax(1)==idx).sum()),log_loss=float(-np.log(np.maximum(p[np.arange(len(y)),idx],1e-15)).mean()),expected_draws=float(p[:,1].sum()),actual_draws=int((idx==1).sum()))
if __name__=='__main__':
 meta=json.load(open('model.json'));cols=meta['model']['features'];g=pd.read_csv('history.csv.gz',parse_dates=['match_date']);h=History();rows=[]
 for day,b in g.groupby('match_date',sort=True):
  for v in b[b.home_indicator==1].itertuples():
   f,_=h.fixture(v.team,v.opponent,day,v.season);rows.append(dict(**f,season=v.season,hg=v.goals_for,ag=v.goals_against,actual=LABELS[{0:0,1:1,3:2}[v.points]]))
  for v in b.itertuples():h.add(v)
 d=pd.DataFrame(rows); parts=[];results=[]
 for season in ['2022-23','2023-24','2024-25']:
  t=d[d.season<season];s=d[d.season==season];med=t[cols].median();sc=StandardScaler();x=sc.fit_transform(t[cols].fillna(med));ls=[PoissonRegressor(alpha=.3,max_iter=400).fit(x,t[k]) for k in ['hg','ag']];m=dict(kind='poisson',features=cols,median=med.to_numpy(),mean=sc.mean_,scale=sc.scale_,coef=[l.coef_ for l in ls],intercept=[l.intercept_ for l in ls]);p=predict(m,s);y=s.actual.to_numpy()
  if season=='2024-25':
   r=pd.read_csv('replay.csv');p=r[LABELS].to_numpy();y=r.actual.to_numpy()
  results.append(dict(season=season,method='Original',**metrics(p,y)))
  if parts:
   old=np.vstack([a for a,b in parts]);truth=np.concatenate([b for a,b in parts]);fit=minimize_scalar(lambda b:metrics(adjusted(old,b),truth)['log_loss'],bounds=(-1,1),method='bounded');q=adjusted(p,fit.x);results.append(dict(season=season,method='Draw-adjusted trial',**metrics(q,y),log_multiplier=float(fit.x)))
  parts.append((p,y))
 pd.DataFrame(results).to_csv('forecast_trial.csv',index=False);print(pd.DataFrame(results).to_string(index=False))
