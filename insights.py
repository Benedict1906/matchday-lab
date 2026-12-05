import numpy as np
import pandas as pd
from engine import LABELS

def enrich(r):
 r=r.copy();d=pd.to_datetime(r.date);r['week']=(d-pd.to_timedelta(d.dt.weekday,unit='D')).dt.strftime('%Y-%m-%d');v=np.sort(r[LABELS].to_numpy(float),axis=1);r['confidence']=v[:,-1];r['gap']=v[:,-1]-v[:,-2];return r

def comparable(r,x):
 lo=np.floor(x.confidence*10)/10;hi=lo+.1;s=r[(r.date<x.date)&(r.confidence>=lo)&(r.confidence<hi)];return lo,hi,len(s),int((s['pick']==s.actual).sum())

def goal_rates(m,x):
 v=pd.to_numeric(x[m['features']],errors='coerce').to_numpy(dtype=float);v=(np.where(np.isfinite(v),v,m['median'])-m['mean'])/m['scale'];return np.exp(np.asarray(m['coef'])@v+m['intercept'])

def club_points(r):
 frames=[]
 for side,label in [('home','Home win'),('away','Away win')]:
  frames.append(pd.DataFrame({'Club':r[side],'Matches':1,'Expected points':3*r[label]+r.Draw,'Actual points':3*(r.actual==label).astype(int)+(r.actual=='Draw').astype(int)}))
 t=pd.concat(frames).groupby('Club').sum();t['Above / below']=t['Actual points']-t['Expected points'];return t.sort_values('Above / below',ascending=False)
