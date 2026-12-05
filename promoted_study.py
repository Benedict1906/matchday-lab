"""Expanding-season evaluation; test a fixed, shrinking prior for promoted clubs."""
import json
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from integrity import history,probabilities
from engine import History,LABELS,predict

def run():
    g=history('history.csv.gz');h=History();rows=[];last=None;cols=json.load(open('model.json'))['model']['features']
    for season,s in g.groupby('season',sort=True):
        clubs=set(s.team);new=clubs-last if last is not None else set();last=clubs;games=Counter()
        for day,b in s.groupby('match_date'):
            for r in b[b.home_indicator==1].itertuples():
                f,_=h.fixture(r.team,r.opponent,day,season);n=[games[t] for t in (r.team,r.opponent) if t in new];group=('both' if {r.team,r.opponent}<=new else 'home' if r.team in new else 'away' if r.opponent in new else 'none');rows.append(dict(**f,season=season,hg=r.goals_for,ag=r.goals_against,y={0:0,1:1,3:2}[r.points],group=group,played=min(n,default=99),early=min(games[r.team],games[r.opponent])<5));games.update([r.team,r.opponent])
            for r in b.itertuples():h.add(r)
    d=pd.DataFrame(rows);result=[]
    for season in sorted(d.season.unique())[-3:]:
        t=d[d.season<season];s=d[d.season==season];med=t[cols].median();sc=StandardScaler();x=sc.fit_transform(t[cols].fillna(med));models=[PoissonRegressor(alpha=.3,max_iter=400).fit(x,t[v]) for v in ['hg','ag']];m=dict(kind='poisson',features=cols,median=med.to_numpy(),mean=sc.mean_,scale=sc.scale_,coef=[v.coef_ for v in models],intercept=[v.intercept_ for v in models]);p=predict(m,s);q=p.copy();groups=s.group.to_numpy();played=s.played.to_numpy();y=s.y.to_numpy()
        for group in ['both','home','away']:
            old=t[(t.group==group)&(t.played<5)];prior=(np.bincount(old.y,minlength=3)+1)/(len(old)+3);idx=(groups==group)&(played<5);w=(.25*(5-played[idx])/5)[:,None];q[idx]=(1-w)*p[idx]+w*prior
        for name,ix in [('Promoted: first five',played<5),('Established: early season',(groups=='none')&s.early.to_numpy())]:
            for method,arr in [('Baseline',p),('Shrinking prior',q)]:
                v=arr[ix];z=y[ix];probabilities(pd.DataFrame(v,columns=LABELS));result.append(dict(season=season,cohort=name,method=method,matches=len(z),correct=int((v.argmax(1)==z).sum()),log_loss=-np.log(v[np.arange(len(z)),z]).mean()))
    pd.DataFrame(result).to_csv('promoted_results.csv',index=False)
if __name__=='__main__':run()
