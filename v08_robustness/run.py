import pandas as pd, numpy as np, zipfile, sys
from pathlib import Path
out=Path(__file__).parent; z=zipfile.ZipFile(sys.argv[1]);
def read(prefix): return pd.read_csv(z.open(next(n for n in z.namelist() if n.startswith(prefix))),sep=';').rename(columns=lambda x:x.strip())
q=read('qualidade_energia_f').rename(columns={'Data do Fim':'Data de Fim'}); s=read('qualidade_energia_s'); c=read('12-continuidade');
k=['Código','Barramento','Data de Início','Data de Fim']; q=q.rename(columns={'Ano':'report_year'}); s=s.rename(columns={'Ano':'overvoltage_year'}); cols=['S1','S2','S3','T1','T2','T3']; assert not s.duplicated(k).any(); d=q.merge(s[k+cols+['Exceção']],on=k,how='left',validate='many_to_one'); d['start']=pd.to_datetime(d[k[2]]); d['end']=pd.to_datetime(d[k[3]]); d['municipality']=d['Código'].str[:4].astype(int); d['region']=d['Código'].str[:2]; d['target']=np.where(d[cols].notna().all(axis=1),(d[cols]>0).any(axis=1).astype(int),np.nan); d['split']='excluded';
for name,a,b in [('train','2013-01-01','2021-01-01'),('validation','2021-01-01','2023-01-01'),('test','2023-01-01','2025-01-01')]: d.loc[(d.start>=a)&(d.end<b),'split']=name
# conservative context: annual data from two calendar years earlier; municipality aggregate rows only
c=c[c['zona rqs'].eq('Concelho')].copy(); assert not c.duplicated(['Ano','Código Concelho']).any(); d['context_year']=d.start.dt.year-2; d=d.merge(c.drop(columns=['Concelho','NUTS III','zona rqs']),left_on=['context_year','municipality'],right_on=['Ano','Código Concelho'],how='left',validate='many_to_one'); d.to_csv(out/'integrated.csv',index=False); e=d[d.target.notna() & d.split.ne('excluded')].copy(); print(d.groupby('split').agg(rows=('target','size'),matched=('target','count'),positive=('target','sum')).to_string()); print('context matched',d.Ano.notna().sum());
# replay: weekly starts, one shared budget of ceil(25% candidates), delayed updates; no outcome used in selection
rows=[]
for seed in range(5):
 for method in ['random','round_robin','historical','ucb']:
  rng=np.random.default_rng(seed); stats={}; last={}; pending=[]; total={};
  for week,g in e.sort_values('start').groupby(e.start.dt.to_period('W-SUN'),sort=True):
   t=g.start.min(); ready=[p for p in pending if p[0]<t]; pending=[p for p in pending if p[0]>=t];
   for _,asset,y in ready:
    n,h=stats.get(asset,(0,0)); stats[asset]=(n+1,h+y)
   scores=[]
   for idx,r in g.iterrows():
    asset=r['Código']; n,h=stats.get(asset,(0,0)); score={'random':rng.random(),'round_robin':-last.get(asset,-1000000),'historical':(h+1)/(n+2),'ucb':(h+1)/(n+2)+np.sqrt(2*np.log(2+sum(v[0] for v in stats.values()))/(n+1))}[method]; scores.append((score,rng.random(),idx))
   chosen=[x[2] for x in sorted(scores,reverse=True)[:int(np.ceil(len(g)*.25))]]
   for idx,r in g.iterrows():
    a=total.setdefault(r.split,[0,0,0,0]); a[0]+=1;a[1]+=r.target
    if idx in chosen:
     a[2]+=1;a[3]+=r.target;last[r['Código']]=t.toordinal();pending.append((r.end,r['Código'],r.target))
  for split,(n,p,b,h) in total.items(): rows.append(dict(seed=seed,method=method,split=split,candidates=n,positives=p,selected=b,hits=h,coverage=h/p if p else np.nan))
r=pd.DataFrame(rows);r.to_csv(out/'baseline_runs.csv',index=False); print(r.groupby(['split','method'])[['selected','hits','coverage']].mean().to_string())
