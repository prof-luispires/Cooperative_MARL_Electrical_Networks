"""Candidate-level delayed-return learning; shared budget, no unselected labels."""
import numpy as np, pandas as pd, math, time
from collections import defaultdict
from experiment import load

def run(job):
 method,seed,cap,gamma,penalty=job
 rng=np.random.default_rng(seed); d=load(); threshold=d[d.split=='train']['saidi mt min'].median(); hist=defaultdict(lambda:[0,0]); regional=defaultdict(lambda:[0,0]); last={}; Q=defaultdict(lambda:np.zeros(2)); counts=defaultdict(lambda:np.zeros(2)); rows=[]; begin=time.perf_counter()
 for split in ['train','validation','test']:
  g=d[d.split==split]; batches={int(t):b.to_dict('records') for t,b in g.groupby('start')}; active=[]; selected=hits=days=peak=waits=0; reward=0.; regions=defaultdict(lambda:[0,0]); pending=[]
  for t in range(int(g.start.min()),int(g.end.max())+2):
   completed=[x for x in active if x[0]<t]; active=[x for x in active if x[0]>=t]
   r=sum(x[2] for x in completed)-penalty*len(active)/365; days+=len(active); reward+=r
   for end,asset,y,reg in completed:
    hist[asset][0]+=1; hist[asset][1]+=y; regional[reg][0]+=1; regional[reg][1]+=y; hits+=y
   batch=batches.get(t,[]); available=cap-len(active); candidates=[]
   for x in batch:
    asset=x['Código']; reg=x['region']; n,h=hist[asset]; nr,hr=regional[reg]; regions[reg][0]+=1
    occ=min(3,4*len(active)//cap); age=int(t-last.get(asset,-100000)>365); risk=0 if pd.isna(x['saidi mt min']) else 1+int(x['saidi mt min']>threshold)
    keys=[('asset',int(h>0),age,occ),('region',reg,int(hr>0),occ),('continuity',risk,age,occ)]
    if method=='central_v5': keys=[('central',int(h>0),age,risk,occ)]
    if method=='independent_v5': keys=[keys[1]]
    weights=np.array([1+math.sqrt(counts[k].sum()) for k in keys]); weights/=weights.sum()
    score=float(np.dot(weights,[Q[k][1]-Q[k][0] for k in keys])); score+=rng.uniform(-1,1) if split=='train' and rng.random()<.2 else 0
    candidates.append((score,rng.random(),x,keys))
   # Update previous decision batch with elapsed-day discounted team reward.
   if split=='train':
    pending=[(k,a,v+gamma**lag*r,lag+1) for k,a,v,lag in pending]
    if batch or t==int(g.end.max())+1:
     for k,a,v,lag in pending:
      nxt=max((Q[z].max() for _,_,_,ks in candidates for z in ks if z[0]==k[0]),default=0.)
      Q[k][a]+=.1*(v+gamma**lag*nxt-Q[k][a]); counts[k][a]+=1
     pending=[]
   for score,_,x,keys in sorted(candidates,key=lambda z:z[:2],reverse=True):
    if available<=0: continue
    choose=score>=0 or (method=='cooperative_guarded' and available/cap>=.75)
    if choose:
     active.append((int(x['end']),x['Código'],float(x['target']),x['region'])); available-=1; selected+=1; last[x['Código']]=t; regions[x['region']][1]+=1; days+=1; reward-=penalty/365
    else: waits+=1
    if split=='train': pending.extend((k,int(choose),-penalty/365 if choose else 0.,0) for k in keys)
   peak=max(peak,len(active)); assert peak<=cap
  positives=int(g.target.sum()); rates=[b/a for a,b in regions.values()]; rows.append(dict(method=method,seed=seed,capacity=cap,gamma=gamma,penalty=penalty,split=split,positives=positives,selected=selected,hits=hits,coverage=hits/positives,slot_days=days,peak=peak,reward=reward,waits=waits,regional_gap=max(rates)-min(rates),seconds=time.perf_counter()-begin))
 return rows
