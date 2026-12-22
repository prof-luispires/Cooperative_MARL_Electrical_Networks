"""Duration-constrained historical replay. No current outcomes in policy inputs."""
import argparse, heapq, math, os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
METHODS=['random','round_robin','historical','ucb','central_q','independent_q','cooperative_q']
def load():
 d=pd.read_csv(ROOT/'integrated.csv',dtype={'region':str}); d=d[d.target.notna() & d.split.ne('excluded')].copy(); d['start']=pd.to_datetime(d.start); d['end']=pd.to_datetime(d.end); d['duration']=(d.end-d.start).dt.days+1
 assert (d.duration>0).all(); return d

def run(job):
 method,seed,capacity,gamma=job; rng=np.random.default_rng(seed); d=load(); train=d[d.split=='train']; threshold=train['saidi mt min'].median(); Q=defaultdict(lambda:np.zeros(2)); stats=defaultdict(lambda:[0,0]); last={}; pending=[]; serial=0; output=[]; history=defaultdict(lambda:[0,0]); total_seen=0
 for split in ['train','validation','test']:
  # partitions are purged; no active campaigns cross boundaries
  g=d[d.split==split]; hits=selected=days=peak=0; reward=0.; region_counts=defaultdict(lambda:[0,0]); prev=None
  def release(t):
   nonlocal total_seen,reward
   while pending and pending[0][0]<t:
    end,_,asset,region,y,keys,cost=heapq.heappop(pending); stats[asset][0]+=1; stats[asset][1]+=y; history[region][0]+=1; history[region][1]+=y; total_seen+=1; r=y-.05*cost/365; reward+=r
    if split=='train' and method.endswith('_q'):
     for key in keys:
      # delayed contextual feedback; no fabricated reward for unobserved action
      Q[key][1]+=.15*(r-Q[key][1])
  for t,batch in g.sort_values('start').groupby('start',sort=True):
   t=t.toordinal(); release(t); available=capacity-len(pending); candidates=[]
   for row in batch.itertuples(index=False,name=None):
    x=dict(zip(batch.columns,row)); asset=x['Código']; region=x['region']; n,h=stats[asset]; rn,rh=history[region]; risk=int(n>0 and h>0); age=int(t-last.get(asset,-100000)>365); context=0 if pd.isna(x['saidi mt min']) else 1+int(x['saidi mt min']>threshold); dur=int(x['duration']); db=int(dur>90)+int(dur>365); occupancy=int(len(pending)*2>=capacity); state=(risk,age,context,db,occupancy); keys=[('central',state)] if method=='central_q' else [('regional',region,state)] if method=='independent_q' else [('regional',region,state),('shared',state)]
    if method=='random': score=rng.random()
    elif method=='round_robin': score=-last.get(asset,-100000)
    elif method=='historical': score=(h+1)/(n+2)
    elif method=='ucb': score=(h+1)/(n+2)+math.sqrt(2*math.log(2+total_seen)/(n+1))
    else:
     score=float(np.mean([Q[k][1]-Q[k][0] for k in keys])); score+=.1*(rh+1)/(rn+2) if method=='cooperative_q' else 0
     if split=='train' and rng.random()<.2: score=rng.uniform(-1,1)
    candidates.append((score,rng.random(),asset,region,float(x['target']),keys,dur,x['end'].toordinal())); region_counts[region][0]+=1
   for _,__,asset,region,y,keys,dur,end in sorted(candidates,key=lambda x:x[:2],reverse=True)[:available]:
    serial+=1; heapq.heappush(pending,(end,serial,asset,region,y,keys,dur)); last[asset]=t; selected+=1; hits+=y; days+=dur; region_counts[region][1]+=1
   peak=max(peak,len(pending)); assert peak<=capacity
  release(10**9); positives=g.target.sum(); rates=[b/a for a,b in region_counts.values()]; output.append(dict(method=method,seed=seed,capacity=capacity,split=split,candidates=len(g),positives=positives,selected=selected,hits=hits,coverage=hits/positives,slot_days=days,peak=peak,reward=reward,regional_gap=max(rates)-min(rates)))
 return output

def main():
 p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=min(16,os.cpu_count() or 1)); p.add_argument('--seeds',type=int,default=5); p.add_argument('--capacities',type=int,nargs='+',default=[8,16,32]); a=p.parse_args(); assert min(a.capacities)>0 and a.seeds>0 and a.workers>0
 jobs=[(m,s,c,0) for c in a.capacities for s in range(a.seeds) for m in METHODS]; out=ROOT/'results'; out.mkdir(exist_ok=True)
 with ProcessPoolExecutor(max_workers=a.workers) as pool: rows=[r for group in pool.map(run,jobs) for r in group]
 df=pd.DataFrame(rows); df.to_csv(out/'runs.csv',index=False); summary=df.groupby(['split','capacity','method'])[['selected','hits','coverage','slot_days','peak','reward','regional_gap']].agg(['mean','std']); summary.to_csv(out/'summary.csv'); print(summary.to_string())
if __name__=='__main__': main()
