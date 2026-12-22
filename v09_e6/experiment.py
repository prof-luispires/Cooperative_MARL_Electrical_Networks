"""Sequential replay: actual duration hidden until completion; daily rewards; train-only updates."""
import argparse, os, json, time, math, zipfile, hashlib
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
METHODS=['random','round_robin','historical','ucb','central_q','independent_q','cooperative_q']
def load():
 d=pd.read_csv(ROOT/'integrated.csv',dtype={'region':str}); d=d[d.target.notna() & d.split.ne('excluded')].copy()
 d['start']=pd.to_datetime(d.start).map(lambda x:x.toordinal()); d['end']=pd.to_datetime(d.end).map(lambda x:x.toordinal()); return d

def run(job):
 method,seed,cap,gamma=job; rng=np.random.default_rng(seed); d=load(); threshold=d[d.split=='train']['saidi mt min'].median(); Q=defaultdict(lambda:np.zeros(2)); hist=defaultdict(lambda:[0,0]); last={}; rows=[]; total=0; begin=time.perf_counter()
 for split in ['train','validation','test']:
  g=d[d.split==split]; batches={int(t):b.to_dict('records') for t,b in g.groupby('start')}; active=[]; selected=hits=days=peak=0; prev=[]; regions=defaultdict(lambda:[0,0]); reward=0.; waits=0
  for t in range(int(g.start.min()),int(g.end.max())+2):
   completed=[x for x in active if x[0]<t]; active=[x for x in active if x[0]>=t]; r=sum(x[2] for x in completed)-.05*len(active)/365; reward+=r; days+=len(active)
   for end,asset,y in completed: hist[asset][0]+=1; hist[asset][1]+=y; total+=1; hits+=y
   batch=batches.get(t,[]); available=cap-len(active); candidates=[]; states=[]
   for x in batch:
    asset=x['Código']; reg=x['region']; n,h=hist[asset]; regions[reg][0]+=1
    state=(int(h>0),int(t-last.get(asset,-100000)>365),0 if pd.isna(x['saidi mt min']) else 1+int(x['saidi mt min']>threshold),min(3,4*len(active)//cap),min(2,len(batch)//4))
    keys=[('global',state)] if method=='central_q' else [('region',reg,state)] if method=='independent_q' else [('region',reg,state),('global',state)]
    if method=='random': score=rng.random()
    elif method=='round_robin': score=-last.get(asset,-100000)
    elif method=='historical': score=(h+1)/(n+2)
    elif method=='ucb': score=(h+1)/(n+2)+math.sqrt(2*math.log(2+total)/(n+1))
    else:
     score=float(np.mean([Q[k][1]-Q[k][0] for k in keys])); score+=rng.uniform(-1,1) if split=='train' and rng.random()<.2 else 0
    candidates.append((score,rng.random(),x,keys)); states.extend(keys)
   if split=='train' and method.endswith('_q') and prev:
    # Shared daily reward, one-step bootstrap to next available decision context.
    # No outcome from unselected campaigns is used. Days without decisions carry pending credit.
    for k,a,acc,lag in prev:
     acc+=gamma**lag*r; lag+=1
     if states or t==int(g.end.max())+1:
      nxt=max((float(Q[z].max()) for z in states if z[:-1]==k[:-1]),default=0.)
      Q[k][a]+=.1*(acc+gamma**lag*nxt-Q[k][a])
    prev=[(k,a,acc+gamma**lag*r,lag+1) for k,a,acc,lag in prev] if not states and t!=int(g.end.max())+1 else []
   for score,_,x,keys in sorted(candidates,key=lambda z:z[:2],reverse=True):
    choose=available>0 and (not method.endswith('_q') or score>=0)
    if choose:
     active.append((int(x['end']),x['Código'],float(x['target']))); available-=1; selected+=1; last[x['Código']]=t; regions[x['region']][1]+=1; days+=1; reward-=.05/365
    elif available>0: waits+=1
    if split=='train' and method.endswith('_q') and (choose or available>0): prev.extend((k,int(choose),0.,0) for k in keys)
   peak=max(peak,len(active)); assert peak<=cap
  positives=int(g.target.sum()); rates=[b/a for a,b in regions.values()]; rows.append(dict(method=method,seed=seed,capacity=cap,gamma=gamma,split=split,positives=positives,selected=selected,hits=hits,coverage=hits/positives if positives else float('nan'),slot_days=days,peak=peak,reward=reward,waits=waits,regional_gap=max(rates)-min(rates),seconds=time.perf_counter()-begin))
 return rows

def main():
 p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=16); p.add_argument('--seeds',type=int,default=30); p.add_argument('--capacities',type=int,nargs='+',default=[8,16,32,64,128,256]); p.add_argument('--gammas',type=float,nargs='+',default=[0,.5,.9,.95,.99]); p.add_argument('--out',default='results_v04'); a=p.parse_args(); assert a.workers>0 and a.seeds>0 and min(a.capacities)>0 and all(0<=g<1 for g in a.gammas)
 out=ROOT/a.out; out.mkdir(exist_ok=True); config=dict(vars(a),data_sha256=hashlib.sha256((ROOT/'integrated.csv').read_bytes()).hexdigest(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()); key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]; ck=out/key; ck.mkdir(exist_ok=True); (ck/'config.json').write_text(json.dumps(config,indent=2)); jobs=[(m,s,c,g) for c in a.capacities for s in range(a.seeds) for m in METHODS for g in (a.gammas if m.endswith('_q') else [0.])]; paths={j:ck/('_'.join(map(str,j))+'.json') for j in jobs}; todo=[j for j in jobs if not paths[j].exists()]; print(f'{len(jobs)-len(todo)}/{len(jobs)} resumed',flush=True); start=time.monotonic()
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  fs={pool.submit(run,j):j for j in todo}
  for i,f in enumerate(as_completed(fs),1):
   path=paths[fs[f]]; tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(f.result())); tmp.replace(path)
   if i%10==0 or i==len(todo): print(f'{i}/{len(todo)} new jobs; ETA {(time.monotonic()-start)/i*(len(todo)-i)/60:.1f} min',flush=True)
 df=pd.DataFrame([r for j in jobs for r in json.loads(paths[j].read_text())]); df.to_csv(ck/'runs.csv',index=False); summary=df.groupby(['split','capacity','method','gamma']).coverage.agg(['mean','std','count']).reset_index(); summary['seed_mc_se']=summary['std']/np.sqrt(summary['count']); summary.to_csv(ck/'summary.csv',index=False)
 # Select discount using validation only, then report matching test rows.
 val=summary[summary.split=='validation'].sort_values(['mean','gamma'],ascending=[False,True]).drop_duplicates(['capacity','method']); test=summary[summary.split=='test'].merge(val[['capacity','method','gamma']],on=['capacity','method','gamma']); test.to_csv(ck/'validation_selected_test.csv',index=False)
 import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
 for m,b in test.groupby('method'): plt.plot(b.capacity,b['mean']*100,marker='o',label=m)
 plt.xlabel('Monitoring slots'); plt.ylabel('Positive campaign coverage (%)'); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(ck/'coverage.png',dpi=200); plt.savefig(ck/'coverage.pdf'); plt.close()
 with zipfile.ZipFile(ROOT/'RESULTS_FOR_ANALYSIS.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in ck.glob('*'): z.write(f,f.name)
  for name in ['hardware_info.txt','gpu_probe.json','execution.log','environment.txt']:
   if (ROOT/name).exists(): z.write(ROOT/name,name)
if __name__=='__main__': main()
