import argparse, os, json, hashlib, zipfile, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import pandas as pd
from neural import run, METHODS

def main():
 p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=16); p.add_argument('--seeds',type=int,default=30); p.add_argument('--capacities',type=int,nargs='+',default=[8,16,32,64,128,256]); p.add_argument('--gammas',type=float,nargs='+',default=[0,.9]); p.add_argument('--penalties',type=float,nargs='+',default=[0,.05]); p.add_argument('--epochs',type=int,default=10); p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS); p.add_argument('--cpu',action='store_true'); a=p.parse_args(); import torch
 devices=['cpu'] if a.cpu else ['cuda:'+str(i) for i in range(torch.cuda.device_count())]; assert devices,'No CUDA device; use --cpu for explicit CPU test'; config=vars(a)|{'devices':devices,'hashes':{f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ['neural.py','experiment.py','run_v07.py','integrated.csv']}}; root=Path('results_v07')/hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]; root.mkdir(parents=True,exist_ok=True); (root/'config.json').write_text(json.dumps(config,indent=2)); jobs=[(m,s,c,g,l) for m in a.methods for s in range(a.seeds) for c in a.capacities for g in (a.gammas if m not in METHODS[:4] else [0.]) for l in (a.penalties if m not in METHODS[:4] else [.05])]; paths={j:root/('_'.join(map(str,j))+'.json') for j in jobs}; todo=[j for j in jobs if not paths[j].exists()]; ctx=mp.get_context('spawn'); pools=[ProcessPoolExecutor(max_workers=1,mp_context=ctx) for d in devices]; cpu=ProcessPoolExecutor(max_workers=a.workers,mp_context=ctx); futures={}; start=time.monotonic()
 try:
  for i,j in enumerate(todo):
   if j[0] in METHODS[:4]:f=cpu.submit(run,j,'cpu',1)
   else:f=pools[i%len(pools)].submit(run,j,devices[i%len(devices)],a.epochs)
   futures[f]=j
  for i,f in enumerate(as_completed(futures),1):
   path=paths[futures[f]]; tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(f.result())); tmp.replace(path); print(f'{i}/{len(todo)} ETA {(time.monotonic()-start)/i*(len(todo)-i)/60:.1f} min',flush=True)
 finally:
  for pool in pools+[cpu]:pool.shutdown()
 df=pd.DataFrame([r for j in jobs for r in json.loads(paths[j].read_text())]); df['precision']=df.hits/df.selected.replace(0,float('nan')); df['hits_per_1000_days']=1000*df.hits/df.slot_days.replace(0,float('nan')); df['collapse']=(df.selected==0).astype(int); df.to_csv(root/'runs.csv',index=False); keys=['method','capacity','gamma','penalty']; summary=df.groupby(['split']+keys).coverage.agg(['mean','std','count']).reset_index(); summary.to_csv(root/'summary.csv',index=False); val=summary[summary.split=='validation'].sort_values(['mean','gamma','penalty'],ascending=[False,True,True]).drop_duplicates(['method','capacity']); test=summary[summary.split=='test'].merge(val[keys],on=keys); test.to_csv(root/'validation_selected_test.csv',index=False)
 from scipy.stats import wilcoxon
 chosen=df[df.split=='test'].merge(val[keys],on=keys); comparisons=[]
 for cap in a.capacities:
  for left,right in [('regional_dqn','regional_guard'),('uniform','uniform_guard'),('adaptive','adaptive_guard'),('uniform','adaptive'),('regional_guard','adaptive_guard'),('uniform','selective'),('selective','selective_guard'),('selective_guard','selective_capacity'),('uniform_capacity','selective_capacity'),('regional_capacity','selective_capacity'),('adaptive','drop_asset'),('adaptive','drop_region'),('adaptive','drop_continuity'),('historical','selective_capacity')]:
   x=chosen[(chosen.capacity==cap)&(chosen.method==left)].set_index('seed').coverage; y=chosen[(chosen.capacity==cap)&(chosen.method==right)].set_index('seed').coverage; delta=(y-x).dropna()
   if len(delta):
    import numpy as np
    rng=np.random.default_rng(2027); boot=rng.choice(delta.to_numpy(),size=(5000,len(delta)),replace=True).mean(1); nz=delta[delta!=0]; from scipy.stats import rankdata; ranks=rankdata(abs(nz)); effect=float((ranks*np.sign(nz)).sum()/ranks.sum()) if len(nz) else 0.
    comparisons.append(dict(ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),rank_biserial=effect,capacity=cap,left=left,right=right,n=len(delta),mean_delta=delta.mean(),p=wilcoxon(delta).pvalue if (delta!=0).any() else 1.))
 if comparisons:
  c=pd.DataFrame(comparisons).sort_values('p'); c['holm_p']=(c.p*(len(c)-pd.Series(range(len(c)),index=c.index))).cummax().clip(upper=1); c.to_csv(root/'paired_tests.csv',index=False)
 with zipfile.ZipFile('RESULTS_FOR_ANALYSIS.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in root.iterdir():z.write(f,f.name)
  for f in ['hardware_info.txt','gpu_probe.json','environment.txt','execution.log']:
   if Path(f).exists():z.write(f,f)
if __name__=='__main__':main()
