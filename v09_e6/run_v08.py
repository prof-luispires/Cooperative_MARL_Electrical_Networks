"""Frozen-policy transfer tests; retrospective, not independent confirmation."""
import argparse, itertools, json, hashlib, zipfile, time, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
from experiment import load
from neural_v08 import run
METHODS=['random','round_robin','historical','ucb','dqn','ddqn','regional_capacity','uniform','uniform_capacity','adaptive','adaptive_guard','selective_capacity','drop_continuity']
WINDOWS={'T1':(2017,2018,2020),'T2':(2019,2020,2022),'T3':(2020,2022,2024),'T4':(2021,2022,2024)}
def partition(window,region=''):
 d=load(); a,b,c=WINDOWS[window]; y=d.start.map(lambda v:pd.Timestamp.fromordinal(v).year); e=d.end.map(lambda v:pd.Timestamp.fromordinal(v).year)
 d['split']='excluded'; d.loc[(y<=a)&(e<=a),'split']='train'; d.loc[(y>a)&(e<=b),'split']='validation'; d.loc[(y>b)&(e<=c),'split']='test'
 if region: d=d[((d.region!=region)&(d.split!='test'))|((d.region==region)&(d.split=='test'))]
 return d[d.split!='excluded'].copy()
def execute(job,device,epochs):
 group,window,region,m,seed,cap,gamma,penalty,noise,drop=job; d=partition(window,region); counts=d.groupby('split').target.agg(['size','sum']);
 if any(k not in counts.index for k in ['train','validation','test']) or counts.loc['train','sum']==0: return [{'group':group,'window':window,'region':region,'method':m,'seed':seed,'capacity':cap,'gamma':gamma,'penalty':penalty,'noise':noise,'drop':drop,'split':'skipped','reason':'empty or zero-positive partition'}]
 rows=run((m,seed,cap,gamma,penalty),device,epochs if m not in METHODS[:4] else 1,data=d,train_caps=[8,32,128,256] if group=='capacity' else None,noise=noise,drop=drop)
 return [r|dict(group=group,window=window,region=region,noise=noise,drop=drop) for r in rows]
def main():
 p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=20);p.add_argument('--seeds',type=int,default=30);p.add_argument('--epochs',type=int,default=10);p.add_argument('--groups',nargs='+',choices=['temporal','geographic','capacity','robustness'],default=['temporal','geographic','capacity','robustness']);p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS);p.add_argument('--capacities',nargs='+',type=int,default=[32,128]);p.add_argument('--regions',nargs='+',default=sorted(load().region.unique()));p.add_argument('--cpu',action='store_true'); a=p.parse_args(); import torch
 devices=['cpu'] if a.cpu else ['cuda:'+str(i) for i in range(torch.cuda.device_count())]; assert devices,'No CUDA; use --cpu'; scenarios=[]
 if 'temporal' in a.groups: scenarios += [('temporal',w,'',c,0.,-1) for w,c in itertools.product(WINDOWS,a.capacities)]
 if 'geographic' in a.groups: scenarios += [('geographic','T3',r,c,0.,-1) for r,c in itertools.product(a.regions,a.capacities)]
 if 'capacity' in a.groups: scenarios += [('capacity','T3','',c,0.,-1) for c in [8,12,16,24,32,48,64,96,128,192,256,384,512]]
 if 'robustness' in a.groups: scenarios += [('robustness','T3','',c,n,d) for c,(n,d) in itertools.product(a.capacities,[(0.,-1),(.1,-1),(.2,-1),(.4,-1),(0.,0),(0.,1),(0.,2)])]
 jobs=[(g,w,r,m,s,c,ga,pe,n,d) for g,w,r,c,n,d in scenarios for m in a.methods for s in range(a.seeds) for ga,pe in ([(0.,.05)] if m in METHODS[:4] else list(itertools.product([0.,.9],[0.,.05])))]; cfg=vars(a)|{'devices':devices,'hashes':{f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ['neural_v08.py','experiment.py','run_v08.py','integrated.csv']}}; root=Path('results_v08')/hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:16];root.mkdir(parents=True,exist_ok=True);(root/'config.json').write_text(json.dumps(cfg,indent=2)); paths={j:root/(hashlib.sha256(repr(j).encode()).hexdigest()[:24]+'.json') for j in jobs}; todo=[j for j in jobs if not paths[j].exists()];print('Total jobs:',len(jobs),'remaining:',len(todo),flush=True); ctx=mp.get_context('spawn'); pools=[ProcessPoolExecutor(max_workers=1,mp_context=ctx) for _ in devices];cpu=ProcessPoolExecutor(max_workers=a.workers,mp_context=ctx); start=time.monotonic()
 try:
  fs={ (cpu.submit(execute,j,'cpu',a.epochs) if j[3] in METHODS[:4] else pools[i%len(pools)].submit(execute,j,devices[i%len(devices)],a.epochs)):j for i,j in enumerate(todo)}
  for i,f in enumerate(as_completed(fs),1):
   path=paths[fs[f]];tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(f.result()));tmp.replace(path);print(f'{i}/{len(todo)} ETA {(time.monotonic()-start)/i*(len(todo)-i)/60:.1f} min',flush=True)
 finally:
  for pool in pools+[cpu]:pool.shutdown()
 df=pd.DataFrame([r for j in jobs for r in json.loads(paths[j].read_text())]);df.to_csv(root/'runs.csv',index=False); good=df[df.split!='skipped'].copy();
 if len(good):
  good['precision']=good.hits/good.selected.replace(0,float('nan'));good['efficiency']=1000*good.hits/good.slot_days.replace(0,float('nan'));good['collapse']=(good.selected==0).astype(int); keys=['group','window','region','method','capacity','noise','drop','gamma','penalty'];good.groupby(['split']+keys)[['coverage','slot_days','precision','efficiency','collapse']].agg(['mean','std','count']).to_csv(root/'summary.csv');good.to_csv(root/'metrics.csv',index=False)
 with zipfile.ZipFile('RESULTS_FOR_ANALYSIS.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in root.iterdir():z.write(f,f.name)
  for name in ['hardware_info.txt','environment.txt','execution.log','gpu_probe.json']:
   if Path(name).exists():z.write(name,name)
if __name__=='__main__':main()
