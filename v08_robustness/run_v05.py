"""Sequential replay: actual duration hidden until completion; daily rewards; train-only updates."""
import argparse, os, json, time, math, zipfile, hashlib
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
METHODS=['random','round_robin','historical','ucb','central_q','independent_q','cooperative_q']
from adaptive import run
METHODS=['central_v5','independent_v5','cooperative_v5','cooperative_guarded']
def main():
 p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=16); p.add_argument('--seeds',type=int,default=30); p.add_argument('--capacities',type=int,nargs='+',default=[8,16,32,64,128,256]); p.add_argument('--gammas',type=float,nargs='+',default=[0,.5,.9,.95,.99]); p.add_argument('--out',default='results_v05'); p.add_argument('--penalties',type=float,nargs='+',default=[0,.05,.2]); a=p.parse_args(); assert a.workers>0 and a.seeds>0 and min(a.capacities)>0 and all(0<=g<1 for g in a.gammas)
 out=ROOT/a.out; out.mkdir(exist_ok=True); config=dict(vars(a),data_sha256=hashlib.sha256((ROOT/'integrated.csv').read_bytes()).hexdigest(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()+(ROOT/'adaptive.py').read_bytes()+(ROOT/'experiment.py').read_bytes()).hexdigest()); key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]; ck=out/key; ck.mkdir(exist_ok=True); (ck/'config.json').write_text(json.dumps(config,indent=2)); jobs=[(m,s,c,g,l) for c in a.capacities for s in range(a.seeds) for m in METHODS for g in a.gammas for l in a.penalties]; paths={j:ck/('_'.join(map(str,j))+'.json') for j in jobs}; todo=[j for j in jobs if not paths[j].exists()]; print(f'{len(jobs)-len(todo)}/{len(jobs)} resumed',flush=True); start=time.monotonic()
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  fs={pool.submit(run,j):j for j in todo}
  for i,f in enumerate(as_completed(fs),1):
   path=paths[fs[f]]; tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(f.result())); tmp.replace(path)
   if i%10==0 or i==len(todo): print(f'{i}/{len(todo)} new jobs; ETA {(time.monotonic()-start)/i*(len(todo)-i)/60:.1f} min',flush=True)
 df=pd.DataFrame([r for j in jobs for r in json.loads(paths[j].read_text())]); df.to_csv(ck/'runs.csv',index=False); summary=df.groupby(['split','capacity','method','gamma','penalty']).coverage.agg(['mean','std','count']).reset_index(); summary['seed_mc_se']=summary['std']/np.sqrt(summary['count']); summary.to_csv(ck/'summary.csv',index=False)
 # Select discount using validation only, then report matching test rows.
 val=summary[summary.split=='validation'].sort_values(['mean','gamma','penalty'],ascending=[False,True,True]).drop_duplicates(['capacity','method']); test=summary[summary.split=='test'].merge(val[['capacity','method','gamma','penalty']],on=['capacity','method','gamma','penalty']); test.to_csv(ck/'validation_selected_test.csv',index=False)
 import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
 for m,b in test.groupby('method'): plt.plot(b.capacity,b['mean']*100,marker='o',label=m)
 plt.xlabel('Monitoring slots'); plt.ylabel('Positive campaign coverage (%)'); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(ck/'coverage.png',dpi=200); plt.savefig(ck/'coverage.pdf'); plt.close()
 with zipfile.ZipFile(ROOT/'RESULTS_FOR_ANALYSIS.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in ck.glob('*'): z.write(f,f.name)
  for name in ['hardware_info.txt','gpu_probe.json','execution.log','environment.txt']:
   if (ROOT/name).exists(): z.write(ROOT/name,name)
if __name__=='__main__': main()
