"""E6 orchestrator: two GPU workers, independent CPU pool, resumable exact job manifest."""
import argparse,hashlib,itertools,json,multiprocessing as mp,os,sys,time,zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import pandas as pd
from e6_core import NEURAL,BASE,CALIBRATED,run,partition
from analysis_e6 import analyze

ROOT=Path(__file__).resolve().parent
CODE_FILES=["e6_core.py","run_v09.py","analysis_e6.py","neural_v08.py","experiment.py","integrated.csv","run_ubuntu.sh","requirements.txt","test_e6.py"]
def job_id(job):return hashlib.sha256(json.dumps(job,separators=(",",":")).encode()).hexdigest()[:24]
def atomic_json(path,obj):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(obj,allow_nan=False,indent=2));tmp.replace(path)
def jobs_for(caps,seeds,ps,baseline_only=False):
    for c,s in itertools.product(caps,range(seeds)):
        if not baseline_only:
            for m,(ga,pe) in itertools.product(NEURAL,itertools.product([0.,.9],[0.,.05])):
                yield (m,s,c,ga,pe,0.)
        for m in BASE:yield (m,s,c,0.,.05,0.)
        for m,p in itertools.product(CALIBRATED,ps):yield (m,s,c,0.,.05,p)
def valid_checkpoint(path,job):
    try:
        r=json.loads(path.read_text())
        if len(r)!=3 or {v["split"] for v in r}!={"train","validation","test"}:return False
        return all((v["method"],v["seed"],v["capacity"],v["gamma"],v["penalty"],v["acceptance_p"])==job and v["group"]=="e6" for v in r)
    except (OSError,ValueError,TypeError,KeyError):return False
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=20,help="total CPU budget, including host GPU workers")
    p.add_argument("--seeds",type=int,default=30);p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--capacities",type=int,nargs="+",default=[32,128])
    p.add_argument("--smoke",action="store_true",help="2 seeds, 1 epoch, capacity 32, p=0,0.5,1")
    p.add_argument("--baseline-only",action="store_true",help="CPU-only diagnostics; never substitutes for the full campaign")
    p.add_argument("--cpu",action="store_true",help="explicit CPU neural fallback; can be slow")
    p.add_argument("--dry-run",action="store_true",help="print planned job count only")
    a=p.parse_args()
    if a.smoke:a.seeds=2;a.epochs=1;a.capacities=[32]
    ps=[0.,.5,1.] if a.smoke else [i/20 for i in range(21)]
    if min(a.workers,a.seeds,a.epochs,*a.capacities)<=0 or len(set(a.capacities))!=len(a.capacities):
        p.error("positive parameters; capacities must be unique")
    jobs=list(jobs_for(a.capacities,a.seeds,ps,a.baseline_only))
    n=sum(j[0] in NEURAL for j in jobs)
    print(f"E6 planned jobs: {len(jobs)} = {n} neural + {len(jobs)-n} CPU references; {3*len(jobs)} partition records",flush=True)
    if a.dry_run:return
    os.chdir(ROOT)
    partition() # verify exact T3 before scheduling
    devices=[]
    if not a.baseline_only and not a.cpu:
        import torch
        devices=[f"cuda:{i}" for i in range(torch.cuda.device_count())]
        if not devices:raise RuntimeError("No CUDA GPU detected; verify driver or explicitly use --cpu")
        # Workstation has two equivalent GPUs; use no more than specified worker budget.
        devices=devices[:max(1,a.workers-1)]
    cpu_workers=max(1,a.workers-len(devices))
    cfg=dict(version="V09_E6",protocol="common_order_guard_and_validation_cost_match",window="T3",
        capacities=a.capacities,seeds=a.seeds,epochs=a.epochs,probability_grid=ps,smoke=a.smoke,
        baseline_only=a.baseline_only,cpu=a.cpu,workers=a.workers,cpu_workers=cpu_workers,devices=devices,
        expected_jobs=len(jobs),expected_neural_jobs=n,expected_cpu_reference_jobs=len(jobs)-n,
        hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in CODE_FILES},
        numpy_version=__import__("numpy").__version__,pandas_version=pd.__version__)
    if not a.baseline_only:
        import torch
        cfg.update(torch_version=torch.__version__,cuda_version=torch.version.cuda,
            gpu_names=[torch.cuda.get_device_name(int(x.split(":")[1])) for x in devices])
    for name in ("environment.txt","gpu_probe.json"):
        if (ROOT/name).exists():cfg[name+"_sha256"]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:16]
    out=ROOT/"results_v09"/key;out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/"config.json",cfg)
    manifest=pd.DataFrame([dict(job_id=job_id(j),method=j[0],seed=j[1],capacity=j[2],gamma=j[3],penalty=j[4],acceptance_p=j[5]) for j in jobs])
    manifest.to_csv(out/"manifest.csv",index=False)
    paths={j:out/(job_id(j)+".json") for j in jobs}
    assert len(set(paths.values()))==len(jobs)
    todo=[j for j in jobs if not valid_checkpoint(paths[j],j)]
    print(f"Run key {key}; resumed {len(jobs)-len(todo)}/{len(jobs)}; CPU workers={cpu_workers}; GPU workers={len(devices)}",flush=True)
    ctx=mp.get_context("spawn")
    cpu=ProcessPoolExecutor(max_workers=cpu_workers,mp_context=ctx)
    gpu=[ProcessPoolExecutor(max_workers=1,mp_context=ctx) for _ in devices]
    started=time.monotonic();neural_i=0;futs={}
    try:
        for j in todo:
            if j[0] in NEURAL and gpu:
                i=neural_i%len(gpu);neural_i+=1
                f=gpu[i].submit(run,j,devices[i],a.epochs)
            else:f=cpu.submit(run,j,"cpu",a.epochs)
            futs[f]=j
        n_done=c_done=0;n_total=sum(j[0] in NEURAL for j in todo);c_total=len(todo)-n_total
        for i,f in enumerate(as_completed(futs),1):
            j=futs[f];rows=f.result();atomic_json(paths[j],rows)
            if j[0] in NEURAL:n_done+=1
            else:c_done+=1
            if i==1 or i%20==0 or i==len(todo):
                elapsed=time.monotonic()-started
                eta=max((elapsed/d*(tot-d) if d else 0) for d,tot in ((n_done,n_total),(c_done,c_total)))/60
                print(f"{i}/{len(todo)} new; neural {n_done}/{n_total}, CPU ref {c_done}/{c_total}; indicative ETA {eta:.1f} min",flush=True)
    except BaseException:
        for f in futs:f.cancel()
        raise
    finally:
        for pool in gpu+[cpu]:pool.shutdown(cancel_futures=True)
    rows=[]
    for j in jobs:
        if not valid_checkpoint(paths[j],j):raise RuntimeError(f"Incomplete checkpoint: {j}")
        rows.extend(r|{"job_id":job_id(j)} for r in json.loads(paths[j].read_text()))
    df=pd.DataFrame(rows);assert len(df)==3*len(jobs)
    df.to_csv(out/"runs.csv",index=False)
    analyze(df,out)
    name="RESULTS_SMOKE.zip" if a.smoke else "RESULTS_BASELINE_ONLY.zip" if a.baseline_only else "RESULTS_FOR_ANALYSIS.zip"
    final=ROOT/name;tmp=final.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file():z.write(f,f.name)
        for f in ("hardware_info.txt","environment.txt","gpu_probe.json","execution.log"):
            if (ROOT/f).exists():z.write(ROOT/f,f)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise RuntimeError("ZIP CRC failure")
    tmp.replace(final);print("Completed:",final,flush=True)
if __name__=="__main__":main()
