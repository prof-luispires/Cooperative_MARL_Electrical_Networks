"""E6 calibration and paired analyses. All choice/fit decisions use validation only."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata, binomtest
from e6_core import NEURAL, BASE, CALIBRATED

KEY=["method","capacity","gamma","penalty","acceptance_p"]
METRICS=["coverage","slot_days","selected","hits","forced_acceptances","residual_acceptances","free_decisions","waits","precision","efficiency","collapse"]

def choose_validation(validation):
    """Single pair per method/capacity, common across seeds. Calibration uses only validation occupation."""
    assert set(validation.split)=={"validation"}
    grid=validation.groupby(KEY,as_index=False).agg(
        validation_coverage=("coverage","mean"),validation_slots=("slot_days","mean"),n=("seed","size"))
    neural=grid[grid.method.isin(NEURAL)]
    selected=neural.sort_values(["method","capacity","validation_coverage","gamma","penalty"],
        ascending=[True,True,False,True,True]).drop_duplicates(["method","capacity"])
    # Match each learned policy to two same-order, same-guard curves by nearest validation slots.
    rows=[]
    for _,l in selected.iterrows():
        for kind in ("random","history"):
            ref=f"{kind}_{NEURAL[l.method]}"
            g=grid[(grid.method==ref)&(grid.capacity==l.capacity)].copy()
            if g.empty:raise ValueError(f"Missing calibration curve: {ref}, C={l.capacity}")
            g["gap_slots"]=(g.validation_slots-l.validation_slots).abs()
            # Rounded differences suppress floating roundoff; lower p resolves exact ties, not test or coverage.
            g["gap_sort"]=g.gap_slots.round(9)
            r=g.sort_values(["gap_sort","acceptance_p"]).iloc[0]
            rows.append(dict(method=l.method,capacity=int(l.capacity),gamma=l.gamma,penalty=l.penalty,
                learned_p=l.acceptance_p,reference=ref,reference_gamma=r.gamma,reference_penalty=r.penalty,
                reference_p=r.acceptance_p,learned_validation_slots=l.validation_slots,
                reference_validation_slots=r.validation_slots,validation_gap_slots=r.validation_slots-l.validation_slots,
                validation_gap_pct=100*(r.validation_slots-l.validation_slots)/l.validation_slots if l.validation_slots else np.nan,
                validation_match_within_5pct=(abs(r.validation_slots-l.validation_slots)<=.05*l.validation_slots if l.validation_slots else r.validation_slots==0),
                grid_min_slots=g.validation_slots.min(),grid_max_slots=g.validation_slots.max()))
    return grid,selected,pd.DataFrame(rows)

def paired_stats(d,rng,metric):
    d=np.asarray(d,dtype=float);assert np.isfinite(d).all() and len(d)>0
    v=np.round(d,12);nz=v[v!=0];r=rankdata(abs(nz));rb=float((np.sign(nz)*r).sum()/r.sum()) if len(nz) else 0.
    if metric=="collapse":
        up=int((v>0).sum());down=int((v<0).sum())
        p=binomtest(up,up+down,p=.5).pvalue if up+down else 1.
    else:p=wilcoxon(v).pvalue if len(nz) else 1.
    lo,hi=np.percentile(rng.choice(d,(5000,len(d)),replace=True).mean(axis=1),[2.5,97.5])
    return dict(n=len(d),delta=float(d.mean()),ci_lo=lo,ci_hi=hi,p=p,rank_biserial=rb)

def holm(g):
    g=g.sort_values("p").copy()
    g["p_holm"]=np.minimum(1,np.maximum.accumulate(g.p.to_numpy()*(len(g)-np.arange(len(g)))))
    return g

def group_eval(t,method,cap,gamma,penalty,p):
    g=t[(t.method==method)&(t.capacity==cap)&(t.gamma==gamma)&(t.penalty==penalty)&(t.acceptance_p==p)].set_index("seed").sort_index()
    if g.empty or not g.index.is_unique:raise ValueError((method,cap,gamma,penalty,p))
    return g

def audit_runs(df):
    assert set(df.split)=={"train","validation","test"}
    assert not df.duplicated(KEY+["seed","split"]).any()
    assert (df.slot_days==df.duration_sum).all()
    assert (df.peak<=df.capacity).all() and (df.hits<=df.selected).all() and (df.hits<=df.positives).all()
    assert (df.selected==df.forced_acceptances+df.residual_acceptances).all()
    assert (df.selected+df.waits+df.unavailable==df.candidates).all()
    assert (df.free_decisions==df.residual_acceptances+df.waits).all()
    assert np.allclose(df.hits/df.positives,df.coverage)
    assert np.allclose(df.reward,df.hits-df.penalty*df.slot_days/365,atol=1e-7)
    fixed=df[df.method!="historical_ranked"];assert (fixed.order_sha256==fixed.base_order_sha256).all()
    # Common evaluation ordering is independent of capacity, seed-specific model and hyperparameters.
    assert df[df.split.isin(["validation","test"])].groupby(["seed","split"]).base_order_sha256.nunique().eq(1).all()
    nn=df[df.method.isin(NEURAL)]
    if not nn.empty:
        assert nn.groupby(KEY+["seed"]).weights_sha256.nunique().eq(1).all()
        assert nn.weights_sha256.str.len().eq(64).all()
    # Endpoints: p=0 reproduces the relevant guard-only policy; p=1 reproduces random fill.
    z=df[~df.method.isin(NEURAL)].set_index(["method","seed","capacity","acceptance_p","split"])
    for m,guard in CALIBRATED.items():
        for p in (0.,1.):
            try:g=z.loc[(m,slice(None),slice(None),p,slice(None)),:].reset_index()
            except KeyError:continue
            if g.empty:continue
            if p==0. and guard=="none":
                assert (g.selected==0).all();continue
            ref="random_fill" if p==1. else f"guard_only_{guard}"
            h=z.loc[(ref,slice(None),slice(None),0.,slice(None)),:].reset_index()
            mg=g.merge(h,on=["seed","capacity","split"],validate="one_to_one",suffixes=("_a","_b"))
            assert len(mg)==len(g)
            for k in ("hits","slot_days","selected","peak","action_sha256"):
                assert (mg[k+"_a"]==mg[k+"_b"]).all(),(m,p,k)
    return True

def analyze(df,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    audit_runs(df)
    df=df.copy()
    df["precision"]=df.hits/df.selected.replace(0,np.nan)
    df["efficiency"]=1000*df.hits/df.slot_days.replace(0,np.nan)
    df["collapse"]=(df.selected==0).astype(int)
    df.to_csv(out/"metrics.csv",index=False)
    grid,selected,match=choose_validation(df[df.split=="validation"].copy())
    # Freeze all choices as files BEFORE reading the test partition for comparisons.
    grid.to_csv(out/"validation_grid.csv",index=False)
    selected.to_csv(out/"selected_neural_validation.csv",index=False)
    match.to_csv(out/"matched_reference_validation.csv",index=False)
    metric_summary=df.groupby(["split"]+KEY)[METRICS].agg(["mean","std","count"])
    metric_summary.to_csv(out/"summary.csv")
    if selected.empty:
        print("Baseline-only: audit and validation curves complete; no learned-policy comparisons.",flush=True)
        return
    t=df[df.split=="test"]
    rng=np.random.default_rng(20261222);comparisons=[];pair_rows=[];summary=[];chosen_runs=[]
    for _,l in selected.iterrows():
        cap=int(l.capacity);m=l.method
        g=group_eval(t,m,cap,l.gamma,l.penalty,l.acceptance_p)
        chosen_runs.append(g.reset_index().assign(role="learned",target_method=m))
        refs=[]
        guard=NEURAL[m]
        if guard!="none":refs.append(("guard_only",f"guard_only_{guard}",0.,.05,0.))
        for _,r in match[(match.method==m)&(match.capacity==cap)].iterrows():
            refs.append(("occupation_matched",r.reference,r.reference_gamma,r.reference_penalty,r.reference_p))
        for typ,ref,ga,pe,p in refs:
            h=group_eval(t,ref,cap,ga,pe,p)
            assert g.index.equals(h.index)
            assert (g.order_sha256==h.order_sha256).all()
            chosen_runs.append(h.reset_index().assign(role=typ,target_method=m))
            gs=g.slot_days.mean();hs=h.slot_days.mean()
            info=dict(capacity=cap,method=m,reference=ref,comparison=typ,gamma=l.gamma,penalty=l.penalty,reference_p=p,
                      learned_coverage=g.coverage.mean(),reference_coverage=h.coverage.mean(),
                      learned_slots=gs,reference_slots=hs,test_slot_gap=gs-hs,
                      test_slot_gap_pct=100*(gs-hs)/gs if gs else np.nan,
                      descriptive_test_match_within_5pct=(abs(gs-hs)<=.05*gs if gs else hs==0),
                      learned_forced=g.forced_acceptances.mean(),learned_residual=g.residual_acceptances.mean(),
                      reference_forced=h.forced_acceptances.mean(),reference_residual=h.residual_acceptances.mean())
            summary.append(info)
            for metric in ("coverage","slot_days","collapse"):
                comparisons.append(dict(capacity=cap,method=m,reference=ref,comparison=typ,reference_p=p,metric=metric,
                                        **paired_stats(g[metric]-h[metric],rng,metric)))
            for seed in g.index:
                pair_rows.append(dict(capacity=cap,seed=seed,method=m,reference=ref,comparison=typ,reference_p=p,
                    coverage_delta=g.loc[seed,"coverage"]-h.loc[seed,"coverage"],
                    slots_delta=g.loc[seed,"slot_days"]-h.loc[seed,"slot_days"],
                    collapse_delta=g.loc[seed,"collapse"]-h.loc[seed,"collapse"]))
    pd.concat(chosen_runs,ignore_index=True).to_csv(out/"selected_test_runs.csv",index=False)
    pd.DataFrame(summary).to_csv(out/"paired_summary.csv",index=False)
    pd.DataFrame(pair_rows).to_csv(out/"paired_seed_differences.csv",index=False)
    f=pd.DataFrame(comparisons)
    pd.concat([holm(g) for _,g in f.groupby("metric")],ignore_index=True).to_csv(out/"paired_primary_tests.csv",index=False)
    # Secondary architecture contrasts: selective vs uniform and regional, common order/guard.
    rows=[]
    for cap in sorted(selected.capacity.unique()):
        l=selected[(selected.method=="selective_capacity")&(selected.capacity==cap)].iloc[0]
        g=group_eval(t,l.method,cap,l.gamma,l.penalty,l.acceptance_p)
        for ref in ("uniform_capacity","regional_capacity"):
            r=selected[(selected.method==ref)&(selected.capacity==cap)].iloc[0]
            h=group_eval(t,r.method,cap,r.gamma,r.penalty,r.acceptance_p)
            assert g.index.equals(h.index) and (g.order_sha256==h.order_sha256).all()
            for metric in ("coverage","slot_days"):
                rows.append(dict(capacity=cap,method=l.method,reference=ref,metric=metric,**paired_stats(g[metric]-h[metric],rng,metric)))
    f=pd.DataFrame(rows)
    pd.concat([holm(g) for _,g in f.groupby("metric")],ignore_index=True).to_csv(out/"paired_architecture_tests.csv",index=False)
    print("E6 analysis complete: primary comparison counts",pd.DataFrame(comparisons).groupby("metric").size().to_dict(),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("runs",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    analyze(pd.read_csv(a.runs,keep_default_na=False),a.out)
