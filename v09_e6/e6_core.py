"""E6: common-order replay, matched guards, no future information in policies."""
from __future__ import annotations
import hashlib, math, time
from collections import defaultdict, deque
from functools import lru_cache
import numpy as np
import pandas as pd
from experiment import load

NEURAL = {
    "ddqn": "none", "regional_capacity": "capacity",
    "uniform_capacity": "capacity", "adaptive_guard": "fixed",
    "selective_capacity": "capacity",
}
BASE = {
    "guard_only_fixed": "fixed", "guard_only_capacity": "capacity",
    "random_fill": "none", "historical_ranked": "none",
}
CALIBRATED = {
    f"{kind}_{guard}": guard
    for kind in ("random", "history") for guard in ("none", "fixed", "capacity")
}
GUARDS = NEURAL | BASE | CALIBRATED
SPLIT_ID = {"train": 0, "validation": 1, "test": 2}
STREAM_ORDER = 901
STREAM_ACCEPT = 902
STREAM_LEARN = 903

@lru_cache(maxsize=1)
def partition():
    """Exactly the original T3 temporal cohort; stable IDs are original CSV row indices."""
    d = load()
    y = d.start.map(lambda v: pd.Timestamp.fromordinal(v).year)
    e = d.end.map(lambda v: pd.Timestamp.fromordinal(v).year)
    d["split"] = "excluded"
    d.loc[(y<=2020)&(e<=2020),"split"]="train"
    d.loc[(y>2020)&(e<=2022),"split"]="validation"
    d.loc[(y>2022)&(e<=2024),"split"]="test"
    d = d[d.split!="excluded"].copy()
    d["_candidate_id"] = d.index.astype(int)
    counts = d.groupby("split").target.agg(["size","sum"])
    for s, expected in {"train": (986,119), "validation": (707,24), "test": (544,23)}.items():
        if tuple(counts.loc[s]) != expected:
            raise ValueError(f"T3 partition changed: {s}={tuple(counts.loc[s])}; expected {expected}")
    if not d._candidate_id.is_unique or not (d.end>=d.start).all():
        raise ValueError("Invalid candidate identifiers/durations")
    return d

def stream(seed, split, epoch, code):
    return np.random.default_rng(np.random.SeedSequence([seed, SPLIT_ID[split], epoch, code]))

def guard_trigger(kind, occupied, cap):
    if occupied >= cap or kind == "none":
        return False
    tau = .25 if kind == "fixed" else min(.75, .15 + cap/512)
    return occupied/cap <= tau

def historical_probability(p, r):
    # Residual acceptance: prior odds weighted by historical posterior odds.
    # r=(h+1)/(n+2), so strictly between 0 and 1; endpoints p=0,1 exact.
    return (p*r)/(p*r+(1-p)*(1-r))

def make_batches(g, seed, split, epoch):
    """Fixed order and one exogenous uniform draw per candidate, independent of decisions.
    Uses sorted stable row IDs and independent split/epoch RNG streams; hashes can be audited.
    """
    order_rng = stream(seed,split,epoch,STREAM_ORDER)
    accept_rng = stream(seed,split,epoch,STREAM_ACCEPT)
    out = {}
    base_hash = hashlib.sha256()
    for t,b in g.groupby("start",sort=True):
        records = b.sort_values("_candidate_id").to_dict("records")
        order_rng.shuffle(records)
        for z in records:
            z["_u"] = float(accept_rng.random())
            base_hash.update(f"{int(t)}:{int(z['_candidate_id'])};".encode())
        out[int(t)] = records
    return out,base_hash.hexdigest()

class Learner:
    """V0.8r architecture and update, separated from exogenous replay streams."""
    def __init__(self, method, seed, device, gamma):
        import torch
        from neural_v08 import Net
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        if str(device).startswith("cuda"):
            torch.cuda.manual_seed_all(seed)
        # Workstation launcher sets CUBLAS_WORKSPACE_CONFIG before importing torch.
        torch.use_deterministic_algorithms(True)
        self.torch=torch; self.device=device; self.gamma=gamma
        self.rng=np.random.default_rng(np.random.SeedSequence([seed,STREAM_LEARN]))
        self.net=Net(method).to(device)
        self.target=Net(method).to(device)
        self.target.load_state_dict(self.net.state_dict())
        self.opt=torch.optim.Adam(self.net.parameters(),lr=.001)
        self.replay=deque(maxlen=20000); self.steps=0
    def add(self,old,a,r,x,discount,mask):
        self.replay.append((old,a,r,x,discount,mask))
        if len(self.replay)<32:return
        torch=self.torch
        b=[self.replay[i] for i in self.rng.choice(len(self.replay),32,replace=False)]
        x,a,r,n,disc,mask=zip(*b)
        x=torch.tensor(np.array(x),device=self.device)
        n=torch.tensor(np.array(n),device=self.device)
        a=torch.tensor(a,device=self.device)
        r=torch.tensor(r,dtype=torch.float32,device=self.device)
        disc=torch.tensor(disc,dtype=torch.float32,device=self.device)
        mask=torch.tensor(mask,device=self.device)
        with torch.no_grad():
            tq=self.target(n).masked_fill(~mask,-1e9)
            nq=tq.gather(1,self.net(n).masked_fill(~mask,-1e9).argmax(1,keepdim=True)).squeeze(1)
            y=r+disc*nq
        loss=torch.nn.functional.smooth_l1_loss(self.net(x).gather(1,a[:,None]).squeeze(1),y)
        self.opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.net.parameters(),5);self.opt.step()
        self.steps+=1
        if self.steps%100==0:self.target.load_state_dict(self.net.state_dict())
    def action(self,x,training):
        torch=self.torch
        with torch.no_grad():
            a=int(self.net(torch.tensor(x,device=self.device)[None]).argmax().item())
        if training and self.rng.random()<.2:a=int(self.rng.integers(2))
        return a
    def weights_hash(self):
        h=hashlib.sha256()
        for name,value in sorted(self.net.state_dict().items()):
            h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

def run(job,device="cpu",epochs=10,data=None,learner_factory=Learner):
    """job=(method,seed,capacity,gamma,penalty,acceptance_p).

    Only learned policies train; each stage resets histories and occupancy as V0.8r.
    The original ranked historical reference reorders the common daily list by
    available history (explicit exception; never used as a matched-order control).
    """
    method,seed,cap,gamma,penalty,p = job
    if method not in GUARDS or not 0<=p<=1 or cap<=0:raise ValueError(job)
    neural=method in NEURAL
    if not neural:epochs=1
    d=partition() if data is None else data
    threshold=d[d.split=="train"]["saidi mt min"].median()
    learner=learner_factory(method,seed,device,gamma) if neural else None
    begin=time.perf_counter();rows=[]
    for ep in range(epochs+2):
        split="train" if ep<epochs else "validation" if ep==epochs else "test"
        training=split=="train"
        # Test/validation epoch always zero, not dependent on number of training iterations.
        g=d[d.split==split]
        batches,base_digest=make_batches(g,seed,split,ep if training else 0)
        hist=defaultdict(lambda:[0,0]);reg=defaultdict(lambda:[0,0]);last={}
        active=[];pending=None;regions=defaultdict(lambda:[0,0])
        selected=hits=days=peak=waits=forced=residual=unavailable=free_decisions=0
        duration_sum=0;reward=0.;actual=hashlib.sha256();actions=hashlib.sha256()
        def finish(x,mask):
            nonlocal pending
            if pending is not None and training and neural:
                old,a,r,lag=pending
                learner.add(old,a,r,x,gamma**lag,mask)
            pending=None
        for t in range(int(g.start.min()),int(g.end.max())+2):
            completed=[v for v in active if v[0]<t];active=[v for v in active if v[0]>=t]
            r=sum(v[2] for v in completed)-penalty*len(active)/365
            days+=len(active);reward+=r
            if pending is not None:
                old,a,acc,lag=pending;pending=(old,a,acc+gamma**lag*r,lag+1)
            for end,asset,y,region in completed:
                hist[asset][0]+=1;hist[asset][1]+=y
                reg[region][0]+=1;reg[region][1]+=y;hits+=y
            batch=batches.get(t,[])
            if method=="historical_ranked":
                # Stable sort preserves common order when equal prior scores.
                batch=sorted(batch,key=lambda z:(hist[z["Código"]][1]+1)/(hist[z["Código"]][0]+2),reverse=True)
            for z in batch:
                cid=int(z["_candidate_id"]);actual.update(f"{t}:{cid};".encode())
                asset=z["Código"];region=z["region"];n,h=hist[asset];nr,hr=reg[region]
                regions[region][0]+=1
                occupied=len(active);occ=occupied/cap;available=occupied<cap
                guard=guard_trigger(GUARDS[method],occupied,cap)
                if neural:
                    age=float(t-last.get(asset,-100000)>365)
                    risk=z["saidi mt min"];risk=0 if np.isnan(risk) else float(1+int(risk>threshold))/2
                    x=np.array([(h+1)/(n+2),min(n/20,1),age,occ,(hr+1)/(nr+2),min(nr/100,1),age,occ,risk,age,occ,min(len(batch)/20,1),math.log2(cap)/9],dtype=np.float32)
                    finish(x,[not guard,available])
                if not available:
                    a=0;unavailable+=1
                elif guard:
                    a=1;forced+=1
                else:
                    free_decisions+=1
                    if neural:a=learner.action(x,training)
                    elif method in ("random_fill","historical_ranked"):a=1
                    elif method.startswith("guard_only"):a=0
                    elif method.startswith("random_"):a=int(z["_u"]<p)
                    elif method.startswith("history_"):a=int(z["_u"]<historical_probability(p,(h+1)/(n+2)))
                    else:raise ValueError(method)
                    residual+=a
                actions.update(f"{t}:{cid}:{a};".encode())
                if a:
                    # Completion and target are simulator outcomes, not policy inputs.
                    active.append((int(z["end"]),asset,float(z["target"]),region))
                    selected+=1;last[asset]=t;regions[region][1]+=1;days+=1
                    duration_sum+=int(z["end"])-t+1
                    reward-=penalty/365
                elif available:waits+=1
                if training and neural:pending=(x,a,-penalty/365 if a else 0.,0)
                peak=max(peak,len(active))
                assert peak<=cap
        if pending is not None and training and neural:
            old,a,r,lag=pending;learner.add(old,a,r,np.zeros(13,dtype=np.float32),0.,[True,False])
        assert not active and days==duration_sum and selected==forced+residual
        assert selected+waits+unavailable==len(g) and residual+waits==free_decisions
        assert math.isclose(reward,hits-penalty*days/365,rel_tol=1e-8,abs_tol=1e-7)
        observed_digest=actual.hexdigest()
        if method!="historical_ranked":assert observed_digest==base_digest
        if training and ep!=epochs-1:continue
        positives=int(g.target.sum());rates=[b/a for a,b in regions.values()]
        rows.append(dict(group="e6",window="T3",method=method,seed=seed,capacity=cap,gamma=gamma,penalty=penalty,
            acceptance_p=p,guard=GUARDS[method],split=split,candidates=len(g),positives=positives,selected=selected,hits=hits,
            coverage=hits/positives if positives else float("nan"),slot_days=days,duration_sum=duration_sum,
            peak=peak,reward=reward,waits=waits,unavailable=unavailable,forced_acceptances=forced,
            residual_acceptances=residual,free_decisions=free_decisions,regional_gap=max(rates)-min(rates),
            order_sha256=observed_digest,base_order_sha256=base_digest,action_sha256=actions.hexdigest(),
            weights_sha256=learner.weights_hash() if neural else "",
            seconds=time.perf_counter()-begin,device=device,updates=learner.steps if neural else 0))
    if neural:assert len({r["weights_sha256"] for r in rows})==1,"Frozen weights changed during evaluation"
    return rows
