"""Candidate-level sequential DQN; shared binary action, not canonical joint-action QMIX."""
import numpy as np, torch, math, time
from torch import nn
from collections import defaultdict, deque
from experiment import load
METHODS=['random','round_robin','historical','ucb','dqn','ddqn','regional_dqn','regional_guard','uniform','uniform_guard','adaptive','adaptive_guard','monotonic']
METHODS += ['selective','selective_guard','selective_capacity','uniform_capacity','regional_capacity','drop_asset','drop_region','drop_continuity']
class Net(nn.Module):
 def __init__(self,method):
  super().__init__(); self.method=method; self.local=nn.ModuleList([nn.Sequential(nn.Linear(5,32),nn.ReLU(),nn.Linear(32,2)) for _ in range(3)]); self.central=nn.Sequential(nn.Linear(13,64),nn.ReLU(),nn.Linear(64,2)); self.gate=nn.Sequential(nn.Linear(13,32),nn.ReLU(),nn.Linear(32,3)); self.bias=nn.Linear(13,1)
 def forward(self,x):
  if self.method in ['dqn','ddqn']: return self.central(x)
  q=torch.stack([m(torch.cat((x[:,i*4:(i+1)*4],x[:,12:13]),1)) for i,m in enumerate(self.local)],1)
  if self.method.startswith('regional'): return q[:,1]
  if self.method.startswith('uniform'): return q.mean(1)
  w=self.gate(x).softmax(1)
  if self.method.startswith('selective'):
   keep=w.topk(2,dim=1).indices; mask=torch.zeros_like(w).scatter_(1,keep,1.); w=w*mask; w=w/w.sum(1,keepdim=True)
  if self.method.startswith('drop_'):
   i=['drop_asset','drop_region','drop_continuity'].index(self.method); mask=torch.ones_like(w); mask[:,i]=0; w=w*mask; w=w/w.sum(1,keepdim=True)
  y=(q*w.unsqueeze(-1)).sum(1)
  return y+self.bias(x) if self.method=='monotonic' else y

def run(job,device='cpu',epochs=3, data=None, train_caps=None, noise=0., drop=-1):
 method,seed,cap,gamma,penalty=job; torch.set_num_threads(1); torch.manual_seed(seed); rng=np.random.default_rng(seed); mask_rng=np.random.default_rng(np.random.SeedSequence([seed,20261221])); d=load() if data is None else data; threshold=d[d.split=='train']['saidi mt min'].median(); neural=method not in METHODS[:4]; net=Net(method).to(device); target=Net(method).to(device); target.load_state_dict(net.state_dict()); opt=torch.optim.Adam(net.parameters(),lr=.001); replay=deque(maxlen=20000); steps=0; rows=[]; begin=time.perf_counter()
 def learn():
  nonlocal steps
  if len(replay)<32:return
  b=[replay[i] for i in rng.choice(len(replay),32,replace=False)]; x,a,r,n,disc,mask=zip(*b); x=torch.tensor(np.array(x),device=device); n=torch.tensor(np.array(n),device=device); a=torch.tensor(a,device=device); r=torch.tensor(r,dtype=torch.float32,device=device); disc=torch.tensor(disc,dtype=torch.float32,device=device); mask=torch.tensor(mask,device=device)
  with torch.no_grad():
   tq=target(n).masked_fill(~mask,-1e9); nq=tq.max(1).values if method=='dqn' else tq.gather(1,net(n).masked_fill(~mask,-1e9).argmax(1,keepdim=True)).squeeze(1); y=r+disc*nq
  loss=nn.functional.smooth_l1_loss(net(x).gather(1,a[:,None]).squeeze(1),y); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),5); opt.step(); steps+=1
  if steps%100==0:target.load_state_dict(net.state_dict())
 for ep in range(epochs+2):
  split='train' if ep<epochs else 'validation' if ep==epochs else 'test'; training=split=='train'; cap=int(train_caps[ep%len(train_caps)]) if training and train_caps else job[2]; g=d[d.split==split]; hist=defaultdict(lambda:[0,0]); reg=defaultdict(lambda:[0,0]); last={}; active=[]; pending=None; selected=hits=days=peak=waits=0; reward=0.; regions=defaultdict(lambda:[0,0]); total=0; previous_day=None
  def finish(x,mask,t):
   nonlocal pending
   if pending is not None and training and neural:
    old,a,r,lag=pending; replay.append((old,a,r,x,gamma**lag,mask)); learn()
   pending=None
  batches={int(t):b.to_dict('records') for t,b in g.groupby('start')}
  for t in range(int(g.start.min()),int(g.end.max())+2):
   completed=[v for v in active if v[0]<t]; active=[v for v in active if v[0]>=t]; r=sum(v[2] for v in completed)-penalty*len(active)/365; days+=len(active); reward+=r
   if pending is not None:
    old,a,acc,lag=pending; pending=(old,a,acc+gamma**lag*r,lag+1)
   for end,asset,y,region in completed:
    hist[asset][0]+=1; hist[asset][1]+=y; reg[region][0]+=1; reg[region][1]+=y; hits+=y; total+=1
   batch=batches.get(t,[]); rng.shuffle(batch)
   if method=="round_robin": batch.sort(key=lambda z:last.get(z["Código"],-100000))
   if method in ["historical","ucb"]:
    def score(z):
     n,h=hist[z["Código"]]; return (h+1)/(n+2)+(math.sqrt(2*math.log(2+total)/(n+1)) if method=="ucb" else 0)
    batch.sort(key=score,reverse=True)
   for z in batch:
    asset=z['Código']; region=z['region']; n,h=hist[asset]; nr,hr=reg[region]; regions[region][0]+=1; occ=len(active)/cap; age=float(t-last.get(asset,-100000)>365); risk=z['saidi mt min']; risk=0 if np.isnan(risk) else float(1+int(risk>threshold))/2; x=np.array([(h+1)/(n+2),min(n/20,1),age,occ,(hr+1)/(nr+2),min(nr/100,1),age,occ,risk,age,occ,min(len(batch)/20,1),math.log2(cap)/9],dtype=np.float32)
    if not training and split=='test':
     if noise: x[:12]=np.where(mask_rng.random(12)<noise,0.,x[:12])
     if drop>=0: x[drop*4:(drop+1)*4]=0.
    available=len(active)<cap; guard=((method.endswith('guard') and occ<=.25) or (method.endswith('capacity') and occ<=min(.75,.15+cap/512))) and available; mask=[not guard,available]; finish(x,mask,t)
    if not available:a=0
    elif guard:a=1
    elif neural:
     with torch.no_grad():a=int(net(torch.tensor(x,device=device)[None]).argmax().item())
     if training and rng.random()<.2:a=int(rng.integers(2))
    else:
     # Baselines rank candidates below; accept until full.
     a=1
    if a:
     active.append((int(z['end']),asset,float(z['target']),region)); selected+=1; last[asset]=t; regions[region][1]+=1; days+=1; reward-=penalty/365
    elif available:waits+=1
    if training and neural:pending=(x,a,-penalty/365 if a else 0.,0)
    peak=max(peak,len(active)); assert peak<=cap
  if pending is not None and training and neural:
   old,a,r,lag=pending; replay.append((old,a,r,np.zeros(13,dtype=np.float32),0.,[True,False])); learn()
  if training and ep!=epochs-1:continue
  positives=int(g.target.sum()); rates=[b/a for a,b in regions.values()]; rows.append(dict(method=method,seed=seed,capacity=cap,gamma=gamma,penalty=penalty,split=split,positives=positives,selected=selected,hits=hits,coverage=hits/positives if positives else float('nan'),slot_days=days,peak=peak,reward=reward,waits=waits,regional_gap=max(rates)-min(rates) if rates else float("nan"),seconds=time.perf_counter()-begin,device=device,updates=steps))
 return rows
