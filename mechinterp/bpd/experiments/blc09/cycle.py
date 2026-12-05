"""CPU development pilot, BLC-09A."""
import hashlib,json
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
from torch import nn
N,H,ROOTS,TRAIN,EVAL,STEPS,BATCH=8,16,64,128,64,120,32
SEED=202612052000
ARMS=('trace','forced','cycle','sham1','sham2'); A=len(ARMS)

def dataset(rng,n,depth,train,seen):
    gs=[]
    while len(gs)<n:
        g=np.argsort(rng.random((depth,N)),axis=-1)
        h=hashlib.sha256(json.dumps(g.tolist(),separators=(',',':')).encode()).hexdigest()
        if h in seen or (int(h,16)%10<8)!=train: continue
        seen.add(h); gs.append(g)
    g=np.stack(gs); s=rng.integers(N,size=n); t=[s]
    for j in range(depth): t.append(g[np.arange(n),j,t[-1]])
    t=np.stack(t,axis=1); inv=np.argsort(g,axis=-1)[:,::-1].copy()
    return torch.tensor(np.concatenate((g,inv))),torch.tensor(np.concatenate((t,t[:,::-1].copy())))

class Model(nn.Module):
    def __init__(self,gen):
        super().__init__()
        def param(a,b,scale=1): return nn.Parameter((torch.randn((1,a,b),generator=gen)*scale/a**.5).repeat(A,1,1))
        self.v,self.q,self.c=param(N,H),param(H,N,3),param(H,N,3)
    def step(self,h,g):
        return ((h@self.q).softmax(-1).unsqueeze(-1)*self.v[:,g]).sum(-2)
    def path(self,g,s):
        h=self.v[:,s]; ys=[]
        for j in range(g.shape[1]):
            h=self.step(h,g[:,j]); ys.append(h@self.c)
        return torch.stack(ys,2)

def ce(logits,target):
    target=target.expand(logits.shape[:-1])
    return nn.functional.cross_entropy(logits.reshape(-1,N),target.reshape(-1),reduction='none').reshape(logits.shape[:-1])

@torch.no_grad()
def score(model,g,t):
    pred=model.path(g,t[:,0]).argmax(-1); n=len(g)//2
    final=pred[:,:,-1]==t[None,:,-1]; trace=pred==t[None,:,1:]
    inv=torch.argsort(g[:n],dim=-1).flip(1)
    h=model.v[torch.arange(A)[:,None],pred[:,:n,-1]]
    for j in range(inv.shape[1]): h=model.step(h,inv[:,j])
    cons=(h@model.c).argmax(-1)==t[None,:n,0]
    return {a:dict(forward=int(final[i,:n].sum()),inverse=int(final[i,n:].sum()),trace_steps=int(trace[i].sum()),trace_total=trace[i].numel(),roundtrip=int(cons[i].sum()),false_consistent=int((cons[i]&~final[i,:n]).sum())) for i,a in enumerate(ARMS)}

def root(seed):
    rng=np.random.default_rng(seed); seen=set()
    g,t=dataset(rng,TRAIN,3,True,seen); dg,dt=dataset(rng,EVAL,3,False,seen); eg,et=dataset(rng,EVAL,6,False,seen)
    gen=torch.Generator().manual_seed(seed); model=Model(gen); opt=torch.optim.Adam(model.parameters(),lr=.01)
    for _ in range(STEPS):
        ids=torch.randint(len(g),(BATCH,),generator=gen); j=torch.randint(3,(BATCH,),generator=gen); gg,tt=g[ids],t[ids]
        main=ce(model.path(gg,tt[:,0]),tt[None,:,1:]).mean((1,2))
        i=torch.arange(BATCH); rows=gg[i,j]; src=tt[i,j]; dst=tt[i,j+1]
        h=model.step(model.v[:,src],rows); first=ce(h@model.c,dst[None,:]).mean(1)
        h2=torch.stack([h[0],model.v[1,dst],h[2],h[3],h[4]])
        ret=model.step(h2,torch.argsort(rows,dim=-1))@model.c
        labels=torch.stack([src,src,src,src[torch.randperm(BATCH,generator=gen)],src[torch.randperm(BATCH,generator=gen)]])
        loss=main+.25*torch.tensor([0.,1.,1.,1.,1.])*(first+ce(ret,labels).mean(1))
        opt.zero_grad(); loss.sum().backward(); opt.step()
    same,deep=score(model,dg,dt),score(model,eg,et)
    def cnt(a): return deep[a]['forward']+deep[a]['inverse']
    return dict(unit_id=f'blc09-{seed}',seed=seed,same=same,deep=deep,unique_graphs=len(seen),paired_effect=str(Fraction(cnt('cycle')-cnt('forced'),2*EVAL)),sham_effects=[str(Fraction(cnt('sham1')-cnt('sham2'),2*EVAL))])

def main():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    out=Path(__file__).resolve().parent; dest=out/'roots.jsonl'
    if dest.exists(): raise SystemExit('fresh directory required')
    rows=[]
    for seed in range(SEED,SEED+ROOTS):
        r=root(seed); rows.append(r)
        with dest.open('a') as f: f.write(json.dumps(r)+'\n')
        print(seed,r['paired_effect'],flush=True)
    pilot=dict(schema_version=1,experiment_id='BLC-09A-cycle-dev',independent_unit='fresh synthetic data and initialization root; shared task family',alpha='0.05',scientific_min_effect='0.08',target_effect='0.12',measurement_resolution=str(Fraction(1,2*EVAL)),sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)
    (out/'pilot.json').write_text(json.dumps(pilot,indent=2)+'\n')
    def agg(split):return {a:{k:sum(r[split][a][k] for r in rows) for k in rows[0][split][a]} for a in ARMS}
    e=np.array([float(Fraction(r['paired_effect'])) for r in rows]); rng=np.random.default_rng(1941)
    summary=dict(roots=ROOTS,fits=ROOTS*A,same=agg('same'),deep=agg('deep'),primary_mean=float(e.mean()),root_signs=[int((e>0).sum()),int((e==0).sum()),int((e<0).sum())],descriptive_bootstrap95=np.quantile(e[rng.integers(ROOTS,size=(10000,ROOTS))].mean(1),[.025,.975]).tolist(),torch=torch.__version__,numpy=np.__version__)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
