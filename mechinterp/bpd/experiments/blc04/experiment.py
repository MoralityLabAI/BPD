"""BLC-04: decision-relative pointer-chase development, CPU."""
import json
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
from torch import nn
N,L,H,T,ROOTS,TRAIN,IID,EDIT,STEPS=4,2,24,3,64,256,256,128,150
ARMS=('kd','weighted_endpoint','uniform_delta','decision_delta','sham1','sham2')
D,SEED=N+L*N*N,202612050400

def solve(g,s):
    for row in g: s=int(row[s])
    return s

def encode(g,s):
    return np.concatenate((np.eye(N)[s],np.eye(N)[g].reshape(-1)))

def pairs(rng,count):
    xs,ys=[],[]
    for _ in range(count):
        while True:
            g=rng.integers(N,size=(L,N)); s=int(rng.integers(N)); t=int(rng.integers(L))
            p=s if t==0 else int(g[0,s]); y=solve(g,s)
            choices=[k for k in range(N) if (k if t==1 else g[1,k])!=y]
            if choices: break
        a=g.copy(); a[t,p]=rng.choice(choices)
        q=int(rng.choice([k for k in range(N) if k!=p])); b=g.copy()
        b[t,q]=rng.choice([k for k in range(N) if k!=g[t,q]])
        assert solve(a,s)!=y and solve(b,s)==y
        for e in (a,b):
            x,z=encode(g,s),encode(e,s)
            assert np.sum((x-z)**2)==2 and np.count_nonzero(g!=e)==1
            xs.append([x,z]); ys.append([y,solve(e,s)])
    return np.asarray(xs),np.asarray(ys)

class Students(nn.Module):
    def __init__(self,gen):
        super().__init__()
        def param(a,b):
            v=torch.randn(1,a,b,generator=gen)/np.sqrt(a)
            return nn.Parameter(v.repeat(len(ARMS),1,1))
        self.e,self.a,self.c=param(D,H),param(H,H),param(H,N)
    def forward(self,x):
        z=x.reshape(1,-1,D)@self.e; h=torch.zeros_like(z); out=[]
        for _ in range(T):
            h=torch.tanh(z+h@self.a); out.append(h@self.c)
        return torch.stack(out,2).reshape(len(ARMS),*x.shape[:-1],T,N)

def root(seed):
    rng=np.random.default_rng(seed); x,y=pairs(rng,TRAIN); ex,ey=pairs(rng,EDIT)
    ix,iy=[],[]
    for _ in range(IID):
        g=rng.integers(N,size=(L,N)); s=int(rng.integers(N)); ix.append(encode(g,s)); iy.append(solve(g,s))
    ix,iy=np.asarray(ix),np.asarray(iy)
    gen=torch.Generator().manual_seed(seed); model=Students(gen); opt=torch.optim.Adam(model.parameters(),lr=.005)
    xt=torch.tensor(x,dtype=torch.float32); one=nn.functional.one_hot(torch.tensor(y),N).float()
    w=np.where(y[:,0]!=y[:,1],1.5,.5); assert w.mean()==1
    weights=torch.tensor(np.stack([np.ones_like(w),w,np.ones_like(w),w,rng.permutation(w),rng.permutation(w)]),dtype=torch.float32)
    ep=torch.tensor([1,1,0,0,0,0],dtype=torch.float32)[:,None,None]
    for _ in range(STEPS):
        ids=torch.randint(len(x),(64,),generator=gen); logits=model(xt[ids]); prob=logits.softmax(-1)
        truth=one[ids][None,:,:,None,:]; err=prob-truth
        ce=-(truth*logits.log_softmax(-1)).sum(-1).mean((1,2,3))
        end=err.square().sum(-1).mean(2); contrast=(err[:,:,1]-err[:,:,0]).square().sum(-1)/4
        extra=(ep*end+(1-ep)*contrast)*weights[:,ids,None]
        loss=ce+.5*end.mean((1,2))+.5*extra.mean((1,2))
        opt.zero_grad(); loss.sum().backward(); opt.step()
    with torch.no_grad():
        il=model(torch.tensor(ix,dtype=torch.float32)); el=model(torch.tensor(ex,dtype=torch.float32)); p=el.softmax(-1).numpy()
        ip=il.argmax(-1).numpy(); pred=el.argmax(-1).numpy()
    correct=(ip==iy[None,:,None]).sum(1); early=correct[:,:2].sum(1)
    ok=pred==ey[None,:,:,None]; both=ok.all(2); changed=pred[:,:,0]!=pred[:,:,1]
    causal=ey[:,0]!=ey[:,1]; nuisance=~causal
    err=p-np.eye(N)[ey][None,:,:,None,:]; diff=(err[:,:,1]-err[:,:,0])**2
    def arm(v): return dict(zip(ARMS,np.asarray(v).tolist()))
    return dict(unit_id=f'blc04-dev-{seed}',seed=seed,early_iid=arm(early),iid_correct=arm(correct),
        paired_effect=str(Fraction(int(early[3]-max(early[0],early[1])),IID*2)),
        sham_effects=[str(Fraction(int(early[4]-early[5]),IID*2))],
        causal_both_correct=arm(both[:,causal].sum(1)),nuisance_both_correct=arm(both[:,nuisance].sum(1)),
        causal_pred_change=arm(changed[:,causal].sum(1)),nuisance_pred_change=arm(changed[:,nuisance].sum(1)),
        causal_response_mse=arm(diff[:,causal].sum(-1).mean(1)),nuisance_response_mse=arm(diff[:,nuisance].sum(-1).mean(1)),
        recovery=arm((~ok[:,:,0]&ok[:,:,1]).sum(1)),corruption=arm((ok[:,:,0]&~ok[:,:,1]).sum(1)))

def main():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    out=Path(__file__).resolve().parent; path=out/'roots.jsonl'
    if path.exists(): raise SystemExit('Use a fresh directory to replay')
    rows=[]
    for i in range(ROOTS):
        r=root(SEED+i); rows.append(r)
        with path.open('a') as f: f.write(json.dumps(r)+'\n')
        print(f'root {i+1}/{ROOTS}',r['paired_effect'],flush=True)
    spec=dict(schema_version=1,experiment_id='BLC-04-POINTER-DEV',independent_unit='independently seeded training and evaluation root (shared pointer task family)',alpha='0.05',scientific_min_effect='0.08',target_effect='0.12',measurement_resolution=str(Fraction(1,IID*2)),sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)
    def avg(k,den=1): return {a:(np.mean([r[k][a] for r in rows],axis=0)/den).tolist() for a in ARMS}
    effects=np.array([float(Fraction(r['paired_effect'])) for r in rows]); summary=dict(roots=ROOTS,fits=ROOTS*len(ARMS),train_pairs=2*TRAIN*ROOTS,iid_examples=IID*ROOTS,eval_pairs=2*EDIT*ROOTS,torch=torch.__version__,numpy=np.__version__,early_iid=avg('early_iid',IID*2),iid_by_visit=avg('iid_correct',IID),primary=float(effects.mean()),root_sd=float(effects.std(ddof=1)),root_signs=[int((effects>0).sum()),int((effects==0).sum()),int((effects<0).sum())],causal_both_correct=avg('causal_both_correct',EDIT),nuisance_both_correct=avg('nuisance_both_correct',EDIT),causal_pred_change=avg('causal_pred_change',EDIT),nuisance_pred_change=avg('nuisance_pred_change',EDIT),causal_response_mse=avg('causal_response_mse'),nuisance_response_mse=avg('nuisance_response_mse'),recovery=avg('recovery',2*EDIT),corruption=avg('corruption',2*EDIT))
    (out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n'); (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
