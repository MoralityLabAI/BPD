"""PTO-inspired adaptive displacement projection, CPU frozen-feature pilot."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
SEEDS=(3701,3702,3703,3704,3705)
ARMS=('adamw','hard','soft','adaptive','random_adaptive','shuffled_adaptive')
def project(old,new,u,cal,w0,budget=.4):
    component=((new-old)@u)@u.T
    for a in (0.,.25,.5,.75,1.):
        w=new-a*component
        if (cal@(w-w0).T).square().mean().sqrt().item()<=budget: return w,a,True
    return new-component,1.,False
def fixture(seed):
    g=torch.Generator().manual_seed(seed); rand=lambda *s:torch.randn(*s,generator=g)
    q=torch.linalg.qr(rand(48,48)).Q; w=rand(8,48)*.45; teacher=w+rand(8,48)*.7
    def protect(n):return rand(n,24)@q[:,:24].T+.035*rand(n,48)
    x=rand(1024,48)*.65; vx=rand(512,48)*.65
    return dict(w0=w,x=x,y=(x@teacher.T).softmax(-1),vx=vx,vy=(vx@teacher.T).softmax(-1),basis_x=protect(768),cal=protect(512),test=protect(1536),batches=torch.randint(1024,(80,64),generator=g))
def run(seed,d):
    w0=d['w0']; rank=min(24,w0.shape[1]//2); u=torch.linalg.svd(d['basis_x'],full_matrices=False).Vh[:rank].T
    g=torch.Generator().manual_seed(seed+9); r=torch.linalg.qr(torch.randn(w0.shape[1],rank,generator=g)).Q; sh=u[torch.randperm(u.shape[0],generator=g)]
    def nll(w,x,p):return -(p*F.log_softmax(x@w.T,-1)).sum(-1).mean()
    base=nll(w0,d['vx'],d['vy']).item(); p0=F.log_softmax(d['test']@w0.T,-1); out=[]
    for arm in ARMS:
        w=nn.Parameter(w0.clone()); opt=torch.optim.AdamW([w],lr=.02); alphas=[]; misses=0
        for idx in d['batches']:
            old=w.detach().clone(); opt.zero_grad(); nll(w,d['x'][idx],d['y'][idx]).backward(); opt.step()
            with torch.no_grad():
                if arm in ('hard','soft'):
                    a=1. if arm=='hard' else .8; w.copy_(w-a*((w-old)@u)@u.T)
                elif arm.endswith('adaptive'):
                    z,a,ok=project(old,w,{'adaptive':u,'random_adaptive':r,'shuffled_adaptive':sh}[arm],d['cal'],w0);w.copy_(z);misses+=not ok
                else:a=0.
                alphas.append(a)
        with torch.no_grad():
            p1=F.log_softmax(d['test']@w.T,-1)
            out.append(dict(seed=seed,arm=arm,gain=base-nll(w,d['vx'],d['vy']).item(),kl=(p0.exp()*(p0-p1)).sum(-1).mean().item(),retention=(p0.argmax(-1)==p1.argmax(-1)).float().mean().item(),alpha=sum(alphas)/len(alphas),budget_misses=misses))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--trace',type=Path);p.add_argument('--out',type=Path,default=Path('pto02_results.json'));a=p.parse_args();t=time.perf_counter()
    data=torch.load(a.trace,map_location='cpu',weights_only=True) if a.trace else None
    rows=[z for s in (SEEDS if data is None else SEEDS[:1]) for z in run(s,fixture(s) if data is None else data)]
    summary={arm:{k:sum(r[k] for r in rows if r['arm']==arm)/sum(r['arm']==arm for r in rows) for k in ('gain','kl','retention','alpha','budget_misses')} for arm in ARMS}
    a.out.write_text(json.dumps(dict(scope='supplied frozen features' if data is not None else 'synthetic frozen features',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch=torch.__version__,seconds=time.perf_counter()-t,rows=rows,summary=summary),indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
