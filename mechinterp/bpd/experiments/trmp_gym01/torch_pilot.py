"""Independent CPU PyTorch credit-horizon fixture; no upstream imports."""
import json, random, resource, time
import torch
from torch import nn
T,N,D,B,W,STEPS,ROOTS=10,30,8,16,16,24,8
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def graph(r,lo,hi):
    d=r.randint(lo,hi); s=r.randint(1,d-1); p=r.choice((-1,1)); kind=r.randrange(3)
    A=torch.zeros(N,N,dtype=torch.int64); nxt=2
    def path(k,w):
        nonlocal nxt
        u=0
        for j in range(1,k+1):
            v=1 if j==k else nxt
            if j!=k: nxt+=1
            A[v,u]+=w if j==k else 1; u=v
    if kind==0: path(s,p); path(s,-p); path(d,p)
    elif kind==1: path(s,p); path(d,-2*p)
    else: path(s,p); path(s,p); path(d,p)
    h=torch.zeros(N,dtype=torch.int64); h[0]=1
    for _ in range(T): h=A@h; h[0]=1
    gain=-p if kind==1 else 3*p if kind==2 else p
    assert h[1].item()==gain
    return A,gain,kind

def scalar_check():
    r=random.Random(1976); err=0.; count=0; parity=0
    for _ in range(9):
        A,_,_=graph(r,2,9); A=A.double()
        x=torch.tensor([r.choice((-1.,1.)) for _ in range(D)],dtype=torch.float64); y=r.choice((-1,1))
        th=torch.tensor([r.uniform(-.15,.15) for _ in range(D)]+[.04,.94,.05,.9,1.1,0.],dtype=torch.float64,requires_grad=True)
        def forward(k):
            z=torch.tanh(th[:D]@x); H=[torch.cat((z[None],z.new_zeros(N-1)))]; S=[z*0]
            for t in range(1,T+1):
                prev=H[-1]; q=torch.cat((z[None],torch.tanh(th[D]*prev[1:]+th[D+1]*(A@prev)[1:])))
                a=torch.tanh(th[D+2]*S[-1]+th[D+3]*q[1])
                if k<T and t==T-k: q=q.detach(); a=a.detach()
                H.append(q); S.append(a)
            out=th[D+4]*S[-1]+th[D+5]
            return H,S,z,out,nn.functional.softplus(-y*out)
        with torch.no_grad(): H,S,Z,out0,_=forward(T)
        for k in (0,2,4,6,8,10):
            *_,out,loss=forward(k); assert abs(out.item()-out0.item())<1e-13; parity+=1
            exact,=torch.autograd.grad(loss,th)
            with torch.no_grad():
                g=torch.zeros_like(th); dh=th.new_zeros(N); dl=-y*torch.sigmoid(-y*out0); da=dl*th[D+4]; dz=0.
                g[D+4]=dl*S[T]; g[D+5]=dl
                for t in range(T,T-k,-1):
                    a=da*(1-S[t]**2); g[D+2]+=a*S[t-1]; g[D+3]+=a*H[t][1]; dh[1]+=a*th[D+3]; da=a*th[D+2]; dz+=float(dh[0])
                    q=dh*(1-H[t]**2); q[0]=0.; g[D]+=q@H[t-1]; g[D+1]+=q@(A@H[t-1]); dh=th[D]*q+th[D+1]*(A.T@q)
                if k==T: dz+=float(dh[0])
                g[:D]=dz*(1-Z**2)*x; err=max(err,float((g-exact).abs().max())); count+=len(g)
                assert torch.allclose(g,exact,atol=1e-11,rtol=1e-10)
    return dict(autograd_elements=count,forward_parity=parity,max_abs_error=err)

class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.enc=nn.Linear(D,W,bias=False); self.maps=nn.ModuleList(nn.Linear(W,W,bias=False) for _ in range(4)); self.out=nn.Linear(W,1)
        with torch.no_grad():
            for m,s in zip(self.maps,(.04,.94,.05,.9)): m.weight.copy_(s*torch.eye(W)+.01*torch.randn(W,W))
    def forward(self,A,x,k=T,trace=False):
        z=self.enc(x).tanh(); h=torch.cat((z[:,None,:],z.new_zeros(len(x),N-1,W)),1); a=z.new_zeros(len(x),W); tr=[]
        for t in range(1,T+1):
            with torch.set_grad_enabled(torch.is_grad_enabled() and t>T-k):
                q=(self.maps[0](h)+self.maps[1](A@h)).tanh(); h=torch.cat((z[:,None,:],q[:,1:,:]),1); a=(self.maps[2](a)+self.maps[3](h[:,1,:])).tanh()
            if trace: tr.append(self.out(a).squeeze(-1))
        return torch.stack(tr,1) if trace else self.out(a).squeeze(-1)

def dataset(seed):
    r=random.Random(seed); teacher=torch.tensor([r.uniform(-1,1) for _ in range(D)])
    def batch(n,lo,hi):
        X=[]; A=[]; Y=[]; K=[]
        for _ in range(n):
            a,g,k=graph(r,lo,hi); x=torch.tensor([r.choice((-1.,1.)) for _ in range(D)])
            A.append(a.float()); X.append(x); Y.append(float(1 if g*(x@teacher).item()>=0 else -1)); K.append(k)
        return torch.stack(A),torch.stack(X),torch.tensor(Y),K
    return [batch(B,2,6) for _ in range(STEPS)],batch(256,2,6),batch(256,7,10)

@torch.no_grad()
def score(m,data):
    A,x,y,k=data; z=m(A,x); hit=torch.where(z>=0,1.,-1.)==y
    return dict(acc=hit.float().mean().item(),loss=nn.functional.softplus(-y*z).mean().item())

def train(seed,ds,mode,lr,dose=None):
    torch.manual_seed(seed); m=Model(); r=random.Random(seed+131); opt=torch.optim.SGD(m.parameters(),lr=lr); t0=time.perf_counter(); swaps=[]; bw=fw=extra=groups=0
    for step,(A,x,y,_) in enumerate(ds[0]):
        h=[T if mode=='full' else 4]*B
        if mode in ('random','sham'):
            ids=list(range(B)); r.shuffle(ids); n=B//2 if mode=='random' else dose[step]
            for i in ids[:n]: h[i]=2
            for i in ids[n:2*n]: h[i]=6
        if mode=='trace':
            with torch.no_grad(): v=m(A,x,trace=True); extra+=B
            v2,v4,v6,end=(v[:,j-1] for j in (2,4,6,10))
            rec=[i for i in range(B) if v4[i]*end[i]<0 and v6[i]*end[i]>0]; don=[i for i in range(B) if v2[i]*end[i]>0 and v4[i]*end[i]>0 and abs(v2[i])>=.8*abs(v4[i])]
            rec.sort(key=lambda i:-float(abs(v6[i]-v4[i]))); don.sort(key=lambda i:-float(abs(v2[i])))
            for a,b in zip(rec[:4],don[:4]): h[a]=6; h[b]=2
        swaps.append(h.count(6)); assert sum(h)==B*(T if mode=='full' else 4); opt.zero_grad(set_to_none=True)
        for k in sorted(set(h)):
            ids=[i for i,v in enumerate(h) if v==k]; z=m(A[ids],x[ids],k)
            (nn.functional.softplus(-y[ids]*z).sum()/B).backward(); fw+=len(ids); bw+=k*len(ids); groups+=1
        nn.utils.clip_grad_norm_(m.parameters(),3.); opt.step()
    elapsed=time.perf_counter()-t0
    return dict(mode=mode,seed=seed,lr=lr,seconds=elapsed,params=sum(p.numel() for p in m.parameters()),forward_examples=fw,trace_forward_examples=extra,backward_example_rounds=bw,groups=groups,swaps=swaps,iid=score(m,ds[1]),ood=score(m,ds[2]))

def main():
    checks=scalar_check(); torch.manual_seed(1); m=Model(); A,x,_,_=dataset(1190000)[0][0]
    with torch.no_grad(): base=m(A,x,T)
    for k in (0,2,4,6,8,10): assert torch.allclose(m(A,x,k),base,atol=1e-7,rtol=1e-6)
    tune=[]; chosen={}; datasets=[dataset(1200000+i) for i in range(3)]
    for mode in ('fixed','full'):
        for lr in (.055,.11,.22):
            for i,ds in enumerate(datasets): tune.append(train(1200000+i,ds,mode,lr))
        chosen[mode]=min((.055,.11,.22),key=lambda lr:sum(r['iid']['loss'] for r in tune if r['mode']==mode and r['lr']==lr))
    results=[]; modes=('fixed','full','random','trace','sham')
    for root in range(ROOTS):
        seed=1210000+root; ds=dataset(seed)
        for mode in modes:
            dose=next((r['swaps'] for r in results if r['seed']==seed and r['mode']=='trace'),None)
            results.append(train(seed,ds,mode,chosen['full' if mode=='full' else 'fixed'],dose))
    means={}; paired={}
    for mode in modes:
        rows=[r for r in results if r['mode']==mode]; avg=lambda f:sum(f(r) for r in rows)/len(rows)
        means[mode]=dict(ood=avg(lambda r:r['ood']['acc']),ood_loss=avg(lambda r:r['ood']['loss']),seconds=avg(lambda r:r['seconds']),backward_example_rounds=avg(lambda r:r['backward_example_rounds']),trace_forward_examples=avg(lambda r:r['trace_forward_examples']),swaps=avg(lambda r:sum(r['swaps'])))
        if mode!='fixed':
            ds=[r['ood']['acc']-next(q['ood']['acc'] for q in results if q['seed']==r['seed'] and q['mode']=='fixed') for r in rows]
            paired[mode]=dict(root_deltas=ds,mean=sum(ds)/ROOTS,wins=sum(d>0 for d in ds),ties=sum(d==0 for d in ds))
    return dict(schema='TRMP-GYM-03A/v1',scope='independent dense PyTorch recurrent fixture, exploratory; no native TRMP/BPD decomposition',torch=torch.__version__,threads=torch.get_num_threads(),checks=checks,wide_forward_parity=6,config=dict(T=T,N=N,D=D,B=B,W=W,STEPS=STEPS,ROOTS=ROOTS,tune_seeds=[1200000,1200002],explore_seeds=[1210000,1210007],reserved_confirmation=[610000,610063]),chosen=chosen,tuning=tune,means=means,paired=paired,results=results,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__': print(json.dumps(main(),indent=2))
