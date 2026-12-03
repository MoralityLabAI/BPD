"""TRMP-GYM-04A: tied behavioral factors and matched rank-one repair."""
import argparse,json,platform,resource,time
import torch
from torch import nn
from torch.nn import functional as F
W,C,Q,B,T,R,S=12,24,4,16,4,6,8
BASE,FIT,STEPS,ROOTS=8,40,16,8

def rng(s):return torch.Generator().manual_seed(s)
def batch(g,b,n,t):
    p=torch.rand(b,n,generator=g).argsort(1); c=torch.randint(Q,(b,n),generator=g); w=torch.arange(n).expand(b,-1); ys=[]
    for _ in range(t):w=p.gather(1,w);ys.append(c.gather(1,w))
    pp,cc,yy=p.tolist(),c.tolist(),torch.stack(ys,1).tolist()
    for i in range(b):
        for j in range(n):
            v=j
            for k in range(t):v=pp[i][v];assert yy[i][k][j]==cc[i][v]
    return p,F.one_hot(c,Q).float(),torch.stack(ys,1)
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.enc=nn.Linear(Q,W);self.selfmap=nn.Linear(W,W,bias=False);self.msg=nn.Linear(W,W,bias=False);self.head=nn.Linear(W,Q)
        with torch.no_grad():self.selfmap.weight.mul_(.3);self.msg.weight.copy_(.7*torch.eye(W)+.15*self.msg.weight)
    def forward(self,p,x,t,k=None,weight=None):
        h=self.enc(x).tanh();zs=[]
        for i in range(t):
            if k is not None and i==t-k:h=h.detach()
            a=h.gather(1,p[...,None].expand(-1,-1,W));m=self.msg(a) if weight is None else F.linear(a,weight);h=(self.selfmap(h)+m).tanh();zs.append(self.head(h))
        return torch.stack(zs,1)
def loss(m,b,t,k=None,weight=None,deep=False):
    p,x,y=b;z=m(p,x,t,k,weight)
    if not deep:z,y=z[:,-1],y[:,-1]
    return F.cross_entropy(z.reshape(-1,Q),y.reshape(-1))
@torch.no_grad()
def score(m,b,weight=None):
    p,x,y=b;z=m(p,x,S,weight=weight)[:,-1];h=z.argmax(-1)==y[:,-1]
    return dict(acc=float(h.float().mean()),loss=float(F.cross_entropy(z.reshape(-1,Q),y[:,-1].flatten())),exact=float(h.all(1).float().mean()),correct=int(h.sum()),nodes=h.numel())
def atoms(v,u):
    a=torch.einsum('ic,co->coi',v,u);return a/a.flatten(1).norm(dim=1).clamp_min(1e-10)[:,None,None]
def fit(m,g,bs,native):
    target=m.msg.weight.detach();u0,s,vh=torch.linalg.svd(target,full_matrices=False)
    if native:
        from mechinterp.bpd.components import TiedComponentLinear
        from mechinterp.bpd.config import AblationConfig
        w=TiedComponentLinear(m.msg,C,max_passes=S,ablation=AblationConfig(mode='zero',sphere_rescale=False));v,u=w.V,w.U
    else:
        v=nn.Parameter(torch.cat([vh.T*s.sqrt(),.1*torch.randn(W,C-W,generator=g)],1));u=nn.Parameter(torch.cat([s.sqrt()[:,None]*u0.T,.02*torch.randn(C-W,W,generator=g)],0))
    initial=atoms(v,u).detach();opt=torch.optim.Adam([v,u],lr=.008);hist=[];m.requires_grad_(False);t0=time.process_time()
    for i in range(FIT):
        p,x,_=bs[i%len(bs)]
        with torch.no_grad():z=m(p,x,T)
        mask=(torch.rand(C,generator=g)<.75).float();pred=m(p,x,T,weight=((v*mask)@u/.75).T);kl=F.kl_div(pred.log_softmax(-1),z.softmax(-1),reduction='sum')/(z.numel()/Q);faith=((v@u).T-target).square().mean();obj=kl+20*faith+.002*(v.norm(dim=0)-u.norm(dim=1)).square().mean();opt.zero_grad();obj.backward();opt.step()
        if i in (0,FIT-1):hist.append([float(kl.detach()),float(faith.detach())])
    with torch.no_grad():
        rec=(v@u).T;rel=float((rec-target).norm()/target.norm());assert torch.allclose(rec+(target-rec),target,atol=1e-7,rtol=1e-6);err=None
        if native:
            from mechinterp.bpd.components import ComponentIntervention
            w.reset_pass_state();w.intervention=ComponentIntervention((0,),frozenset({0}),'add_alpha',scale=.2);z=m.enc(bs[0][1]).tanh();a=w(z);b=F.linear(z,target+.2*torch.outer(u[0],v[:,0]));err=float((a-b).abs().max());assert torch.allclose(a,b,atol=2e-6,rtol=1e-5)
    with torch.no_grad():
        q,_=torch.linalg.qr(torch.randn(C,C,generator=g));vr=v@q;ur=q.T@u;rot_err=float(((vr@ur).T-rec).abs().max());assert rot_err<2e-6
        rotated=atoms(vr,ur);fitted=atoms(v,u)
    return dict(factors=fitted.detach(),initial=initial,rotated=rotated.detach()),dict(cpu=time.process_time()-t0,residual=rel,history=hist,native_error=err,gauge_max_abs_error=rot_err)
def repair(m,banks,train,test,mode,seed,dose=.055):
    w=m.msg.weight.detach().clone().requires_grad_(True);g0=rng(seed);t0=time.process_time();ds=[];choices=[]
    for b in train:
        if mode=='noop':continue
        l=loss(m,b,R,4,w);g,=torch.autograd.grad(l,w)
        if mode=='full_gradient':d=g/g.norm().clamp_min(1e-12);i=-1
        elif mode=='gradient_rank1':u,s,vh=torch.linalg.svd(g,full_matrices=False);d=torch.outer(u[:,0],vh[0]);i=-1
        else:
            bank=banks['factors' if mode=='random_component' else mode];q=torch.einsum('coi,oi->c',bank,g);i=int(torch.randint(len(bank),(1,),generator=g0)) if mode=='random_component' else int(q.abs().argmax());d=bank[i]*q[i].sign()
        delta=dose*d;ds.append(float(delta.norm()));choices.append(i);assert abs(ds[-1]-dose)<1e-6
        if mode!='full_gradient':assert torch.linalg.matrix_rank(delta,atol=1e-6,rtol=0)==1
        w=(w.detach()-delta).requires_grad_(True)
    cpu=time.process_time()-t0;return dict(mode=mode,cpu=cpu,doses=ds,choices=choices,net_edit=float((w.detach()-m.msg.weight).norm()),**score(m,test,w))
def root(i,native):
    seed=2000000+i;torch.manual_seed(seed);m=Model();opt=torch.optim.Adam(m.parameters(),lr=.008);g,f,r,e,a=[rng(seed+j*1000) for j in range(1,6)];train=[batch(g,B,12,T) for _ in range(BASE)];fb=[batch(f,B,12,T) for _ in range(10)];rb=[batch(r,B,18,R) for _ in range(STEPS)];test=batch(e,128,24,S);t0=time.process_time()
    for b in train:
        l=loss(m,b,T,deep=True);opt.zero_grad();l.backward();opt.step()
    cpu=time.process_time()-t0;bank,info=fit(m,a,fb,native)
    u,s,vh=torch.linalg.svd(m.msg.weight,full_matrices=False);banks=dict(**bank,svd=atoms(vh.T,u.T),random=atoms(torch.randn(W,C,generator=a),torch.randn(C,W,generator=a)),random2=atoms(torch.randn(W,C,generator=a),torch.randn(C,W,generator=a)))
    modes=['noop','factors','initial','rotated','random','random2','svd','random_component','gradient_rank1','full_gradient'];return dict(seed=seed,base_cpu=cpu,fit=info,arms=[repair(m,banks,rb,test,mode,seed+6000) for mode in modes])
def main(native,roots):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);t0=time.process_time();rows=[root(i,native) for i in range(roots)];means={};pairs={}
    for mode in [q['mode'] for q in rows[0]['arms']]:
        a=[next(q for q in r['arms'] if q['mode']==mode) for r in rows];means[mode]={k:sum(q[k] for q in a)/roots for k in ('acc','loss','exact','cpu','net_edit')};d=[next(q for q in r['arms'] if q['mode']=='factors')['acc']-v['acc'] for r,v in zip(rows,a)];pairs[mode]=dict(mean=sum(d)/roots,wins=sum(x>0 for x in d),ties=sum(x==0 for x in d),deltas=d)
    return dict(schema='TRMP-GYM-04C/v1',native_wrapper=native,scope='exploratory shared-factor behavioral-fit proxy; optional native wrapper; no full BPDTrainer or upstream TRMP',env=dict(torch=torch.__version__,python=platform.python_version(),threads=1,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu=time.process_time()-t0),config=dict(W=W,C=C,Q=Q,B=B,T=T,R=R,S=S,BASE=BASE,FIT=FIT,STEPS=STEPS,roots=roots,params=sum(p.numel() for p in Model().parameters()),dose=.055,reserved=[610000,610063]),means=means,paired=pairs,roots=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--native',action='store_true');p.add_argument('--roots',type=int,default=ROOTS);a=p.parse_args();print(json.dumps(main(a.native,a.roots),indent=2))
