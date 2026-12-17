"""KCCL-08: expandable learned multiplicative components; CPU development only."""
import argparse, copy, hashlib, json, platform
from pathlib import Path
import torch
from torch import nn

D, K, R, NP, NS, P, S, B = 12, 6, 4, 512, 256, 512, 384, 128
BUDGETS = (8, 16, 32, 64, 128, 256)
NAMES0 = ('warm','cold_frozen','structured','raw','retrieval','oracle')
NAMES1 = ('protected','joint','replay','cold_shift','frozen','random_growth','sham0','sham1','sham2','sham3','structured_fixed','structured_grown','raw','retrieval','oracle')

def gen(s): return torch.Generator().manual_seed(s)
def rand(g,*shape): return torch.randn(shape,generator=g,dtype=torch.float64)
def unit(x): return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-12)
def digest(x): return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def outer(x): return torch.einsum('bi,bj->bij',x[:,:D],x[:,D:]).flatten(1)
def ridge(x,y,q,lam=.001):
    n,d=x.shape
    mu,ym=x.mean(0),y.mean(0); a=x-mu; b=y-ym
    if n<d: w=a.T@torch.linalg.solve(a@a.T+lam*torch.eye(n,dtype=x.dtype),b)
    else: w=torch.linalg.solve(a.T@a+lam*torch.eye(d,dtype=x.dtype),a.T@b)
    return (q-mu)@w+ym,w,ym-mu@w

def bits(p,y): return p.ge(0).eq(y.ge(0))
def stats(p,y):
    assert torch.isfinite(p).all()
    return [int(bits(p,y).sum()),float((p-y).square().sum())]

def initial(g,k): return (rand(g,2,D,k)*.2).float()
def feat(f,x): return (x[:,:D]@f[0])*(x[:,D:]@f[1])
def train(f0,x,y,steps,order,mode='joint',prior=None):
    # Fixed old factor prefix for protected growth. The shift head is new.
    old=f0[:,:,:K].detach().clone(); extra=nn.Parameter(f0[:,:,K:].clone())
    full=nn.Parameter(f0.clone()); head=nn.Parameter(torch.zeros(f0.shape[-1],y.shape[-1]))
    if mode=='protected': params=[extra,head]
    else: params=[full,head]
    opt=torch.optim.Adam(params,lr=.025)
    def factors(): return torch.cat((old,extra),2) if mode=='protected' else full
    for i in range(steps):
        ix=order[i]; f=factors(); opt.zero_grad(set_to_none=True)
        loss=(feat(f,x[ix])@head-y[ix]).square().mean()
        if prior is not None:
            px,py,ph,po=prior; ip=po[i]
            loss=loss+(feat(f[:,:,:K],px[ip])@ph-py[ip]).square().mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        f=factors().detach().clone(); h=head.detach().clone()
        mse=float((feat(f,x)@h-y).square().mean())
    return f,h,mse

def bank(x,y):
    w=torch.linalg.lstsq(outer(x),y,driver='gelsd').solution
    u,s,_=torch.linalg.svd(w,full_matrices=False)
    return u[:,s>s[0]*1e-8]

def run(root):
    seed=28008000+1009*root; g,tr,ev,sh,ini=[gen(seed+i) for i in range(5)]
    mix=[torch.linalg.qr(rand(g,D,D))[0] for _ in range(2)]
    # prior, expansion, support, query pools are separate for both sides
    pools=[[rand(g,256,D) for _ in range(4)] for _ in range(2)]
    def data(split,n,rng):
        ids=torch.randperm(256*256,generator=rng)[:n]
        a,b=pools[0][split][ids//256],pools[1][split][ids%256]
        return torch.cat((a@mix[0],b@mix[1]),1),a[:,:6]*b[:,:6]
    px,pz=data(0,NP,tr); sx,sz=data(1,NS,tr)
    cp=torch.cat((unit(rand(g,8,4)),torch.zeros(8,2,dtype=torch.float64)),1)
    cs=unit(rand(g,6,6)); py=pz@cp.T; sy=sz@cs.T
    pxf,pyf,sxf,syf=px.float(),py.float(),sx.float(),sy.float()
    f0=initial(ini,K); extra=initial(ini,R)
    po=torch.randint(NP,(P,B),generator=tr); so=torch.randint(NS,(S,B),generator=tr); ro=torch.randint(NP,(S,B),generator=tr)
    warm,ph,pm=train(f0,pxf,pyf,P,po)
    start=torch.cat((warm,extra),2); coldstart=torch.cat((f0,extra),2)
    protected,_,mp=train(start,sxf,syf,S,so,'protected')
    joint,_,mj=train(start,sxf,syf,S,so)
    replay,_,mr=train(start,sxf,syf,S,so,prior=(pxf,pyf,ph,ro))
    cold,_,mc=train(coldstart,sxf,syf,S,so)
    assert torch.equal(protected[:,:,:K],warm)
    delta=protected[:,:,K:]-extra; dose=float(delta.double().norm()); errors=[]; shams=[]
    for _ in range(4):
        d=torch.stack([v.flatten()[torch.randperm(v.numel(),generator=sh)].reshape_as(v) for v in delta])
        changed=extra+d; errors.append(abs(float((changed-extra).double().norm())-dose)); shams.append(torch.cat((warm,changed),2))
    assert max(errors)<=1e-6*max(1,dose)
    prior_bank=bank(px,py); shifted_bank=bank(sx,sy)
    u,s,_=torch.linalg.svd(torch.cat((prior_bank,shifted_bank),1),full_matrices=False); grown_bank=u[:,s>1e-8]
    assert prior_bank.shape[1]==4 and grown_bank.shape[1]==6
    models=[protected,joint,replay,cold,warm,start,*shams]; tasks=[]; retention=[]; cold_task=[]
    for phase in range(3):
        for j in range(4):
            c=unit(rand(g,6 if phase==1 else 4))
            if phase!=1: c=torch.cat((c,torch.zeros(2,dtype=torch.float64)))
            x,z=data(2,256,ev); q,v=data(3,128,ev); y,t=z@c,v@c
            fx,fq=outer(x),outer(q); xf,qf=x.float(),q.float()
            def pair(f): return feat(f,xf).double(),feat(f,qf).double()
            ps=([pair(warm),pair(f0),(fx@prior_bank,fq@prior_bank)] if phase==0 else [pair(f) for f in models]+[(fx@prior_bank,fq@prior_bank),(fx@grown_bank,fq@grown_bank)])+[(fx,fq)]
            names=NAMES0 if phase==0 else NAMES1
            scores=[]
            for n in BUDGETS:
                pred=[ridge(a[:n],y[:n],b)[0] for a,b in ps]
                pred += [y[:n][torch.cdist(q,x[:n]).argmin(1)],torch.linalg.lstsq(z[:n],y[:n],driver='gelsd').solution@v.T]
                assert len(pred)==len(names)
                scores.append([stats(a,t) for a in pred])
            if phase==0:
                # Keep an earlier acquired head fixed; explicitly zero-route new components.
                _,w,bias=ridge(ps[0][0][:64],y[:64],ps[0][1]); hq=ps[0][1]@w+bias; before=bits(hq,t)
                rr=[]
                for f in models:
                    new=feat(f[:,:,:K],qf).double()@w+bias; after=bits(new,t)
                    rr.append([int(after.sum()),int((before&~after).sum()),int((~before&after).sum()),float((new-hq).abs().max())])
                assert rr[0][3]==0 and rr[4][3]==0 and rr[5][3]==0 and all(a[3]==0 for a in rr[6:])
                retention.append([int(before.sum()),rr])
            if j==0:
                # Strong cold end-to-end training on 64 labels, full 10-factor capacity.
                order=torch.randint(64,(128,64),generator=ev)
                f,h,m=train(coldstart,xf[:64],y[:64,None].float(),128,order)
                cold_task.append(stats((feat(f,qf)@h).flatten().double(),t))
            tasks.append({'phase':phase,'task':j,'scores':scores})
    primary=[sum(t['scores'][1][i][0] for t in tasks if t['phase']==1) for i in (0,6,7,8,9)]
    return {'root':root,'seed':seed,'primary':primary,'dose':dose,'dose_error':max(errors),'fit_mse':[pm,mp,mj,mr,mc],'digests':[digest(a) for a in (warm,protected,joint,replay,cold)],'tasks':tasks,'retention':retention,'cold_task':cold_task}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--start',type=int,default=0); p.add_argument('--end',type=int,default=64); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    assert 0<=a.start<a.end<=64
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    rows=[]
    for r in range(a.start,a.end):
        rows.append(run(r)); a.out.write_text(json.dumps({'schema':'KCCL-08/v1','torch':torch.__version__,'python':platform.python_version(),'rows':rows},separators=(',',':'))+'\n'); print(r,rows[-1]['primary'],flush=True)
if __name__=='__main__': main()
