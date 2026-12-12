"""QV-03: disjoint tables, source-only recurrent Jacobian, exact lattice dose."""
import argparse, hashlib, json, math, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from qv02_base import N,D,NAMES,DEPTHS,gen,model,avg,diff,trunc,project,quant
CORE=('Q','K','V'); RANK=2; NS=192

def split(seed):
    allab=torch.cartesian_prod(torch.arange(2,N),torch.arange(N)); idx=torch.randperm(len(allab),generator=gen(seed+1));return allab[idx[96:]],allab[idx[:96]]

def affine(t):
    i=torch.arange(N);return (t==(t[:,:1]+(t[:,1:2]-t[:,:1])*i)%N).all(-1)

def examples(g,perm,fam,n,steps,ab=None,exhaust=False):
    i=torch.arange(N);x0=torch.randint(N,(n,),generator=g)
    if fam==3:
        if exhaust:
            a,b=ab.repeat_interleave(N,0).T;x0=i.repeat(len(ab));n=len(x0)
        else:a,b=ab[torch.randint(len(ab),(n,),generator=g)].T
        t=(a[:,None]*i+b[:,None])%N
    elif fam==2:t=(i+torch.randint(N,(n,1),generator=g))%N
    elif fam in (0,1):
        def draw(k):return torch.randint(N,(k,N),generator=g) if fam==0 else torch.rand((k,N),generator=g).argsort(-1)
        t=draw(n);bad=affine(t)
        while bad.any():t[bad]=draw(int(bad.sum()));bad=affine(t)
        assert not affine(t).any()
    else:raise ValueError(fam)
    x=x0.clone();y=[]
    for _ in range(steps):x=t[torch.arange(n),x];y.append(perm[x])
    return perm[x0],perm[t[:,perm.argsort()]],torch.stack(y,1)

def train(p,perm,fams,seed,it,b=0,ab=None):
    p=nn.ParameterDict({k:nn.Parameter(w.clone()) for k,w in p.items()});opt=torch.optim.AdamW(p.parameters(),lr=.012,weight_decay=.01);g=gen(seed)
    for j in range(it):
        x,t,y=examples(g,perm,fams[j%len(fams)],48,4,ab);l,_,_=model(p,x,t,4,b,True);loss=F.cross_entropy(l.flatten(0,1),y.flatten());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(p.parameters(),2);opt.step()
    return {k:w.detach().clone() for k,w in p.items()}

def flatten(p):return torch.cat([p[k].reshape(-1) for k in CORE])
def unflatten(v):return {k:w.reshape(D,D) for k,w in zip(CORE,v.split(D*D))}
def norm(v):return float(v.double().norm())

def metrics(p,perm,seed):
    data=[examples(gen(seed+f),perm,f,12,8) for f in range(3)];x,t,_=[torch.cat(z) for z in zip(*data)]
    _,_,c=model(p,x,t,8,record=True);cov={}
    for k in CORE:
        a=torch.cat(c[k]);G=a.T@a/len(a);cov[k]=G/(G.trace()/D).clamp_min(1e-8)+.05*torch.eye(D)
    def states(v):return model({**p,**unflatten(v)},x,t,8)[1].reshape(-1)
    w=flatten(p);J=torch.func.jacfwd(states)(w).double();G=J.T@J;G=G/(G.trace()/NS).clamp_min(1e-12)+.05*torch.eye(NS,dtype=torch.double)
    z=torch.randn(w.shape,generator=gen(seed+100));_,jvp=torch.func.jvp(states,(w,),(z,));err=norm(J@z.double()-jvp.double())/max(norm(jvp),1e-9)
    assert err<2e-5,(err,seed)
    return cov,G,err

def jac_rank(v,G):
    target=flatten(v).double(); U=[];V=[]
    for k in CORE:
        u,s,z=torch.linalg.svd(v[k].double(),full_matrices=False);U.append(nn.Parameter(u[:,:RANK]*s[:RANK].sqrt()));V.append(nn.Parameter(s[:RANK,None].sqrt()*z[:RANK]))
    def vector():return torch.cat([(u@z).reshape(-1) for u,z in zip(U,V)])
    def objective(w):e=w-target;return e@G@e
    opt=torch.optim.Adam(U+V,lr=.025);best=vector().detach().clone();initial=float(objective(best));lossbest=initial
    for _ in range(120):
        loss=objective(vector());opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            w=vector();val=float(objective(w))
            if val<lossbest:best=w.clone();lossbest=val
    return {k:w.float() for k,w in unflatten(best).items()},initial,lossbest

def lattice(p):
    scales={k:p[k].abs().amax(-1,keepdim=True).clamp_min(1e-9)/3 for k in NAMES};codes={k:(p[k]/scales[k]).round().clamp(-3,3).to(torch.int64) for k in NAMES};base={k:codes[k]*scales[k] for k in NAMES};return scales,codes,base

def options(scales,codes):
    rows=[]
    for l,k in enumerate(CORE):
        for i in range(D):
            opts=[(l*D*D+i*D+j,s,float(scales[k][i,0])) for j in range(D) if abs(int(codes[k][i,j]))<3 for s in (-1,1)]
            rows.append(opts)
    return rows

def snap(v,rows):
    w=flatten(v);a=torch.zeros(NS,dtype=torch.double)
    for opts in rows:
        if opts:
            j,s,h=max(opts,key=lambda z:float(w[z[0]])*z[1]);a[j]=s*h
    return a

def optimize_lattice(start,rows,target,G):
    a=start.clone();e=a-target;initial=float(e@G@e)
    for _ in range(4):
        for opts in rows:
            if not opts:continue
            idx=torch.tensor(sorted(set(z[0] for z in opts)));a[idx]=0;e=a-target;ge=G@e
            j,s,h=min(opts,key=lambda z:float(2*z[1]*z[2]*ge[z[0]]+z[2]**2*G[z[0],z[0]]));a[j]=s*h
    e=a-target;return a,initial,float(e@G@e)

def deliver(a,scales,codes,base):
    out=dict(base);ds=unflatten(a);moves=[];doses=[];rowd=[]
    for k in CORE:
        delta=(ds[k]/scales[k].double()).round().long();expected=(codes[k].abs()<3).any(-1).long()
        assert torch.equal(delta.abs().sum(-1),expected) and (delta.abs()<=1).all()
        assert ((delta!=0)&(codes[k].abs()>=3)).sum()==0
        assert ((codes[k]+delta).abs()<=3).all()
        out[k]=(codes[k]+delta)*scales[k];physical=out[k].double()-base[k].double();target=expected.double()*scales[k][:,0].double()**2
        assert torch.allclose(physical.square().sum(-1),target,atol=2e-6,rtol=2e-6)
        moves.append(int(delta.abs().sum()));doses.append(norm(physical));rowd.extend(physical.square().sum(-1).sqrt().tolist())
    return out,{'moves':moves,'layer_norms':doses,'row_norms':rowd,'global_norm':math.sqrt(sum(x*x for x in doses))}

@torch.no_grad()
def eval_arm(p,data,baseline,href):
    x,t,y=data;l,h,_=model(p,x,t,16);good=l.argmax(-1)==y
    return {'correct':[int(good[:,i-1].sum()) for i in DEPTHS],'recovery':[int((good[:,i-1]&~baseline[:,i-1]).sum()) for i in DEPTHS],'corruption':[int((~good[:,i-1]&baseline[:,i-1]).sum()) for i in DEPTHS],'drift':[float((h[:,i-1]-href[:,i-1]).square().mean().sqrt()) for i in DEPTHS]}

def root(seed,it):
    g=gen(seed);perm=torch.randperm(N,generator=g);tr,dev=split(seed);assert not set(map(tuple,tr.tolist()))&set(map(tuple,dev.tolist()));assert len(tr)+len(dev)==483
    p={k:torch.randn((N,D) if k in ('E','O') else (D,D),generator=g)*(.5 if k=='E' else .3) for k in NAMES};p=train(p,perm,[0,1,2],seed+10,it*2);donors=[]
    for f in range(3):
        fp=train(p,perm,[f],seed+20+f,it);qat=train(p,perm,[f],seed+20+f,it,3);donors.append(diff(qat,fp))
    v={k:w for k,w in avg(donors).items() if k in CORE};cov,G,jvp_err=metrics(p,perm,seed+40);svd={k:trunc(w,RANK) for k,w in v.items()};cv=project(v,cov,RANK);jac,ini,best=jac_rank(v,G)
    rec=train(p,perm,[3],seed+30,it,ab=tr);oracle=train(p,perm,[3],seed+30,it,3,tr);scales,codes,base=lattice(rec);rows=options(scales,codes)
    dirs={'donor':v,'svd':svd,'cov':cv,'jac':jac,'jac_flip':{k:-w for k,w in jac.items()}}
    for j in range(4):dirs[f'sham{j}']={k:trunc(torch.randn(w.shape,generator=gen(seed+100+17*j+i)),RANK) for i,(k,w) in enumerate(v.items())}
    patches={k:snap(w,rows) for k,w in dirs.items()};target=flatten(v).double();patches['lattice_euc'],e0,e1=optimize_lattice(patches['svd'],rows,target,torch.eye(NS,dtype=torch.double));patches['lattice_jac'],j0,j1=optimize_lattice(patches['svd'],rows,target,G)
    arms={'fp':rec,'ptq':base,'qat':{k:quant(w,3) for k,w in oracle.items()}};delivery={}
    for k,a in patches.items():arms[k],delivery[k]=deliver(a,scales,codes,base)
    doses=[d['global_norm'] for d in delivery.values()];assert max(doses)-min(doses)<2e-6
    x,t,y=data=examples(gen(seed+500),perm,3,len(dev)*N,16,dev,True);assert len(set((int(z),tuple(a.tolist())) for z,a in zip(x,t)))==len(x)
    with torch.no_grad():baseline=model(base,x,t,16)[0].argmax(-1)==y;href=model(rec,x,t,16)[1]
    return {'seed':seed,'n':len(x),'train_maps':tr.tolist(),'dev_maps':dev.tolist(),'world':perm.tolist(),'jvp_error':jvp_err,'rank_objective':[ini,best],'lattice_euc_objective':[e0,e1],'lattice_jac_objective':[j0,j1],'arms':{k:eval_arm(a,data,baseline,href) for k,a in arms.items()},'delivery':delivery,'dose_spread':max(doses)-min(doses)}

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=Path('results.json'));a.add_argument('--smoke',action='store_true');z=a.parse_args();rows=[];t=time.time()
    for i in range(1 if z.smoke else 12):
        rows.append(root(902101 if z.smoke else 832031+10007*i,2 if z.smoke else 100));z.out.write_text(json.dumps({'torch':torch.__version__,'smoke':z.smoke,'roots':rows,'elapsed_s':time.time()-t},indent=2)+'\n');r=rows[-1];print(i+1,{k:round(v['correct'][-1]/r['n']*100,1) for k,v in r['arms'].items()},flush=True)
if __name__=='__main__':main()
