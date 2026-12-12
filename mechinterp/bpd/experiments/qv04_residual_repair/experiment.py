"""QV04: residual-aware calibrated lattice repair, development only."""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from qv02_base import N,D,NAMES,DEPTHS,gen,model,avg,diff,quant
from qv03_base import CORE,NS,examples,train,lattice,options,flatten,unflatten

BUDGETS=(0,1,2,4,8,16,24)
LAM=.25

def splits(seed):
    ab=torch.cartesian_prod(torch.arange(2,N),torch.arange(N));ab=ab[torch.randperm(len(ab),generator=gen(seed+1))]
    return ab[192:],ab[96:144],ab[144:192],ab[:96]

def inputs(perm,ab,seed,m):
    # Unique maps, m distinct starts per map; labels never passed to optimizer.
    g=gen(seed);x=torch.rand((len(ab),N),generator=g).argsort(-1)[:,:m].flatten()
    a,b=ab.repeat_interleave(m,0).T;t=(a[:,None]*torch.arange(N)+b[:,None])%N
    return perm[x],perm[t[:,perm.argsort()]]

def pack(p):return torch.cat([p[k].flatten() for k in NAMES])
def unpack(v,p):return {k:w.reshape(p[k].shape) for k,w in zip(NAMES,v.split([p[k].numel() for k in NAMES]))}

def feature(p,data,scales):
    l,h,_=model(p,*data,8)
    return torch.cat([h.flatten()/scales[0],l.flatten()/scales[1]])

def teacher(p,data):
    l,h,_=model(p,*data,8)
    scales=(max(float(h.norm()),1e-8),max(float(l.norm()),1e-8))
    return feature(p,data,scales),scales

def metric(p,base,data,seed):
    _,scales=teacher(p,data);w=pack(p);e=(pack(base)-w).double()
    f=lambda v:feature(unpack(v,p),data,scales)
    J=torch.func.jacfwd(f)(w).double();start=p['E'].numel();C=J[:,start:start+NS]
    G=C.T@C;g=C.T@(J@e);s=G.diag().mean().clamp_min(1e-12)
    z=torch.randn(w.shape,generator=gen(seed));_,jvp=torch.func.jvp(f,(w,),(z,))
    err=float((J@z.double()-jvp.double()).norm()/jvp.double().norm().clamp_min(1e-12));assert err<2e-5
    return G/s,g/s,float(s),err

def row_candidates(row):
    j,s,h=zip(*row);return torch.tensor(j),torch.tensor(s,dtype=torch.double)*torch.tensor(h,dtype=torch.double)

def choose(a,row,G,g):
    j,h=row_candidates(row);d=2*h*(G@a+g)[j]+h.square()*G.diag()[j];i=int(d.argmin());return int(j[i]),float(h[i]),float(d[i])

def schedule(rows,G,g):
    a=torch.zeros(NS,dtype=torch.double);order=[];unused=[i for i,r in enumerate(rows) if r]
    while unused:
        choices=[choose(a,rows[i],G,g) for i in unused];k=min(range(len(unused)),key=lambda k:choices[k][2]);r=unused.pop(k);j,h,_=choices[k];a[j]=h;order.append(r)
    return order

def fit(rows,order,G,g,prior=None,lam=0.):
    a=torch.zeros(NS,dtype=torch.double);q=G+lam*torch.eye(NS,dtype=torch.double);c=g if prior is None else g-lam*prior
    for r in order:
        j,h,_=choose(a,rows[r],q,c);a[j]=h
    for _ in range(3):
        for r in order:
            a[r*D:(r+1)*D]=0;j,h,_=choose(a,rows[r],q,c);a[j]=h
    return a

def deliver(a,sc,codes,base,order):
    p=dict(base);row_norms=[];moves=[];expected=set(order)
    for i,k in enumerate(CORE):
        d=(unflatten(a)[k]/sc[k].double()).round().long();assert (d.abs()<=1).all();assert ((d!=0)&(codes[k].abs()>=3)).sum()==0;assert ((codes[k]+d).abs()<=3).all()
        mask=torch.tensor([int(i*D+j in expected) for j in range(D)]);assert torch.equal(d.abs().sum(-1),mask)
        p[k]=(codes[k]+d)*sc[k];actual=(p[k].double()-base[k].double()).norm(dim=-1);assert torch.allclose(actual,mask*sc[k][:,0].double(),rtol=2e-6,atol=2e-6)
        row_norms.extend(actual.tolist());moves.append(int(d.abs().sum()))
    return p,{'moves':moves,'row_norms':row_norms,'norm':math.sqrt(sum(x*x for x in row_norms)),'delta':a.tolist()}

def loss_fn(p,base,data):
    target,scales=teacher(p,data)
    def loss(a):
        z={**base,**{k:base[k]+w.float() for k,w in unflatten(a).items()}}
        return (feature(z,data,scales)-target).square().sum()
    return loss

@torch.no_grad()
def nonlinear(a,rows,order,loss,prior=None,lam=0.):
    a=a.clone()
    for _ in range(2):
        for r in order:
            j,h=row_candidates(rows[r]);a[r*D:(r+1)*D]=0;batch=a.repeat(len(j),1);batch[torch.arange(len(j)),j]=h
            val=torch.vmap(loss)(batch).double()
            if prior is not None:val+=lam*(batch-prior).square().sum(-1)
            a=batch[int(val.argmin())].clone()
    return a

@torch.no_grad()
def score(p,data,baseline,fl,fh):
    x,t,y=data;l,h,_=model(p,x,t,16);good=l.argmax(-1)==y
    out={k:[] for k in ('correct','recovery','corruption','drift','logit_drift','fp_agreement','radius','bits')}
    for d in DEPTHS:
        i=d-1;b=good[:,i];q=baseline[:,i];out['correct'].append(int(b.sum()));out['recovery'].append(int((b&~q).sum()));out['corruption'].append(int((~b&q).sum()));out['drift'].append(float((h[:,i]-fh[:,i]).square().mean().sqrt()));out['logit_drift'].append(float((l[:,i]-fl[:,i]).square().mean().sqrt()));out['fp_agreement'].append(int((l[:,i].argmax(-1)==fl[:,i].argmax(-1)).sum()));out['radius'].append(float(h[:,i].norm(dim=-1).mean()));out['bits'].append(np.packbits(b.numpy()).tobytes().hex())
    return out

def root(seed,it):
    perm=torch.randperm(N,generator=gen(seed));tr,cal,sel,dev=splits(seed);g=gen(seed+2)
    p={k:torch.randn((N,D) if k in ('E','O') else (D,D),generator=g)*(.5 if k=='E' else .3) for k in NAMES};p=train(p,perm,[0,1,2],seed+10,2*it)
    v=flatten(avg([diff(train(p,perm,[f],seed+20+f,it,3),train(p,perm,[f],seed+20+f,it)) for f in range(3)])).double()
    rec=train(p,perm,[3],seed+30,it,ab=tr);oracle=train(p,perm,[3],seed+30,it,3,tr);sc,codes,base=lattice(rec);rows=options(sc,codes)
    ca=inputs(perm,cal,seed+40,1);cs=inputs(perm,sel,seed+41,2);G,grad,s,jvp=metric(rec,base,ca,seed+42);lf=loss_fn(rec,base,ca);ls=loss_fn(rec,base,cs);order=schedule(rows,G,grad)
    paths={min(k,len(order)):fit(rows,order[:k],G,grad) for k in BUDGETS};losses={k:float(ls(a)) for k,a in paths.items()};budget=min(losses,key=lambda k:(losses[k],k));active=order[:budget]
    r=paths[budget];prior=fit(rows,active,G,grad,v,LAM);flip=fit(rows,active,G,grad,-v,LAM);only=fit(rows,active,torch.eye(NS,dtype=torch.double),-v)
    nlr=nonlinear(r,rows,active,lf);nld=nonlinear(prior,rows,active,lf,v,LAM*s);shams={}
    for j in range(4):
        z=torch.randn(NS,generator=gen(seed+100+j),dtype=torch.double);z*=v.norm()/z.norm().clamp_min(1e-12);shams[f'sham{j}']=fit(rows,active,G,grad,z,LAM)
    edits={'residual':r,'donor':prior,'flip':flip,'prior_only':only,'nonlinear':nlr,'nonlinear_donor':nld,**shams}
    patches={k:deliver(a,sc,codes,base,active) for k,a in edits.items()};doses=[v[1]['norm'] for v in patches.values()];spread=max(doses)-min(doses);assert spread<2e-6
    arms={'fp':rec,'ptq':base,'qat':{k:quant(w,3) for k,w in oracle.items()},**{k:t[0] for k,t in patches.items()}}
    data=examples(gen(seed+500),perm,3,len(dev)*N,16,dev,True);x,t,y=data
    with torch.no_grad():baseline=model(base,x,t,16)[0].argmax(-1)==y;fl,fh,_=model(rec,x,t,16)
    return {'seed':seed,'n':len(x),'splits':[a.tolist() for a in (tr,cal,sel,dev)],'world':perm.tolist(),'budget':budget,'rows':active,'jvp_error':jvp,'scale':s,'donor_norm':float(v.norm()),'dose_spread':spread,'selection':losses,'cal_fit':{k:float(lf(a)) for k,a in edits.items()},'cal_select':{k:float(ls(a)) for k,a in edits.items()},'delivery':{k:t[1] for k,t in patches.items()},'arms':{k:score(p,data,baseline,fl,fh) for k,p in arms.items()}}

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=Path('results.json'));a.add_argument('--smoke',action='store_true');z=a.parse_args();roots=[];t=time.time()
    for i in range(1 if z.smoke else 12):
        r=root(777111 if z.smoke else 2604101+10009*i,2 if z.smoke else 100);roots.append(r);z.out.write_text(json.dumps({'torch':torch.__version__,'roots':roots,'elapsed_s':time.time()-t},indent=2)+'\n');print(i+1,r['budget'],{k:round(v['correct'][-1]/r['n']*100,2) for k,v in r['arms'].items()},flush=True)
if __name__=='__main__':main()
