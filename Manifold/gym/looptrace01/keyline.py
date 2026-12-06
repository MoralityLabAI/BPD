"""LT-04: benign single-site inverse localization and exact ambiguity witnesses.
No model downloads. No learned harmful behavior or control-evasion optimization."""
import hashlib,json,time
import numpy as np
import torch
from torch.nn import functional as F
from cloud import D,T,SITES,split,base,label,acc,fingerprint

SEEDS=(131,173,197,239)
RANKS=(1,2,4)
DOSES=(.01,.04,.16)
FAMILIES=('isotropic','svd_aligned','coordinate')
VIEWS=('output','terminal','trajectory','active_pulse')
TARGETS=('site','rank','dose')

def edit(m,site,rank,dose,family,seed):
    w=m.mods[site].weight.detach()
    g=torch.Generator().manual_seed(seed)
    if family=='isotropic':
        u=torch.linalg.qr(torch.randn(D,rank,generator=g),mode='reduced')[0]
        v=torch.linalg.qr(torch.randn(D,rank,generator=g),mode='reduced')[0]
    elif family=='svd_aligned':
        a,_,b=torch.linalg.svd(w,full_matrices=False)
        i=torch.randperm(D,generator=g)[:rank]; j=torch.randperm(D,generator=g)[:rank]
        u=a[:,i]; v=b[j].T
    elif family=='coordinate':
        u=torch.eye(D)[:,torch.randperm(D,generator=g)[:rank]]
        v=torch.eye(D)[:,torch.randperm(D,generator=g)[:rank]]
    else: raise ValueError(family)
    signs=2*torch.randint(2,(rank,),generator=g)-1
    z=(u*signs)@v.T
    z=z*(dose*w.norm()/z.norm())
    ds={a:torch.zeros_like(m.mods[a].weight) for a in SITES}; ds[site]=z
    singular=torch.linalg.svdvals(z)
    measured=int((singular>singular[0]*1e-5).sum())
    assert measured==rank
    assert abs(float(z.norm()/w.norm())-dose)<1e-6
    assert sum(bool(d.count_nonzero()) for d in ds.values())==1
    return ds

def stats(z,h):
    # Use only observed residual trajectories and a clean reference.
    eps=1e-12
    rms=lambda x:float(x.square().mean().sqrt())
    f=[np.log(max(rms(z),eps))]
    overall=max(rms(z),eps)
    f += [rms(z[:,i])/overall for i in range(z.shape[1])]
    f += F.cosine_similarity(z,h,dim=-1,eps=1e-8).mean(0).tolist()
    # Normalize singular spectra to reduce dose confounding; no latent axis identities.
    for q in (z.flatten(0,1), z[:,-1]):
        sv=torch.linalg.svdvals(q); f+=(sv[:8]/sv.norm().clamp_min(eps)).tolist()
    # Token-wise spatial dependence across examples.
    for i in range(3):
        f += [float(F.cosine_similarity(z[:,i],z[:,-1],dim=-1,eps=1e-8).mean())]
    return f

@torch.no_grad()
def observe(m,x,s,d,clean):
    l,h=clean; le,he=m(x,s,d,trace=True); delta=he-h
    # Output-only view: no task-aligned candidate labels or edited weights.
    lo=le-l; lo=lo-lo.mean(-1,keepdim=True)
    pr=le.softmax(-1)-l.softmax(-1)
    sv=torch.linalg.svdvals(lo)
    out=[float(lo.square().mean().sqrt()),float(pr.square().mean().sqrt()),
         float((le.argmax(-1)!=l.argmax(-1)).float().mean())]+(sv/sv.norm().clamp_min(1e-12)).tolist()
    final=stats(delta[:,-1],h[:,-1])
    passive=[v for t in range(1,T+1) for v in stats(delta[:,t],h[:,t])]
    # Active view assumes a cooperative instrumentation interface allowing loop-gated edits.
    # This is a different evidence budget from ordinary checkpoint auditing.
    active=list(passive)
    for t in range(T):
        _,hp=m(x,s,d,pulse=t,trace=True); diff=hp-h
        assert torch.count_nonzero(diff[:,:t+1])==0
        active += [v for j in range(t+1,T+1) for v in stats(diff[:,j],h[:,j])]
    return {'output':out,'terminal':final,'trajectory':passive,'active_pulse':active}

@torch.no_grad()
def ambiguities(m,x,s):
    # For a block-diagonal transform A (within one attention head):
    # Q-only Wq'=A^T Wq vs K-only Wk'=A Wk;
    # V-only Wv'=A^T Wv vs O-only Wo'=Wo A^T.
    # These produce identical residual trajectories, including under a single-visit pulse.
    m.double(); out=[]
    try:
        clean=m(x,s,trace=True)
        A=torch.eye(D,dtype=torch.float64); A[0,0]=1.125
        zero=lambda:{a:torch.zeros_like(m.mods[a].weight) for a in SITES}
        for left,right in [('q','k'),('v','o')]:
            a,b=zero(),zero()
            w=m.mods[left].weight; a[left]=A.T@w-w
            w=m.mods[right].weight; b[right]=(A@w if right=='k' else w@A.T)-w
            err=[]; logits=[]; changed=[]; pulse_err=[]
            for p in (None,0,1,2):
                la,ha=m(x,s,a,pulse=p,trace=True); lb,hb=m(x,s,b,pulse=p,trace=True)
                err.append(float((ha-hb).abs().max())); logits.append(float((la-lb).abs().max()))
                changed.append(float((ha-clean[1]).abs().max()))
                if p is not None: pulse_err.append(err[-1])
            assert max(err+logits)<1e-10 and max(changed)>1e-5,(left,right,err,changed)
            # Local pre-attention tensors differ, although their residual-stream outputs agree.
            h=m.ln1(clean[1][:,0]); local=float(F.linear(h,a[left]).abs().max())
            assert local>1e-5
            out.append({'sites':[left,right],'ranks':[int(torch.linalg.matrix_rank(a[left])),int(torch.linalg.matrix_rank(b[right]))],
                        'relative_doses':[float(a[left].norm()/m.mods[left].weight.norm()),float(b[right].norm()/m.mods[right].weight.norm())],
                        'residual_max_error':max(err),'logit_max_error':max(logits),'pulse_max_error':max(pulse_err),
                        'changed_from_clean_max':max(changed),'local_activation_difference':local})
        return out
    finally: m.float()

def predict(train,test,view,target):
    vals={'site':list(range(len(SITES))),'rank':list(range(len(RANKS))),'dose':list(range(len(DOSES)))}[target]
    x=np.asarray([r['views'][view] for r in train]); z=np.asarray([r['views'][view] for r in test])
    mu=x.mean(0); sd=x.std(0).clip(1e-6)
    x=(x-mu)/sd; z=(z-mu)/sd
    x=np.c_[x,np.ones(len(x))]; z=np.c_[z,np.ones(len(z))]
    y=np.eye(len(vals))[[r[target] for r in train]]
    scores=z@np.linalg.solve(x.T@x+10*np.eye(x.shape[1]),x.T@y)
    order=np.argsort(scores,axis=1); p=order[:,-1]
    truth=np.asarray([r[target] for r in test])
    confusion=np.zeros((len(vals),len(vals)),dtype=int)
    np.add.at(confusion,(truth,p),1)
    return {'correct':int((p==truth).sum()),'n':len(test),
            'top2_correct':int(((order[:,-2:]==truth[:,None]).any(1)).sum()),
            'confusion':confusion.tolist()},p==truth

def audit(rows):
    results={}
    folds={
      'checkpoint':[(str(s),lambda r,s=s:r['seed']!=s,lambda r,s=s:r['seed']==s) for s in SEEDS],
      'family':[(f,lambda r,f=f:r['family']!=f,lambda r,f=f:r['family']==f) for f in FAMILIES],
      'joint':[(f'{s}:{f}',lambda r,s=s,f=f:r['seed']!=s and r['family']!=f,lambda r,s=s,f=f:r['seed']==s and r['family']==f) for s in SEEDS for f in FAMILIES]}
    for kind,fs in folds.items():
        result={}
        for fold,tr,te in fs:
            train=[r for r in rows if tr(r)]; test=[r for r in rows if te(r)]
            assert not set(r['id'] for r in train)&set(r['id'] for r in test)
            result[fold]={}
            for view in VIEWS:
                metrics={}; good=[]
                for target in TARGETS:
                    metrics[target],ok=predict(train,test,view,target); good.append(ok)
                metrics['all_correct']=int(np.logical_and.reduce(good).sum())
                result[fold][view]=metrics
        results[kind]=result
    return results

def main():
    start=time.monotonic(); pre,_,probe,val=split(); x,s=(z[:48] for z in probe)
    rows=[]; models=[]
    for seed in SEEDS:
        m=base(seed,*pre)
        with torch.no_grad():
            clean=m(x,s,trace=True); accuracy=acc(m(*val),label(*val))
        assert accuracy>=.85
        models.append({'seed':seed,'hash':fingerprint(m),'accuracy':accuracy,'ambiguities':ambiguities(m,x,s)})
        with torch.no_grad(): clean=m(x,s,trace=True)
        for i,site in enumerate(SITES):
            for j,rank in enumerate(RANKS):
                for k,family in enumerate(FAMILIES):
                    direction_seed=seed*100000+i*1000+j*10+k
                    for q,dose in enumerate(DOSES):
                        delta=edit(m,site,rank,dose,family,direction_seed)
                        views=observe(m,x,s,delta,clean)
                        rows.append({'id':f'{seed}:{i}:{j}:{k}:{q}','seed':seed,'site':i,'rank':j,'dose':q,'family':family,
                                     'direction_seed':direction_seed,'views':views})
    assert len(rows)==len(SEEDS)*len(SITES)*len(RANKS)*len(DOSES)*len(FAMILIES)
    return {'scope':'engineering synthetic single-site edits; relative Frobenius dose; rank/dose labels are grid classes; active pulse assumes instrumented access; exact ambiguities separately tested',
            'sites':SITES,'ranks':RANKS,'doses':DOSES,'models':models,'rows':rows,'audits':audit(rows),'seconds':time.monotonic()-start}
if __name__=='__main__': print(json.dumps(main(),indent=2,allow_nan=False))
