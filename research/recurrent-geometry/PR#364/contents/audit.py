"""Selection-exposed RLG03 replay, edit delivery audit and manifold projection."""
import json,sys,hashlib
from pathlib import Path
from pilot import *

@t.no_grad()
def project(task,h,q,r,mode,k):
    if mode in ('visible','both','chart_both'):
        v=q@h if mode=='chart_both' else h[:k]
        if task=='pointer': h[:k]=t.nn.functional.one_hot(v.argmax(0),k).T.float()
        else: h[:k]=v/v.norm(dim=0).clamp_min(1e-12)*r
    if mode in ('reset','both','chart_both'): h[k:]=0
    return h

@t.no_grad()
def audit(task,root,params,seed):
    x,y,xe,ye,f,*_=root; A,W,Q,bias=params; k=ye.shape[-2]; i=ARMS.index('transition'); h=xe.clone()
    for _ in range(T): h=step(A[i],W[i],bias[i],h)
    q=Q[i]; U=q[:,k:]; pinv=t.linalg.pinv(U); dose=.05*h.norm(dim=0); residual=ye[T]-q@h; v=pinv@residual
    rng=np.random.default_rng(seed+1000000); rs=[t.tensor(rng.normal(size=v.shape),dtype=h.dtype) for _ in range(3)]; null=rs[2]-pinv@(U@rs[2]); delivery={}
    for name,d in {'target':v,'opposite':-v,'random1+':rs[0],'random1-':-rs[0],'random2+':rs[1],'random2-':-rs[1],'null':null}.items():
        delta=d/d.norm(dim=0)*dose; new=residual-U@delta
        delivery[name]=dict(before=float(residual.square().mean()),after=float(new.square().mean()),improved=int((new.norm(dim=0)<residual.norm(dim=0)).sum()),max_chart_delta=float((U@delta).abs().max()))
    projections={}; certificates={}
    for arm in ('base','transition','direct'):
        i=ARMS.index(arm); a,w,q,b=A[i],W[i],Q[i],bias[i]; projections[arm]={}; certificates[arm]={}
        r=xe[:k].norm(dim=0)
        for mode in ('free','visible','reset','both','chart_both'):
            p=xe.clone(); counts=[]; first=None
            for j in range(1,129):
                p=project(task,step(a,w,b,p),q,r,mode,k)
                if j==1: first=int(correct(task,p[:k],ye[j]).sum())
                if j in DEPTHS: counts.append(int(correct(task,p[:k],ye[j]).sum()))
            projections[arm][mode]=dict(counts=counts,first=first)
            if task=='pointer' and mode in ('both','chart_both'):
                canonical=t.cat((t.eye(k),t.zeros((xe.shape[0]-k,k))),0)
                p=project(task,step(a,w,b,canonical),q,t.ones(k),mode,k)
                n=int(correct(task,p[:k],f).sum()); assert t.equal(p[k:],t.zeros_like(p[k:])) and t.equal(p[:k],t.nn.functional.one_hot(p[:k].argmax(0),k).T.float())
                certificates[arm][mode]=dict(canonical_correct=n,canonical_total=k,initial_correct=first,initial_total=xe.shape[-1],all_depths_certified=n==k and first==xe.shape[-1])
    return dict(seed=seed,n=xe.shape[-1],delivery=delivery,projections=projections,certificates=certificates)

def run_audit(task):
    primary=json.loads(Path(task+'.json').read_text()); seeds=[r['seed'] for r in primary['roots']]; roots=[setup(task,s) for s in seeds]; weights=train(task,roots); rows=[]
    for i,(r,s) in enumerate(zip(roots,seeds)):
        params=[p[i] for p in weights]; replay=evaluate(task,r,params,s); assert replay==primary['roots'][i],(task,s,'replay mismatch')
        rows.append(audit(task,r,params,s))
    return dict(task=task,selection_exposed=True,primary_sha256=hashlib.sha256(Path(task+'.json').read_bytes()).hexdigest(),replay_identical=len(rows),roots=rows)
if __name__=='__main__': print(json.dumps(run_audit(sys.argv[1]),indent=2,allow_nan=False))
