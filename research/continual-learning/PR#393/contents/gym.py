"""KCCL-10: cumulative functional budgets, development-only CPU gym."""
import argparse, itertools, json, platform
from pathlib import Path
import torch
from torch import nn

D,K,R,N,Q,T=12,6,2,128,128,4
ARMS=('certified','cert_magnitude','unguarded_magnitude','frozen')
REGIMES=(4,6,4,8,4)
TAU=.10
VAL=.08
MASKS=list(itertools.combinations(range(K+R),K))

def gen(s): return torch.Generator().manual_seed(s)
def rand(g,*shape): return torch.randn(shape,generator=g,dtype=torch.float64)
def unit(x): return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-12)
def feat(f,x): return (x[:,:D]@f[0])*(x[:,D:]@f[1])
def mat(f): return torch.einsum('ik,jk->ijk',f[0],f[1]).reshape(D*D,-1)
def outer(x): return torch.einsum('bi,bj->bij',x[:,:D],x[:,D:]).flatten(1)
def fit(x,y,lam=.001):
    return torch.linalg.solve(x.T@x+lam*torch.eye(x.shape[1],dtype=x.dtype),x.T@y)
def init(g,n): return rand(g,2,D,n)*.2

def train(f0,x,y,order):
    f=nn.Parameter(f0.clone()); h=nn.Parameter(torch.zeros(f0.shape[-1],y.shape[1],dtype=x.dtype))
    opt=torch.optim.Adam([f,h],lr=.025)
    for ix in order:
        opt.zero_grad(set_to_none=True); loss=(feat(f,x[ix])@h-y[ix]).square().mean(); loss.backward(); opt.step()
    return f.detach().clone()

def correct(p,y): return p.ge(0).eq(y.ge(0))
def relval(f,x,y):
    z=feat(f,x); w=fit(z[:96],y[:96]); return float((z[96:]@w-y[96:]).square().sum()/y[96:].square().sum().clamp_min(1e-12))
def pad_budget(delta,old,new):
    # Numerical allowance, not an interval-arithmetic enclosure.
    return delta+1e-10*(1+old.norm(dim=0)+new.norm(dim=0))

def proposal(f,state,x,y,ids):
    old=mat(state['f'])@state['h']; nf=f[:,:,ids].contiguous(); b=mat(nf)
    nh=torch.linalg.pinv(b,rtol=1e-10)@old; new=b@nh
    delta=(new-old).norm(dim=0); bound=state['bound']+pad_budget(delta,old,new)
    ratio=bound/state['scale']; return dict(f=nf,h=nh,bound=bound,ratio=float(ratio.max()),val=relval(nf,x,y),ids=ids)

def magnitude(f,state,x,y):
    b=mat(f); z=feat(f,x); new=fit(z[:96],y[:96]); old=torch.cat((state['h'],torch.zeros(R,state['h'].shape[1],dtype=x.dtype)))
    c=torch.cat((old,new),1); nold=old.shape[1]
    weights=torch.cat((torch.full((nold,),.5/nold,dtype=x.dtype),torch.full((T,),.5/T,dtype=x.dtype)))
    importance=(c.square()*(weights/(b@c).square().sum(0).clamp_min(1e-18))).sum(1)*b.square().sum(0)
    return tuple(sorted(torch.topk(importance,K).indices.tolist()))

def clone_state(s):
    return {k:(v.clone() if isinstance(v,torch.Tensor) else list(v)) for k,v in s.items()}

def run(root):
    seed=30100000+1009*root; g,tr,ev,ini,sh=[gen(seed+i) for i in range(5)]
    mix=[torch.linalg.qr(rand(g,D,D))[0] for _ in range(2)]
    pools=[[rand(g,192,D) for _ in range(4)] for _ in range(2)]
    def data(split,n,rng):
        ids=torch.randperm(192*192,generator=rng)[:n]; a,b=pools[0][split][ids//192],pools[1][split][ids%192]
        return torch.cat((a@mix[0],b@mix[1]),1),a[:,:8]*b[:,:8]
    def coef(k,n):
        c=torch.zeros(8,n,dtype=torch.float64); c[:k]=unit(rand(g,n,k)).T; return c
    def teacher(c): return torch.einsum('ik,jk,kl->ijl',mix[0].T[:,:8],mix[1].T[:,:8],c).reshape(D*D,-1)
    px,pz=data(0,256,tr); pq,pqz=data(3,Q,ev); cp=coef(4,8); py=pz@cp; pty=pqz@cp
    f=train(init(ini,K),px,py,torch.randint(256,(384,64),generator=tr)); h=fit(feat(f,px),py)
    initial=mat(f)@h; scale=initial.norm(dim=0).clamp_min(1e-12)
    s=dict(f=f,h=h,scale=scale,bound=torch.zeros(8,dtype=f.dtype),ids=list(range(8)))
    states={a:clone_state(s) for a in ARMS}; anchors={a:initial.clone() for a in ARMS}
    # Query data, teacher matrices and acquisition-time matrices live in the evaluator only.
    events=[(pq,pty[:,i]) for i in range(8)]; true=[teacher(cp)]
    prior=int(correct(feat(f,pq)@h,pty).sum()); records=[]; primary=None; checks=0
    for phase,k in enumerate(REGIMES):
        c=coef(k,T); true.append(teacher(c)); x,z=data(1,N,tr); q,v=data(2,Q,ev); y,t=z@c,v@c
        extra=init(ini,R); order=torch.randint(96,(128,64),generator=tr); rids=torch.randint(len(MASKS),(4,),generator=sh).tolist()
        alltrue=torch.cat(true,1); a=alltrue/alltrue.norm(dim=0,keepdim=True); singular=torch.linalg.svdvals(a)
        rec={'phase':phase,'teacher_rank':int((singular>1e-8).sum()),'unrestricted_relative_mse_floor':float(singular[K:].square().sum()/a.shape[1]),'arms':{}}
        new_ids=list(range(len(events),len(events)+T))
        for arm in ARMS:
            state=states[arm]; f,h=state['f'],state['h']; oldmat=mat(f)@h; nold=h.shape[1]
            guard=relval(f,x,y); trigger=guard>VAL
            oldpred=[feat(f,events[j][0])@h[:,i] for i,j in enumerate(state['ids'])]
            before=[correct(p,events[j][1]) for p,j in zip(oldpred,state['ids'])]
            selected=None; proposals=0; feasible=0; minratio=None
            if trigger and arm!='frozen':
                # Scratch only sees first 96 labels; last 32 are never training targets.
                zf=feat(f,x); residual=y[:96]-zf[:96]@fit(zf[:96],y[:96]); e=train(extra,x[:96],residual,order)
                ex=torch.cat((f,e),2); magids=magnitude(ex,state,x,y)
                mag=proposal(ex,state,x,y,magids)
                if arm=='certified':
                    opts=[proposal(ex,state,x,y,ids) for ids in MASKS]; proposals=len(opts)
                    good=[a for a in opts if a['ratio']<=TAU]; feasible=len(good); minratio=min(a['ratio'] for a in opts)
                    selected=min(good,key=lambda a:(a['val'],a['ratio'],a['ids'])) if good else min(opts,key=lambda a:(a['ratio'],a['val'],a['ids']))
                    if phase==1:
                        # Fixed-denominator hypothetical proposal diagnostic, irrespective of commit.
                        controls=[selected,mag]+[opts[i] for i in rids]; counts=[]
                        for u in controls:
                            fh=u['f']; oh=u['h']; nh=fit(feat(fh,x),y)
                            oc=int(correct(feat(fh,pq)@oh[:,:8],pty).sum()); nc=int(correct(feat(fh,q)@nh,t).sum()); counts.append([oc,nc])
                        primary={'counts':counts,'dose':2,'masks':[a['ids'] for a in controls]}
                else: selected=mag; proposals=1; feasible=int(mag['ratio']<=TAU); minratio=mag['ratio']
            else:
                selected=dict(f=f,h=h,bound=state['bound'],ratio=float((state['bound']/state['scale']).max()),val=guard,ids=None)
                if phase==1 and arm=='certified':
                    oc=int(correct(feat(f,pq)@h[:,:8],pty).sum()); nc=int(correct(feat(f,q)@fit(feat(f,x),y),t).sum()); primary={'counts':[[oc,nc]]*6,'dose':0,'masks':None}
            eligible=selected['ratio']<=TAU and selected['val']<=VAL
            accept=eligible or arm=='unguarded_magnitude'
            if accept:
                nf,oh,bound=selected['f'],selected['h'],selected['bound']; nw=fit(feat(nf,x),y); nh=torch.cat((oh,nw),1)
                nm=mat(nf)@nw; scales=torch.cat((state['scale'],nm.norm(dim=0).clamp_min(1e-12)))
                states[arm]=dict(f=nf,h=nh,bound=torch.cat((bound,torch.zeros(T,dtype=f.dtype))),scale=scales,ids=state['ids']+new_ids)
                anchors[arm]=torch.cat((anchors[arm],nm),1); newpred=feat(nf,q)@nw
                nc=int(correct(newpred,t).sum()); tasks90=int((correct(newpred,t).sum(0)>=116).sum())
            else:
                nf,oh=f,h; nc=tasks90=0
            # Audit-only prior-to-current telescoping bound and pointwise sign certificate.
            ns=states[arm]; actual=mat(ns['f'])@ns['h']; diff=(actual-anchors[arm]).norm(dim=0)
            err=float((diff-ns['bound']).max()); assert err<=1e-8; checks+=1
            if arm!='unguarded_magnitude': assert float((ns['bound']/ns['scale']).max())<=TAU+1e-10; checks+=1
            oldafter=[feat(nf,events[j][0])@oh[:,i] for i,j in enumerate(state['ids'])]
            after=[correct(p,events[j][1]) for p,j in zip(oldafter,state['ids'])]
            bc=sum(int(a.sum()) for a in before); ac=sum(int(a.sum()) for a in after)
            corrupt=sum(int((a&~b).sum()) for a,b in zip(before,after)); recover=sum(int((~a&b).sum()) for a,b in zip(before,after)); assert ac==bc-corrupt+recover; checks+=1
            certified=agree=0; maxpar=0.
            for i,j in enumerate(ns['ids'][:nold]):
                qj=events[j][0]; pred=feat(ns['f'],qj)@ns['h'][:,i]; anchor=outer(qj)@anchors[arm][:,i]
                # Certify sign relative to acquisition prediction, not ground truth.
                safe=pred.abs()>ns['bound'][i]*qj[:,:D].norm(dim=1)*qj[:,D:].norm(dim=1)+1e-9
                assert not bool((safe & pred.ge(0).ne(anchor.ge(0))).any()); checks+=1
                certified+=int(safe.sum()); agree+=int(pred.ge(0).eq(anchor.ge(0)).sum()); maxpar=max(maxpar,float((pred-outer(qj)@actual[:,i]).abs().max()))
            assert maxpar<1e-8; checks+=1
            rec['arms'][arm]=dict(trigger=trigger,accept=accept,eligible=eligible,proposals=proposals,feasible=feasible,minratio=minratio,proposal_ratio=selected['ratio'],proposal_val=selected['val'],before=bc,after=ac,old_den=nold*Q,corrupt=corrupt,recover=recover,new_correct=nc,new_den=T*Q,tasks90=tasks90,accepted_rules=len(ns['ids']),max_actual_ratio=float((diff/ns['scale']).max()),max_bound_ratio=float((ns['bound']/ns['scale']).max()),certified=certified,agree=agree,prior_correct=int(correct(feat(ns['f'],pq)@ns['h'][:,:8],pty).sum()),prior_den=8*Q)
        events.extend([(q,t[:,i]) for i in range(T)]); records.append(rec)
    assert primary is not None
    return dict(root=root,seed=seed,prior_correct=prior,prior_den=8*Q,records=records,primary=primary,checks=checks)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--start',type=int,default=0); p.add_argument('--end',type=int,default=64); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); assert 0<=a.start<a.end<=64
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    rows=[]
    for r in range(a.start,a.end):
        rows.append(run(r)); a.out.write_text(json.dumps(dict(schema='KCCL-10/v1',torch=torch.__version__,python=platform.python_version(),rows=rows),separators=(',',':'))+'\n'); print(r,rows[-1]['primary']['counts'],flush=True)
if __name__=='__main__': main()
