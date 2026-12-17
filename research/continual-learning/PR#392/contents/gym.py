"""KCCL-09: fixed-capacity functional consolidation, CPU development only."""
import argparse, hashlib, itertools, json, platform
from pathlib import Path
import torch
from torch import nn

D,K,R,N,Q,T=12,6,2,128,128,4
ARMS=('functional','magnitude','random','frozen','joint')
MASKS=list(itertools.combinations(range(K+R),K))

def gen(s): return torch.Generator().manual_seed(s)
def rand(g,*shape): return torch.randn(shape,generator=g,dtype=torch.float64)
def unit(x): return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-12)
def feat(f,x): return (x[:,:D]@f[0])*(x[:,D:]@f[1])
def matrices(f): return torch.einsum('ik,jk->ijk',f[0],f[1]).reshape(D*D,-1).double()
def outer(x): return torch.einsum('bi,bj->bij',x[:,:D],x[:,D:]).flatten(1)
def fit(x,y,lam=.001):
    return torch.linalg.solve(x.T@x+lam*torch.eye(x.shape[1],dtype=x.dtype),x.T@y)
def accuracy(p,y): return p.ge(0).eq(y.ge(0))
def score(p,y):
    assert torch.isfinite(p).all()
    b=accuracy(p,y)
    return dict(correct=int(b.sum()),den=b.numel(),mse=float((p-y).square().mean()))
def init(g,n): return (rand(g,2,D,n)*.2).float()
def train(f0,x,y,steps,order,lr=.025):
    f=nn.Parameter(f0.clone()); h=nn.Parameter(torch.zeros(f0.shape[-1],y.shape[1]))
    opt=torch.optim.Adam([f,h],lr=lr)
    for ix in order[:steps]:
        opt.zero_grad(set_to_none=True); loss=(feat(f,x[ix])@h-y[ix]).square().mean(); loss.backward(); opt.step()
    return f.detach().clone(),h.detach().clone()
def old_targets(f,h): return matrices(f)@h

def remap(m,target):
    # Least-squares projection of the learner's own previous functions.
    return torch.linalg.pinv(m,rtol=1e-8)@target

def projection_scores(m,target,nold):
    # Each group has equal weight; normalize by the energy of each function.
    t=target/target.norm(dim=0,keepdim=True).clamp_min(1e-9)
    weights=torch.cat((torch.full((nold,),.5/nold,dtype=t.dtype),torch.full((t.shape[1]-nold,),.5/(t.shape[1]-nold),dtype=t.dtype)))
    t=t*weights.sqrt(); out=[]
    for ids in MASKS:
        a=m[:,ids]; e=t-a@remap(a,t); out.append(float(e.square().sum()))
    return out

def choose_magnitude(m,c,nold):
    # Same old and provisional new heads, normalize each represented function.
    target=m@c
    wt=torch.cat((torch.full((nold,),.5/nold,dtype=c.dtype),torch.full((c.shape[1]-nold,),.5/(c.shape[1]-nold),dtype=c.dtype)))
    importance=(c.square()*(wt/target.square().sum(0).clamp_min(1e-18))).sum(1)*m.square().sum(0)
    return tuple(sorted(torch.topk(importance,K).indices.tolist()))

def grow(f,h,x,y,extra,order,policy,random_id):
    base=feat(f,x).double(); head=fit(base,y)
    residual=(y-base@head).float()
    e,_,=train(extra,x,residual,len(order),order)
    expanded=torch.cat((f,e),2); m=matrices(expanded); en=feat(expanded,x).double()
    new=fit(en,y); old=torch.cat((h,torch.zeros(R,h.shape[1],dtype=h.dtype)))
    c=torch.cat((old,new),1); target=m@c; nold=h.shape[1]
    scores=projection_scores(m,target,nold) if policy=='functional' else None
    if policy=='functional': ids=MASKS[min(range(len(scores)),key=lambda j:scores[j])]
    elif policy=='magnitude': ids=choose_magnitude(m,c,nold)
    else: ids=MASKS[random_id]
    return expanded,m,target,ids,scores

def install(expanded,m,target,ids,x,y,nold):
    f=expanded[:,:,ids].contiguous(); h=remap(m[:,ids],target[:,:nold]); new=fit(feat(f,x).double(),y)
    return f,torch.cat((h,new),1)

def evaluate(f,h,events):
    return [feat(f,x.float()).double()@h[:,i*T:(i+1)*T] for i,(x,y) in enumerate(events)]

def run(root):
    seed=29009000+1009*root; g,tr,ev,ini,sh=[gen(seed+i) for i in range(5)]
    mix=[torch.linalg.qr(rand(g,D,D))[0] for _ in range(2)]
    pools=[[rand(g,192,D) for _ in range(4)] for _ in range(2)]
    def sample(split,n,r):
        ids=torch.randperm(192*192,generator=r)[:n]; a,b=pools[0][split][ids//192],pools[1][split][ids%192]
        x=torch.cat((a@mix[0],b@mix[1]),1); z=a[:,:8]*b[:,:8]
        # The extra nonlinear feature cannot be exactly represented by a bilinear bank.
        return x,torch.cat((z,torch.tanh(2*z[:,:1])),1)
    px,pz=sample(0,256,tr); pq,pqz=sample(3,Q,ev)
    cp=torch.zeros(9,8,dtype=torch.float64); cp[:4]=unit(rand(g,8,4)).T
    py=pz@cp; pty=pqz@cp; f0=init(ini,K)
    f,ph=train(f0,px.float(),py.float(),384,torch.randint(256,(384,64),generator=tr))
    h=fit(feat(f,px.float()).double(),py)
    states={a:(f.clone(),h.clone()) for a in ARMS}
    # Prior comprises two four-rule blocks. Query arrays live in the evaluator only.
    events=[(pq,pty[:,:4]),(pq,pty[:,4:])]; prior=score(feat(f,pq.float()).double()@h,pty)
    records=[]; primary=None; guard_flags={a:[] for a in ARMS}
    for phase,k in enumerate((4,6,4,9,4)):
        c=torch.zeros(9,T,dtype=torch.float64); c[:k]=unit(rand(g,T,k)).T
        x,z=sample(1,N,tr); q,v=sample(2,Q,ev); y,t=z@c,v@c
        x=x.float(); extra=init(ini,R); order=torch.randint(96,(160,64),generator=tr)
        random_ids=torch.randint(len(MASKS),(4,),generator=sh).tolist(); nold=len(events)*T
        rec={'phase':phase,'arms':{},'raw':score(outer(q)@fit(outer(x.double()),y,lam=.01),t),'oracle':score(v@fit(z,y,lam=1e-8),t)}
        for arm in ARMS:
            f,h=states[arm]; old=evaluate(f,h,events); before=[accuracy(a,b[1]) for a,b in zip(old,events)]
            fx=feat(f,x).double(); val=fx[96:]@fit(fx[:96],y[:96]); guard=float((val-y[96:]).square().mean()/y[96:].square().mean().clamp_min(1e-9)); trigger=guard>.08
            guard_flags[arm].append(trigger)
            ids=None; scores=None
            if trigger and arm in ('functional','magnitude','random'):
                ex,m,target,ids,scores=grow(f,h,x,y,extra,order,arm,random_ids[0]); nf,nh=install(ex,m,target,ids,x,y,nold)
                if phase==1 and arm=='functional':
                    # Mask intervention on the same transient eight-component bank.
                    # All arms remove exactly two components, and remap the same heads.
                    counts=[]; mask_ids=[ids]+[MASKS[j] for j in random_ids]+[choose_magnitude(m,torch.cat((torch.cat((h,torch.zeros(R,nold,dtype=h.dtype))),fit(feat(ex,x).double(),y)),1),nold)]
                    for selected in mask_ids:
                        af,ah=install(ex,m,target,selected,x,y,nold); op=evaluate(af,ah,events); nc=score(feat(af,q.float()).double()@ah[:,-T:],t)['correct']; oc=sum(score(p,b[1])['correct'] for p,b in zip(op,events))
                        counts.append([oc,nc])
                    primary={'counts':counts,'masks':mask_ids,'old_den':nold*Q,'new_den':T*Q,'dose_sq':2,'objective':scores}
            elif trigger and arm=='joint':
                nf,_=train(f,x,y.float(),len(order),order); nh=torch.cat((remap(matrices(nf),old_targets(f,h)),fit(feat(nf,x).double(),y)),1)
            else:
                nf=f; nh=torch.cat((h,fit(fx,y)),1)
            new=score(feat(nf,q.float()).double()@nh[:,-T:],t); after=evaluate(nf,nh,events)
            afterbits=[accuracy(a,b[1]) for a,b in zip(after,events)]
            bc=sum(int(b.sum()) for b in before); ac=sum(int(b.sum()) for b in afterbits)
            corrupt=sum(int((a&~b).sum()) for a,b in zip(before,afterbits)); recover=sum(int((~a&b).sum()) for a,b in zip(before,afterbits)); assert ac==bc-corrupt+recover
            assert nf.shape==(2,D,K) and nh.shape==(K,nold+T)
            rec['arms'][arm]={'guard':guard,'trigger':trigger,'mask':ids,'before':bc,'after':ac,'old_den':nold*Q,'corrupt':corrupt,'recover':recover,'new':new,'tasks90':int((accuracy(feat(nf,q.float()).double()@nh[:,-T:],t).sum(0)>=116).sum()),'factor_digest':hashlib.sha256(nf.numpy().tobytes()).hexdigest()}
            states[arm]=(nf,nh)
            if phase==1 and arm=='functional' and primary is None:
                # No growth: the preregistered ITT diagnostic is a tied outcome.
                primary={'counts':[[ac,new['correct']]]*6,'masks':None,'old_den':nold*Q,'new_den':T*Q,'dose_sq':0,'objective':None}
        events.append((q,t)); records.append(rec)
    assert primary is not None
    return {'root':root,'seed':seed,'prior':prior,'records':records,'primary':primary,'guard_flags':guard_flags}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--start',type=int,default=0); p.add_argument('--end',type=int,default=64); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); assert 0<=a.start<a.end<=64
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    rows=[]
    for r in range(a.start,a.end):
        rows.append(run(r)); a.out.write_text(json.dumps({'schema':'KCCL-09/v1','torch':torch.__version__,'python':platform.python_version(),'rows':rows},separators=(',',':'))+'\n'); print(r,rows[-1]['primary']['counts'],flush=True)
if __name__=='__main__': main()
