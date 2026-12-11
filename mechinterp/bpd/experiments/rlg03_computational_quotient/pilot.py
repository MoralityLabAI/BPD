"""RLG03: synthetic learned-quotient transition supervision and causal state edits."""
import hashlib,json,math,platform,sys
from pathlib import Path
import numpy as np
import torch as t

t.set_num_threads(1); t.set_num_interop_threads(1); t.use_deterministic_algorithms(True)
N,STEPS,T=12,500,6
DEPTHS=(6,8,16,32,64,128)
ARMS=('base','chart','transition','direct','energy','reverse')

def setup(task,seed):
    rng=np.random.default_rng(seed); k,d,b,e=(2,10,32,128) if task=='rotation' else (11,26,22,132)
    def tensor(x): return t.tensor(x,dtype=t.float32)
    def rotdata(n):
        phi=rng.uniform(-np.pi,np.pi,n); rad=rng.uniform(.45,1.1,n)
        h=rng.normal(0,.12,(d,n)); h[:2]=rad*np.array([np.cos(phi),np.sin(phi)])
        y=np.stack([rad*np.array([np.cos(phi+j*(a+c*(rad**2-.6))),np.sin(phi+j*(a+c*(rad**2-.6)))]) for j in range(129)])
        return h,y
    def ptrdata(n):
        starts=np.tile(np.arange(k),n//k); rng.shuffle(starts); h=rng.normal(0,.12,(d,n)); h[:k]=np.eye(k)[starts].T
        ys=[h[:k].copy()]; state=starts.copy()
        for _ in range(128): state=p[state]; ys.append(np.eye(k)[state].T)
        return h,np.stack(ys)
    if task=='rotation':
        a=rng.uniform(.2,1.25); c=rng.uniform(.1,.45)*rng.choice([-1,1]); x,y=rotdata(b); xe,ye=rotdata(e)
        u,v=y[:2]; phase=np.arctan2(u[0]*v[1]-u[1]*v[0],(u*v).sum(0)); f=np.linalg.lstsq(np.stack([np.ones(b),(u*u).sum(0)-.6],1),phase,rcond=None)[0]
        assert np.max(abs(f-[a,c]))<1e-10
    else:
        order=rng.permutation(k); p=np.empty(k,dtype=int); p[order]=np.roll(order,-1); x,y=ptrdata(b); xe,ye=ptrdata(e)
        f=y[1]@y[0].T/(b/k); assert np.array_equal(f,np.eye(k)[p].T)
    A=.65*np.eye(d)+rng.normal(0,.10,(d,d)); W=rng.normal(0,.20,(d,d)); Q=np.eye(k,d)+rng.normal(0,.05,(k,d)); bias=np.zeros((d,1))
    return tuple(map(tensor,(x,y,xe,ye,f,A,W,Q,bias)))

def F(task,q,f,rev=False):
    if task=='pointer': return (f.transpose(-1,-2) if rev else f)@q
    ang=f[...,0,None]+f[...,1,None]*((q*q).sum(-2)-.6); ang=-ang if rev else ang
    co,si=ang.cos(),ang.sin(); u,v=q.unbind(-2)
    return t.stack((co*u-si*v,si*u+co*v),-2)

def step(A,W,bias,h): return A@h+.4*t.tanh(W@h+bias)

def correct(task,h,y):
    if task=='rotation': return ((h>=0)==(y>=0)).all(-2)
    return h.argmax(-2)==y.argmax(-2)

def train(task,roots):
    x,y,xe,ye,f,A,W,Q,bias=[t.stack(v) for v in zip(*roots)]; k=y.shape[-2]
    na=len(ARMS); rep=lambda z:z[:,None].expand(-1,na,*z.shape[1:]).clone()
    x,y,f=map(rep,(x,y[:,:T+1],f)); A,W,Q,bias=[t.nn.Parameter(rep(z)) for z in (A,W,Q,bias)]
    opt=t.optim.AdamW([A,W,Q,bias],lr=.008,weight_decay=.001); idx={a:i for i,a in enumerate(ARMS)}
    for i in range(STEPS):
        opt.zero_grad(); hs=[x]
        for _ in range(T): hs.append(step(A,W,bias,hs[-1]))
        main=sum((h[...,:k,:]-y[:,:,j]).square().mean((-2,-1)) for j,h in enumerate(hs[1:],1))/T
        qs=[Q@t.cat((h[:,:1].detach(),h[:,1:]),1) for h in hs]
        anchor=sum((q-y[:,:,j]).square().mean((-2,-1)) for j,q in enumerate(qs))/(T+1)
        tr=sum((qs[j+1]-F(task,qs[j],f)).square().mean((-2,-1)) for j in range(T))/T
        inv=sum((qs[j+1]-F(task,qs[j],f,True)).square().mean((-2,-1)) for j in range(T))/T
        direct=sum((qs[j+1]-y[:,:,j+1]).square().mean((-2,-1)) for j in range(T))/T
        energy=sum(((q*q).sum(-2)-(y[:,:,j]**2).sum(-2)).square().mean(-1) for j,q in enumerate(qs))/(T+1)
        loss=(main+.5*anchor).sum()+.5*(tr[:,idx['transition']].sum()+inv[:,idx['reverse']].sum()+direct[:,idx['direct']].sum()+energy[:,idx['energy']].sum())
        loss.backward(); opt.step()
    return [z.detach() for z in (A,W,Q,bias)]

@t.no_grad()
def evaluate(task,root,params,seed):
    x,y,xe,ye,f,*_=root; A,W,Q,bias=params; k,d=ye.shape[-2],xe.shape[-2]; na=len(ARMS)
    hs=[xe.expand(na,-1,-1).clone()]; ys=[]; qerr=[]; mainloss=[]
    for j in range(1,129):
        h=step(A,W,bias,hs[-1]); hs.append(h)
        if j in DEPTHS:
            q=Q@h; prev=Q@hs[-2]; z=ye[j]; acc=correct(task,h[:,:k],z)
            ys.append(acc); qerr.append((q-F(task,prev,f)).square().mean((-2,-1))); mainloss.append((h[:,:k]-z).square().mean((-2,-1)))
    results={a:dict(counts=[int(c[i].sum()) for c in ys],quotient_residual=[float(c[i]) for c in qerr],visible_mse=[float(c[i]) for c in mainloss]) for i,a in enumerate(ARMS)}
    z=xe[:k]; oracle=[]
    for j in range(1,129):
        z=F(task,z,f)
        if j in DEPTHS: oracle.append(int(correct(task,z,ye[j]).sum()))
    i=ARMS.index('transition'); h=hs[T][i].clone(); a,w,q,bb=A[i],W[i],Q[i],bias[i]; U=q[:,k:]; pinv=t.linalg.pinv(U); dose=.05*h.norm(dim=0)
    target=pinv@(ye[T]-q@h); rng=np.random.default_rng(seed+1000000); rs=[t.tensor(rng.normal(size=target.shape),dtype=h.dtype) for _ in range(3)]
    null=rs[2]-pinv@(U@rs[2]); edits={}; maxerr=0.; maxparity=0.
    dirs={'target':target,'opposite':-target,'random1+':rs[0],'random1-':-rs[0],'random2+':rs[1],'random2-':-rs[1],'null':null}
    for name,v in dirs.items():
        norm=v.norm(dim=0); assert (norm>1e-8).all(),(seed,name)
        p=h.clone(); p[k:]+=v/norm*dose
        maxerr=max(maxerr,float(((p-h).norm(dim=0)-dose).abs().max())); maxparity=max(maxparity,float((p[:k]-h[:k]).abs().max()))
        rows=[]
        for j in range(T+1,129):
            p=step(a,w,bb,p)
            if j in DEPTHS:
                old=correct(task,hs[j][i,:k],ye[j]); new=correct(task,p[:k],ye[j]); rows.append([int((~old&new).sum()),int((old&~new).sum()),int(new.sum())])
        edits[name]=rows
    assert maxparity==0 and maxerr<2e-5,(seed,maxparity,maxerr)
    h=x.expand(na,-1,-1); losses=[]
    for j in range(1,T+1): h=step(A,W,bias,h); losses.append((h[:,:k]-y[j]).square().mean((-2,-1)))
    for i,a in enumerate(ARMS): results[a]['train_mse']=float(t.stack(losses).mean(0)[i])
    return dict(seed=seed,n=xe.shape[-1],arms=results,oracle=oracle,edits=edits,max_dose_error=maxerr,max_head_error=maxparity)

def selftest():
    for task in ('rotation','pointer'):
        x,y,xe,ye,f,*_=setup(task,42); assert t.allclose(F(task,y[0],f),y[1],atol=1e-6)
        assert t.allclose(F(task,F(task,y[0],f),f,True),y[0],atol=1e-6)
        assert t.isfinite(F(task,y[0],f)).all()
    assert correct('pointer',t.eye(3),t.eye(3)).all()

def run(task):
    selftest(); base={'rotation':26121300,'pointer':26121400}[task]
    seeds=list(range(base,base+N)); roots=[setup(task,s) for s in seeds]; weights=train(task,roots)
    out=[evaluate(task,r,[p[i] for p in weights],s) for i,(r,s) in enumerate(zip(roots,seeds))]
    return dict(experiment='BPD-RLG-03',task=task,python=platform.python_version(),torch=t.__version__,numpy=np.__version__,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),depths=DEPTHS,arms=ARMS,steps=STEPS,roots=out)
if __name__=='__main__': print(json.dumps(run(sys.argv[1]),indent=2,allow_nan=False))
