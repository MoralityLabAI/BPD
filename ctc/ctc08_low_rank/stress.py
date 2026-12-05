"""CTC-08c: stress cached linear Krylov under curvature-hidden directions."""
import itertools
import json
import time
from pathlib import Path
import numpy as np
from experiment import Access,TOL,BUDGET,MARGIN
from amortized import setup,TASKS


def world(gap,r,radius,seed):
    rng=np.random.default_rng(np.random.SeedSequence([2026120515,seed]))
    n=64 if seed%2==0 else 128
    O,_=np.linalg.qr(rng.normal(size=(n,n)))
    B=O[:,:4]
    # The exact linearization preserves B; its nonlinear part mixes the hidden axes.
    U=O[:,:4+r]@np.linalg.qr(rng.normal(size=(4+r,r)))[0]
    eig=1-gap*np.r_[np.linspace(1,2,4),rng.uniform(1,3,n-4)]
    J=(O*eig)@O.T
    gamma=gap*rng.uniform(.72,.84,r)
    A=J-(U*gamma)@U.T
    w=O[:,:4+r]@rng.normal(size=4+r);w/=np.linalg.norm(w)
    L=1-gap
    bs=rng.normal(size=(TASKS,4))@B.T
    bs*= (radius*(1-L)/np.linalg.norm(bs,axis=1))[:,None]
    return A,U,B,w,gamma,L,J,bs


def solve(name,api,b,w,L,Q,M,prev):
    x=prev.copy() if name=='warm' else np.zeros_like(w)
    if Q is not None:
        x=Q@(M@(Q.T@b))
        for _ in range(8):
            r=api.f(x)-x;bound=float(np.linalg.norm(r)/(1-L)+MARGIN)
            if bound<=TOL:return x,bound,False
            x=x+Q@(M@(Q.T@r))
    xs=[];ys=[];radius=max(1.,np.linalg.norm(b)/(1-L))
    while api.calls<BUDGET:
        y=api.f(x);r=y-x;bound=float(np.linalg.norm(r)/(1-L)+MARGIN)
        if bound<=TOL or api.calls==BUDGET:return x,bound,Q is not None
        xs=(xs+[x])[-8:];ys=(ys+[y])[-8:]
        D=np.array(ys)-np.array(xs);G=D@D.T+1e-14*np.eye(len(D))
        z=np.linalg.solve(G,np.ones(len(D)));x=(z/z.sum())@np.array(ys)
        x/=max(1.,np.linalg.norm(x)/radius)
    raise RuntimeError('no result')


def run():
    rows=[]
    for gap,r,radius,_ in itertools.product((.1,.01,.001),(1,3,6),(1.,6.),range(2)):
        seed=len(rows);A,U,B,w,gamma,L,J,bs=world(gap,r,radius,seed)
        inv=np.linalg.inv(np.eye(len(A))-J);gold=[]
        for b in bs:
            x=inv@b
            for _ in range(512):
                res=A@x+b+U@(gamma*np.tanh(U.T@x))-x
                if np.linalg.norm(res)/(1-L)<=1e-10:break
                x=x+inv@res
            else:raise RuntimeError('oracle')
            gold.append(float(w@x))
        row=dict(seed=seed,gap=gap,rank=r,radius=radius,n=len(A),arms={})
        for name in ('cold','warm','linear','learned','random','dense'):
            t=time.perf_counter_ns();Q,M,f,j=setup(name,A,U,B,gamma,J,seed+20000);setup_ns=time.perf_counter_ns()-t
            prev=np.zeros_like(w);tasks=[]
            for b,target in zip(bs,gold):
                api=Access(A,b,U,gamma,J);t=time.perf_counter_ns()
                x,bound,fallback=solve(name,api,b,w,L,Q,M,prev);prev=x
                err=abs(float(w@x)-target)
                tasks.append(dict(q=float(w@x),error=err,bound=bound,covered=bool(err<=bound+1e-9),certified=bool(bound<=TOL),accurate=bool(err<=TOL),calls=api.calls,fallback=fallback,ns=time.perf_counter_ns()-t))
            row['arms'][name]=dict(setup_forward=f,setup_jvp=j,setup_ns=setup_ns,dimension=0 if Q is None else Q.shape[1],cache_bytes=0 if Q is None else Q.nbytes+M.nbytes,tasks=tasks)
        rows.append(row)
    return rows

if __name__=='__main__':
    import sys
    Path(sys.argv[1] if len(sys.argv)>1 else 'stress_results.json').write_text(json.dumps(run(),indent=2,allow_nan=False)+'\n')
