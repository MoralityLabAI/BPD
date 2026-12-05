"""CTC-08b: shared-input amortized reduced nonlinear solving."""
import itertools
import json
import time
from pathlib import Path
import numpy as np
from experiment import discover, Access, TOL, BUDGET, MARGIN

TASKS=48

def world(gap,r,regime,seed):
    rng=np.random.default_rng(np.random.SeedSequence([2026120513,seed]))
    n=64 if seed%2==0 else 128
    O,_=np.linalg.qr(rng.normal(size=(n,n)))
    d=min(n,r+4) if regime=='core' else n
    A=(O*(1-gap*np.r_[np.linspace(1,4,d),rng.uniform(1,5,n-d)]))@O.T
    U=O[:,:d]@np.linalg.qr(rng.normal(size=(d,r)))[0]
    B=O[:,:d]@np.linalg.qr(rng.normal(size=(d,4)))[0]
    w=O[:,:d]@rng.normal(size=d); w/=np.linalg.norm(w)
    gamma=gap*rng.uniform(.32,.45,r); L=1-gap+max(gamma)
    J=A+(U*gamma)@U.T
    bs=rng.normal(size=(TASKS,4))@B.T
    bs*= (.9*(1-L)/np.linalg.norm(bs,axis=1))[:,None]
    return A,U,B,w,gamma,L,J,bs

def project(api,starts,limit):
    u,s,_=np.linalg.svd(starts,full_matrices=False)
    Q=u[:,:int(np.sum(s>1e-10))]; i=0; zs=[]
    while i<Q.shape[1] and i<limit:
        z=api.j(Q[:,i]); zs.append(z); i+=1
        v=z-Q@(Q.T@z); v-=Q@(Q.T@v)
        if np.linalg.norm(v)>1e-10 and Q.shape[1]<min(limit,len(starts)):
            Q=np.column_stack([Q,v/np.linalg.norm(v)])
    Q=Q[:,:i]; Z=np.column_stack(zs)
    return Q,np.linalg.inv(np.eye(i)-Q.T@Z)

def setup(name,A,U,B,gamma,J,seed):
    api=Access(A,np.zeros(len(A)),U,gamma,J)
    if name=='dense':
        Q=np.eye(len(A)); Z=np.column_stack([api.j(Q[:,i]) for i in range(len(A))]); M=np.linalg.inv(np.eye(len(A))-Z)
    elif name in ('learned','random'):
        b0=api.f(np.zeros(len(A))); R=discover(api,b0,seed+10000)
        if name=='random':
            rng=np.random.default_rng(np.random.SeedSequence([2026120514,seed])); R=np.linalg.qr(rng.normal(size=R.shape))[0]
        Q,M=project(api,np.column_stack([B,R]),48)
    elif name=='linear':
        Q,M=project(api,B,48)
    else:
        return None,None,0,0
    return Q,M,api.forward,api.jvp

def solve(name,api,b,w,L,Q,M,prev):
    x=prev.copy() if name=='warm' else np.zeros_like(w)
    if Q is not None:
        x=Q@(M@(Q.T@b))
        for _ in range(8):
            r=api.f(x)-x; bound=float(np.linalg.norm(r)/(1-L)+MARGIN)
            if bound<=TOL:
                return x,bound,False
            x=x+Q@(M@(Q.T@r))
    xs=[];ys=[]
    while api.calls<BUDGET:
        y=api.f(x);r=y-x;bound=float(np.linalg.norm(r)/(1-L)+MARGIN)
        if bound<=TOL or api.calls==BUDGET:
            return x,bound,Q is not None
        xs=(xs+[x])[-8:];ys=(ys+[y])[-8:]
        D=np.array(ys)-np.array(xs);G=D@D.T+1e-14*np.eye(len(D))
        z=np.linalg.solve(G,np.ones(len(D)));x=(z/z.sum())@np.array(ys)
        x/=max(1.,np.linalg.norm(x))
    raise RuntimeError('no result')

def run():
    rows=[]
    for gap,r,regime,_ in itertools.product((.1,.01,.001),(1,3,6),('core','diffuse'),range(2)):
        seed=len(rows);A,U,B,w,gamma,L,J,bs=world(gap,r,regime,seed)
        inv=np.linalg.inv(np.eye(len(A))-J)
        gold=[]
        for b in bs:
            x=inv@b
            for _ in range(256):
                res=A@x+b+U@(gamma*np.tanh(U.T@x))-x
                if np.linalg.norm(res)/(1-L)<=1e-10: break
                x=x+inv@res
            else: raise RuntimeError('oracle')
            gold.append(float(w@x))
        row=dict(seed=seed,gap=gap,rank=r,regime=regime,n=len(A),arms={})
        for name in ('cold','warm','linear','learned','random','dense'):
            t=time.perf_counter_ns();Q,M,f,j=setup(name,A,U,B,gamma,J,seed);setup_ns=time.perf_counter_ns()-t
            prev=np.zeros_like(w); tasks=[]
            for b,target in zip(bs,gold):
                api=Access(A,b,U,gamma,J);t=time.perf_counter_ns()
                x,bound,fallback=solve(name,api,b,w,L,Q,M,prev)
                prev=x; err=abs(float(w@x)-target)
                tasks.append(dict(q=float(w@x),error=err,bound=bound,covered=bool(err<=bound+1e-9),certified=bool(bound<=TOL),accurate=bool(err<=TOL),calls=api.calls,fallback=fallback,ns=time.perf_counter_ns()-t))
            row['arms'][name]=dict(setup_forward=f,setup_jvp=j,setup_ns=setup_ns,dimension=0 if Q is None else Q.shape[1],cache_bytes=0 if Q is None else Q.nbytes+M.nbytes,tasks=tasks)
        rows.append(row)
    return rows

if __name__=='__main__':
    import sys
    Path(sys.argv[1] if len(sys.argv)>1 else 'amortized_results.json').write_text(json.dumps(run(),indent=2,allow_nan=False)+'\n')
