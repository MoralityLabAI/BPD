"""Joint nonlinear adjoint: structural certificate development pilot."""
import itertools
import json
import time
from pathlib import Path

import numpy as np

from experiment import BUDGET, TOL, adjoint, basis, iterate, oracle


def world(gap, kind, seed):
    rng = np.random.default_rng(np.random.SeedSequence([2026120509, seed]))
    n = 64 if seed % 2 == 0 else 128
    d = 4 if n == 64 else 8
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eig = 1-gap*np.r_[np.linspace(1, 3, d), rng.uniform(1, 5, n-d)]
    A = (U*eig)@U.T
    w = U[:, :d]@(np.ones(d)/np.sqrt(d))
    u = {'aligned':w, 'nuisance':U[:,d], 'mixed':(w+U[:,d])/np.sqrt(2)}[kind]
    gamma = .4*gap
    L = float(max(abs(eig))+gamma)
    b = (1-L)*(.7*w+.15*U[:,d+1])
    J = A+gamma*np.outer(u,u)
    return A,b,w,u,gamma,L,J


def witness(J,f):
    Q,Z,calls=basis(J,f)
    coeff=np.linalg.solve(np.eye(Q.shape[1])-Q.T@Z,Q.T@f)
    v=Q@coeff
    residual=np.linalg.norm(f-v+Z@coeff)
    return v,float(residual),calls


def joint(b,w,u,gamma,L,J):
    radius=float(np.linalg.norm(b)/(1-L))
    v,r,calls=witness(J,w)
    q0=float(v@b)
    k=float(gamma*(v@u))
    if abs(k)*(radius-np.tanh(radius))+r*radius+1e-10 <= TOL:
        return q0,float(abs(k)*(radius-np.tanh(radius))+r*radius+1e-10),calls+1,0
    if np.linalg.norm(w-u)<1e-12:
        v2,r2=v,r
    else:
        v2,r2,c2=witness(J,u)
        calls+=c2
    s0=float(v2@b)
    k2=float(gamma*(v2@u))
    if k2<0:
        return q0,float('inf'),calls+1,0
    lo,hi=-abs(s0)-1,abs(s0)+1
    for _ in range(50):
        mid=(lo+hi)/2
        if mid+k2*(mid-np.tanh(mid)) < s0:
            lo=mid
        else:
            hi=mid
    s=(lo+hi)/2
    inv_res=abs(s+k2*(s-np.tanh(s))-s0)
    q=q0+k*(np.tanh(s)-s)
    bound=radius*r+abs(k)*(radius*r2+inv_res)+1e-10
    return float(q),float(bound),calls+1,50


def run():
    rows=[]
    for gap,kind,_ in itertools.product((.1,.01,.001),('aligned','nuisance','mixed'),range(4)):
        seed=len(rows)
        A,b,w,u,gamma,L,J=world(gap,kind,seed)
        gold=float(w@oracle(A,b,u,gamma,L))
        row=dict(seed=seed,gap=gap,kind=kind,n=len(w),gold=gold,arms={})
        for name in ('anderson','krylov','joint','joint_hybrid'):
            t=time.perf_counter_ns()
            steps=0
            if name=='anderson':
                q,bound,calls=iterate(A,b,w,u,gamma,L,BUDGET,True)
            elif name=='krylov':
                Q,Z,calls=basis(J,w)
                q,bound,calls=adjoint(b,w,u,gamma,Q,Z,calls)
            else:
                q,bound,calls,steps=joint(b,w,u,gamma,L,J)
                if name=='joint_hybrid' and bound>TOL:
                    q,bound,extra=iterate(A,b,w,u,gamma,L,BUDGET-calls,True)
                    calls+=extra
            err=abs(q-gold)
            row['arms'][name]=dict(q=q,bound=bound,calls=calls,scalar_steps=steps,error=err,
                accurate=bool(err<=TOL),certified=bool(bound<=TOL),covered=bool(err<=bound+1e-9),
                ns=time.perf_counter_ns()-t)
        rows.append(row)
    return rows


if __name__=='__main__':
    import sys
    Path(sys.argv[1] if len(sys.argv)>1 else 'followup_results.json').write_text(json.dumps(run(),indent=2)+'\n')
