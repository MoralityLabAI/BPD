"""CTC-08b: reuse observable subspace and adjoints over new right-hand sides."""
import itertools
import json
import time
from pathlib import Path

import numpy as np

from experiment import Access, BUDGET, MARGIN, TOL, block_witness, discover, world


def cached_setup(A, U, gamma, w, J, L, seed, name):
    api = Access(A, np.zeros_like(w), U, gamma, J)
    start = time.perf_counter_ns()
    if name == 'dense':
        eye = np.eye(len(w))
        mat = np.column_stack([api.j(eye[:, i]) for i in range(len(w))])
        cache = {'inverse': np.linalg.inv(eye-mat)}
    else:
        b0 = api.f(np.zeros_like(w))
        Q = discover(api, b0, seed)
        if name == 'random':
            rng = np.random.default_rng(np.random.SeedSequence([2026120514, seed]))
            Q, _ = np.linalg.qr(rng.normal(size=Q.shape))
        V, E = block_witness(api, np.column_stack([w, Q]))
        JQ = np.column_stack([api.j(Q[:, i]) for i in range(Q.shape[1])])
        raw = V[:, 1:].T@Q
        H = (raw+raw.T)/2
        eig = np.linalg.eigvalsh(H)
        # These scalars are audit-only structural information.
        delta = float(np.linalg.norm(U-Q@(Q.T@U), 2))
        cache = dict(Q=Q, V=V, E=E, JQ=JQ, H=H,
                     Hmin=float(eig[0]), Hmax=float(eig[-1]), delta=delta,
                     asym=float(np.linalg.norm(raw-H, 2)))
    size = sum(v.nbytes if isinstance(v, np.ndarray) else 8 for v in cache.values())
    return cache, dict(forward=api.forward, jvp=api.jvp, bytes=size,
                       ns=time.perf_counter_ns()-start)


def anderson(api, w, L, x=None):
    x = np.zeros_like(w) if x is None else x.copy()
    xs, ys = [], []
    while api.calls < BUDGET:
        y = api.f(x)
        q, bound = float(w@x), float(np.linalg.norm(y-x)/(1-L)+MARGIN)
        if bound <= TOL:
            break
        xs, ys = (xs+[x])[-8:], (ys+[y])[-8:]
        D = np.array(ys)-np.array(xs)
        z = np.linalg.solve(D@D.T+1e-14*np.eye(len(D)), np.ones(len(D)))
        x = (z/z.sum())@np.array(ys)
        x /= max(1., np.linalg.norm(x))
    return q, bound, x


def reduced(api, w, U, gamma, L, cache):
    Q,V,E,JQ,H = (cache[k] for k in ('Q','V','E','JQ','H'))
    b = api.f(np.zeros_like(w))
    R, g = float(np.linalg.norm(b)/(1-L)), float(max(gamma))
    v,W = V[:,0],V[:,1:]
    e,D = E[:,0],E[:,1:]
    lin = float(v@b)
    linbound = float(R*np.linalg.norm(e)+np.linalg.norm(v)*g*(R-np.tanh(R))+MARGIN)
    if linbound <= TOL:
        return lin, linbound, False
    if cache['Hmin'] <= 0:
        q,bound,_ = anderson(api,w,L)
        return q,bound,True
    # Certificate uses a known Lipschitz bound and a structural projection audit.
    projection = 2*g*cache['delta']*R
    Emax = R*np.linalg.norm(D,2)+projection*np.linalg.norm(W,2)+cache['asym']*g*R
    constant = R*np.linalg.norm(e)+projection*np.linalg.norm(v)+MARGIN
    multiplier = g*np.linalg.norm(Q.T@v)
    floor = constant+multiplier*cache['Hmax']/cache['Hmin']*Emax
    if floor > TOL:
        q,bound,_=anderson(api,w,L)
        return q,bound,True
    d=W.T@b
    z=d.copy()
    # Reduced iteration uses only observations of F_b, not the true U.
    for _ in range(32):
        n=Q.T@(api.f(Q@z)-b-JQ@z)
        q=float(lin+(Q.T@v)@n)
        zerr=cache['Hmax']/cache['Hmin']*Emax+cache['Hmax']*np.linalg.norm(np.linalg.solve(H,z-d)-n)
        bound=float(constant+multiplier*zerr)
        if bound <= TOL:
            return q,bound,False
        z=d+H@n
    q,bound,_=anderson(api,w,L)
    return q,bound,True


def oracle_factory(A,U,gamma,L):
    # Privileged independent reference: use the linear part A, rather than J0.
    inv=np.linalg.inv(np.eye(len(A))-A)
    B=inv@(U*gamma)
    H=U.T@B
    def oracle(b):
        h0=inv@b
        z=U.T@h0
        for _ in range(1000):
            y=U.T@h0+H@np.tanh(z)
            if np.linalg.norm(y-z)<1e-14:
                z=y
                break
            z=y
        x=h0+B@np.tanh(z)
        r=np.linalg.norm(A@x+b+U@(gamma*np.tanh(U.T@x))-x)/(1-L)
        if r>1e-10:
            raise RuntimeError(f'gold residual {r}')
        return x,float(r)
    return oracle


def run():
    rows=[]
    for gap,rank,regime,_ in itertools.product((.1,.01,.001),(1,3,6),('core','diffuse'),range(2)):
        seed=10000+len(rows)
        A,_,U,gamma,w,J,L=world(gap,rank,regime,seed)
        oracle=oracle_factory(A,U,gamma,L)
        rng=np.random.default_rng(np.random.SeedSequence([2026120513,seed]))
        setup, cache = {}, {}
        for name in ('learned','random','dense'):
            cache[name],setup[name]=cached_setup(A,U,gamma,w,J,L,seed,name)
        for name in ('anderson','warm'):
            setup[name]=dict(forward=0,jvp=0,bytes=(w.nbytes if name=='warm' else 0),ns=0)
        cases=[];prev=None
        for _ in range(64):
            b=w*rng.normal()+U@rng.normal(size=rank)/np.sqrt(rank)+rng.normal(size=len(w))/np.sqrt(len(w))
            b*=rng.uniform(.2,.9)*(1-L)/np.linalg.norm(b)
            xgold,r=oracle(b);target=float(w@xgold);arms={}
            for name in ('anderson','warm','learned','random','dense'):
                api=Access(A,b,U,gamma,J);start=time.perf_counter_ns();fallback=False
                if name=='learned' or name=='random':
                    q,bound,fallback=reduced(api,w,U,gamma,L,cache[name])
                elif name=='dense':
                    b0=api.f(np.zeros_like(w))
                    q,bound,_=anderson(api,w,L,cache[name]['inverse']@b0)
                else:
                    q,bound,x=anderson(api,w,L,prev if name=='warm' else None)
                    if name=='warm': prev=x
                err=abs(q-target)
                arms[name]=dict(error=err,q=q,bound=bound,accurate=bool(err<=TOL),certified=bool(bound<=TOL),covered=bool(err<=bound+1e-9),forward=api.forward,jvp=api.jvp,ns=time.perf_counter_ns()-start,fallback=fallback)
            cases.append(dict(target=target,gold_residual=r,arms=arms))
        rows.append(dict(seed=seed,gap=gap,rank=rank,regime=regime,n=len(w),setup=setup,cases=cases))
    return rows


if __name__=='__main__':
    import sys
    Path(sys.argv[1] if len(sys.argv)>1 else 'amortized_results.json').write_text(json.dumps(run(),indent=2,allow_nan=False)+'\n')
