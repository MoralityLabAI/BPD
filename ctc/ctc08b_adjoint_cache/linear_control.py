"""Exposed-data control for the CTC-08b cached nonlinear solver."""
import itertools
import json
import time
from pathlib import Path
import numpy as np
from experiment import Access, MARGIN, TOL, block_witness, world
from amortized import anderson, oracle_factory


def run():
    rows=[]
    for gap,rank,regime,_ in itertools.product((.1,.01,.001),(1,3,6),('core','diffuse'),range(2)):
        seed=10000+len(rows)
        A,_,U,gamma,w,J,L=world(gap,rank,regime,seed)
        oracle=oracle_factory(A,U,gamma,L)
        rng=np.random.default_rng(np.random.SeedSequence([2026120513,seed]))
        api=Access(A,np.zeros_like(w),U,gamma,J)
        t=time.perf_counter_ns();V,E=block_witness(api,w[:,None]);v,e=V[:,0],E[:,0]
        setup=dict(forward=api.forward,jvp=api.jvp,bytes=v.nbytes+e.nbytes,ns=time.perf_counter_ns()-t)
        cases=[]
        for _ in range(64):
            b=w*rng.normal()+U@rng.normal(size=rank)/np.sqrt(rank)+rng.normal(size=len(w))/np.sqrt(len(w))
            b*=rng.uniform(.2,.9)*(1-L)/np.linalg.norm(b)
            xgold,r=oracle(b);target=float(w@xgold)
            api=Access(A,b,U,gamma,J);t=time.perf_counter_ns();b0=api.f(np.zeros_like(w))
            R=np.linalg.norm(b0)/(1-L)
            q=float(v@b0);bound=float(R*np.linalg.norm(e)+np.linalg.norm(v)*max(gamma)*(R-np.tanh(R))+MARGIN)
            fallback=bool(bound>TOL)
            if fallback:q,bound,_=anderson(api,w,L)
            err=abs(q-target)
            cases.append(dict(target=target,error=err,q=q,bound=bound,accurate=bool(err<=TOL),certified=bool(bound<=TOL),covered=bool(err<=bound+1e-9),forward=api.forward,jvp=api.jvp,ns=time.perf_counter_ns()-t,fallback=fallback))
        rows.append(dict(seed=seed,gap=gap,rank=rank,regime=regime,n=len(w),setup=setup,cases=cases))
    return rows

if __name__=='__main__':
    import sys
    Path(sys.argv[1] if len(sys.argv)>1 else 'linear_results.json').write_text(json.dumps(run(),indent=2,allow_nan=False)+'\n')
