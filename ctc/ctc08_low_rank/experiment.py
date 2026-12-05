"""CTC-08: learn a nonlinear subspace and certify a reduced equilibrium."""
import itertools
import json
import time
from pathlib import Path
import numpy as np

TOL, BUDGET, MARGIN = .02, 256, 1e-9


def world(gap, rank, regime, seed):
    rng = np.random.default_rng(np.random.SeedSequence([2026120510, seed]))
    n = 64 if seed % 2 == 0 else 128
    O, _ = np.linalg.qr(rng.normal(size=(n, n)))
    d = min(n, rank + 4) if regime == 'core' else n
    rates = np.r_[np.linspace(1, 4, d), rng.uniform(1, 5, n-d)]
    A = (O * (1-gap*rates)) @ O.T
    W, _ = np.linalg.qr(rng.normal(size=(d, rank)))
    U = O[:, :d] @ W
    w = O[:, :d] @ rng.normal(size=d)
    w /= np.linalg.norm(w)
    gamma = gap * rng.uniform(.32, .45, rank)
    L = 1-gap+max(gamma)
    b = w + U @ rng.normal(size=rank)/np.sqrt(rank)
    b *= .9*(1-L)/np.linalg.norm(b)
    J = A + (U*gamma) @ U.T
    return A, b, U, gamma, w, J, L


class Access:
    def __init__(self, A, b, U, gamma, J):
        self.A, self.b, self.U, self.gamma, self.J = A, b, U, gamma, J
        self.forward = self.jvp = 0

    @property
    def calls(self):
        return self.forward+self.jvp

    def f(self, x):
        if self.calls >= BUDGET:
            raise RuntimeError('budget')
        self.forward += 1
        return self.A@x+self.b+self.U@(self.gamma*np.tanh(self.U.T@x))

    def j(self, x):
        if self.calls >= BUDGET:
            raise RuntimeError('budget')
        self.jvp += 1
        return self.J@x


def gold(A,b,U,gamma,L):
    x = np.zeros_like(b)
    for _ in range(100000):
        y = A@x+b+U@(gamma*np.tanh(U.T@x))
        if np.linalg.norm(y-x) <= 1e-10*(1-L):
            return y
        x = y
    raise RuntimeError('gold failed')


def iterate(api, w, L, anderson):
    x = np.zeros_like(w)
    xs, ys = [], []
    while api.calls < BUDGET:
        y = api.f(x)
        r = y-x
        q, bound = float(w@x), float(np.linalg.norm(r)/(1-L)+MARGIN)
        if bound <= TOL:
            break
        if anderson:
            xs, ys = (xs+[x])[-8:], (ys+[y])[-8:]
            D = np.array(ys)-np.array(xs)
            G = D@D.T+1e-14*np.eye(len(D))
            z = np.linalg.solve(G,np.ones(len(D)))
            x = (z/z.sum()) @ np.array(ys)
            x /= max(1.,np.linalg.norm(x))
        else:
            x = y
    return q,bound


def discover(api,b,seed):
    rng = np.random.default_rng(np.random.SeedSequence([2026120511,seed]))
    Y = []
    for _ in range(12):
        x = rng.normal(size=len(b)); x /= np.linalg.norm(x)
        Y.append(api.f(x)-b-api.j(x))
    Q,s,_ = np.linalg.svd(np.column_stack(Y),full_matrices=False)
    r = max(1,int(np.sum(s>max(1e-12,s[0]*1e-8))))
    return Q[:,:r]


def block_witness(api,F,maxcols=96):
    """Block Krylov Galerkin solve; symmetry of J is part of the contract."""
    Q,_ = np.linalg.qr(F)
    # QR may include arbitrary columns for dependent inputs; cost them.
    Z=[]; i=0
    while i < Q.shape[1] and i < maxcols and api.calls < BUDGET-40:
        z = api.j(Q[:,i]); Z.append(z); i+=1
        residual=z-Q@(Q.T@z)
        residual-=Q@(Q.T@residual)
        norm=np.linalg.norm(residual)
        if norm>1e-10 and Q.shape[1]<min(maxcols,len(F)):
            Q=np.column_stack([Q,residual/norm])
    Q=Q[:,:i]; Z=np.column_stack(Z)
    C=np.linalg.solve(np.eye(i)-Q.T@Z,Q.T@F)
    return Q@C,F-Q@C+Z@C


def subspace_certificate(api,b,w,Q,U,gamma,L):
    """Learned Q; U/gamma are provided to the auditor only."""
    R=float(np.linalg.norm(b)/(1-L)); g=float(max(gamma))
    V,E=block_witness(api,np.column_stack([w,Q]))
    v, W=V[:,0],V[:,1:]
    e, D=E[:,0],E[:,1:]
    Hraw=W.T@Q; H=(Hraw+Hraw.T)/2
    eig=np.linalg.eigvalsh(H)
    delta=float(np.linalg.norm(U-Q@(Q.T@U),2))
    if min(eig)<=0:
        return float(v@b),float('inf'),delta
    JQ=np.column_stack([api.j(Q[:,i]) for i in range(Q.shape[1])])
    d=W.T@b; z=d.copy()
    # n(z) uses only F, b and cached JQ. No nonlinear axes used by solver.
    while api.calls < BUDGET:
        n=Q.T@(api.f(Q@z)-b-JQ@z)
        update=d+H@n
        if np.linalg.norm(update-z)<1e-10 or api.calls==BUDGET:
            break
        z=update
    # g(z)=H^-1(z-d)-n(z) is strongly monotone on R^r.
    proj_error=2*g*delta*R
    Emax=R*np.linalg.norm(D,2)+proj_error*np.linalg.norm(W,2)
    Emax+=np.linalg.norm(Hraw-H,2)*g*R
    zerr=(max(eig)/min(eig))*Emax+max(eig)*np.linalg.norm(np.linalg.solve(H,z-d)-n)
    q=float(v@b+(Q.T@v)@n)
    bound=R*np.linalg.norm(e)+proj_error*np.linalg.norm(v)+g*np.linalg.norm(Q.T@v)*zerr+MARGIN
    return q,float(bound),delta


def run():
    rows=[]
    for gap,rank,regime,_ in itertools.product((.1,.01,.001),(1,3,6),('core','diffuse'),range(2)):
        seed=len(rows)
        A,b,U,gamma,w,J,L=world(gap,rank,regime,seed)
        target=float(w@gold(A,b,U,gamma,L)); arms={}
        for name in ('forward','anderson','linear','learned','random','privileged'):
            api=Access(A,b,U,gamma,J); start=time.perf_counter_ns()
            delta=None; recovered=None
            if name in ('forward','anderson'):
                q,bound=iterate(api,w,L,name=='anderson')
            else:
                b0=api.f(np.zeros_like(w)); R=np.linalg.norm(b0)/(1-L)
                if name=='linear':
                    V,E=block_witness(api,w[:,None]); v=V[:,0]
                    q=float(v@b0)
                    bound=float(R*np.linalg.norm(E[:,0])+np.linalg.norm(v)*max(gamma)*(R-np.tanh(R))+MARGIN)
                else:
                    Q=U if name=='privileged' else discover(api,b0,seed)
                    recovered=Q.shape[1]
                    if name=='random':
                        rng=np.random.default_rng(np.random.SeedSequence([2026120512,seed]))
                        Q,_=np.linalg.qr(rng.normal(size=Q.shape))
                    q,bound,delta=subspace_certificate(api,b0,w,Q,U,gamma,L)
            err=abs(q-target)
            arms[name]=dict(q=q,bound=bound,error=err,accurate=bool(err<=TOL),certified=bool(bound<=TOL),covered=bool(err<=bound+1e-9),forward=api.forward,jvp=api.jvp,delta=delta,recovered=recovered,ns=time.perf_counter_ns()-start)
        rows.append(dict(seed=seed,gap=gap,rank=rank,regime=regime,n=len(w),target=target,arms=arms))
    return rows


if __name__=='__main__':
    import sys
    Path(sys.argv[1] if len(sys.argv)>1 else 'results.json').write_text(json.dumps(run(),indent=2,allow_nan=False)+'\n')
