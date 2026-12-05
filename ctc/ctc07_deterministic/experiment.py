"""CTC-07: deterministic synthetic recurrent equilibrium pilot."""
import itertools
import json
import time
from pathlib import Path

import numpy as np

TOL = .02
BUDGET = 256


def world(gap, kind, seed):
    rng = np.random.default_rng(np.random.SeedSequence([2026120508, seed]))
    n = 64 if seed % 2 == 0 else 128
    d = 4 if n == 64 else 8
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eig = 1 - gap * np.r_[np.linspace(1, 3, d), rng.uniform(1, 5, n-d)]
    A = (U * eig) @ U.T
    w = U[:, :d] @ (np.ones(d) / np.sqrt(d))
    u = w if kind == 'task' else U[:, d]
    gamma = 0. if kind == 'linear' else .4 * gap
    L = float(max(abs(eig)) + gamma)
    b = (1-L) * (.7*w + .15*U[:, d+1])
    J = A + gamma*np.outer(u, u)
    return A, b, w, u, gamma, L, J


def forward(A, b, u, gamma, x):
    return A@x + b + gamma*u*np.tanh(u@x)


def oracle(A, b, u, gamma, L):
    x = np.zeros_like(b)
    for _ in range(100000):
        y = forward(A, b, u, gamma, x)
        if np.linalg.norm(y-x) <= 1e-12*(1-L):
            return y
        x = y
    raise RuntimeError('oracle failed')


def iterate(A, b, w, u, gamma, L, budget, anderson=False):
    x = np.zeros_like(b)
    xs, ys = [], []
    q, bound = 0., float('inf')
    for calls in range(1, budget+1):
        y = forward(A, b, u, gamma, x)
        r = y-x
        q = float(w@x)
        bound = float(np.linalg.norm(r)/(1-L)+1e-10)
        if bound <= TOL:
            break
        if anderson:
            xs.append(x.copy())
            ys.append(y.copy())
            xs, ys = xs[-8:], ys[-8:]
            R = np.array(ys)-np.array(xs)
            G = R@R.T + 1e-14*np.eye(len(R))
            z = np.linalg.solve(G, np.ones(len(R)))
            x = (z/z.sum())@np.array(ys)
            x /= max(1., np.linalg.norm(x))
        else:
            x = y
    return q, bound, calls


def basis(J, w, rank=8, random_seed=None):
    n = len(w)
    if random_seed is not None:
        rng = np.random.default_rng(random_seed)
        Q, _ = np.linalg.qr(np.column_stack([w, rng.normal(size=(n, rank-1))]))
        Z = np.column_stack([J.T@Q[:, i] for i in range(rank)])
        return Q, Z, rank
    qs, zs = [w.copy()], []
    for _ in range(rank):
        z = J.T@qs[-1]
        zs.append(z)
        Q = np.column_stack(qs)
        r = z-Q@(Q.T@z)
        r -= Q@(Q.T@r)
        if len(qs) == rank or np.linalg.norm(r) < 1e-10:
            break
        qs.append(r/np.linalg.norm(r))
    return np.column_stack(qs), np.column_stack(zs), len(zs)


def adjoint(b, w, u, gamma, Q, Z, calls):
    c = np.linalg.solve(np.eye(Q.shape[1])-Q.T@Z, Q.T@w)
    v = Q@c
    # The verifier knows the global unit-ball invariant and the nonlinear term.
    bound = np.linalg.norm(w-v+Z@c) + gamma*abs(u@v)*(1-np.tanh(1))
    return float(v@b), float(bound+1e-10), calls+1  # F(0) gives b


def run():
    rows = []
    for g, kind, i in itertools.product((.1,.01,.001), ('linear','nuisance','task'), range(4)):
        seed = len(rows)
        A,b,w,u,gamma,L,J = world(g,kind,seed)
        gold = float(w@oracle(A,b,u,gamma,L))
        n = len(w)
        row = dict(seed=seed, gap=g, kind=kind, n=n, gold=gold, arms={})
        for name in ('forward','anderson','krylov','random','dense','hybrid'):
            t = time.perf_counter_ns()
            if name in ('forward','anderson'):
                q, bound, calls = iterate(A,b,w,u,gamma,L,BUDGET,name=='anderson')
                rank = 0
            else:
                if name == 'dense':
                    Q=np.eye(n)
                    Z=np.column_stack([J.T@Q[:, j] for j in range(n)])
                    count=n
                else:
                    Q,Z,count=basis(J,w,random_seed=seed if name=='random' else None)
                rank=Q.shape[1]
                q,bound,calls=adjoint(b,w,u,gamma,Q,Z,count)
                if name == 'hybrid' and bound>TOL:
                    q,bound,extra=iterate(A,b,w,u,gamma,L,BUDGET-calls)
                    calls+=extra
            err=abs(q-gold)
            row['arms'][name]=dict(q=q,bound=bound,calls=calls,rank=rank,
                error=err,accurate=bool(err<=TOL),certified=bool(bound<=TOL),
                covered=bool(err<=bound+1e-9),ns=time.perf_counter_ns()-t)
        rows.append(row)
    return rows


if __name__ == '__main__':
    import sys
    path=Path(sys.argv[1] if len(sys.argv)>1 else 'results.json')
    path.write_text(json.dumps(run(),indent=2)+'\n')
