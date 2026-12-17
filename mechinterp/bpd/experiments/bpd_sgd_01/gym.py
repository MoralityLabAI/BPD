"""BPD-SGD-01: CPU-only synthetic covariance controls; NumPy required."""
import json
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np


def rel(x, y):
    return float(np.linalg.norm(x-y) / np.linalg.norm(y))


def cov(x):
    return np.cov(x, rowvar=False, ddof=1)


def exact(H, Q, lr, batch):
    """Exact stationary discrete covariance and leading continuous approximation."""
    lam, U = np.linalg.eigh(H)
    a = 1-lr*lam
    if np.min(lam) <= 0 or np.max(np.abs(a)) >= 1:
        raise ValueError('unstable or non-positive curvature')
    R = U.T @ Q @ U / batch
    V = U @ (lr**2*R/(1-np.outer(a,a))) @ U.T
    C = U @ (lr*R/(lam[:,None]+lam[None,:])) @ U.T
    return V, C


def allocate(weights, variances, total):
    """Greedy exact integer optimum of sum w^2 v/n, n>=1, equal costs."""
    if total < len(weights):
        raise ValueError('budget below number of lanes')
    n = np.ones(len(weights), dtype=int)
    score = weights**2 * variances
    for _ in range(total-len(n)):
        n[np.argmax(score/(n*(n+1)))] += 1
    return n


def run(seed=20261207, replicas=16384):
    rng = np.random.default_rng(seed)
    H = np.diag([.3, .8, 1.7, 3.0])
    M = np.array([[1.,.7,0.,0.],[.2,1.,.3,0.],[0.,.1,.8,.4],[.3,0.,0.,1.]])
    Q = M @ M.T
    P = np.linalg.qr(rng.normal(size=(4,2)))[0].T
    batch = 8
    rows = []
    for lr in [.2,.1,.05,.025]:
        V,C = exact(H,Q,lr,batch)
        A = np.eye(4)-lr*H
        residual = rel(A@V@A.T+lr**2*Q/batch,V)
        cont_residual = rel(H@C+C@H,lr*Q/batch)
        # Finite time from a common deterministic start, no stationary warm start.
        X = np.zeros((replicas,4)); T = np.zeros((4,4)); steps = round(4/lr)
        for _ in range(steps):
            X = X@A.T + lr*rng.normal(size=X.shape)@M.T/np.sqrt(batch)
            T = A@T@A.T+lr**2*Q/batch
        rows.append(dict(lr=lr, steps=steps, discrete_residual=residual,
                         continuous_residual=cont_residual, asymptotic_error=rel(C,V),
                         empirical_error=rel(cov(X),T), projected_error=rel(cov(X@P.T),P@T@P.T)))
    w = np.array([.25,.35,.2,.15,.05]); s = np.array([.25,1.,9.,4.,36.]); N=80
    mu = rng.normal(size=(5,2)); mu0=w@mu
    # Projected Gaussian lane fixtures with trace covariance s.
    within = float(w@s); between = float(w@np.sum((mu-mu0)**2,axis=1))
    counts = {'equal': np.full(5,16), 'proportional': (N*w).astype(int), 'optimal': allocate(w,s,N)}
    lane = {'iid_theory': (within+between)/N, 'counts': {}}
    idx = rng.choice(5,size=(replicas,N),p=w)
    iid = (mu[idx]+rng.normal(size=(replicas,N,2))*np.sqrt(s[idx,None]/2)).mean(axis=1)
    lane['iid_empirical'] = float(np.trace(cov(iid)))
    for name,n in counts.items():
        theory = float(np.sum(w*w*s/n))
        estimate = mu0 + (rng.normal(size=(replicas,5,2))*np.sqrt(s/(2*n))[None,:,None]*w[None,:,None]).sum(axis=1)
        lane['counts'][name] = dict(n=n.tolist(), theory=theory, empirical=float(np.trace(cov(estimate))),
                                    bias_norm=float(np.linalg.norm(estimate.mean(axis=0)-mu0)))
    # Shared versus freshly sampled parameter noise in a stable nonnormal recurrence.
    J = np.array([[.8,.4],[0.,.7]])
    K = rng.normal(size=(2,4)); V,_ = exact(H,Q,.05,batch)
    L = np.linalg.cholesky(V); delta = rng.normal(size=(replicas,4))@L.T
    shared=np.zeros((replicas,2)); fresh=shared.copy(); S=np.zeros((2,4)); F=np.zeros((2,2)); loop=[]
    for visit in range(1,13):
        shared=shared@J.T+delta@K.T
        fresh=fresh@J.T+rng.normal(size=(replicas,4))@L.T@K.T
        S=J@S+K; F=J@F@J.T+K@V@K.T; T=S@V@S.T
        loop.append(dict(visit=visit, shared_trace=float(np.trace(T)), fresh_trace=float(np.trace(F)),
                         shared_error=rel(cov(shared),T), fresh_error=rel(cov(fresh),F),
                         wrong_model_error=rel(F,T)))
    gates = dict(noncommuting=bool(np.linalg.norm(H@Q-Q@H)>.1),
                 exact=all(max(r['discrete_residual'],r['continuous_residual'])<1e-12 for r in rows),
                 small_step=all(a['asymptotic_error']>b['asymptotic_error'] for a,b in zip(rows,rows[1:])),
                 empirical=all(max(r['empirical_error'],r['projected_error'])<.06 for r in rows),
                 lane=all(abs(v['empirical']/v['theory']-1)<.06 and v['bias_norm']<.02 for v in lane['counts'].values()) and abs(lane['iid_empirical']/lane['iid_theory']-1)<.06,
                 allocation=lane['counts']['optimal']['theory']<min(lane['counts']['equal']['theory'],lane['counts']['proportional']['theory']),
                 recurrence=all(max(r['shared_error'],r['fresh_error'])<.06 for r in loop),
                 shared_negative_control=loop[-1]['wrong_model_error']>.2)
    return dict(seed=seed, replicas=replicas, evidence='SYNTHETIC_ONLY', gates=gates, sgd=rows, lanes=lane, recurrence=loop)


if __name__=='__main__':
    result=run()
    print(json.dumps(result,indent=2,allow_nan=False))
    raise SystemExit(0 if all(result['gates'].values()) else 1)
