"""PDG-01: paired state alignment and surrogate dynamics, CPU/NumPy only."""
import argparse
import json
from pathlib import Path
import numpy as np


def mse(a, b):
    return float(np.mean(np.sum((a-b)**2, axis=1)))


def frame(x, whiten):
    m = x.mean(0)
    d = x.shape[1]
    if not whiten:
        return m, np.eye(d), np.eye(d)
    s, v = np.linalg.eigh((x-m).T @ (x-m)/len(x))
    if s[0] <= 1e-8*s[-1] or s[-1] <= 0:
        raise ValueError('whitening requires full numerical rank')
    return m, (v/s**0.5) @ v.T, (v*s**0.5) @ v.T


def fit(x, y, kind):
    if kind == 'orthogonal':
        if x.shape[1] != y.shape[1]:
            raise ValueError('orthogonal requires equal dimensions')
        u, _, vt = np.linalg.svd(x.T @ y, full_matrices=False)
        return u @ vt
    if kind == 'ridge':
        return np.linalg.solve(x.T @ x + len(x)*1e-3*np.eye(x.shape[1]), x.T @ y)
    a = np.linalg.lstsq(x, y, rcond=1e-10)[0]
    if kind == 'rank_half':
        _, _, vt = np.linalg.svd(x @ a, full_matrices=False)
        v = vt[:max(1, min(x.shape[1], y.shape[1])//2)].T
        a = a @ v @ v.T
    return a


def predict_dynamics(x, x1, q):
    # Independent affine transition fit; q is a query in native coordinates.
    a = np.linalg.lstsq(np.c_[x, np.ones(len(x))], x1, rcond=1e-10)[0]
    return np.c_[q, np.ones(len(q))] @ a


def assess(x, y, x1, y1, root, split, whiten=False):
    x, y, x1, y1 = [np.asarray(a, dtype=np.float64) for a in (x,y,x1,y1)]
    root, split = np.asarray(root), np.asarray(split)
    n = len(root)
    if root.ndim != 1 or split.shape != (n,) or len(set(root.tolist())) != n:
        raise ValueError('one row per independent root required')
    if set(split.tolist()) != {'train','dev','test'}:
        raise ValueError('split must contain train, dev, test')
    if any(a.ndim != 2 or len(a) != n or not np.isfinite(a).all() for a in (x,y,x1,y1)) or x.shape != x1.shape or y.shape != y1.shape:
        raise ValueError('invalid state arrays')
    tr, te = split == 'train', split == 'test'
    mx, wx, _ = frame(x[tr], whiten)
    my, wy, iy = frame(y[tr], whiten)
    xx, yy = (x-mx)@wx, (y-my)@wy
    den = mse(y[te], np.broadcast_to(my, y[te].shape))
    dyn_den = mse(y1[te], np.broadcast_to(y1[tr].mean(0), y1[te].shape))
    if min(den,dyn_den) <= 1e-15:
        raise ValueError('degenerate target energy')
    report = {'n_train':int(tr.sum()), 'n_dev':int((split=='dev').sum()), 'n_test':int(te.sum()), 'whiten':whiten, 'maps':{}}
    gx = predict_dynamics(x[tr], x1[tr], x[te])
    gy = predict_dynamics(y[tr], y1[tr], y[te])
    report['source_dynamics_nmse'] = mse(gx,x1[te])/max(mse(x1[te],np.broadcast_to(x1[tr].mean(0),x1[te].shape)),1e-15)
    report['target_dynamics_nmse'] = mse(gy,y1[te])/dyn_den
    kinds = ['ols','ridge','rank_half','shuffled_ols']
    if x.shape[1] == y.shape[1]:
        kinds.insert(0,'orthogonal')
    for kind in kinds:
        target = yy[tr] if kind != 'shuffled_ols' else yy[tr][np.random.default_rng(42).permutation(tr.sum())]
        a = fit(xx[tr],target,kind)
        native = wx @ a @ iy
        transport = lambda z: (z-mx) @ native + my
        ay, ay1 = transport(x[te]), transport(x1[te])
        g_ay = predict_dynamics(y[tr],y1[tr],ay)
        report['maps'][kind] = {
            'static_nmse':mse(ay,y[te])/den,
            'paired_successor_nmse':mse(ay1,y1[te])/dyn_den,
            'surrogate_commutation_nmse':mse(ay1,g_ay)/dyn_den,
            'singular_values':np.linalg.svd(native,compute_uv=False).tolist(),
            'rank':int(np.linalg.matrix_rank(native)),
        }
    return report


def fixture(kind, seed=17):
    rng = np.random.default_rng(seed)
    n, d = 896, 4
    x = rng.normal(size=(n,d)); private = rng.normal(size=(n,2))
    q, _ = np.linalg.qr(rng.normal(size=(d,d)))
    f = np.diag([.8,.6,.4,.2]); x1 = x @ f
    if kind == 'rotation':
        y, y1 = x@q, x1@q
    elif kind == 'anisotropy':
        a = q @ np.diag([2.,1.,.5,.2]); y,y1 = x@a,x1@a
    elif kind == 'asymmetry':
        y = np.c_[x[:,:2],private]; y1 = np.c_[x1[:,:2],private*.7]
    elif kind == 'dynamic_mismatch':
        y = x@q; y1 = x @ (-f) @ q
    elif kind == 'nonlinear':
        def warp(z):
            w=z.copy(); w[:,1] += .8*z[:,0]**2; return w@q
        y,y1=warp(x),warp(x1)
    else:
        raise ValueError(kind)
    split=np.array(['train']*512+['dev']*128+['test']*256)
    return x,y,x1,y1,np.arange(n),split


def self_test():
    r = {k:assess(*fixture(k)) for k in ('rotation','anisotropy','asymmetry','dynamic_mismatch','nonlinear')}
    w = assess(*fixture('anisotropy'),whiten=True)
    assert r['rotation']['maps']['orthogonal']['static_nmse'] < 1e-20
    assert r['rotation']['maps']['ols']['surrogate_commutation_nmse'] < 1e-20
    assert r['anisotropy']['maps']['ols']['static_nmse'] < 1e-20
    assert r['anisotropy']['maps']['orthogonal']['static_nmse'] > .1
    assert w['maps']['orthogonal']['static_nmse'] < 1e-20
    assert .35 < r['asymmetry']['maps']['ols']['static_nmse'] < .65
    assert r['asymmetry']['maps']['ols']['rank'] == 4  # finite sample nuisance fit
    assert r['dynamic_mismatch']['maps']['ols']['static_nmse'] < 1e-20
    assert r['dynamic_mismatch']['maps']['ols']['surrogate_commutation_nmse'] > 3.9
    assert r['dynamic_mismatch']['target_dynamics_nmse'] < 1e-20
    assert r['nonlinear']['maps']['ols']['static_nmse'] > .1
    assert r['rotation']['maps']['shuffled_ols']['static_nmse'] > .8
    bad=list(fixture('rotation')); bad[4]=np.zeros(len(bad[4]),dtype=int)
    try:
        assess(*bad)
    except ValueError:
        pass
    else:
        raise AssertionError('duplicate roots accepted')
    return {'evidence':'synthetic engineering only','assertions_passed':13,'fixtures':r,'whitened_anisotropy':w}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path); p.add_argument('--whiten',action='store_true'); p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    if args.input:
        with np.load(args.input,allow_pickle=False) as f:
            result=assess(*(f[k] for k in ('x','y','x1','y1','root','split')),whiten=args.whiten)
        result={'evidence':'paired observational alignment; surrogate dynamics only','report':result}
    else:
        result=self_test()
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
