"""HC-BPD-03C: operational continuous transport diagnostics, CPU only.
Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python continuous_transport.py.
All parameters and split seeds are engineering choices, fixed before execution.
"""
import argparse
import json
import math
import numpy as np

D = 12
BUDGETS = (1, 4, 8, 12, 24, 36)
NAMES = ('isotropic_log_contraction', 'log_stretch_dispersion', 'polar_rotation',
         'even_response', 'head_rotation')
SCALES = np.array([.60, .24, 1.40, .70, 1.40])
SPLITS = {'cal': 190031000, 'test': 190032000, 'combo': 190033000,
          'order': 190034000, 'extra_even': 190035000, 'odd_cubic': 190036000,
          'noise': 190037000}
DOSE = .05


def unit(x):
    return x / max(np.linalg.norm(x), 1e-15)


def dirs(rng, n):
    return np.array([unit(x) for x in rng.normal(size=(n, D))])


def angle(u, v):
    return np.arccos(np.clip(unit(u) @ unit(v), -1, 1))


def linear_components(j):
    u, s, vt = np.linalg.svd(j)
    # Singular values near zero are an invalid regime for log stretch.
    if min(s) < 1e-6:
        raise ValueError('near-singular estimate')
    logs = np.log(s)
    q = u @ vt
    # chordal rotation size, equals 2 abs(sin(theta/2)) for a single plane
    return np.array([-logs.mean(), logs.std(), np.linalg.norm(q-np.eye(D))/math.sqrt(2)])


def make_world(seed, family):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(D,D)))
    u,v,w,z = q[:, :4].T
    # Training/calibration and ordinary test omit simultaneous high strengths.
    while True:
        c,a,t,b,p = rng.uniform(0, [ .6,.8,1.4,.7,1.4])
        high = sum(x > .67*y for x,y in zip((c,a,t,b,p),(.6,.8,1.4,.7,1.4)))
        if (family == 'combo' and high >= 4) or (family != 'combo' and high <= 3):
            break
    stretch = np.exp(-c - a*(np.r_[1., np.zeros(D-1)]-1/D))
    s = q @ np.diag(stretch) @ q.T
    r = np.eye(D) + (math.cos(t)-1)*(np.outer(u,u)+np.outer(v,v)) + math.sin(t)*(np.outer(v,u)-np.outer(u,v))
    j = s @ r if family == 'order' else r @ s
    h0 = unit(rng.normal(size=D)); hv = unit(w-h0*(h0@w))
    h1 = math.cos(p)*h0+math.sin(p)*hv
    # Even response (central asymmetry), and two intentionally misspecified families.
    def f(x):
        y = j @ x - b*abs(u@x)*u
        if family == 'extra_even':
            y -= .65*abs(z@x)*z
        if family == 'odd_cubic':
            y += .9*(np.linalg.norm(x)/DOSE)**2*(w@x)*w
        return y
    # For odd cubic, the target J is the derivative at zero, not a finite-dose secant.
    # For extra-even, report operational isotropic RMS even response strength.
    even = math.hypot(b,.65) if family == 'extra_even' else b
    truth = np.r_[linear_components(j), even, angle(h0,h1)]
    sigma = rng.uniform(.012,.065) if family != 'noise' else rng.uniform(.11,.20)
    noise_axis = unit(rng.normal(size=D))
    def observe(x):
        return f(x)+sigma*np.linalg.norm(x)*(rng.normal(size=D)/math.sqrt(D)+.5*rng.normal()*noise_axis)
    frame, _ = np.linalg.qr(rng.normal(size=(D,D)))
    probes = np.vstack((frame.T, dirs(rng, max(BUDGETS)-D)))
    plus = np.array([observe(DOSE*x)/DOSE for x in probes])
    minus = np.array([observe(-DOSE*x)/DOSE for x in probes])
    # Head sensitivity observations are separate from state observations.
    heads = np.stack([probes@h0+rng.normal(0,sigma,len(probes)),
                      probes@h1+rng.normal(0,sigma,len(probes))],axis=1)
    validation = dirs(rng, 16)
    val_x = np.concatenate([d*validation for d in (.01,.05,.10)])
    val_y = np.array([observe(x) for x in val_x])
    # Multi-horizon test: deterministic true trajectories from fresh small edits.
    initial = .01*dirs(rng,8)
    trajectory = []
    state = initial.copy()
    for h in range(1,5):
        state = np.array([f(x) for x in state])
        if h in (1,2,4): trajectory.append(state.copy())
    return truth, probes, plus, minus, heads, val_x, val_y, initial, trajectory


def estimate(data, budget):
    truth, probes, plus, minus, heads, val_x, val_y, initial, trajectory = data
    x, y, e = probes[:budget], (plus[:budget]-minus[:budget])/2, (plus[:budget]+minus[:budget])/2
    if np.linalg.matrix_rank(x) < D:
        return None  # full-space components are not identified from rank-deficient probes
    j = np.linalg.lstsq(x,y,rcond=None)[0].T
    _,even_sv,vt = np.linalg.svd(e,full_matrices=False)
    axis = vt[0]
    if np.mean(e@axis)>0: axis=-axis
    amplitudes = np.abs(x@axis)
    b = max(0., -float(amplitudes@(e@axis))/max(float(amplitudes@amplitudes),1e-12))
    head = np.linalg.lstsq(x,heads[:budget],rcond=None)[0]
    even_energy = math.sqrt(D * np.mean(np.sum(e**2, axis=1)))
    try: prediction = np.r_[linear_components(j), even_energy, angle(head[:,0],head[:,1])]
    except ValueError: return None
    def predict(z): return z@j.T-b*np.abs(z@axis)[:,None]*axis
    # Independent validation at three doses, relative to original write norms.
    den = np.linalg.norm(val_x,axis=1)
    residual = float(np.sqrt(np.mean((np.linalg.norm(predict(val_x)-val_y,axis=1)/den)**2)))
    linear_residual = float(np.sqrt(np.mean((np.linalg.norm(val_x@j.T-val_y,axis=1)/den)**2)))
    state = initial.copy(); lin = initial.copy(); horizon = []; lin_horizon = []
    for h in range(1,5):
        state = predict(state); lin = lin@j.T
        if h in (1,2,4):
            true = trajectory[(1,2,4).index(h)]
            horizon.append(float(np.sqrt(np.mean(np.sum((state-true)**2,axis=1)))/.01))
            lin_horizon.append(float(np.sqrt(np.mean(np.sum((lin-true)**2,axis=1)))/.01))
    novelty = max(residual, float(even_sv[1])*math.sqrt(D/budget))
    return dict(truth=truth,pred=prediction,residual=residual,novelty=novelty,
                rank1_even_error=abs(b-truth[3]),linear_residual=linear_residual,
                horizon=horizon,linear_horizon=lin_horizon)


def quantile(values, coverage=.90):
    values=sorted(values)
    rank=math.ceil((len(values)+1)*coverage)
    return values[rank-1] if rank<=len(values) else math.inf


def evaluate(rows, threshold, width):
    valid=[r for r in rows if r is not None]
    accepted=[r for r in valid if r['novelty']<=threshold]
    out=dict(n=len(rows),identified=len(valid),accepted=len(accepted),rejected=len(rows)-len(accepted))
    if not valid: return out
    def metrics(rs):
        if not rs: return None
        error=np.array([np.abs(r['pred']-r['truth']) for r in rs])
        return dict(mae=dict(zip(NAMES,error.mean(axis=0).tolist())),
                    joint_covered=int(np.sum(np.all(error<=width,axis=1))),
                    horizon_rmse=np.mean([r['horizon'] for r in rs],axis=0).tolist(),
                    linear_horizon_rmse=np.mean([r['linear_horizon'] for r in rs],axis=0).tolist(),
                    residual=float(np.mean([r['residual'] for r in rs])),
                    rank1_even_mae=float(np.mean([r['rank1_even_error'] for r in rs])),
                    linear_residual=float(np.mean([r['linear_residual'] for r in rs])))
    out['all']=metrics(valid);out['accepted_metrics']=metrics(accepted)
    return out


def campaign(n=192):
    if not 20<=n<=999: raise ValueError('n must be 20..999')
    results={b:{k:[] for k in SPLITS} for b in BUDGETS}
    for name, seed in SPLITS.items():
        for i in range(n):
            data=make_world(seed+500000+i,name)
            for b in BUDGETS: results[b][name].append(estimate(data,b))
    out={}
    for b,panels in results.items():
        cal=[r for r in panels['cal'] if r is not None]
        if not cal:
            out[str(b)]={'status':'rank_deficient','panels':{k:evaluate(v,0,0) for k,v in panels.items() if k!='cal'}}
            continue
        gate=quantile([r['novelty'] for r in cal],.95)
        # Simultaneous intervals calibrated on all identified calibration worlds.
        # Marginal joint coverage is not a guarantee conditional on novelty acceptance.
        width=quantile([max(np.abs(r['pred']-r['truth'])/SCALES) for r in cal]) * SCALES
        out[str(b)]={'status':'identified','calibration_n':len(cal),'gate':gate,
                     'interval_half_width':dict(zip(NAMES,width.tolist())),
                     'panels':{k:evaluate(v,gate,width) for k,v in panels.items() if k!='cal'}}
    return dict(n_per_panel=n,worlds=n*len(SPLITS),budgets=list(BUDGETS),horizons=[1,2,4],results=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--roots',type=int,default=192)
    args=p.parse_args();print(json.dumps(campaign(args.roots),indent=2,sort_keys=True,allow_nan=False))
