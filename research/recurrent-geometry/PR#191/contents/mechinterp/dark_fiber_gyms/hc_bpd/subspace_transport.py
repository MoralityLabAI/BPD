"""HC-BPD-03D: restricted transport, rank selection and closure counterexamples."""
import argparse
import json
import math
import numpy as np

K, D, REF = 6, 32, .05
BUDGETS = (12, 24, 48)
PANELS = ('cal', 'test', 'three_axis', 'leak', 'feedback', 'cubic')
SEEDS = {p: 190040000 + 10000*i for i,p in enumerate(PANELS)}
RANKS = (0, 1, 2, 3)
RISK = .15


def dirs(rng, n):
    x = rng.normal(size=(n,K))
    return x/np.linalg.norm(x,axis=1,keepdims=True)


def quad(x):
    i,j = np.triu_indices(K)
    return x[:,i]*x[:,j]*np.where(i==j,1.,math.sqrt(2))


def make(seed, panel):
    rng = np.random.default_rng(seed)
    q,_ = np.linalg.qr(rng.normal(size=(K,K)))
    a = q@np.diag(rng.uniform(.48,.88,K))@q.T
    a += .08*(np.outer(q[:,1],q[:,0])-np.outer(q[:,0],q[:,1]))
    h = D-K
    l = rng.normal(size=(h,K)); l *= rng.uniform(.005,.05)/np.linalg.norm(l,2)
    b = rng.normal(size=(K,h)); b *= rng.uniform(.02,.10)/np.linalg.norm(b,2)
    c = np.eye(h)*rng.uniform(.2,.75)
    if panel=='leak': l *= 7
    if panel=='feedback':
        # Low one-step leakage but hidden growth and feedback.
        c = np.eye(h)*rng.uniform(1.6,3.0)
        b *= 12
    rank = 3 if panel=='three_axis' else int(rng.integers(1,3))
    v,_ = np.linalg.qr(rng.normal(size=(K,K)))
    strength = rng.uniform(.15,.65,rank)
    def f(z):
        x,y = z[:,:K],z[:,K:]
        nonlinear = ((x@q[:,:rank])**2*strength)@v[:,:rank].T/REF
        if panel=='cubic': nonlinear += .45*(x@q[:,3:4])**3@v[:,3:4].T/REF**2
        return np.c_[x@a.T+y@b.T+nonlinear, x@l.T+y@c.T]
    def lift(x): return np.c_[x,np.zeros((len(x),h))]
    sigma = rng.uniform(.005,.025)
    def observe(x):
        out=f(lift(x)); return out+rng.normal(size=out.shape)*sigma*np.linalg.norm(x,axis=1,keepdims=True)/math.sqrt(D)
    frame,_=np.linalg.qr(rng.normal(size=(K,K)))
    x=np.vstack((frame.T,dirs(rng,max(BUDGETS)-K)))
    plus,minus=observe(REF*x)/REF,observe(-REF*x)/REF
    def sample(n):
        return np.concatenate([d*dirs(rng,n) for d in (.01,.05,.10)])
    tune=sample(8); gate=sample(8); final=sample(8)
    # Separate noisy selection and validation directions; two-step gate and final
    # trajectories are exact simulator observations (not available for free on LMs).
    return dict(rank=rank, x=x, plus=plus, minus=minus, tune=tune,
                tune_y=observe(tune), gate=gate, gate_y=observe(gate),
                gate_two=f(f(lift(gate))), final=final, f=f, lift=lift)


def rms(y,truth,x):
    return float(np.sqrt(np.mean(np.sum((y-truth)**2,axis=1)/np.sum(x*x,axis=1))))


def estimate(w,budget):
    x=w['x'][:budget]; p=w['plus'][:budget]; m=w['minus'][:budget]
    j=np.linalg.lstsq(x,(p-m)/2,rcond=None)[0].T
    z=quad(x); e=(p+m)/2
    # Ridge penalizes underidentified quadratic fits; output rank truncation is
    # a prediction prior, not identification of the actual input/output axes.
    coef=np.linalg.solve(z.T@z+.015*np.eye(z.shape[1]),z.T@e)
    u,s,vt=np.linalg.svd(coef,full_matrices=False)
    models={r:(u[:,:r]*s[:r])@vt[:r] for r in RANKS}
    def pred(x,r): return x@j.T+quad(x)@models[r]/REF
    tune={r:rms(pred(w['tune'],r),w['tune_y'],w['tune']) for r in RANKS}
    best=min(tune.values()); chosen=min(r for r in RANKS if tune[r]<=best+.007)
    xg=w['gate']; yg=w['gate_y']; g=pred(xg,chosen)
    residual=rms(g,yg,xg)
    leakage=float(np.sqrt(np.mean(np.sum(yg[:,K:]**2,axis=1)/np.sum(xg*xg,axis=1))))
    two=rms(pred(g[:,:K],chosen),w['gate_two'],xg)
    # Restricted rollout discards the hidden component before every next step.
    # Predict full ambient output of each restricted step; never claim full J.
    initial=w['final']; true=w['lift'](initial)
    states={r:initial.copy() for r in RANKS}; errors={r:[] for r in RANKS}
    for t in range(1,5):
        true=w['f'](true)
        for r in RANKS:
            y=pred(states[r],r); states[r]=y[:,:K]
            if t in (1,2,4): errors[r].append(rms(y,true,initial))
    return dict(rank=w['rank'],chosen=chosen,one=residual,leak=leakage,two=two,
                errors=errors,adaptive=errors[chosen],quad_rank=int(np.linalg.matrix_rank(z)))


def quantile(x,p):
    x=sorted(x); k=math.ceil((len(x)+1)*p)
    return x[k-1] if k<=len(x) else math.inf


def evaluate(rows,limits,closure):
    def accept(r):
        return r['one']<=limits[0] and r['leak']<=limits[1] and (not closure or r['two']<=limits[2])
    good=[r for r in rows if accept(r)]; unsafe=[r for r in rows if r['adaptive'][-1]>RISK]
    bad=[r for r in good if r['adaptive'][-1]>RISK]
    return dict(n=len(rows),accepted=len(good),unsafe=len(unsafe),unsafe_accepted=len(bad),
                mean_h4_accepted=float(np.mean([r['adaptive'][-1] for r in good])) if good else None)


def witness():
    # P=span(e1), F_A and F_B agree on every x in P but differ on its complement.
    a=np.array([[.8,0],[.1,0]]); b=np.array([[.8,2],[.1,2]])
    x=np.array([1.,0.]); ya=a@x; yb=b@x
    assert np.array_equal(ya,yb) and not np.allclose(a@ya,b@yb)
    return dict(one=ya.tolist(),two_a=(a@ya).tolist(),two_b=(b@yb).tolist(),
                four_a=(np.linalg.matrix_power(a,4)@x).tolist(),four_b=(np.linalg.matrix_power(b,4)@x).tolist())


def campaign(n=128):
    if not 40<=n<=999: raise ValueError('n must be 40..999')
    results={b:{p:[] for p in PANELS} for b in BUDGETS}
    for panel in PANELS:
        for i in range(n):
            w=make(SEEDS[panel]+i,panel)
            for b in BUDGETS: results[b][panel].append(estimate(w,b))
    out={}
    for b,panels in results.items():
        # Bonferroni-style separate marginal upper gates, not a joint 95% gate.
        limits=[quantile([r[k] for r in panels['cal']],.975) for k in ('one','leak','two')]
        out[str(b)]={'limits':limits,'panels':{}}
        for p,rows in panels.items():
            if p=='cal': continue
            out[str(b)]['panels'][p]=dict(
                one_step_gate=evaluate(rows,limits,False),closure_gate=evaluate(rows,limits,True),
                h_errors={str(r):np.mean([x['errors'][r] for x in rows],axis=0).tolist() for r in RANKS},
                adaptive=np.mean([r['adaptive'] for r in rows],axis=0).tolist(),
                chosen={str(r):sum(x['chosen']==r for x in rows) for r in RANKS},
                quad_rank_range=[min(x['quad_rank'] for x in rows),max(x['quad_rank'] for x in rows)],
                rank2_truth=sum(x['rank']==2 for x in rows))
    return dict(n=n,worlds=n*len(PANELS),ambient=D,subspace=K,budgets=list(BUDGETS),risk=RISK,witness=witness(),results=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--roots',type=int,default=128)
    args=p.parse_args(); print(json.dumps(campaign(args.roots),indent=2,sort_keys=True,allow_nan=False))
