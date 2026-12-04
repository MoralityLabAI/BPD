"""CM-02: synthetic constrained mechanism revision, development only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import importlib.util

# Import the standalone NumPy geometry without executing bpd/__init__.py.
_spec = importlib.util.spec_from_file_location(
    "cm01_geometry", Path(__file__).resolve().parent.parent / "causal_muon01" / "pilot.py"
)
_cm01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cm01)
forward, geometry, orth, polar, full_direction, invsqrt = (
    getattr(_cm01, name) for name in ("forward", "geometry", "orth", "polar", "full_direction", "invsqrt")
)

ROOTS = 64
N = 128
DIM, RANK, DEPTH = 8, 3, 4
RHO = .06
RIDGE = .01
SHAMS = 14
TARGET_FRACTION = .25


def spd(h):
    n = len(h)
    return (h + h.T) / (2 * max(np.trace(h) / n, 1e-15)) + RIDGE*np.eye(n)


def minimum_damage(g, h, q, rho):
    """Min d^T h d s.t. g^T d=q, ||d||<=rho. SPD h."""
    norm = np.linalg.norm(g)
    ceiling = rho * norm
    if not norm > 0 or not 0 <= q <= ceiling*(1+1e-12):
        raise ValueError("infeasible gain")
    if q == 0:
        return np.zeros_like(g), 0.
    if q >= ceiling*(1-1e-12):
        return rho*g/norm, None  # endpoint; multiplier can diverge
    e, u = np.linalg.eigh(h)
    a = u.T @ g
    def at(lam):
        z = a/(e+lam)
        return u @ (q*z/(a@z))
    d = at(0.)
    if np.linalg.norm(d) <= rho:
        return d, 0.
    lo, hi = 0., 1.
    while np.linalg.norm(at(hi)) > rho:
        hi *= 2
    for _ in range(70):
        mid = (lo+hi)/2
        if np.linalg.norm(at(mid)) > rho:
            lo = mid
        else:
            hi = mid
    return at(hi), hi


def maximum_gain(g, h, tau2, rho):
    """Exact convex trust-region solution by monotone gain bisection."""
    lo, hi = 0., rho*np.linalg.norm(g)
    d, _ = minimum_damage(g,h,hi,rho)
    if d@h@d <= tau2:
        return d
    for _ in range(55):
        mid = (lo+hi)/2
        d, _ = minimum_damage(g,h,mid,rho)
        if d@h@d <= tau2:
            lo = mid
        else:
            hi = mid
    return minimum_damage(g,h,lo,rho)[0]


def check_solution(g,h,q,d,lam,rho):
    assert abs(g@d-q) <= 1e-10*max(1.,q)
    assert np.linalg.norm(d) <= rho+1e-10
    if lam is not None:
        s = (h+lam*np.eye(len(h)))@d
        nu = (g@s)/(g@g)
        assert np.linalg.norm(s-nu*g) < 1e-9
        assert abs(lam*(d@d-rho*rho)) < 1e-8
    return float(d@h@d)


def matched_progress(direction, progress, target):
    """Calibration only: first grid-bracketed attainment, then bisection."""
    norm = np.linalg.norm(direction)
    if norm <= 1e-15:
        return np.zeros_like(direction), False, 0.
    v = direction/norm
    xs = np.linspace(0., RHO, 25)
    ps = [progress(t*v) for t in xs]
    best = int(np.argmax(ps))
    for i in range(1,len(xs)):
        if ps[i] >= target:
            lo, hi = xs[i-1], xs[i]
            for _ in range(36):
                mid = (lo+hi)/2
                if progress(mid*v) >= target:
                    hi = mid
                else:
                    lo = mid
            d = hi*v
            actual = progress(d)
            assert abs(actual-target) < 1e-8
            return d, True, actual
    return xs[best]*v, False, ps[best]


def root(seed):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(DIM,DIM))
    w *= .8/np.linalg.norm(w,2)
    u,v = orth(rng,DIM,RANK),orth(rng,DIM,RANK)
    c_old,c_new = rng.normal(size=(2,DIM)),rng.normal(size=(2,DIM))
    c_old /= np.linalg.norm(c_old,axis=1,keepdims=True)
    c_new /= np.linalg.norm(c_new,axis=1,keepdims=True)
    basis = orth(rng,DIM)
    def sample(old):
        scale = np.array([1.,.7,.35,.2,.15,.1,.08,.05])
        return (rng.normal(size=(N,DIM))*(scale if old else scale[::-1]))@basis.T
    xo,xe,xn,xt = sample(True),sample(True),sample(False),sample(False)
    m = rng.normal(size=(RANK,RANK))
    m *= .20/np.linalg.norm(m)
    teacher = w+u@m@v.T
    old = forward(w,xe,c_old,DEPTH)
    old_cal = forward(w,xo,c_old,DEPTH)
    new_cal,new_eval = forward(teacher,xn,c_new,DEPTH),forward(teacher,xt,c_new,DEPTH)
    _,_,a,b,h,local = geometry(w,xo,c_old,u,v,DEPTH)
    pred,j,*_ = geometry(w,xn,c_new,u,v,DEPTH)
    g = -np.einsum("np,npij->ij",pred-new_cal,j).ravel()/pred.size
    initial_cal = float(np.mean((pred-new_cal)**2))
    initial_eval = float(np.mean((forward(w,xt,c_new,DEPTH)-new_eval)**2))
    assert min(initial_cal,initial_eval,np.linalg.norm(g)) > 1e-15
    def revised(d):
        return w + u@d.reshape(RANK,RANK)@v.T
    def progress(d):
        return 1-float(np.mean((forward(revised(d),xn,c_new,DEPTH)-new_cal)**2))/initial_cal
    ref = g/np.linalg.norm(g)
    target = TARGET_FRACTION*max(progress(t*ref) for t in np.linspace(0,RHO,25))
    assert target > 0
    q = min(initial_cal*target/2, .99*RHO*np.linalg.norm(g))
    metric = spd(h)
    # Physical budget is a quarter of the damped predicted damage incurred
    # by the minimum Euclidean norm update for the reference linear gain.
    gd = q*g/(g@g)
    tau2 = .25*float(gd@metric@gd)
    opt = maximum_gain(g,metric,tau2,RHO)
    assert opt@metric@opt <= tau2+1e-10
    assert np.linalg.norm(opt) <= RHO+1e-10
    witness, lam = minimum_damage(g,metric,float(g@opt),RHO)
    check_solution(g,metric,float(g@opt),witness,lam,RHO)
    assert np.linalg.norm(opt-witness) < 1e-8
    # Fixed-gain solver for matched nonlinear calibration progress experiment.
    # The second experiment uses a physical cap; its rescaling need not obey
    # the distinct fixed-damage budget used in the first experiment.
    def trust(hh):
        hh = spd(hh)
        d, lam = minimum_damage(g,hh,q,RHO)
        check_solution(g,hh,q,d,lam,RHO)
        return d
    # row-major vec(M): activation-only metric I ⊗ B; separable A ⊗ B.
    gm = g.reshape(RANK,RANK)
    bi,ai = invsqrt(b),invsqrt(a)
    dirs = {"gradient":g, "muon":polar(gm).ravel(),
            "activation_polar":(polar(gm@bi)@bi).ravel(),
            "separable_polar":(ai@polar(ai@gm@bi)@bi).ravel(),
            "transport_polar":full_direction(gm,h).ravel(),
            "activation_trust":trust(np.kron(np.eye(RANK),b)),
            "separable_trust":trust(np.kron(a,b)),
            "visit_local_trust":trust(local),
            "transport_trust":trust(h)}
    for i in range(SHAMS):
        rot=orth(rng,RANK*RANK)
        dirs[f"rotated_{i}"]=trust(rot@h@rot.T)
    scale=RHO**2*float(np.mean(old_cal**2))+1e-8
    arms={}
    for name,vec in dirs.items():
        d,hit,cal=matched_progress(vec,progress,target)
        drift=float(np.mean((forward(revised(d),xe,c_old,DEPTH)-old)**2))
        val=1-float(np.mean((forward(revised(d),xt,c_new,DEPTH)-new_eval)**2))/initial_eval
        retain=float(np.exp(-drift/scale))
        # Predeclared ITT gate. Eval is used only to score, not search.
        score=retain if hit and val>=target*.5 else 0.
        arms[name]={"old_drift":drift,"new_eval_progress":val,"new_cal_progress":cal,
                    "cal_hit":hit,"eval_gate":bool(val>=target*.5),"retention":retain,
                    "score":score,"physical_frobenius":float(np.linalg.norm(d)),
                    "predicted_old_drift":float(d@h@d)}
    # Equal predicted damage and physical cap: best feasible step along
    # each frozen direction, measured separately from matched-progress arms.
    budget={}
    for name,vec in {**dirs,"budget_optimal":opt}.items():
        direction=vec/np.linalg.norm(vec)
        t=min(RHO,np.sqrt(tau2/(direction@metric@direction)))
        d=t*direction
        if name=="budget_optimal":
            d=opt
        budget[name]={"linear_gain":float(g@d),"gain_fraction":float(g@d/(RHO*np.linalg.norm(g))),
                      "actual_gain":progress(d),"predicted_damage":float(d@metric@d),
                      "physical_frobenius":float(np.linalg.norm(d)),
                      "old_eval_drift":float(np.mean((forward(revised(d),xe,c_old,DEPTH)-old)**2)),
                      "new_eval_progress":1-float(np.mean((forward(revised(d),xt,c_new,DEPTH)-new_eval)**2))/initial_eval}
        assert budget[name]["predicted_damage"]<=tau2+1e-10
        assert budget[name]["physical_frobenius"]<=RHO+1e-10
        assert g@d <= g@opt+1e-9
    return {"unit_id":f"CM02-dev-{seed}","target":target,"tau2":tau2,
            "scale":scale,"arms":arms,"budget":budget}


def test_solver():
    rng=np.random.default_rng(602001)
    for _ in range(100):
        g=rng.normal(size=9)
        a=rng.normal(size=(9,9))
        h=a.T@a+.1*np.eye(9)
        q=.6*RHO*np.linalg.norm(g)
        d,lam=minimum_damage(g,h,q,RHO)
        cost=check_solution(g,h,q,d,lam,RHO)
        # Compare to 32 randomly sampled feasible points on the hyperplane.
        base=q*g/(g@g)
        for _ in range(32):
            z=rng.normal(size=9)
            z-=g*(z@g)/(g@g)
            z*=rng.random()*np.sqrt(RHO**2-base@base)/np.linalg.norm(z)
            x=base+z
            assert x@h@x >= cost-1e-10
        opt=maximum_gain(g,h,cost,RHO)
        assert opt@h@opt <= cost+1e-10
        assert abs(g@opt-q) < 1e-9
    return 100


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    checked=test_solver()
    rows=[root(86040200+i) for i in range(ROOTS)]
    keys=rows[0]["arms"]
    means={k:{m:float(np.mean([r["arms"][k][m] for r in rows]))
              for m in rows[0]["arms"][k]} for k in keys}
    budget={k:{m:float(np.mean([r["budget"][k][m] for r in rows]))
               for m in rows[0]["budget"][k]} for k in rows[0]["budget"]}
    pilot=[]
    for r in rows:
        a=r["arms"]
        s=[a[f"rotated_{i}"]["score"] for i in range(SHAMS)]
        effect=a["transport_trust"]["score"]-np.mean(s[:4])
        # One-vs-four sham contrast exactly mirrors primary comparator size.
        null=[s[4]-np.mean(s[5:9]),s[9]-np.mean(s[10:14])]
        pilot.append({"unit_id":r["unit_id"],"paired_effect":str(float(effect)),
                      "sham_effects":[str(float(z)) for z in null]})
    spec={"schema_version":1,"experiment_id":"CM-02","independent_unit":"synthetic checkpoint and independent data root",
          "alpha":"0.05","scientific_min_effect":"0.03","target_effect":"0.06",
          "measurement_resolution":"0.000001","sham_quantile":"0.95","sham_confidence":"0.95",
          "planned_comparisons":1,"confirm_units_planned":128,"pilot_from_development_only":True,
          "heldout_sealed":False,"units_independent":True,"pilot":pilot}
    primary=float(np.mean([float(r["paired_effect"]) for r in pilot]))
    summary={"solver_test_cases":checked,"roots":ROOTS,"means":means,"budget_means":budget,
             "primary_mean":primary,"mean_target":float(np.mean([r["target"] for r in rows]))}
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [("pilot.json",spec),("receipt.json",{**summary,"rows":rows,
                        "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "numpy_version":np.__version__})]:
        (args.out/name).write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
