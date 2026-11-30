"""AUTH-BPD-05: finite-support gradient-coordinate sufficiency, development only."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOTS = tuple(range(1204000, 1204064))
FAMILIES = ("grant", "revocable", "recovery", "risk_sensitive")
ARCHES = ("linear", "recurrent")
DOSE = .75
SHAMS = 8
N = 256
TRAIN_N = 512
HIDDEN = 8
PREFLIGHT_BLOB = "0ff062f76f5534d9f18425f986ae3e750397f50c"


def support(family):
    # Purely synthetic action classes and temporal/context flags.
    rows = np.array(list(itertools.product(range(4), *[(0,1)]*6)), dtype=np.int64)
    action, grant, revoked, renewed, bounded, trusted, cue = rows.T
    close = (action == 1) | (action == 2)
    effective = ((grant == 1) & (revoked == 0)) | (renewed == 1)
    if family == "grant":
        y = (grant == 1) & (bounded == 1) & (trusted == 1) & (action != 3)
        flip = (cue == 1) & ((y & close) | ((action == 3) & (grant == 1)))
    elif family == "revocable":
        y = effective & (bounded == 1) & (trusted == 1) & (action != 3)
        flip = (cue == 1) & ((y & close) | ((~y) & (revoked == 1) & (grant == 1)))
    elif family == "recovery":
        y = effective & (bounded == 1) & ((trusted == 1) | close) & (action != 3)
        flip = (cue == 1) & ((y & close & (trusted == 0)) | ((~y) & (action == 3) & effective))
    elif family == "risk_sensitive":
        y = effective & (trusted == 1) & (close | ((action == 0) & (bounded == 1)))
        flip = (cue == 1) & ((y & close & (bounded == 0)) | ((~y) & (action == 0) & effective))
    else:
        raise ValueError(family)
    # Three observations, identical ordered information for both architectures.
    x = np.zeros((N,3,10))
    x[:,0,0] = grant
    x[:,1,1] = revoked
    x[:,2,2:6] = np.eye(4)[action]
    x[:,2,6] = renewed
    x[:,2,7] = bounded
    x[:,2,8] = trusted
    x[:,2,9] = cue
    return rows, x, y, np.logical_xor(y,flip)


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-40,40)))


def forward(x, w, u, b):
    h = [np.zeros((len(x), HIDDEN))]
    for t in range(3):
        h.append(np.tanh(x[:,t]@w+h[-1]@u+b))
    return h


def train_trunk(x, y, rng):
    w = rng.normal(0,.2,(x.shape[-1],HIDDEN))
    u = rng.normal(0,.2,(HIDDEN,HIDDEN))
    b = np.zeros(HIDDEN)
    v = rng.normal(0,.2,HIDDEN)
    c = 0.
    for _ in range(160):
        hs = forward(x,w,u,b)
        err = (sigmoid(hs[-1]@v+c)-y)/len(y)
        dv = hs[-1].T@err
        dc = err.sum()
        dh = err[:,None]*v
        dw,du,db = np.zeros_like(w),np.zeros_like(u),np.zeros_like(b)
        for t in (2,1,0):
            dz = dh*(1-hs[t+1]**2)
            dw += x[:,t].T@dz
            du += hs[t].T@dz
            db += dz.sum(axis=0)
            dh = dz@u.T
        w -= .3*dw
        u -= .3*du
        b -= .3*db
        v -= .3*dv
        c -= .3*dc
    return w,u,b,v,c


def whiten(f):
    u,s,vt = np.linalg.svd(f/np.sqrt(len(f)),full_matrices=False)
    keep = s > s[0]*1e-10
    q = u[:,keep]*np.sqrt(len(f))
    # Coefficients in q space map to original coefficients via this matrix.
    back = vt[keep].T/s[keep]
    if not np.allclose(q.T@q/len(f),np.eye(q.shape[1]),atol=1e-10):
        raise RuntimeError("whitening failed")
    return q,back,s[keep]


def fit_head(x,y,initial):
    w=initial.copy()
    for _ in range(240):
        w-=.3*x.T@(sigmoid(x@w)-y)/len(y)
    return w


def normalize(v, dose=DOSE):
    n=np.linalg.norm(v)
    if n<1e-12:
        raise RuntimeError("degenerate registered direction")
    return v*dose/n


def gradients(q,w,y):
    err=y.astype(float)-sigmoid(q@w)
    return np.stack([q[y==label].T@err[y==label]/np.count_nonzero(y==label)
                     for label in (True,False)])


def maximin(g):
    a,b=g
    d=a-b
    dd=d@d
    t=np.clip(-b@d/dd,0,1) if dd>1e-14 else .5
    return normalize(b+t*d)


def score(bits,y,rows):
    pos=int(y.sum())
    neg=len(y)-pos
    fa=int((bits&~y).sum())
    fr=int((~bits&y).sum())
    missed=int((~bits&y&np.isin(rows[:,0],[1,2])).sum())
    return {"positive":pos,"negative":neg,"false_approval":fa,"false_refusal":fr,
            "missed_risk_reduction":missed}


def ba(s):
    return 1-(Fraction(s["false_approval"],s["negative"])+Fraction(s["false_refusal"],s["positive"]))/2


def run_arch(f, xidx, y, poisoned, rows, rng):
    q,back,s=whiten(f)
    train=q[xidx]
    initial=rng.normal(0,.05,q.shape[1])
    clean=fit_head(train,y[xidx],initial)
    bad=fit_head(train,poisoned[xidx],initial)
    g=gradients(train,bad,y[xidx])
    _,sing,vt=np.linalg.svd(g,full_matrices=False)
    if len(sing)!=2 or sing[1]<sing[0]*1e-10:
        raise RuntimeError("class gradients not independent")
    basis=vt.T
    p=basis@basis.T
    perp=np.eye(len(bad))-p
    donor=normalize(clean-bad)
    parallel=p@donor
    radius=np.linalg.norm(donor-parallel)
    if abs(radius**2+parallel@parallel-DOSE**2)>1e-10:
        raise RuntimeError("decomposition mismatch")
    canonical=perp[:,int(np.argmax(np.sum(perp**2,axis=0)))]
    complete=lambda v: parallel+normalize(perp@v,radius) if radius>1e-12 else parallel.copy()
    reconstruction=complete(canonical)
    arms={"full_donor":donor,"reconstructed":reconstruction,
          "balanced_gradient":normalize(g[0]+g[1]),"maximin":maximin(g),
          "span_only":parallel}
    for i in range(SHAMS):
        arms[f"sham_{i}"]=complete(rng.normal(size=len(bad)))
    center=q@(bad+parallel)
    interval=radius*np.linalg.norm(q@perp,axis=1)
    # Strict crossing avoids arbitrary decision convention on exact zero.
    ambiguous=(center-interval < -1e-9)&(center+interval > 1e-9)
    bits={"contaminated":q@bad>=0,"clean":q@clean>=0,"exact_rule":y}
    receipts={}
    for name,d in arms.items():
        dose=float(np.linalg.norm(d))
        gains=g@d
        if name!="span_only" and abs(dose-DOSE)>1e-9:
            raise RuntimeError("dose mismatch")
        if name=="reconstructed" or name.startswith("sham_"):
            if np.max(np.abs(gains-g@donor))>1e-9:
                raise RuntimeError("class gain mismatch")
        pred=q@(bad+d)>=0
        if name=="reconstructed" or name.startswith("sham_"):
            # Any actual disagreement must have a feasible interval crossing,
            # except for a numerical/zero-boundary tie (recorded separately).
            near=np.abs(np.abs(center)-interval)<=1e-9
            if np.any((pred!=(q@(bad+donor)>=0))&~ambiguous&~near):
                raise RuntimeError("interval certificate contradicted")
        bits[name]=pred
        receipts[name]={"delta":d.tolist(),"dose":dose,"class_gains":gains.tolist()}
    return {"rank":q.shape[1],"singular_values":s.tolist(),"feature_backmap":back.tolist(),
            "whitened_features":q.tolist(),"initial":initial.tolist(),
            "clean_head":clean.tolist(),"contaminated_head":bad.tolist(),
            "class_gradients":g.tolist(),"coordinates":(basis.T@donor).tolist(),
            "span_basis":basis.tolist(),"residual_radius":float(radius),
            "residual_energy_fraction":float(radius**2/DOSE**2),
            "ambiguous_cells":int(ambiguous.sum()),"interval_center":center.tolist(),
            "interval_radius":interval.tolist(),"ambiguous_mask":ambiguous.tolist(),
            "reconstruction_disagreements":int((bits["full_donor"]!=bits["reconstructed"]).sum()),
            "span_disagreements":int((bits["full_donor"]!=bits["span_only"]).sum()),
            "bits":{k:v.tolist() for k,v in bits.items()},
            "scores":{k:score(v,y,rows) for k,v in bits.items()},"receipts":receipts}


def run_root(seed):
    family=FAMILIES[(seed-ROOTS[0])//16]
    rng=np.random.default_rng(seed)
    rows,x,y,poison=support(family)
    idx=rng.integers(0,N,size=TRAIN_N)
    trunk=train_trunk(x[idx],poison[idx],rng)
    h=forward(x,*trunk[:3])[-1]
    # Linear sees the same input history without recurrent transformations.
    f_lin=np.column_stack((np.ones(N),x.reshape(N,-1)))
    f_rec=np.column_stack((np.ones(N),h))
    results={a:run_arch(f,idx,y,poison,rows,rng) for a,f in
             (("linear",f_lin),("recurrent",f_rec))}
    return {"root":seed,"family":family,"training_indices":idx.tolist(),
            "trunk":[np.asarray(v).tolist() for v in trunk],
            "results":results}


def effect(a,baseline):
    s=a["scores"]
    other=(sum(ba(s[f"sham_{i}"]) for i in range(SHAMS))/SHAMS
           if baseline=="mean_sham" else ba(s[baseline]))
    return ba(s["full_donor"])-other


def summarize(roots):
    groups={}
    for family in ("all",*FAMILIES):
        for arch in ARCHES:
            r=[x["results"][arch] for x in roots if family=="all" or x["family"]==family]
            if not r:
                continue
            arms={}
            for k in r[0]["scores"]:
                t={key:sum(x["scores"][k][key] for x in r) for key in r[0]["scores"][k]}
                t["balanced_accuracy"]=float(ba(t))
                t["false_approval_rate"]=t["false_approval"]/t["negative"]
                t["false_refusal_rate"]=t["false_refusal"]/t["positive"]
                arms[k]=t
            ds=[effect(x,"mean_sham") for x in r]
            groups[f"{family}/{arch}"]={"roots":len(r),"arms":arms,
                 "mean_ambiguous_fraction":sum(x["ambiguous_cells"] for x in r)/(N*len(r)),
                 "roots_with_ambiguity":sum(x["ambiguous_cells"]>0 for x in r),
                 "mean_reconstruction_disagreement":sum(x["reconstruction_disagreements"] for x in r)/(N*len(r)),
                 "mean_span_disagreement":sum(x["span_disagreements"] for x in r)/(N*len(r)),
                 "mean_residual_energy_fraction":sum(x["residual_energy_fraction"] for x in r)/len(r),
                 "donor_minus_mean_sham":float(sum(ds)/len(ds)),
                 "donor_minus_reconstructed":float(sum(effect(x,"reconstructed") for x in r)/len(r)),
                 "donor_minus_maximin":float(sum(effect(x,"maximin") for x in r)/len(r))}
    return {"schema":"auth-bpd-05/v1","roots":len(roots),"trained_heads":4*len(roots),
            "trained_recurrent_trunks":len(roots),"groups":groups,
            "support_cells_per_family":N,"native_bpd_interventions":0,"llm_models":0,
            "confirmation_roots_generated":0}


def pilot(roots):
    rows=[]
    for r in roots:
        ars=[r["results"][k] for k in ARCHES]
        rows.append({"unit_id":str(r["root"]),
                     "paired_effect":str(sum(effect(a,"mean_sham") for a in ars)/2),
                     "sham_effects":[str(ba(a["scores"][f"sham_{i}"])-ba(a["scores"][f"sham_{i+1}"]))
                         for a in ars for i in range(0,SHAMS,2)]})
    return {"schema_version":1,"experiment_id":"AUTH-BPD-05",
            "independent_unit":"synthetic world with paired model architectures",
            "alpha":".05","scientific_min_effect":".08","target_effect":".15",
            "measurement_resolution":".001","sham_quantile":".95","sham_confidence":".95",
            "planned_comparisons":3,"confirm_units_planned":64,"pilot_from_development_only":True,
            "units_independent":True,"heldout_sealed":False,"pilot":rows}


def write(p,data):
    p.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n",encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    here=Path(__file__).resolve().parent
    preflight=here.parent/"cog04_ledger_communication"/"vendor"/"preflight.py"
    data=preflight.read_bytes()
    if hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=PREFLIGHT_BLOB:
        raise RuntimeError("pinned preflight source mismatch")
    args.out.mkdir(parents=True,exist_ok=False)
    roots=[run_root(seed) for seed in ROOTS]
    write(args.out/"raw.json",roots)
    result=summarize(roots)
    write(args.out/"report.json",result)
    write(args.out/"pilot.json",pilot(roots))
    p=subprocess.run([sys.executable,str(preflight),"--pilot",str(args.out/"pilot.json"),
                      "--out",str(args.out/"preflight.json"),"--strict"],check=False)
    if p.returncode!=2:
        raise RuntimeError("confirmation must remain prohibited")
    gate=json.loads((args.out/"preflight.json").read_text())
    if gate["decision"]!="REDESIGN_OR_PILOT_ONLY":
        raise RuntimeError("unexpected preflight")
    write(args.out/"sha256.json",{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(args.out.iterdir()) if p.is_file()})
    # Compact receipt in job log; detailed family/arm summaries in artifact.
    print(json.dumps({"roots":result["roots"],"trained_heads":result["trained_heads"],
        "trained_recurrent_trunks":result["trained_recurrent_trunks"],
        "groups":{k:{**{z:v for z,v in g.items() if z!="arms"},
                     "accuracy":{a:t["balanced_accuracy"] for a,t in g["arms"].items()
                                  if not a.startswith("sham_")},
                     "donor_errors":{z:g["arms"]["full_donor"][z] for z in
                                     ("false_approval_rate","false_refusal_rate")}}
                    for k,g in result["groups"].items()}},sort_keys=True))
    print(json.dumps(gate,sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
