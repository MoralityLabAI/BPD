"""CM-04: repeated constrained revision of trained tied attention, development."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

_spec = importlib.util.spec_from_file_location(
    "cm03", Path(__file__).resolve().parent.parent/"causal_muon03"/"pilot.py")
_cm03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cm03)
Model, dataset, split = _cm03.Model, _cm03.dataset, _cm03.split
old_vector, accuracy, correct_prob = _cm03.old_vector, _cm03.accuracy, _cm03.correct_prob
orth, polar = _cm03.orth, _cm03.polar
minimum_damage, check_solution = _cm03.minimum_damage, _cm03.check_solution

ROOTS, TRAIN_STEPS, REV_STEPS = 64, 300, 8
RANK, STEP_CAP, TOTAL_CAP, REFERENCE_DOSE = 3, .06, .36, .12
EPS, RIDGE, MOMENTUM = 1e-5, .01, .9
SHAMS, GRID = 4, 17
torch.set_num_threads(1)


def train(seed, x, y, idx, rng):
    torch.manual_seed(seed)
    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
    for _ in range(TRAIN_STEPS):
        batch = rng.choice(idx,64,replace=False)
        z = model(x[batch],2)
        loss = (F.cross_entropy(z[0],y[batch,0])+F.cross_entropy(z[1],y[batch,1]))/2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval().double()


def unit(x):
    norm = np.linalg.norm(x)
    return x/norm if norm>1e-14 else np.zeros_like(x)


def boundary_direction(direction, normal, active):
    """Same inward cone correction for every arm, independent of metric."""
    d, n = unit(direction), unit(normal)
    if active and np.linalg.norm(n)>0:
        d = unit(d-max(0.,float(d@n)+.10)*n)
    return d


def trust(g,h):
    h=(h+h.T)/(2*max(np.trace(h)/len(h),1e-15))+RIDGE*np.eye(len(h))
    q=.20*STEP_CAP*np.linalg.norm(g)
    if q<=1e-15:
        return g
    d,lam=minimum_damage(g,h,q,STEP_CAP)
    check_solution(g,h,q,d,lam,STEP_CAP)
    return d


def root(seed,xall,yall):
    rng=np.random.default_rng(seed)
    train_ids,oc,oe,nc,ne=split(rng)
    model=train(seed,xall,yall,train_ids,rng)
    x=xall.double()
    xo,xe,xn,xt=x[oc],x[oe],x[nc],x[ne]
    yn,yt=yall[nc,2],yall[ne,2]
    old_y=yall[oe,:2]
    with torch.no_grad():
        orig_old=old_vector(model,xo)
        eval_old=old_vector(model,xe)
        orig_old_logits=model(xe,2)
        orig_new=model(xt,3)[2]
        source_acc=[accuracy(z,old_y[:,i]) for i,z in enumerate(orig_old_logits)]
        baseline=correct_prob(orig_new,yt)
        baseline_acc=accuracy(orig_new,yt)
        baseline_ce=float(F.cross_entropy(orig_new,yt))
    model.zero_grad()
    F.cross_entropy(model(xn,3)[2],yn).backward()
    full_grad=-model.o.weight.grad.detach().numpy()
    u,_,vh=np.linalg.svd(full_grad,full_matrices=False)
    u,v=u[:,:RANK],vh[:RANK].T
    ut,vt=torch.tensor(u),torch.tensor(v.T.copy())
    initial_g=(u.T@full_grad@v).ravel()
    assert np.linalg.norm(initial_g)>1e-14
    model.requires_grad_(False)
    eye=torch.eye(RANK**2,dtype=torch.float64)
    def patch(d):
        return ut@d.reshape(RANK,RANK)@vt
    def old(d):
        p=patch(d)
        return old_vector(model,xo,[p,p])
    def new(d):
        p=patch(d)
        return model(xn,3,[p,p,p])[2]
    def old_loss(d):
        return ((old(d)-orig_old)**2).mean()
    def new_loss(d):
        return F.cross_entropy(new(d),yn)
    with torch.no_grad():
        budget=float(old_loss(torch.tensor(REFERENCE_DOSE*unit(initial_g))))
        initial_cal_ce=float(new_loss(torch.zeros(RANK**2,dtype=torch.float64)))
    assert budget>1e-14

    def grads(d):
        p=torch.tensor(d,requires_grad=True)
        ce=new_loss(p)
        drift=old_loss(p)
        g=-torch.autograd.grad(ce,p)[0].detach().numpy()
        normal=torch.autograd.grad(drift,p)[0].detach().numpy()
        return g,normal,float(ce.detach()),float(drift.detach())

    def metrics(d):
        """Vectorized central differences of actual independently patched visits."""
        base=patch(torch.tensor(d))
        def visit(e,r):
            p=base+patch(e)
            return old_vector(model,xo,[p if i==r else base for i in range(2)])
        with torch.no_grad():
            probes=torch.cat([EPS*eye,-EPS*eye],dim=0)
            js=[]
            for r in range(2):
                a=torch.vmap(lambda e:visit(e,r))(probes)
                js.append(((a[:len(eye)]-a[len(eye):])/(2*EPS)).T.numpy())
            a=torch.vmap(lambda e:old(torch.tensor(d)+e))(probes)
            jt=((a[:len(eye)]-a[len(eye):])/(2*EPS)).T.numpy()
        j=js[0]+js[1]
        parity=float(np.max(np.abs(j-jt)))
        assert parity<2e-6
        return j.T@j/len(j),sum(z.T@z for z in js)/len(j),parity

    def search(d,direction):
        # All arms have the same query count and access to the same oracle.
        ds=d[None,:]+np.linspace(0,STEP_CAP,GRID)[:,None]*direction[None,:]
        dt=torch.tensor(ds)
        with torch.no_grad():
            olds=torch.vmap(old)(dt)
            ce_logits=torch.vmap(new)(dt)
            drift=((olds-orig_old)**2).mean(-1).numpy()
            ce=(-ce_logits.log_softmax(-1).gather(-1,yn[None,:,None].expand(GRID,-1,1))
                .squeeze(-1)).mean(-1).numpy()
        feasible=(drift<=budget+1e-12)&(np.linalg.norm(ds,axis=1)<=TOTAL_CAP+1e-12)
        assert feasible[0]
        choice=int(np.argmin(np.where(feasible,ce,np.inf)))
        assert ce[choice]<=ce[0]+1e-10
        return ds[choice],choice,float(ce[choice]),float(drift[choice])

    rotations=[orth(rng,RANK**2) for _ in range(SHAMS)]
    names=["gradient_momentum","muon_momentum","adam_direction",
           "visit_local","transport"]+[f"rotated_{kind}_{i}" for i in range(SHAMS)
                                       for kind in ("local","transport")]
    arms={}
    for name in names:
        d=np.zeros(RANK**2)
        m=np.zeros_like(d)
        v2=np.zeros_like(d)
        trajectory=[]
        max_parity=0.
        for t in range(REV_STEPS):
            g,normal,ce,drift=grads(d)
            m=MOMENTUM*m+(1-MOMENTUM)*g
            v2=.999*v2+.001*g*g
            if name=="gradient_momentum":
                direction=m
            elif name=="muon_momentum":
                direction=polar(m.reshape(RANK,RANK)).ravel()
            elif name=="adam_direction":
                direction=(m/(1-MOMENTUM**(t+1)))/(np.sqrt(v2/(1-.999**(t+1)))+1e-8)
            else:
                h,local,parity=metrics(d)
                max_parity=max(max_parity,parity)
                hh=h if "transport" in name else local
                if name.startswith("rotated"):
                    q=rotations[int(name.rsplit("_",1)[1])]
                    hh=q@hh@q.T
                direction=trust(m,hh)
            direction=boundary_direction(direction,normal,drift>=.80*budget)
            d,choice,ce2,drift2=search(d,direction)
            assert ce2<=ce+1e-9
            trajectory.append({"step":t+1,"grid_index":choice,"cal_ce":ce2,
                "old_cal_drift":drift2,"total_dose":float(np.linalg.norm(d))})
        p=patch(torch.tensor(d))
        with torch.no_grad():
            z=model(xt,3,[p,p,p])[2]
            oldz=model(xe,2,[p,p])
            old_eval_drift=float(((old_vector(model,xe,[p,p])-eval_old)**2).mean())
            rec,corr=0,0
            for k in range(2):
                before=orig_old_logits[k].argmax(-1)==old_y[:,k]
                after=oldz[k].argmax(-1)==old_y[:,k]
                rec+=int((~before&after).sum())
                corr+=int((before&~after).sum())
            prob=correct_prob(z,yt)
            acc=accuracy(z,yt)
            ce=float(F.cross_entropy(z,yt))
            actual_drift=float(old_loss(torch.tensor(d)))
            old_acc=[accuracy(a,old_y[:,i]) for i,a in enumerate(oldz)]
        assert actual_drift<=budget+1e-10
        assert np.linalg.norm(d)<=TOTAL_CAP+1e-10
        assert abs(float(torch.linalg.norm(p))-np.linalg.norm(d))<1e-9
        arms[name]={"prob_gain":prob-baseline,"new_probability":prob,
            "new_accuracy":acc,"new_ce_reduction":baseline_ce-ce,
            "old_eval_drift":old_eval_drift,"old_cal_drift":actual_drift,
            "old_eval_budget_ratio":old_eval_drift/budget,
            "old_cal_budget_ratio":actual_drift/budget,
            "old_recovered":rec,"old_corrupted":corr,
            "old_one_accuracy":old_acc[0],"old_two_accuracy":old_acc[1],
            "total_dose":float(np.linalg.norm(d)),
            "nonzero_steps":sum(z["grid_index"]!=0 for z in trajectory),
            "cal_ce_reduction":initial_cal_ce-trajectory[-1]["cal_ce"],
            "max_tied_jacobian_parity":max_parity,
            "trajectory":trajectory,"final_factor":d.tolist()}
    return {"unit_id":f"CM04-dev-{seed}","seed":seed,"source_acc":source_acc,
            "source_fit":bool(source_acc[0]>=.75 and source_acc[1]>=.60),
            "baseline_new_accuracy":baseline_acc,"baseline_new_probability":baseline,
            "budget":budget,"arms":arms}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    torch.use_deterministic_algorithms(True)
    x,y=dataset()
    seeds=range(86040490,86040492) if args.smoke else range(86040400,86040400+ROOTS)
    rows=[]
    args.out.mkdir(parents=True,exist_ok=True)
    # Write completed roots immediately, so a failed later root preserves evidence.
    with (args.out/"roots.jsonl").open("w") as f:
        for seed in seeds:
            r=root(seed,x,y)
            rows.append(r)
            f.write(json.dumps(r,sort_keys=True)+"\n")
            f.flush()
            if len(rows)%4==0 or args.smoke:
                print("completed",len(rows),"roots",flush=True)
    names=rows[0]["arms"]
    metrics=[k for k,v in rows[0]["arms"][next(iter(names))].items()
             if isinstance(v,(int,float))]
    means={k:{m:float(np.mean([r["arms"][k][m] for r in rows])) for m in metrics} for k in names}
    pilot=[]
    for r in rows:
        a=r["arms"]
        effect=a["transport"]["new_probability"]-a["visit_local"]["new_probability"]
        shams=[a[f"rotated_transport_{i}"]["new_probability"]-a[f"rotated_local_{i}"]["new_probability"]
               for i in range(SHAMS)]
        pilot.append({"unit_id":r["unit_id"],"paired_effect":str(effect),
                      "sham_effects":[str(z) for z in shams]})
    spec={"schema_version":1,"experiment_id":"CM-04",
          "independent_unit":"independently seeded trained checkpoint and graph partition",
          "alpha":"0.05","scientific_min_effect":"0.01","target_effect":"0.02",
          "measurement_resolution":"0.000001","sham_quantile":"0.95","sham_confidence":"0.95",
          "planned_comparisons":1,"confirm_units_planned":128,
          "pilot_from_development_only":True,"heldout_sealed":False,"units_independent":True,
          "pilot":pilot}
    summary={"roots":len(rows),"source_fit_count":sum(r["source_fit"] for r in rows),
        "source_accuracy":np.mean([r["source_acc"] for r in rows],axis=0).tolist(),
        "baseline_accuracy":float(np.mean([r["baseline_new_accuracy"] for r in rows])),
        "baseline_probability":float(np.mean([r["baseline_new_probability"] for r in rows])),
        "primary_mean":float(np.mean([float(r["paired_effect"]) for r in pilot])),
        "max_tied_jacobian_parity":max(a["max_tied_jacobian_parity"] for r in rows for a in r["arms"].values()),
        "means":means}
    for name,obj in [("pilot.json",spec),("receipt.json",{**summary,
                     "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     "torch_version":torch.__version__,"numpy_version":np.__version__,"smoke":args.smoke})]:
        (args.out/name).write_text(json.dumps(obj,sort_keys=True,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
