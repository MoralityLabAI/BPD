"""CM-03: trained tied-attention pointer revision. Development only."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import itertools

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOTS, STEPS, DIM, RANK = 64, 300, 16, 3
RHO, RIDGE, EPS = .12, .01, 1e-5
SHAMS = 10
torch.set_num_threads(1)

_spec = importlib.util.spec_from_file_location(
    "cm02_solver", Path(__file__).resolve().parent.parent/"causal_muon02"/"pilot.py")
_cm02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cm02)
minimum_damage = _cm02.minimum_damage
check_solution = _cm02.check_solution
polar = _cm02.polar
orth = _cm02.orth


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(9,DIM)
        self.n1 = nn.LayerNorm(DIM)
        self.n2 = nn.LayerNorm(DIM)
        self.q = nn.Linear(DIM,DIM,bias=False)
        self.k = nn.Linear(DIM,DIM,bias=False)
        self.v = nn.Linear(DIM,DIM,bias=False)
        self.o = nn.Linear(DIM,DIM,bias=False)
        self.ff1 = nn.Linear(DIM,2*DIM)
        self.ff2 = nn.Linear(2*DIM,DIM)
        self.head = nn.Linear(DIM,4)
    def forward(self,x,depth,patches=None):
        h=self.emb(x)
        logits=[]
        for r in range(depth):
            z=self.n1(h)
            q,k,v=self.q(z),self.k(z),self.v(z)
            a=(q@k.transpose(-2,-1)/DIM**.5).softmax(-1)@v
            w=self.o.weight if patches is None else self.o.weight+patches[r]
            h=h+F.linear(a,w)
            h=h+self.ff2(F.gelu(self.ff1(self.n2(h))))
            logits.append(self.head(h[:,-1]))
        return logits


def dataset():
    maps=np.array(list(itertools.product(range(4),repeat=4)))
    edges=np.repeat(maps,4,axis=0)
    starts=np.tile(np.arange(4),len(maps))
    x=np.zeros((len(edges),5,9),dtype=np.float32)
    x[:,:4,:4]=np.eye(4)
    x[:,:4,4:8]=np.eye(4)[edges]
    x[:,4,:4]=np.eye(4)[starts]
    x[:,4,8]=1.
    y=[]
    nxt=starts
    for _ in range(3):
        nxt=edges[np.arange(len(edges)),nxt]
        y.append(nxt.copy())
    return torch.tensor(x),torch.tensor(np.stack(y,axis=1),dtype=torch.long)


def split(rng):
    # Split whole graphs (all four starts stay together).
    graphs=rng.permutation(256)
    def ids(a,b):
        return (4*graphs[a:b,None]+np.arange(4)).ravel()
    return ids(0,128),ids(128,160),ids(160,192),ids(192,224),ids(224,256)


def accuracy(z,y):
    return float((z.argmax(-1)==y).double().mean())


def correct_prob(z,y):
    return float(z.softmax(-1).gather(1,y[:,None]).mean())


def centered(z):
    return z-z.mean(-1,keepdim=True)


def old_vector(model,x,patches=None):
    z=model(x,2,patches)
    return torch.cat([centered(t).reshape(-1) for t in z])


def root(seed,xall,yall):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    train,oc,oe,nc,ne=split(rng)
    model=Model()
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
    for _ in range(STEPS):
        idx=rng.choice(train,64,replace=False)
        z=model(xall[idx],2)
        loss=(F.cross_entropy(z[0],yall[idx,0])+F.cross_entropy(z[1],yall[idx,1]))/2
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval().double()
    x=xall.double()
    y=yall
    xo,xe,xn,xt=x[oc],x[oe],x[nc],x[ne]
    yn,yt=y[nc,2],y[ne,2]
    with torch.no_grad():
        oldcal=old_vector(model,xo)
        oldeval=old_vector(model,xe)
        oldlog=model(xe,2)
        source_acc=[accuracy(z,y[oe,i]) for i,z in enumerate(oldlog)]
        newbase=model(xt,3)[2]
        baseline=correct_prob(newbase,yt)
        baseline_acc=accuracy(newbase,yt)
        baseline_ce=float(F.cross_entropy(newbase,yt))
    # The basis is selected on the new-task calibration gradient, never evaluation.
    model.zero_grad()
    F.cross_entropy(model(xn,3)[2],yn).backward()
    gg=-model.o.weight.grad.detach().numpy()
    u,s,vh=np.linalg.svd(gg,full_matrices=False)
    u,v=u[:,:RANK],vh[:RANK].T
    g=(u.T@gg@v).ravel()
    assert np.linalg.norm(g)>1e-15
    def patch(d):
        return torch.tensor(u@d.reshape(RANK,RANK)@v.T,dtype=torch.float64)
    zero=patch(np.zeros(RANK**2))
    def old_with(d,visit=None,tied=False):
        p=patch(d)
        patches=[p,p] if tied else [p if i==visit else zero for i in range(2)]
        with torch.no_grad():
            return old_vector(model,xo,patches)
    # Central finite differences per visit, plus independent tied perturbations.
    # This instruments actual recurrent parameter patches, not activation probes.
    eye=np.eye(RANK**2)
    js=[np.column_stack([((old_with(EPS*e,visit=r)-old_with(-EPS*e,visit=r))/(2*EPS)).numpy()
                         for e in eye]) for r in range(2)]
    jt=np.column_stack([((old_with(EPS*e,tied=True)-old_with(-EPS*e,tied=True))/(2*EPS)).numpy()
                        for e in eye])
    j=sum(js)
    parity=float(np.max(np.abs(j-jt)))
    assert parity < 2e-6
    h=j.T@j/len(j)
    local=sum(z.T@z for z in js)/len(j)
    def old_drift(d,eval_split=False):
        p=patch(d)
        with torch.no_grad():
            z=old_vector(model,xe if eval_split else xo,[p,p])
            return float(((z-(oldeval if eval_split else oldcal))**2).mean())
    def trust(hh):
        hh=(hh+hh.T)/(2*max(np.trace(hh)/len(hh),1e-15))+RIDGE*np.eye(len(hh))
        q=.20*RHO*np.linalg.norm(g)
        d,lam=minimum_damage(g,hh,q,RHO)
        check_solution(g,hh,q,d,lam,RHO)
        return d
    # Common oracle line-dose budget, defined before any arm evaluation.
    # All arms get exactly the same protected calibration data and query budget.
    budget=old_drift((RHO/3)*g/np.linalg.norm(g))
    assert budget>1e-15
    dirs={"gradient":g,"muon":polar(g.reshape(RANK,RANK)).ravel(),
          "transport_trust":trust(h),"visit_local_trust":trust(local)}
    for i in range(SHAMS):
        q=orth(rng,RANK**2)
        dirs[f"rotated_transport_{i}"]=trust(q@h@q.T)
        dirs[f"rotated_local_{i}"]=trust(q@local@q.T)
    arms={}
    for name,direction in dirs.items():
        direction=direction/np.linalg.norm(direction)
        grid=np.linspace(0,RHO,13)
        vals=[old_drift(t*direction) for t in grid]
        alpha=RHO
        for i in range(1,len(grid)):
            if vals[i]>budget:
                lo,hi=grid[i-1],grid[i]
                for _ in range(24):
                    mid=(lo+hi)/2
                    if old_drift(mid*direction)<=budget:
                        lo=mid
                    else:
                        hi=mid
                alpha=lo
                break
        d=alpha*direction
        driftcal=old_drift(d)
        assert driftcal<=budget+1e-10 and np.linalg.norm(d)<=RHO+1e-12
        p=patch(d)
        with torch.no_grad():
            z=model(xt,3,[p,p,p])[2]
            oldz=model(xe,2,[p,p])
            prob=correct_prob(z,yt)
            acc=accuracy(z,yt)
            ce=float(F.cross_entropy(z,yt))
            # Correct-to-wrong and wrong-to-correct accounting.
            rec,corr=0,0
            for k in range(2):
                before=oldlog[k].argmax(-1)==y[oe,k]
                after=oldz[k].argmax(-1)==y[oe,k]
                rec+=int((~before & after).sum())
                corr+=int((before & ~after).sum())
        arms[name]={"new_probability":prob,"new_probability_gain":prob-baseline,
                    "new_accuracy":acc,"new_ce_reduction":baseline_ce-ce,
                    "old_cal_drift":driftcal,"old_eval_drift":old_drift(d,True),
                    "dose":float(torch.linalg.norm(p)),"old_recovered":rec,
                    "old_corrupted":corr,"predicted_old_drift":float(d@h@d),
                    "budget_fraction":driftcal/budget}
    return {"unit_id":f"CM03-dev-{seed}","seed":seed,"source_acc":source_acc,
            "source_fit":bool(source_acc[0]>=.75 and source_acc[1]>=.60),
            "baseline_new_prob":baseline,"baseline_new_accuracy":baseline_acc,
            "budget":budget,"tied_jacobian_parity":parity,"arms":arms}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    torch.use_deterministic_algorithms(True)
    x,y=dataset()
    # Smoke uses separate seeds, excluded from the registered development run.
    seeds=range(86040390,86040392) if args.smoke else range(86040300,86040300+ROOTS)
    rows=[]
    for seed in seeds:
        r=root(seed,x,y)
        rows.append(r)
        if len(rows)%8==0 or args.smoke:
            print("completed",len(rows),"roots",flush=True)
    names=rows[0]["arms"]
    means={k:{m:float(np.mean([r["arms"][k][m] for r in rows]))
              for m in rows[0]["arms"][k]} for k in names}
    pilot=[]
    for r in rows:
        a=r["arms"]
        effect=a["transport_trust"]["new_probability"]-a["visit_local_trust"]["new_probability"]
        sham=[a[f"rotated_transport_{i}"]["new_probability"]-a[f"rotated_local_{i}"]["new_probability"]
              for i in range(SHAMS)]
        pilot.append({"unit_id":r["unit_id"],"paired_effect":str(effect),
                      "sham_effects":[str(z) for z in sham]})
    spec={"schema_version":1,"experiment_id":"CM-03",
          "independent_unit":"independently seeded trained attention checkpoint and graph split",
          "alpha":"0.05","scientific_min_effect":"0.01","target_effect":"0.02",
          "measurement_resolution":"0.000001","sham_quantile":"0.95","sham_confidence":"0.95",
          "planned_comparisons":1,"confirm_units_planned":128,"pilot_from_development_only":True,
          "heldout_sealed":False,"units_independent":True,"pilot":pilot}
    summary={"roots":len(rows),"source_fit_count":sum(r["source_fit"] for r in rows),
             "source_accuracy":np.mean([r["source_acc"] for r in rows],axis=0).tolist(),
             "baseline_new_accuracy":float(np.mean([r["baseline_new_accuracy"] for r in rows])),
             "baseline_new_prob":float(np.mean([r["baseline_new_prob"] for r in rows])),
             "max_tied_jacobian_parity":max(r["tied_jacobian_parity"] for r in rows),
             "means":means,"primary_mean":float(np.mean([float(r["paired_effect"]) for r in pilot]))}
    args.out.mkdir(parents=True,exist_ok=True)
    for name,obj in [("pilot.json",spec),("receipt.json",{**summary,"rows":rows,
                     "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     "torch_version":torch.__version__,"numpy_version":np.__version__,"smoke":args.smoke})]:
        (args.out/name).write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
