"""CA-03: early-silent, delayed-visible component-derived write interventions."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.nn import functional as F

from mechinterp.bpd.components import BPDModel
from mechinterp.bpd.adapters.looped_chase import LoopedChaseBPDAdapter
from mechinterp.loopscope01.scripts.loopscope_toy import LoopedChase
from mechinterp.bpd.experiments.causal_atlas01.atlas import physical_gram, write_receipt, sha256
from mechinterp.bpd.experiments.causal_atlas02.replay import tensor_hash, state_hash, physical_basis, graph_batch

ROOTS, STEPS, T, C, SHAMS = 8, 400, 3, 8, 5
SOURCE_STEP, FRACTION = .01, .08
EPS = 1e-12
torch.set_num_threads(1)


def unit(d,g):
    length=float(np.sqrt(d@g@d))
    if not np.isfinite(length) or length<=EPS:
        raise ValueError("degenerate physical direction")
    return d/length


def modes(early,late,gram):
    """Source-only modes; all unit Frobenius in the rank-one physical span."""
    w=physical_basis(gram)
    a,b=w.T@early@w,w.T@late@w
    scale=max(EPS,float(np.trace(a)/len(a)))
    e,u=np.linalg.eigh(a+.05*scale*np.eye(len(a)))
    z=u/np.sqrt(e)
    vals,v=np.linalg.eigh(z.T@b@z)
    directions=[unit(w@z@v[:,i],gram) for i in reversed(range(len(vals)))]
    target=max(EPS,.1*float(np.trace(b)/len(b)))
    eligible=[d for d in directions if float(d@late@d)>=target]
    _,future=np.linalg.eigh(b)
    _,quiet=np.linalg.eigh(a)
    future=unit(w@future[:,-1],gram)
    quiet=unit(w@quiet[:,0],gram)
    chosen=eligible[0] if eligible else future.copy()
    return {"delayed":chosen,"future_only":future,"early_quiet":quiet},{
        "source_late_gate":bool(eligible),"source_late_floor":target,
        "generalized_eigenvalues":vals.tolist(),
        "selected_early_energy":float(chosen@early@chosen),
        "selected_late_energy":float(chosen@late@chosen)}


def rotate(clean,write,amount,matched):
    """Per-example sphere rotation in the complete selected module output.

    Matched mode uses a signed chord fraction. Calibration mode uses an
    angle proportional to the unnormalized tangent write, whose derivative
    at zero is the projected physical write direction. Returns same dtype.
    """
    if clean.ndim<2 or clean.shape!=write.shape:
        raise ValueError("expected batch-first equally shaped module tensors")
    x=clean.detach().double().flatten(1)
    w=write.detach().double().flatten(1)
    radius=x.norm(dim=1,keepdim=True)
    safe=radius.clamp_min(EPS)
    tangent=w-x*(x*w).sum(1,keepdim=True)/safe.square()
    norm=tangent.norm(dim=1,keepdim=True)
    valid=(radius>EPS)&(norm>EPS)
    if matched:
        angle=torch.full_like(radius,2*np.arcsin(amount/2))
    else:
        angle=amount*norm/safe
    angle=torch.where(valid,angle,torch.zeros_like(angle))
    y=x*angle.cos()+safe*tangent/norm.clamp_min(EPS)*angle.sin()
    changed=y.reshape_as(clean).to(clean.dtype)
    actual=changed.detach().double().flatten(1)
    delivered=(actual-x).norm(dim=1,keepdim=True)
    ratio=actual.norm(dim=1,keepdim=True)/safe
    fraction=delivered/safe
    def values(v):
        return v.flatten().cpu().tolist()
    receipt={"source_radius":values(radius),"delivered_l2":values(delivered),
        "delivered_fraction":values(fraction),"radius_ratio":values(ratio),
        "tangent_l2":values(norm),"valid":values(valid),
        "max_abs_angle":float(angle.abs().max())}
    if not all(np.isfinite(receipt[k]).all() for k in
               ("source_radius","delivered_l2","delivered_fraction","radius_ratio","tangent_l2")):
        raise RuntimeError("nonfinite physical receipt")
    return changed,receipt


def centered(z):
    return z-z.mean(-1,keepdim=True)


@torch.no_grad()
def audit_delayed(bpd,module,ids,n_visits,source_visit,rollout_cal,rollout_eval,
                  labels_eval,*,identity,seed,source_step=SOURCE_STEP,
                  fraction=FRACTION,max_readout=2000000):
    """Generic native BPD hook for deterministic, batch-first recurrent sites.

    Callbacks return all-pass full logits [visits,batch,classes]. Caller
    verifies module visit mapping, source checkpoint/factor hashes and
    input partition independence. All edits are temporary output hooks.
    """
    if not 0<=source_visit<n_visits-1 or not 2<=n_visits<=64 or not 1<=len(ids)<=32:
        raise ValueError("invalid source visit or resource cap")
    if not 0<source_step<=.05 or not 0<fraction<=.2:
        raise ValueError("invalid intervention dose")
    if len(set(ids))!=len(ids) or any(type(i)!=int for i in ids):
        raise ValueError("component identifiers must be unique integers")
    for k in ("root_id","checkpoint_sha256","factor_sha256","calibration_id","evaluation_id",
              "module_name","visit_ids","step_kind","readout_definition"):
        if k not in identity:
            raise ValueError("missing capture provenance "+k)
    for k in ("checkpoint_sha256","factor_sha256"):
        s=identity[k]
        if not isinstance(s,str) or len(s)!=64 or any(ch not in "0123456789abcdef" for ch in s):
            raise ValueError("SHA256 required")
    if identity["calibration_id"]==identity["evaluation_id"]:
        raise ValueError("calibration and evaluation IDs must differ")
    if identity["module_name"]!=module or len(identity["visit_ids"])!=n_visits or len(set(identity["visit_ids"]))!=n_visits:
        raise ValueError("execution identity mismatch")
    if identity["step_kind"] not in ("depth","sequence_time") or bpd.target_model.training:
        raise ValueError("requires frozen eval-mode target and explicit recurrence type")
    for m in bpd.wrappers.values():
        if m.mode!="target" or m.intervention is not None or m.schedule is not None or m.record_inputs or m.update_running_means:
            raise ValueError("requires inactive BPD wrappers")
    w=bpd.wrappers[module]
    if any(i<0 or i>=w.C for i in ids):
        raise ValueError("component out of range")
    v=w.V[:,ids].detach().double()
    u=w.U[ids,:].detach().double()
    norms,gram=physical_gram(v.cpu().numpy(),u.cpu().numpy())
    forward_calls=0
    def run(cb,d,amount,matched):
        nonlocal forward_calls
        if d is not None:
            a=torch.tensor(d/norms,dtype=torch.float64,device=v.device)
        receipt=[]
        def hook(mod,args,out):
            if mod.calls-1!=source_visit:
                return out
            x=args[0]
            if d is None:
                write=torch.zeros_like(out,dtype=torch.float64)
            else:
                write=((x.double()@v)*a)@u
            changed,r=rotate(out,write,amount,matched)
            receipt.append(r)
            return changed
        handle=w.register_forward_hook(hook)
        try:
            # Own invocation counters without recording all input activations.
            bpd.clear_schedules()
            bpd.reset_wrappers()
            z=cb()
            if w.calls!=n_visits or len(receipt)!=1:
                raise RuntimeError("module call order/count mismatch")
        finally:
            handle.remove()
        forward_calls+=1
        if not isinstance(z,torch.Tensor) or z.ndim!=3 or z.shape[0]!=n_visits or z.numel()>max_readout:
            raise ValueError("expected bounded full-logit [visit,batch,class] tensor")
        if z.shape[1]!=len(receipt[0]["source_radius"]) or not bool(torch.isfinite(z).all()):
            raise ValueError("readout batch mismatch or nonfinite logits")
        return z.detach().double().cpu(),receipt[0]
    def clean(cb):
        # First independent unhooked forward, then replay through zero hook.
        nonlocal forward_calls
        bpd.clear_schedules()
        bpd.reset_wrappers()
        base=cb().detach().double().cpu()
        forward_calls+=1
        if w.calls!=n_visits:
            raise RuntimeError("clean visit mapping mismatch")
        z,r=run(cb,None,0.,False)
        if not torch.equal(z,base):
            raise RuntimeError("clean/zero-hook parity failed")
        return base,np.array(r["source_radius"])
    cal,cr=clean(rollout_cal)
    scales=centered(cal).square().mean(dim=(1,2)).sqrt().clamp_min(1e-6)
    def source_jac(eps):
        columns=[]
        max_angle=0.
        for i in range(len(ids)):
            d=np.eye(len(ids))[i]
            p,pr=run(rollout_cal,d,eps,False)
            m,mr=run(rollout_cal,d,-eps,False)
            if not np.array_equal(pr["source_radius"],cr) or not np.array_equal(mr["source_radius"],cr):
                raise RuntimeError("calibration source radius changed before edit")
            max_angle=max(max_angle,pr["max_abs_angle"],mr["max_abs_angle"])
            j=centered(p-m)/(2*eps)/scales[:,None,None]
            columns.append(j.numpy().reshape(n_visits,-1))
        return np.stack(columns,axis=-1),max_angle
    j0,a0=source_jac(source_step)
    j1,a1=source_jac(source_step/2)
    source_convergence=float(np.linalg.norm(j0-j1)/max(EPS,np.linalg.norm(j1),np.linalg.norm(j0)))
    early=j1[source_visit].T@j1[source_visit]/j1.shape[1]
    late=j1[-1].T@j1[-1]/j1.shape[1]
    directions,selection=modes(early,late,gram)
    rng=np.random.default_rng(seed)
    basis=physical_basis(gram)
    for i in range(SHAMS):
        directions[f"sham_{i}"]=unit(basis@rng.normal(size=basis.shape[1]),gram)
    ev,er=clean(rollout_eval)
    labels=torch.as_tensor(labels_eval,dtype=torch.long).cpu()
    if tuple(labels.shape)!=tuple(ev.shape[:2]):
        raise ValueError("labels must be [visit,batch]")
    if bool(((labels<0)|(labels>=ev.shape[-1])).any()):
        raise ValueError("label outside readout vocabulary")
    old_correct=ev.argmax(-1)==labels
    arms={}
    for name,d in directions.items():
        signed=[]
        for sign in (-1,1):
            z,r=run(rollout_eval,d,sign*fraction,True)
            if not np.array_equal(r["source_radius"],er):
                raise RuntimeError("evaluation source radius changed before edit")
            valid=np.asarray(r["valid"],dtype=bool)
            delivered=np.asarray(r["delivered_fraction"])
            radius_ratio=np.asarray(r["radius_ratio"])
            matched=valid&(abs(delivered-fraction)<=max(.002,.02*fraction))&(abs(radius_ratio-1)<=.005)
            # Every root and arm retained, including invalid dose cases.
            # Degenerate tangent cases receive zero edit, never replacement.
            delta=centered(z-ev).square().mean(-1).sqrt()/scales[:,None]
            tv=(z.softmax(-1)-ev.softmax(-1)).abs().sum(-1)/2
            response=delta/(1+delta)
            # The continuous primary scores the delivered intervention even
            # if the physical gate fails; a failed gate blocks interpretation.
            good=z.argmax(-1)==labels
            signed.append({"sign":sign,"physical":r,"dose_matched":matched.tolist(),
                "response":response.tolist(),"relative_logit_rms":delta.tolist(),
                "probability_tv":tv.tolist(),
                "correct_probability_delta":(z.softmax(-1).gather(-1,labels[...,None])-
                  ev.softmax(-1).gather(-1,labels[...,None])).squeeze(-1).tolist(),
                "recovered":(~old_correct&good).tolist(),"corrupted":(old_correct&~good).tolist()})
        response=np.mean([s["response"] for s in signed],axis=0)
        tv=np.mean([s["probability_tv"] for s in signed],axis=0)
        arms[name]={"coefficients":d.tolist(),"physical_norm":float(np.sqrt(d@gram@d)),
            "source_early_energy":float(d@early@d),"source_late_energy":float(d@late@d),
            "early_response":float(response[source_visit].mean()),
            "late_response":float(response[-1].mean()),
            "score":float((1+response[-1].mean()-response[source_visit].mean())/2),
            "mean_tv_by_visit":tv.mean(1).tolist(),
            "matched_cases":sum(sum(s["dose_matched"]) for s in signed),
            "total_cases":2*ev.shape[1],
            "recovered_by_visit":np.asarray([s["recovered"] for s in signed]).sum((0,2)).tolist(),
            "corrupted_by_visit":np.asarray([s["corrupted"] for s in signed]).sum((0,2)).tolist(),
            "signed":signed}
    return {"schema":"bpd-causal-atlas/delayed-write/v1","identity":identity,
        "components":ids,"source_visit":source_visit,"n_visits":n_visits,
        "source_step":source_step,"target_chord_fraction":fraction,
        "source_convergence":source_convergence,"source_max_angle":max(a0,a1),
        "source_numerically_resolved":bool(source_convergence<=.05 and max(a0,a1)<=.2),
        "clean_accuracy":old_correct.double().mean(1).tolist(),
        "source_scales":scales.tolist(),"physical_gram":gram.tolist(),
        "source_early_metric":early.tolist(),"source_late_metric":late.tolist(),
        "selection":selection,"arms":arms,"forward_calls":forward_calls,
        "scope":"Component-derived output-state rotation, not a shared parameter edit. Selected module output radius preserved; downstream residual radius may change."}


def demo_root(seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    n=6
    graphs=np.array(list(itertools.permutations(range(n))))
    graphs=graphs[rng.permutation(len(graphs))]
    tr,ca,ev=graphs[:480],graphs[480:600],graphs[600:]
    model=LoopedChase(n_nodes=n,d=32,layers=1,heads=4)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for _ in range(STEPS):
        x,y=graph_batch(tr[rng.choice(len(tr),32,replace=False)],rng,n)
        z=model.readout(model(x,T))
        loss=F.cross_entropy(z.reshape(-1,n),y.T.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    x,_=graph_batch(ca[rng.choice(len(ca),32,replace=False)],rng,n)
    e,y=graph_batch(ev[rng.choice(len(ev),32,replace=False)],rng,n)
    model.eval()
    checkpoint=state_hash(model)
    adapter=LoopedChaseBPDAdapter(model)
    module="core.0.proj"
    bpd=BPDModel(model,{module:C},max_passes=T)
    w=bpd.wrappers[module]
    factors=hashlib.sha256((tensor_hash(w.V)+tensor_hash(w.U)).encode()).hexdigest()
    def callback(tokens):
        def f():
            ro,_,_,_=adapter.rollout(tokens,T)
            return torch.stack([ro[i][:,0,:] for i in range(T)])
        return f
    identity={"root_id":f"CA03-dev-{seed}","checkpoint_sha256":checkpoint,
        "factor_sha256":factors,"calibration_id":tensor_hash(x),"evaluation_id":tensor_hash(e),
        "module_name":module,"visit_ids":[f"depth-{i}" for i in range(T)],
        "step_kind":"depth","readout_definition":"full cursor logits at every visit"}
    r=audit_delayed(bpd,module,list(range(C)),T,0,callback(x),callback(e),y.T,
                    identity=identity,seed=seed)
    ac=r["clean_accuracy"]
    r["source_fit"]=bool(ac[0]>=.75 and ac[1]>=.60 and ac[2]>=.50)
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    seeds=[86040790] if a.smoke else list(range(86040700,86040700+ROOTS))
    rows=[]
    a.out.mkdir(parents=True,exist_ok=True)
    for seed in seeds:
        r=demo_root(seed)
        rows.append(r)
        write_receipt(a.out/f"root-{seed}.json",r)
        print("root",seed,"accuracy",r["clean_accuracy"],"resolved",r["source_numerically_resolved"],
              "delayed",r["arms"]["delayed"]["score"],flush=True)
    pilot=[]
    for r in rows:
        z=r["arms"]
        s=[z[f"sham_{i}"]["score"] for i in range(SHAMS)]
        pilot.append({"unit_id":r["identity"]["root_id"],
            "paired_effect":str(z["delayed"]["score"]-z["future_only"]["score"]),
            "sham_effects":[str(s[0]-s[1]),str(s[2]-s[3])]})
    summary={"roots":len(rows),"source_fit_count":sum(r["source_fit"] for r in rows),
        "source_resolved_count":sum(r["source_numerically_resolved"] for r in rows),
        "source_late_gate_count":sum(r["selection"]["source_late_gate"] for r in rows),
        "mean_clean_accuracy":np.mean([r["clean_accuracy"] for r in rows],axis=0).tolist(),
        "max_source_convergence":max(r["source_convergence"] for r in rows),
        "primary_mean":float(np.mean([float(r["paired_effect"]) for r in pilot])),
        "arms":{k:{**{m:float(np.mean([r["arms"][k][m] for r in rows]))
                    for m in ("early_response","late_response","score")},
                  "matched_cases":sum(r["arms"][k]["matched_cases"] for r in rows),
                  "total_cases":sum(r["arms"][k]["total_cases"] for r in rows),
                  "recovered":np.sum([r["arms"][k]["recovered_by_visit"] for r in rows],axis=0).tolist(),
                  "corrupted":np.sum([r["arms"][k]["corrupted_by_visit"] for r in rows],axis=0).tolist()}
                for k in rows[0]["arms"]},
        "source_sha256":sha256(__file__),"torch_version":torch.__version__,"smoke":a.smoke}
    spec={"schema_version":1,"experiment_id":"CA-03",
        "independent_unit":"independently trained checkpoint and disjoint within-root graph partition",
        "alpha":"0.05","scientific_min_effect":"0.01","target_effect":"0.02",
        "measurement_resolution":"0.000001","sham_quantile":"0.95","sham_confidence":"0.95",
        "planned_comparisons":1,"confirm_units_planned":128,"pilot_from_development_only":True,
        "heldout_sealed":False,"units_independent":True,"pilot":pilot}
    write_receipt(a.out/"summary.json",summary)
    write_receipt(a.out/"pilot.json",spec)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
