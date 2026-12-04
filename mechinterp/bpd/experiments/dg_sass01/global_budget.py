"""DG-SASS-01-M: exact global FFN-group budgets over tied logical visits.

Calibration-only absolute loss anchors, static integer DP, and online
remaining-budget allocation. Local development only; no confirmation data.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from .bench import digest
from .checkpoint import VISITS, open_checkpoint, validate
from .conditional import ConditionalDecoder, GROUP, build_policies, retain_count, select_top
from .fusion import FusedDecoder, regroup, unique_storage_bytes
from .graph_decode import make_packed_only
from .interaction_routing import augment, collect_root, fit_interactions, interaction_select
from .learned_routing import disjoint, group_gram, load_tasks, prepare_prefix
from .q4_decode import storage_bytes
from .task_loss_routing import (CONTROLS, CausalTeacher, LossFit, choice_loss,
    evaluate, fit_task_policies, group_features, pair_design)

# (objective, count allocator, within-visit group selector).
ARMS = {
    "uniform_random": ("loss","uniform","random"),
    "uniform_loss": ("loss","uniform","loss"),
    "static_loss": ("loss","static","loss"),
    "static_shuffled_loss": ("loss","shuffled","loss"),
    "online_expected_loss": ("loss","online_expected","loss"),
    "online_loss": ("loss","online","loss"),
    "uniform_quad": ("quad","uniform","quad"),
    "static_quad": ("quad","static","quad"),
    "static_shuffled_quad": ("quad","shuffled","quad"),
    "online_expected_quad": ("quad","online_expected","quad"),
    "online_quad": ("quad","online","quad"),
}


def anchored_offsets(rows, fits, visits):
    """Family-weighted mean absolute singleton loss residual per visit.

    Pairwise loss differences alone cannot identify an additive visit offset.
    The individual differences against dense supply that missing reference.
    """
    out={}
    for v in range(len(visits)):
        by={}
        fit=fits[v]
        for row in rows:
            if row["visit"]!=v:
                continue
            if len(row["drop_a"])!=1 or len(row["drop_b"])!=1:
                raise ValueError("absolute anchors require singleton interventions")
            vals=[]
            for side in ("a","b"):
                group=row["drop_"+side][0]
                phi=torch.tensor(row["phi_"+side],dtype=fit.coef.dtype)
                prediction=float(fit.bias[group]+phi@fit.coef)
                vals.append(row["delta_"+side]-prediction)
            by.setdefault(row["family_id"],[]).append(sum(vals)/2)
        if len(by)<2:
            raise ValueError("insufficient independent anchor families")
        value=sum(sum(x)/len(x) for x in by.values())/len(by)
        if not math.isfinite(value):
            raise ValueError("nonfinite absolute anchor")
        out[v]=value
    return out


def cost_curve(cost,phi,matrix=None):
    """Predicted cost indexed by retained count k.

    Nested drop sets sorted by additive removal cost. For the quadratic
    surrogate this is a feasible nested-mask curve, not the optimal
    subset cost at every k. Pair sums use a low-dimensional prefix identity.
    """
    if cost.ndim!=1 or phi.ndim!=2 or len(cost)!=len(phi):
        raise ValueError("invalid curve geometry")
    order=torch.argsort(cost,stable=True)
    c=cost.index_select(0,order).double()
    prefix=c.cumsum(0)
    if matrix is not None:
        psi=augment(phi).index_select(0,order).double()
        mat=matrix.double()
        sums=psi.cumsum(0)
        diag=((psi@mat)*psi).sum(1).cumsum(0)
        prefix=prefix+.5*(((sums@mat)*sums).sum(1)-diag)
    return torch.cat((prefix.new_zeros(1),prefix)).flip(0)


def expected_curves(phis, families, additive, within, anchors):
    """Average curves over calibration roots, giving each family equal weight."""
    if not families or any(len(x)!=len(families) for x in phis):
        raise ValueError("unaligned calibration features")
    members={}
    for i,f in enumerate(families):
        members.setdefault(f,[]).append(i)
    out={"loss":[],"quad":[]}
    for v,rows in enumerate(phis):
        for kind in out:
            matrix=within[v] if kind=="quad" else None
            values=torch.stack([cost_curve(additive[v].scores(phi)+anchors[v],phi,matrix)
                                for phi in rows])
            curve=torch.stack([values[ix].mean(0) for ix in members.values()]).mean(0)
            if not torch.isfinite(curve).all():
                raise ValueError("nonfinite expected cost curve")
            out[kind].append(curve)
    return {k:tuple(v) for k,v in out.items()}


@dataclass
class Plan:
    capacities: tuple
    uniform: tuple
    allowed: tuple
    budget: int
    curves: tuple
    future: torch.Tensor
    static: tuple
    shuffled: tuple


def count_lattice(capacities,fraction,step=4,min_fraction=.25):
    """Stay congruent to uniform counts, so every comparison has exact dose."""
    if step<1 or not 0<min_fraction<=fraction<=1 or not capacities:
        raise ValueError("invalid count lattice")
    uniform=tuple(retain_count(n,fraction) for n in capacities)
    allowed=[]
    for n,u in zip(capacities,uniform):
        lo=min(u,max(1,math.ceil(n*min_fraction)))
        allowed.append(tuple(k for k in range(lo,n+1) if (k-u)%step==0))
    if any(u not in ks for u,ks in zip(uniform,allowed)):
        raise ValueError("uniform allocation unavailable")
    return uniform,tuple(allowed)


def make_plan(curves,capacities,fraction,step,min_fraction,seed):
    """Exact integer DP for frozen separable expected cost on the lattice."""
    capacities=tuple(capacities)
    uniform,allowed=count_lattice(capacities,fraction,step,min_fraction)
    budget=sum(uniform)
    if len(curves)!=len(capacities):
        raise ValueError("curve count mismatch")
    arr=[c.detach().cpu().double().numpy() for c in curves]
    if any(c.shape!=(n+1,) or not np.isfinite(c).all() for c,n in zip(arr,capacities)):
        raise ValueError("invalid frozen cost curves")
    future=np.full((len(capacities)+1,budget+1),np.inf,dtype=np.float64)
    future[-1,0]=0.
    for v in range(len(capacities)-1,-1,-1):
        for k in allowed[v]:
            if k<=budget:
                future[v,k:]=np.minimum(future[v,k:],arr[v][k]+future[v+1,:budget+1-k])
    if not np.isfinite(future[0,budget]):
        raise ValueError("infeasible budget")
    static=[]
    rem=budget
    for v,ks in enumerate(allowed):
        feasible=[k for k in ks if k<=rem and np.isfinite(future[v+1,rem-k])]
        if not feasible:
            raise ValueError("no feasible DP continuation")
        k=min(feasible,key=lambda k:(arr[v][k]+future[v+1,rem-k],k))
        static.append(k)
        rem-=k
    if rem:
        raise ValueError("DP budget mismatch")
    # Permute the learned allocation only within identical count lattices.
    bins={}
    for i,ks in enumerate(allowed):
        bins.setdefault(ks,[]).append(i)
    shuffled=list(static)
    rng=random.Random(seed)
    for ids in bins.values():
        vals=[static[i] for i in ids]
        rng.shuffle(vals)
        for i,k in zip(ids,vals):
            shuffled[i]=k
    return Plan(capacities,uniform,allowed,budget,tuple(c.detach().cpu().double() for c in curves),
                torch.from_numpy(future),tuple(static),tuple(shuffled))


class RuntimePlan:
    def __init__(self,plan,device):
        self.plan=plan
        self.curves=tuple(c.to(device) for c in plan.curves)
        self.future=plan.future.to(device)
        self.allowed=tuple(torch.tensor(x,device=device,dtype=torch.long) for x in plan.allowed)

    def choose(self,v,remaining,live,expected_only=False):
        p=self.plan
        if not 0<=remaining<=p.budget or live.shape!=(p.capacities[v]+1,):
            raise ValueError("invalid online budget state")
        choices=self.allowed[v]
        tail=remaining-choices
        # Infeasible states have infinite future cost, not an invented score.
        values=(self.curves[v] if expected_only else live).index_select(0,choices)
        values=values+self.future[v+1].index_select(0,tail.clamp(0,p.budget))
        values=values.masked_fill((tail<0)|(tail>p.budget),float("inf"))
        # One device-to-host decision is required by the variable-size kernel
        # launch. It is part of the timed path, including in the expected arm.
        index=int(values.argmin().item())
        count=p.allowed[v][index]
        if count>remaining or not math.isfinite(float(p.future[v+1,remaining-count])):
            raise ValueError("online allocation chose an infeasible continuation")
        return count


class BudgetDecoder(ConditionalDecoder):
    def __init__(self,weights,groups,structural,additive,within,anchors,runtime,*,selector,rounds=2,**kwargs):
        super().__init__(weights,groups,structural,policy="sketch",**kwargs)
        self.additive,self.within,self.anchors=additive,within,anchors
        self.runtime,self.selector,self.rounds=runtime,selector,rounds
        self.remaining=0
        self.allocated_counts=[]

    def select_groups(self,z,physical):
        v=self.cursor
        p=self.runtime.plan
        if v==0:
            self.remaining=p.budget
            self.allocated_counts=[]
        if v>=len(self.visits) or self.visits[v]!=physical:
            raise ValueError("global budget visit order mismatch")
        if self.replay is not None:
            b,ids=self.replay[v]
            count=ids.numel()
            if b!=physical:
                raise ValueError("global replay physical mismatch")
        else:
            kind,allocator,selector=ARMS[self.selector]
            if selector=="random":
                count=p.uniform[v]
                ids=self.policies[physical].choose(z,"random",count)
            else:
                phi=group_features(z,self.policies[physical])
                raw=self.additive[v].scores(phi)
                matrix=self.within[v] if kind=="quad" else None
                if allocator=="uniform":
                    count=p.uniform[v]
                elif allocator=="static":
                    count=p.static[v]
                elif allocator=="shuffled":
                    count=p.shuffled[v]
                else:
                    # The absolute anchor is used for allocating counts only.
                    # It is constant within a visit, so group ranking is unchanged.
                    live=cost_curve(raw+self.anchors[v],phi,matrix)
                    count=self.runtime.choose(v,self.remaining,live,allocator=="online_expected")
                ids=(interaction_select(raw,phi,matrix,count,self.rounds)
                     if selector=="quad" else select_top(raw,count))
        tail=self.remaining-count
        if (count not in p.allowed[v] or tail<0
                or not math.isfinite(float(p.future[v+1,tail]))):
            raise ValueError("allocation violates exact budget lattice")
        self.remaining=tail
        self.allocated_counts.append(count)
        if v==len(self.visits)-1 and self.remaining!=0:
            raise ValueError("unspent global budget")
        return count,ids


def collect_budget_root(teacher,task,prepared,index,args):
    xs,rows,audits=collect_root(teacher,task,prepared,index,args)
    # Capture the unmodified state once more to retain absolute feature
    # values, and verify they are the same features used in the paired labels.
    dense,snaps=teacher.capture_dense(prepared)
    l0=choice_loss(dense,task)
    for row in rows:
        if abs(row["dense_loss"]-l0)>1e-4:
            raise ValueError("absolute anchor dense loss mismatch")
        phi=snaps[row["visit"]].group_x
        a,b=tuple(row["drop_a"]),tuple(row["drop_b"])
        delta=torch.tensor(pair_design(phi,a,b))
        if not torch.allclose(delta,torch.tensor(row["feature_delta"]),rtol=1e-6,atol=1e-6):
            raise ValueError("absolute anchor feature mismatch")
        row["phi_a"]=phi[a[0]].tolist()
        row["phi_b"]=phi[b[0]].tolist()
    return rows,audits,[s.group_x for s in snaps]


def mask_work(base,arm,fraction,masks,args):
    capacities=tuple(args.structural[b].groups for b in base.visits)
    units=[]
    for b in base.visits:
        gate=base.w[f"blocks.{b}.gate.weight"]
        down=base.w[f"blocks.{b}.down.weight"]
        units.append(GROUP*(2*gate.shape[1]+down.shape[0]))
    if len(set(units))!=1:
        raise ValueError("group count is not an equal physical work unit")
    if masks is None:
        if arm not in ("dense","dense_sham"):
            raise ValueError("missing execution masks")
        counts=capacities
    else:
        if len(masks)!=len(base.visits):
            raise ValueError("incomplete mask history")
        counts=[]
        for (b,ids),physical,n in zip(masks,base.visits,capacities):
            vals=ids.cpu().tolist()
            if b!=physical or vals!=sorted(set(vals)) or any(x<0 or x>=n for x in vals):
                raise ValueError("invalid physical group history")
            counts.append(len(vals))
        counts=tuple(counts)
    target=sum(capacities)
    if arm in ARMS:
        plan=args.plans[(ARMS[arm][0],fraction)]
        target=plan.budget
        if sum(counts)!=target or any(c not in ks for c,ks in zip(counts,plan.allowed)):
            raise ValueError("global work mismatch")
    elif arm=="certified":
        target=sum(counts)
    elif counts!=capacities:
        raise ValueError("mandatory dense work mismatch")
    return {"dense_ffn_weights_per_token":sum(capacities)*units[0],
            "active_ffn_weights_per_token":sum(counts)*units[0],
            "fraction_active":sum(counts)/sum(capacities),
            "active_groups":sum(counts),"target_groups":target,
            "counts_by_visit":list(counts),"weights_per_group":units[0]}


def timing_audit(model,masks):
    if isinstance(model,BudgetDecoder):
        if masks is None or tuple(model.allocated_counts)!=tuple(ids.numel() for _,ids in masks) or model.remaining:
            raise ValueError("timed allocation differs from qualified live counts")


def allocation_audit(rows,tasks,fractions):
    by={(r["root_id"],r["arm"],r["fraction"]):r for r in rows}
    failures=[]
    n=0
    for task in tasks:
        for f in fractions:
            for kind in ("loss","quad"):
                a=by.get((task.root_id,"static_"+kind,f))
                b=by.get((task.root_id,"online_expected_"+kind,f))
                if a is None or b is None:
                    failures.append({"root_id":task.root_id,"fraction":f,"kind":kind,"reason":"missing arm"})
                    continue
                n+=1
                if (a["active_masks"]!=b["active_masks"] or a["predicted_id"]!=b["predicted_id"]
                        or abs(a["choice_nll"]-b["choice_nll"])>1e-4
                        or abs(a["full_vocab_nll"]-b["full_vocab_nll"])>1e-4):
                    failures.append({"root_id":task.root_id,"fraction":f,"kind":kind,
                                     "reason":"expected-only online DP disagreed with static"})
    expected=len(tasks)*len(fractions)*2
    return {"checked":n,"expected":expected,"passed":n==expected and not failures,"failures":failures}


def save_policy(path,additive,within,anchors,plans,structural,meta):
    from safetensors.torch import save
    data={}
    for v,fit in additive.items():
        for k,t in vars(fit).items():
            data[f"additive.{v}.{k}"]=t.cpu().contiguous().clone()
        data[f"within.{v}"]=within[v].cpu().contiguous().clone()
        data[f"anchor.{v}"]=torch.tensor([anchors[v]],dtype=torch.float64)
    for b,p in structural.items():
        data[f"coords.{b}"]=p.coords.cpu().contiguous().clone()
    for (kind,f),p in plans.items():
        key=f"plan.{kind}.{f:g}"
        data[key+".future"]=p.future.contiguous().clone()
        for v,c in enumerate(p.curves):
            data[key+f".curve.{v}"]=c.contiguous().clone()
    blob=save(data,metadata={k:v if isinstance(v,str) else json.dumps(v) for k,v in meta.items()})
    with path.open("xb") as fh:
        fh.write(blob)
    return hashlib.sha256(blob).hexdigest(),len(blob)


@torch.inference_mode()
def run(args):
    import triton
    from .q4_kernel import launch,launch_swiglu
    from .q4_prefill_kernel import launch as gemm
    from .sparse_ffn_kernel import launch as active
    from .learned_routing import paired_summary
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(12,0):
        raise RuntimeError("local SM120 GPU required")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    calibration=load_tasks(args.calibration,args.calibration_sha,args.tokenizer_sha,
                           "calibration",args.max_roots)
    # Only singleton pair labels identify absolute per-group removal costs.
    args.drop_groups=1
    suffix_calls=len(calibration)*(len(VISITS)*args.pairs*3+args.audit_visits)
    if suffix_calls>args.max_suffix_calls:
        raise ValueError(f"planned suffix calls {suffix_calls} exceed cap")
    start=time.monotonic()
    with open_checkpoint(args.checkpoint,args.sha256) as reader:
        validate(reader)
        weights=make_packed_only(reader,"cuda")
    before=storage_bytes(weights)
    groups=regroup(weights,VISITS)
    if unique_storage_bytes(weights,groups)!=before:
        raise ValueError("changed packed storage")
    structural=build_policies(weights,VISITS,args.seed,args.sketch_width,args.representatives)
    args.structural=structural
    capacities=tuple(structural[b].groups for b in VISITS)
    units=[GROUP*(2*weights[f"blocks.{b}.gate.weight"].shape[1]+
                  weights[f"blocks.{b}.down.weight"].shape[0]) for b in VISITS]
    if len(set(units))!=1:
        raise ValueError("global group budget requires equal work per group")
    kwargs=dict(arm="swiglu",kernel=launch,swiglu_kernel=launch_swiglu,
                rows=args.rows,tile=args.tile,warps=args.warps)
    if args.tiled_prefill:
        kwargs.update(prefill_kernel=gemm,prefill_tile=(32,64,32,4),prefill_precision="tf32x3")
    grams={b:group_gram(weights[f"blocks.{b}.down.weight"]) for b in sorted(set(VISITS))}
    teacher=CausalTeacher(weights,groups,structural,grams,**kwargs)
    labels,audits=[],[]
    phis=[[] for _ in VISITS]
    meta={"experiment":"DG-SASS-01-M","checkpoint_sha256":args.sha256.lower(),
          "calibration_sha256":args.calibration_sha.lower(),"tokenizer_sha256":args.tokenizer_sha.lower(),
          "source_sha256":digest(__file__),"visits":list(VISITS),"capacities":list(capacities),
          "weights_per_group":units[0],"packed_weight_bytes":before,"seed":args.seed,
          "rounds":args.rounds,"sketch_width":args.sketch_width,"representatives":args.representatives,
          "count_step":args.count_step,"minimum_fraction":args.min_fraction,
          "pairs_per_visit":args.pairs,"drop_groups":1,"ridge_group":args.ridge_group,
          "ridge_feature":args.ridge_feature,"interaction_ridge":args.interaction_ridge,
          "suffix_calls_reserved":suffix_calls,
          "full_forward_audits_reserved":len(calibration)*(1+3*args.audit_visits),
          "extra_dense_captures_reserved":len(calibration),
          "calibration_root_order":[t.root_id for t in calibration],
          "learned_bpd_factorization":False,"confirmation_authorized":False}
    for i,task in enumerate(calibration):
        try:
            prepared=prepare_prefix(teacher,task,"cuda")
            rs,checks,features=collect_budget_root(teacher,task,prepared,i,args)
            if len(rs)!=len(VISITS)*args.pairs or len(features)!=len(VISITS):
                raise ValueError("incomplete budget calibration")
            for v,phi in enumerate(features):
                phis[v].append(phi)
            labels.extend(rs)
            audits.extend(checks)
            del prepared
        except Exception as exc:
            return {**meta,"evidence":"failed_or_blocked","calibration_labels":labels,
                    "suffix_audits":audits,"failures":[{"root_id":task.root_id,"error":repr(exc)}]}
    if {r["visit"] for r in audits if r["kind"]=="ab"}!=set(range(len(VISITS))):
        return {**meta,"evidence":"failed_or_blocked","calibration_labels":labels,
                "suffix_audits":audits,"failures":[{"error":"not every visit union audited"}]}
    del teacher,grams
    fits,signs,cov=fit_task_policies(labels,VISITS,{b:p.groups for b,p in structural.items()},
                                    args.ridge_group,args.ridge_feature,args.seed)
    additive=fits["loss_visit"]
    within=fit_interactions(labels,VISITS,args.interaction_ridge,signs)["interaction_visit"]
    anchors=anchored_offsets(labels,additive,VISITS)
    curves=expected_curves(phis,[t.family_id for t in calibration],additive,within,anchors)
    plans={(kind,f):make_plan(cs,capacities,f,args.count_step,args.min_fraction,args.seed)
           for kind,cs in curves.items() for f in args.fractions}
    args.plans=plans
    plan_meta={}
    for (kind,f),plan in plans.items():
        plan_meta[f"{kind}/{f:g}"]={"budget_groups":plan.budget,"uniform":list(plan.uniform),
            "allowed":[list(ks) for ks in plan.allowed],"static":list(plan.static),
            "shuffled":list(plan.shuffled),"expected_objective":{
                "uniform":sum(float(c[k]) for c,k in zip(plan.curves,plan.uniform)),
                "static":sum(float(c[k]) for c,k in zip(plan.curves,plan.static)),
                "shuffled":sum(float(c[k]) for c,k in zip(plan.curves,plan.shuffled))}}
    meta["plans"]=plan_meta
    meta["absolute_anchors"]={str(v):x for v,x in anchors.items()}
    policy_sha,policy_bytes=save_policy(args.policy_out,additive,within,anchors,plans,structural,meta)
    del phis
    torch.cuda.synchronize()
    calibration_seconds=time.monotonic()-start
    # Freeze all models, anchors, expected curves and schedules before opening dev.
    development=load_tasks(args.development,args.development_sha,args.tokenizer_sha,
                           "development",args.max_roots)
    disjoint(calibration,development)
    additive={v:LossFit(m.bias.cuda(),m.coef.cuda()) for v,m in additive.items()}
    within={v:m.cuda() for v,m in within.items()}
    runtime={key:RuntimePlan(p,"cuda") for key,p in plans.items()}
    base=FusedDecoder(weights,groups,**kwargs)
    def make(arm,fraction,mode):
        if arm in ("dense","dense_sham"):
            return base
        kw=dict(fraction=fraction,mode=mode,active_kernel=active,**kwargs)
        if arm in ARMS:
            return BudgetDecoder(weights,groups,structural,additive,within,anchors,
                runtime[(ARMS[arm][0],fraction)],selector=arm,rounds=args.rounds,**kw)
        return ConditionalDecoder(weights,groups,structural,policy=arm,**kw)
    jobs=[(a,1.) for a in CONTROLS]+[(a,f) for a in ARMS for f in args.fractions]
    result=evaluate(base,make,development,jobs,args,primary="online_quad",comparators=tuple(ARMS),
                    work_fn=mask_work,timing_audit=timing_audit)
    # Allocation-only contrasts hold the within-visit selector fixed.
    complete={}
    for a,f in jobs:
        rows=[r for r in result["rows"] if r["arm"]==a and r["fraction"]==f]
        if len(rows)==len(development):
            complete[(a,f)]=rows
    contrasts={}
    for f in args.fractions:
        for kind in ("loss","quad"):
            for a,b in (("static","uniform"),("static","static_shuffled"),
                        ("online","static"),("online","online_expected"),
                        ("online_expected","static")):
                ca,cb=f"{a}_{kind}",f"{b}_{kind}"
                if (ca,f) in complete and (cb,f) in complete:
                    contrasts[f"{ca}/{f:g} vs {cb}/{f:g}"]=paired_summary(complete[ca,f],complete[cb,f])
    audit=allocation_audit(result["rows"],development,args.fractions)
    if not audit["passed"]:
        result["descriptive_frontier"]=[]
    return {**meta,"evidence":"exposed_development_only" if result["controls_complete"] and audit["passed"] else "failed_or_blocked",
            "development_sha256":args.development_sha.lower(),"policy_sha256":policy_sha,"policy_bytes":policy_bytes,
            "gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"triton":triton.__version__,
            "cuda":torch.version.cuda,"calibration_seconds":calibration_seconds,
            "calibration_roots":len(calibration),"calibration_families":len({t.family_id for t in calibration}),
            "development_roots":len(development),"development_families":len({t.family_id for t in development}),
            "calibration_labels":labels,"suffix_audits":audits,"coverage":cov,
            "allocation_audit":audit,"allocation_only_contrasts":contrasts,
            "dependency_sha256":{n:digest(Path(__file__).with_name(n)) for n in
              ("interaction_routing.py","task_loss_routing.py","learned_routing.py","conditional.py",
               "native_decode.py","graph_decode.py","fusion.py","q4_decode.py","q4_kernel.py",
               "q4_projection.py","q4_prefill_kernel.py","sparse_ffn_kernel.py","checkpoint.py")},
            "jobs":[{"arm":a,"fraction":f} for a,f in jobs],**result}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","calibration","development","policy-out","out"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("sha256","calibration-sha","development-sha","tokenizer-sha"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--fractions",type=float,nargs="+",default=[.5,.75,.875])
    p.add_argument("--count-step",type=int,default=4)
    p.add_argument("--min-fraction",type=float,default=.25)
    p.add_argument("--pairs",type=int,default=3)
    p.add_argument("--audit-visits",type=int,default=3)
    p.add_argument("--ridge-group",type=float,default=.01)
    p.add_argument("--ridge-feature",type=float,default=.1)
    p.add_argument("--interaction-ridge",type=float,default=.1)
    p.add_argument("--seed",type=int,default=1705)
    p.add_argument("--rounds",type=int,default=2)
    p.add_argument("--sketch-width",type=int,default=32)
    p.add_argument("--representatives",type=int,default=2)
    p.add_argument("--max-roots",type=int,default=32)
    p.add_argument("--max-suffix-calls",type=int,default=20000)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--rows",type=int,choices=[1,2,4,8],default=4)
    p.add_argument("--tile",type=int,choices=[128,256,512],default=256)
    p.add_argument("--warps",type=int,choices=[4,8],default=4)
    p.add_argument("--tiled-prefill",action="store_true")
    a=p.parse_args()
    if (a.out.exists() or a.policy_out.exists() or a.out.resolve()==a.policy_out.resolve()
            or a.calibration.resolve()==a.development.resolve() or not 8<=a.max_roots<=512
            or not 1<=a.pairs<=16 or not 3<=a.audit_visits<=24 or not 1<=a.rounds<=8
            or not 1<=a.count_step<=32 or not 0<a.min_fraction<=min(a.fractions)
            or a.max_suffix_calls<1 or a.repeats<3 or not 1<=a.sketch_width<=2048
            or not 1<=a.representatives<=GROUP or any(not 0<f<1 for f in a.fractions)
            or len(set(a.fractions))!=len(a.fractions)
            or any(not math.isfinite(v) or v<=0 for v in
                   (a.ridge_group,a.ridge_feature,a.interaction_ridge))):
        p.error("invalid bounded campaign or existing output")
    try:
        result=run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment":"DG-SASS-01-M","evidence":"failed_or_blocked",
                       "error":repr(exc),"source_sha256":digest(__file__)},f,indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    if result["evidence"]=="failed_or_blocked" or result.get("failures"):
        raise SystemExit(2)


if __name__=="__main__":
    main()
