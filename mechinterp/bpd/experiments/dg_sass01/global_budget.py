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
