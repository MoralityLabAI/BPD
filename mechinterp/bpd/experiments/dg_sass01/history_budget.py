"""DG-SASS-01-N: exact-budget, history-conditioned recurrent FFN allocation.

Development only. Combine M's absolute anchors with L's directed history
correction; optionally replan expected future curves using committed masks.
No future activations, calibration on development, or confirmation access.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from .bench import digest
from .checkpoint import VISITS, open_checkpoint, validate
from .conditional import ConditionalDecoder, GROUP, build_policies
from .cross_visit_routing import (CrossTeacher, CrossFit, collect_cross, correction,
    fit_crosses, history, repeated_edges, residualize)
from .fusion import FusedDecoder, regroup, unique_storage_bytes
from .global_budget import (BudgetDecoder, RuntimePlan, anchored_offsets,
    collect_budget_root, cost_curve, expected_curves, make_plan, mask_work, timing_audit)
from .graph_decode import make_packed_only
from .interaction_routing import augment, fit_interactions, interaction_select
from .learned_routing import disjoint, group_gram, load_tasks, prepare_prefix, paired_summary
from .q4_decode import storage_bytes
from .task_loss_routing import (CONTROLS, FEATURE_NAMES, LossFit, evaluate,
    fit_task_policies, group_features)

BASE_ARMS=("uniform_random","uniform_loss","uniform_quad","static_quad",
           "online_expected_quad","online_quad")
# (count allocator, history predictor, shifted-history control)
HISTORY_ARMS={
    "history_uniform":("uniform","cross_visit",False),
    "history_static":("static","cross_visit",False),
    "history_online":("online","cross_visit",False),
    "history_online_zero":("online","cross_zero",False),
    "history_forecast":("forecast","cross_visit",False),
    "history_forecast_zero":("forecast","cross_zero",False),
    "history_forecast_wrong":("forecast","cross_visit",True),
    "history_forecast_sign":("forecast","cross_sign_sham",False),
}
APPROX=BASE_ARMS+tuple(HISTORY_ARMS)


@dataclass
class Moments:
    # Indexed by retained count k: expected sum of dropped psi,
    # and expected inclusion of each physical group in the drop set.
    psi: torch.Tensor
    inclusion: torch.Tensor


def expected_moments(phis,families,additive,visits):
    """Family-weighted nested-mask moments, calibration only.

    The drop masks are ranked by the uncorrected additive score.
    They do not anticipate future live features or a future mask change.
    """
    if not families or len(phis)!=len(visits):
        raise ValueError("invalid moment calibration geometry")
    counts={}
    for f in families:
        counts[f]=counts.get(f,0)+1
    weights=[1./(len(counts)*counts[f]) for f in families]
    out={}
    for _,v in repeated_edges(visits):
        rows=phis[v]
        if len(rows)!=len(families):
            raise ValueError("unaligned moment calibration")
        n=rows[0].shape[0]
        sums=torch.zeros((n+1,augment(rows[0]).shape[1]),dtype=torch.float64)
        incl=torch.zeros((n+1,n),dtype=torch.float64)
        for phi,w in zip(rows,weights):
            order=torch.argsort(additive[v].scores(phi),stable=True)
            psi=augment(phi).index_select(0,order).double()
            prefix=torch.cat((psi.new_zeros((1,psi.shape[1])),psi.cumsum(0)),dim=0).flip(0)
            rank=torch.empty(n,dtype=torch.long)
            rank[order]=torch.arange(n)
            selected=rank[None,:]<(n-torch.arange(n+1))[:,None]
            sums+=w*prefix
            incl+=w*selected.double()
        if not torch.isfinite(sums).all() or not torch.isfinite(incl).all():
            raise ValueError("nonfinite expected moments")
        out[v]=Moments(sums,incl)
    return out


def expected_correction(moments,previous,fit):
    """Expected cross term for a fixed future nested drop-mask family."""
    s,indicator=previous
    return (moments.psi@(s.double()@fit.matrix.double())
            + (moments.inclusion@indicator.double())*fit.overlap.double())


class ForecastRuntime(RuntimePlan):
    """GPU-compatible vectorized Bellman updates for already known histories.

    Keep the original M feasibility table; only costs change. Recompute
    the affected suffix from the last pending late visit. The current
    count is chosen on the host exactly once, as in Stage M.
    """

    def __init__(self,plan,device,moments):
        super().__init__(plan,device)
        self.moments={v:Moments(m.psi.to(device),m.inclusion.to(device))
                      for v,m in moments.items()}
        # Precompute allowed-count transitions. No dynamic-shape index
        # extraction and no per-transition host synchronization.
        states=torch.arange(plan.budget+1,device=device,dtype=torch.long)
        self.transitions=[]
        for choices in self.allowed:
            idx=states[None,:]-choices[:,None]
            self.transitions.append((idx.clamp(0,plan.budget),idx>=0))

    def step_value(self,v,tail,curve):
        idx,valid=self.transitions[v]
        choices=self.allowed[v]
        values=curve.index_select(0,choices)[:,None]+tail[idx]
        return values.masked_fill(~valid,float("inf")).amin(dim=0)

    def future_value(self,v,parent,histories,models):
        # Only already chosen early masks can affect this forecast.
        # In particular, do not insert a hypothetical current mask.
        pending={j:expected_correction(self.moments[j],histories[i],models[j])
                 for j,i in parent.items() if j>v and i<v and i in histories}
        if not pending:
            return self.future[v+1]
        end=max(pending)
        tail=self.future[end+1]
        for j in range(end,v,-1):
            curve=self.curves[j]
            if j in pending:
                curve=curve+pending[j]
            tail=self.step_value(j,tail,curve)
        return tail

    def choose_forecast(self,v,remaining,live,parent,histories,models):
        p=self.plan
        if not 0<=remaining<=p.budget or live.shape!=(p.capacities[v]+1,):
            raise ValueError("invalid forecast budget state")
        choices=self.allowed[v]
        tail=remaining-choices
        future=self.future_value(v,parent,histories,models)
        values=live.index_select(0,choices)+future.index_select(0,tail.clamp(0,p.budget))
        values=values.masked_fill((tail<0)|(tail>p.budget),float("inf"))
        idx=int(values.argmin().item())
        count=p.allowed[v][idx]
        if count>remaining or not math.isfinite(float(p.future[v+1,remaining-count])):
            raise ValueError("forecast infeasible continuation")
        return count


class HistoryBudgetDecoder(BudgetDecoder):
    def __init__(self,weights,groups,structural,additive,within,anchors,runtime,cross,*,selector,**kwargs):
        super().__init__(weights,groups,structural,additive,within,anchors,runtime,
                         selector=selector,**kwargs)
        if selector not in HISTORY_ARMS:
            raise ValueError("unknown history-budget arm")
        self.cross=cross
        self.parent={j:i for i,j in repeated_edges(self.visits)}
        self.senders=set(self.parent.values())
        self.histories={}

    def select_groups(self,z,physical):
        v=self.cursor
        p=self.runtime.plan
        if v==0:
            self.remaining=p.budget
            self.allocated_counts=[]
            self.histories.clear()
        if v>=len(self.visits) or self.visits[v]!=physical:
            raise ValueError("history budget visit order mismatch")
        if self.replay is not None:
            # Replay exact masks; no counterfactual selection from shadow states.
            return super().select_groups(z,physical)
        allocator,kind,wrong=HISTORY_ARMS[self.selector]
        models=self.cross[kind]
        phi=group_features(z,self.policies[physical])
        raw=self.additive[v].scores(phi)
        if v in self.parent:
            raw=raw+correction(phi,self.histories[self.parent[v]],models[v])
        matrix=self.within[v]
        if allocator=="uniform":
            count=p.uniform[v]
        elif allocator=="static":
            count=p.static[v]
        else:
            live=cost_curve(raw+self.anchors[v],phi,matrix)
            if allocator=="forecast":
                count=self.runtime.choose_forecast(v,self.remaining,live,self.parent,
                                                   self.histories,models)
            else:
                count=self.runtime.choose(v,self.remaining,live)
        ids=interaction_select(raw,phi,matrix,count,self.rounds)
        if v in self.senders:
            self.histories[v]=history(phi,ids,count,wrong=wrong)
        tail=self.remaining-count
        if (count not in p.allowed[v] or tail<0
                or not math.isfinite(float(p.future[v+1,tail]))):
            raise ValueError("history allocation violates exact budget")
        self.remaining=tail
        self.allocated_counts.append(count)
        if v==len(self.visits)-1 and tail!=0:
            raise ValueError("unspent history budget")
        return count,ids


def work_audit(base,arm,fraction,masks,args):
    # All new arms share M's quadratic count lattice.
    return mask_work(base,"online_quad" if arm in HISTORY_ARMS else arm,fraction,masks,args)


def zero_audit(rows,tasks,fractions):
    by={(r["root_id"],r["arm"],r["fraction"]):r for r in rows}
    pairs=(("static_quad","online_expected_quad"),
           ("online_quad","history_online_zero"),
           ("online_quad","history_forecast_zero"))
    failures=[]
    n=0
    for t in tasks:
        for f in fractions:
            for a,b in pairs:
                x,y=by.get((t.root_id,a,f)),by.get((t.root_id,b,f))
                if x is None or y is None:
                    failures.append({"root_id":t.root_id,"fraction":f,"pair":[a,b],"reason":"missing arm"})
                    continue
                n+=1
                if (x["active_masks"]!=y["active_masks"] or x["predicted_id"]!=y["predicted_id"]
                        or abs(x["choice_nll"]-y["choice_nll"])>1e-4
                        or abs(x["full_vocab_nll"]-y["full_vocab_nll"])>1e-4):
                    failures.append({"root_id":t.root_id,"fraction":f,"pair":[a,b],
                                     "reason":"zero-control mismatch"})
    expected=len(tasks)*len(fractions)*len(pairs)
    return {"checked":n,"expected":expected,"passed":not failures and n==expected,"failures":failures}


def save_policy(path,additive,within,anchors,cross,moments,plans,structural,meta):
    from safetensors.torch import save
    data={}
    for v,m in additive.items():
        for k,t in vars(m).items():
            data[f"additive.{v}.{k}"]=t.cpu().contiguous().clone()
        data[f"within.{v}"]=within[v].cpu().contiguous().clone()
        data[f"anchor.{v}"]=torch.tensor([anchors[v]],dtype=torch.float64)
    for arm,models in cross.items():
        for v,m in models.items():
            for k,t in vars(m).items():
                data[f"cross.{arm}.{v}.{k}"]=t.cpu().contiguous().clone()
    for v,m in moments.items():
        data[f"moments.{v}.psi"]=m.psi.contiguous().clone()
        data[f"moments.{v}.inclusion"]=m.inclusion.contiguous().clone()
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
