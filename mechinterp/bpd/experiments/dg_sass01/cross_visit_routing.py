"""DG-SASS-01-L: directed cross-visit FFN interactions, development only.

The late predictor observes the live state plus a summary of the earlier
removed groups of the same physical block. No confirmation data or BPD
factorization claim. Local SHA-locked inputs only.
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

import torch

from .bench import digest
from .checkpoint import VISITS, open_checkpoint, validate
from .conditional import ConditionalDecoder, GROUP, build_policies
from .fusion import FusedDecoder, regroup, unique_storage_bytes
from .graph_decode import make_packed_only
from .interaction_routing import (DIM, InteractionDecoder, augment, collect_root,
    complement, fit_interactions, interaction_select, removal_objective)
from .learned_routing import (LearnedDecoder, disjoint, fit_policies, group_gram,
    load_tasks, prepare_prefix, to_device)
from .q4_decode import storage_bytes
from .task_loss_routing import (CONTROLS, FEATURE_NAMES, CausalTeacher, LossDecoder,
    LossFit, choice_loss, drop_activation, evaluate, fit_task_policies,
    group_features, label_audit, root_seed)

CROSS = ("cross_visit", "cross_pooled", "cross_zero", "cross_sign_sham",
         "cross_wrong_history", "cross_raw")
APPROX = ("random", "static", "sketch", "energy_visit", "loss_visit",
          "interaction_visit", *CROSS)


def repeated_edges(visits):
    """Previous occurrence -> next occurrence of one physical block."""
    previous, edges = {}, []
    for j, b in enumerate(visits):
        if b in previous:
            edges.append((previous[b], j))
        previous[b] = j
    return tuple(edges)


def cross_samples(groups, dose, pairs, seed):
    """Balanced same-group and disjoint-group late interventions."""
    if not 1 <= dose <= groups//2 or pairs < 1:
        raise ValueError("invalid cross-visit dose")
    rng = random.Random(seed)
    result = []
    for _ in range(pairs):
        ids = rng.sample(range(groups), 2*dose)
        a, other = tuple(sorted(ids[:dose])), tuple(sorted(ids[dose:]))
        result.append((a, a, other))
    return result


@dataclass
class LateState:
    physical: int
    residual: torch.Tensor
    activation: torch.Tensor
    phi: torch.Tensor


class CrossTeacher(CausalTeacher):
    """Earlier suffix with a captured later FFN boundary; joint replay from it."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cross_plan = None
        self.cross_cursor = 0
        self.capture_at = None
        self.late_state = None

    def residual_ffn(self, x, physical):
        if self.cross_plan is None:
            return super().residual_ffn(x, physical)
        j = self.cross_cursor
        if j >= len(self.visits) or self.visits[j] != physical or x.numel() != self.width:
            raise ValueError("cross-visit replay order mismatch")
        self.cross_cursor += 1
        if j != self.capture_at and j not in self.cross_plan:
            return super().residual_ffn(x, physical)
        z = self.norm(x, self.w[f"blocks.{physical}.n2.weight"])
        a = self.project_swiglu(z, physical)
        if j == self.capture_at:
            self.late_state = LateState(physical, x.detach().clone(), a.detach().clone(),
                                        group_features(z, self.structural[physical]).cpu())
        a = drop_activation(a, self.cross_plan.get(j, ()))
        return x + self.lin(a, self.w[f"blocks.{physical}.down.weight"]).float()

    def _suffix(self, prepared, state, visit, drop):
        if state.physical != self.visits[visit]:
            raise ValueError("snapshot physical block mismatch")
        x = state.residual + self.lin(drop_activation(state.activation, drop),
                                    self.w[f"blocks.{state.physical}.down.weight"]).float()
        table = self.rotary(prepared.n, 1)
        for j in range(visit+1, len(self.visits)):
            x = self.block(x, self.visits[j], prepared.n, table, prepared.cache[j])
        return self.lin(self.norm(x, self.w["norm.weight"]), self.w["embed.weight"]).float().cpu()

    def _check_edge(self, early, late):
        if (early, late) not in repeated_edges(self.visits):
            raise ValueError("unregistered repeated-block edge")
        if self.cross_plan is not None or self.snapshots is not None or self.intervention is not None:
            raise ValueError("nested intervention")

    def early_suffix(self, prepared, snapshots, early, late, drop):
        self._check_edge(early, late)
        self.cross_plan, self.cross_cursor = {}, early+1
        self.capture_at, self.late_state = late, None
        try:
            logits = self._suffix(prepared, snapshots[early], early, drop)
            if self.cross_cursor != len(self.visits) or self.late_state is None:
                raise ValueError("incomplete early suffix")
            return logits, self.late_state
        finally:
            self.cross_plan, self.cross_cursor = None, 0
            self.capture_at, self.late_state = None, None

    def late_suffix(self, prepared, state, late, drop):
        if self.cross_plan is not None:
            raise ValueError("active cross plan")
        return self._suffix(prepared, state, late, drop)

    def full_cross(self, prepared, early, late, a, b):
        self._check_edge(early, late)
        self.cross_plan, self.cross_cursor = {early:a, late:b}, 0
        try:
            logits = self.forward(prepared.last_token, start=prepared.n, cache=prepared.cache)
            if self.cross_cursor != len(self.visits):
                raise ValueError("incomplete cross full forward")
            return logits.cpu()
        finally:
            self.cross_plan, self.cross_cursor = None, 0


def collect_cross(teacher, task, prepared, index, args, *, development=False):
    dense, snapshots = teacher.capture_dense(prepared)
    l0 = choice_loss(dense, task)
    edges = repeated_edges(teacher.visits)
    audit_edges = {edges[(index*args.audit_edges+i)%len(edges)]
                   for i in range(min(args.audit_edges,len(edges)))}
    rows, audits = [], []
    doses = args.diagnostic_doses if development else [args.cross_dose]
    pairs = args.dev_cross_pairs if development else args.cross_pairs
    for early, late in edges:
        s, t = snapshots[early], snapshots[late]
        if s.group_x.shape != t.group_x.shape:
            raise ValueError("repeated block geometry changed")
        for d in doses:
            seed = root_seed(task.root_id, late, args.seed+(2000003+d if development else 700001))
            for i,(a,same,other) in enumerate(cross_samples(s.group_x.shape[0],d,pairs,seed)):
                early_logits, cond = teacher.early_suffix(prepared,snapshots,early,late,a)
                la = choice_loss(early_logits,task)
                audit = not development and i==0 and (early,late) in audit_edges
                if audit:
                    for kind, ref in (
                        ("early_full",teacher.full_cross(prepared,early,late,a,())),
                        ("conditional_no_drop",teacher.late_suffix(prepared,cond,late,())),
                    ):
                        audits.append({"root_id":task.root_id,"early":early,"late":late,
                                       "kind":kind,**label_audit(early_logits,ref,task)})
                for relation,b in (("same",same),("disjoint",other)):
                    late_logits = teacher.suffix_drop(prepared,snapshots,late,b)
                    joint_logits = teacher.late_suffix(prepared,cond,late,b)
                    if audit:
                        audits.append({"root_id":task.root_id,"early":early,"late":late,
                            "kind":"joint_"+relation,**label_audit(joint_logits,
                                teacher.full_cross(prepared,early,late,a,b),task)})
                    lb,lab = choice_loss(late_logits,task),choice_loss(joint_logits,task)
                    raw = lab-la-lb+l0
                    rows.append({"root_id":task.root_id,"family_id":task.family_id,
                        "early":early,"late":late,"physical":s.physical,"pair":i,
                        "dose":d,"relation":relation,"drop_a":list(a),"drop_b":list(b),
                        "loss_0":l0,"loss_a":la,"loss_b":lb,"loss_ab":lab,
                        "raw_interaction":raw,"raw_target":raw/(d*d),
                        "early_phi":s.group_x[list(a)].tolist(),
                        "late_dense_phi":t.group_x[list(b)].tolist(),
                        "late_cond_phi":cond.phi[list(b)].tolist()})
    return rows,audits


def design(row):
    a = augment(torch.tensor(row["early_phi"],dtype=torch.float64)).mean(0)
    b = augment(torch.tensor(row["late_cond_phi"],dtype=torch.float64)).mean(0)
    d = row["dose"]
    overlap = len(set(row["drop_a"]) & set(row["drop_b"]))/(d*d)
    return torch.cat((torch.outer(a,b).flatten(),a.new_tensor([overlap])))


def state_shift(row, additive, within):
    """Change already implied by evaluating the frozen late model on live state."""
    d = row["dose"]
    dense = torch.tensor(row["late_dense_phi"])
    cond = torch.tensor(row["late_cond_phi"])
    cost = additive[row["late"]]
    matrix = within[row["late"]]
    ids = torch.arange(d)
    # Same group biases cancel. The pair term is zero at d=1.
    def objective(phi):
        psi = augment(phi)
        c = cost.bias[torch.tensor(row["drop_b"])] + phi@cost.coef
        return removal_objective(c,psi,matrix,ids)
    return float(objective(cond)-objective(dense))


def residualize(rows, additive, within):
    for row in rows:
        shift = state_shift(row,additive,within)
        row["state_shift"] = shift
        row["target"] = (row["raw_interaction"]-shift)/(row["dose"]**2)
        if not math.isfinite(row["target"]):
            raise ValueError("nonfinite residualized target")


@dataclass
class CrossFit:
    matrix: torch.Tensor
    overlap: torch.Tensor

    def predict(self,row):
        theta = torch.cat((self.matrix.flatten(),self.overlap.reshape(1))).double()
        return float(design(row)@theta)


def fit_cross(rows,ridge,*,raw=False,signs=None):
    if not math.isfinite(ridge) or ridge<=0:
        raise ValueError("invalid ridge")
    counts = {}
    for row in rows:
        counts[row["family_id"]] = counts.get(row["family_id"],0)+1
    if len(counts)<2:
        raise ValueError("need at least two calibration families")
    x = torch.stack([design(row) for row in rows])
    key = "raw_target" if raw else "target"
    y = torch.tensor([row[key]*(1 if signs is None else signs[row["family_id"]])
                      for row in rows],dtype=torch.float64)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("nonfinite cross fit")
    w = torch.tensor([1./counts[row["family_id"]] for row in rows],dtype=torch.float64)
    w /= w.sum()
    theta = torch.linalg.solve(x.T@(x*w[:,None])+ridge*torch.eye(x.shape[1],dtype=x.dtype),
                               x.T@(y*w)).float()
    return CrossFit(theta[:-1].reshape(DIM,DIM),theta[-1:])


def fit_crosses(rows,visits,ridge,signs):
    late = [b for _,b in repeated_edges(visits)]
    per = {j:fit_cross([r for r in rows if r["late"]==j],ridge) for j in late}
    raw = {j:fit_cross([r for r in rows if r["late"]==j],ridge,raw=True) for j in late}
    sham = {j:fit_cross([r for r in rows if r["late"]==j],ridge,signs=signs) for j in late}
    zero = {j:CrossFit(torch.zeros_like(m.matrix),torch.zeros_like(m.overlap)) for j,m in per.items()}
    pooled = fit_cross(rows,ridge)
    return {"cross_visit":per,"cross_pooled":{j:pooled for j in late},
            "cross_zero":zero,"cross_sign_sham":sham,"cross_raw":raw}


def history(phi,keep,count,wrong=False):
    n = phi.shape[0]
    if count!=keep.numel() or not 1<=count<=n:
        raise ValueError("invalid history geometry")
    drop = complement(keep,n,n-count) if count<n else keep[:0]
    if wrong:
        drop = (drop+1)%n
    psi = augment(phi)
    indicator = torch.zeros(n,dtype=phi.dtype,device=phi.device)
    indicator.index_fill_(0,drop,1.)
    return psi.index_select(0,drop).sum(0),indicator


def correction(phi,previous,fit):
    s,indicator = previous
    return augment(phi)@(s@fit.matrix)+indicator*fit.overlap


class CrossDecoder(ConditionalDecoder):
    """Online correction using only earlier selected masks and group features."""

    def __init__(self,weights,groups,structural,additive,within,cross,*,selector,rounds=2,**kwargs):
        super().__init__(weights,groups,structural,policy="sketch",**kwargs)
        if selector not in CROSS:
            raise ValueError("unknown cross arm")
        self.additive,self.within,self.cross = additive,within,cross
        self.selector,self.rounds = selector,rounds
        self.parent = {j:i for i,j in repeated_edges(self.visits)}
        self.senders = set(self.parent.values())
        self.history = {}

    def choose_ids(self,z,physical,count):
        v = self.cursor%len(self.visits)
        if v==0:
            self.history.clear()
        if self.visits[v]!=physical:
            raise ValueError("cross selector visit order")
        phi = group_features(z,self.policies[physical])
        cost = self.additive[v].scores(phi)
        if v in self.parent:
            prev = self.history[self.parent[v]]
            model = self.cross["cross_visit" if self.selector=="cross_wrong_history" else self.selector][v]
            cost = cost+correction(phi,prev,model)
        keep = interaction_select(cost,phi,self.within[v],count,self.rounds)
        if v in self.senders:
            self.history[v] = history(phi,keep,count,wrong=self.selector=="cross_wrong_history")
        return keep


def diagnose(rows,cross,floor=4e-4):
    """Family-weighted error of the extra correction, by dose and relation."""
    by = {}
    arms = [a for a in CROSS if a!="cross_wrong_history"]
    for r in rows:
        r["predictions"] = {a:cross[a][r["late"]].predict(r) for a in arms}
        by.setdefault((r["dose"],r["relation"],r["family_id"]),[]).append(r)
    cells = {}
    for (d,relation,f),rs in sorted(by.items()):
        # Screen the residual correction in unnormalized NLL units.
        resolved = [r for r in rs if abs(r["target"]*d*d)>floor]
        metrics = {}
        for a in arms:
            err = [r["predictions"][a]-r["target"] for r in rs]
            metrics[a] = {"mse":sum(v*v for v in err)/len(err),"mae":sum(abs(v) for v in err)/len(err),
                "sign_accuracy":sum(1. if r["predictions"][a]*r["target"]>0 else
                    .5 if r["predictions"][a]==0 else 0. for r in resolved)/len(resolved) if resolved else None}
        cells.setdefault(f"{d}/{relation}",[]).append({"family_id":f,"n_pairs":len(rs),
            "resolved_pairs":len(resolved),"metrics":metrics,
            "mean_abs_raw_interaction":sum(abs(r["raw_interaction"]) for r in rs)/len(rs),
            "mean_abs_state_shift":sum(abs(r["state_shift"]) for r in rs)/len(rs)})
    out = {}
    for key,fs in cells.items():
        summary = {}
        for a in arms:
            valid = [f["metrics"][a]["sign_accuracy"] for f in fs if f["metrics"][a]["sign_accuracy"] is not None]
            summary[a] = {"family_mean_mse":sum(f["metrics"][a]["mse"] for f in fs)/len(fs),
                          "family_mean_mae":sum(f["metrics"][a]["mae"] for f in fs)/len(fs),
                          "family_mean_sign_accuracy":sum(valid)/len(valid) if valid else None,
                          "resolved_families":len(valid)}
        out[key] = {"families":fs,"n_families":len(fs),"n_pairs":sum(f["n_pairs"] for f in fs),
                    "resolved_pairs":sum(f["resolved_pairs"] for f in fs),"summary":summary}
    return {"residual_tie_floor":floor,"cells":out}


def save_models(path,energy,additive,within,cross,structural,meta):
    from safetensors.torch import save
    data = {}
    for prefix,models in (("energy",energy),("additive",additive),("cross",cross)):
        for arm,fits in models.items():
            for i,fit in fits.items():
                for name,t in vars(fit).items():
                    # Pooled fits can alias; serialize independent tensors.
                    data[f"{prefix}.{arm}.{i}.{name}"] = t.cpu().contiguous().clone()
    for arm,fits in within.items():
        for i,m in fits.items():
            data[f"within.{arm}.{i}"] = m.cpu().contiguous().clone()
    for b,p in structural.items():
        data[f"coords.{b}"] = p.coords.cpu().contiguous().clone()
    blob = save(data,metadata={k:v if isinstance(v,str) else json.dumps(v) for k,v in meta.items()})
    with path.open("xb") as f:
        f.write(blob)
    return hashlib.sha256(blob).hexdigest(),len(blob)
