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


def zero_control_audit(rows,development,fractions):
    """Matched history-overhead control must preserve Stage K decisions."""
    by={(r["root_id"],r["arm"],r["fraction"]):r for r in rows}
    failures=[]
    checks=0
    for task in development:
        for fraction in fractions:
            a=by.get((task.root_id,"interaction_visit",fraction))
            b=by.get((task.root_id,"cross_zero",fraction))
            if a is None or b is None:
                failures.append({"root_id":task.root_id,"fraction":fraction,"reason":"missing arm"})
                continue
            checks+=1
            if (a["active_masks"]!=b["active_masks"] or a["predicted_id"]!=b["predicted_id"]
                    or abs(a["choice_nll"]-b["choice_nll"])>1e-4
                    or abs(a["full_vocab_nll"]-b["full_vocab_nll"])>1e-4):
                failures.append({"root_id":task.root_id,"fraction":fraction,
                                 "reason":"zero history correction changed decision"})
    return {"checked":checks,"expected":len(development)*len(fractions),
            "passed":not failures and checks==len(development)*len(fractions),
            "failures":failures}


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


@torch.inference_mode()
def run(args):
    import triton
    from .q4_kernel import launch,launch_swiglu
    from .q4_prefill_kernel import launch as gemm
    from .sparse_ffn_kernel import launch as active
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(12,0):
        raise RuntimeError("local SM120 GPU required")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    calibration=load_tasks(args.calibration,args.calibration_sha,args.tokenizer_sha,
                           "calibration",args.max_roots)
    edges=repeated_edges(VISITS)
    if not edges:
        raise ValueError("no repeated-block edges")
    # Stage K: three suffix interventions per pair, one no-drop suffix
    # per audited visit. Stage L: early suffix plus two late-only and
    # two joint suffixes per cross sample, one conditional-no-drop audit.
    cal_suffix=len(calibration)*(len(VISITS)*args.pairs*3+args.audit_visits
                                 +len(edges)*args.cross_pairs*5+args.audit_edges)
    dev_suffix=args.max_roots*len(edges)*args.dev_cross_pairs*len(args.diagnostic_doses)*5
    budget=cal_suffix+dev_suffix
    full_audits=len(calibration)*(1+3*args.audit_visits+3*args.audit_edges)
    if budget>args.max_suffix_calls:
        raise ValueError(f"planned suffix calls {budget} exceed cap {args.max_suffix_calls}")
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
    if any(2*d>min(p.groups for p in structural.values())
           for d in (args.drop_groups,args.cross_dose,*args.diagnostic_doses)):
        raise ValueError("dose exceeds disjoint group capacity")
    kwargs=dict(arm="swiglu",kernel=launch,swiglu_kernel=launch_swiglu,
                rows=args.rows,tile=args.tile,warps=args.warps)
    if args.tiled_prefill:
        kwargs.update(prefill_kernel=gemm,prefill_tile=(32,64,32,4),prefill_precision="tf32x3")
    grams={b:group_gram(weights[f"blocks.{b}.down.weight"]) for b in sorted(set(VISITS))}
    teacher=CrossTeacher(weights,groups,structural,grams,**kwargs)
    samples=[[] for _ in VISITS]
    within_labels,cross_labels,within_audits,cross_audits,diag=[],[],[],[],[]
    meta={"experiment":"DG-SASS-01-L","checkpoint_sha256":args.sha256.lower(),
          "calibration_sha256":args.calibration_sha.lower(),"tokenizer_sha256":args.tokenizer_sha.lower(),
          "source_sha256":digest(__file__),"visits":list(VISITS),"edges":[list(e) for e in edges],
          "packed_weight_bytes":before,"seed":args.seed,"rounds":args.rounds,
          "sketch_width":args.sketch_width,"representatives":args.representatives,
          "within_pairs":args.pairs,"within_dose":args.drop_groups,
          "cross_pairs":args.cross_pairs,"cross_dose":args.cross_dose,
          "dev_cross_pairs":args.dev_cross_pairs,"diagnostic_doses":args.diagnostic_doses,
          "ridge_group":args.ridge_group,"ridge_feature":args.ridge_feature,
          "energy_ridge":args.energy_ridge,"interaction_ridge":args.interaction_ridge,
          "cross_ridge":args.cross_ridge,"feature_names":list(FEATURE_NAMES),
          "suffix_calls_reserved":budget,"full_forward_audits_reserved":full_audits,
          "calibration_root_order":[t.root_id for t in calibration],
          "learned_bpd_factorization":False,"confirmation_authorized":False}
    def blocked(error,root=None,policy_sha=None):
        return {**meta,"evidence":"failed_or_blocked","policy_sha256":policy_sha,
                "within_labels":within_labels,"cross_labels":cross_labels,
                "within_audits":within_audits,"cross_audits":cross_audits,
                "development_cross_rows":diag,"failures":[{"root_id":root,"error":error}]}
    for i,task in enumerate(calibration):
        try:
            prepared=prepare_prefix(teacher,task,"cuda")
            xs,rs,audits=collect_root(teacher,task,prepared,i,args)
            if len(xs)!=len(VISITS) or len(rs)!=len(VISITS)*args.pairs:
                raise ValueError("incomplete within-visit calibration")
            for v,x in enumerate(xs):
                samples[v].append(x)
            within_labels.extend(rs)
            within_audits.extend(audits)
            rs,audits=collect_cross(teacher,task,prepared,i,args)
            if len(rs)!=len(edges)*args.cross_pairs*2:
                raise ValueError("incomplete cross-visit calibration")
            cross_labels.extend(rs)
            cross_audits.extend(audits)
            del prepared
        except Exception as exc:
            return blocked(repr(exc),task.root_id)
    if {a["visit"] for a in within_audits if a["kind"]=="ab"}!=set(range(len(VISITS))):
        return blocked("not every within-visit union audited")
    for kind in ("early_full","conditional_no_drop","joint_same","joint_disjoint"):
        if {(a["early"],a["late"]) for a in cross_audits if a["kind"]==kind}!=set(edges):
            return blocked(f"not every edge audited: {kind}")
    energy,_=fit_policies([(torch.stack([a for a,_ in xs]),torch.stack([b for _,b in xs]))
                            for xs in samples],VISITS,args.energy_ridge,args.seed,
                           [t.family_id for t in calibration])
    del samples
    additive,signs,cov=fit_task_policies(within_labels,VISITS,{b:p.groups for b,p in structural.items()},
                                         args.ridge_group,args.ridge_feature,args.seed)
    within=fit_interactions(within_labels,VISITS,args.interaction_ridge,signs)
    residualize(cross_labels,additive["loss_visit"],within["interaction_visit"])
    cross=fit_crosses(cross_labels,VISITS,args.cross_ridge,signs)
    policy_sha,policy_bytes=save_models(args.policy_out,energy,additive,within,cross,structural,meta)
    torch.cuda.synchronize()
    calibration_seconds=time.monotonic()-start
    # Freeze all learned parameters before opening development.
    development=load_tasks(args.development,args.development_sha,args.tokenizer_sha,
                           "development",args.max_roots)
    disjoint(calibration,development)
    if args.dev_cross_pairs:
        for i,task in enumerate(development):
            try:
                prepared=prepare_prefix(teacher,task,"cuda")
                rs,_=collect_cross(teacher,task,prepared,i,args,development=True)
                if len(rs)!=len(edges)*args.dev_cross_pairs*len(args.diagnostic_doses)*2:
                    raise ValueError("incomplete development cross diagnostic")
                residualize(rs,additive["loss_visit"],within["interaction_visit"])
                diag.extend(rs)
                del prepared
            except Exception as exc:
                return blocked(repr(exc),task.root_id,policy_sha)
    diagnostics=diagnose(diag,cross)
    del teacher,grams
    energy={a:{i:to_device(v,"cuda") for i,v in fs.items()} for a,fs in energy.items()}
    additive={a:{i:LossFit(v.bias.cuda(),v.coef.cuda()) for i,v in fs.items()} for a,fs in additive.items()}
    within={a:{i:m.cuda() for i,m in fs.items()} for a,fs in within.items()}
    cross={a:{i:CrossFit(m.matrix.cuda(),m.overlap.cuda()) for i,m in fs.items()} for a,fs in cross.items()}
    base=FusedDecoder(weights,groups,**kwargs)
    def make(arm,fraction,mode):
        if arm in ("dense","dense_sham"):
            return base
        kw=dict(fraction=fraction,mode=mode,active_kernel=active,**kwargs)
        if arm in CROSS:
            return CrossDecoder(weights,groups,structural,additive["loss_visit"],
                                within["interaction_visit"],cross,selector=arm,rounds=args.rounds,**kw)
        if arm=="interaction_visit":
            return InteractionDecoder(weights,groups,structural,additive["loss_visit"],within,
                                      selector=arm,rounds=args.rounds,**kw)
        if arm=="loss_visit":
            return LossDecoder(weights,groups,structural,additive,selector=arm,**kw)
        if arm=="energy_visit":
            return LearnedDecoder(weights,groups,structural,energy,selector="learned_visit",**kw)
        return ConditionalDecoder(weights,groups,structural,policy=arm,**kw)
    jobs=[(a,1.) for a in CONTROLS]+[(a,f) for a in APPROX for f in args.fractions]
    result=evaluate(base,make,development,jobs,args,primary="cross_visit",comparators=APPROX)
    zero_audit=zero_control_audit(result["rows"],development,args.fractions)
    if not zero_audit["passed"]:
        result["descriptive_frontier"]=[]
    return {**meta,"evidence":"exposed_development_only" if result["controls_complete"] and zero_audit["passed"] else "failed_or_blocked",
            "zero_control_audit":zero_audit,
            "development_sha256":args.development_sha.lower(),"policy_sha256":policy_sha,"policy_bytes":policy_bytes,
            "gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"triton":triton.__version__,
            "cuda":torch.version.cuda,"calibration_seconds":calibration_seconds,
            "calibration_roots":len(calibration),"calibration_families":len({t.family_id for t in calibration}),
            "development_roots":len(development),"development_families":len({t.family_id for t in development}),
            "within_labels":within_labels,"cross_labels":cross_labels,"within_audits":within_audits,
            "cross_audits":cross_audits,"within_coverage":cov,"sham_family_signs":signs,
            "development_cross_rows":diag,"cross_diagnostics":diagnostics,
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
    p.add_argument("--pairs",type=int,default=3)
    p.add_argument("--drop-groups",type=int,default=1)
    p.add_argument("--cross-pairs",type=int,default=2)
    p.add_argument("--cross-dose",type=int,default=1)
    p.add_argument("--dev-cross-pairs",type=int,default=1)
    p.add_argument("--diagnostic-doses",type=int,nargs="+",default=[1,4])
    p.add_argument("--audit-visits",type=int,default=3)
    p.add_argument("--audit-edges",type=int,default=2)
    p.add_argument("--ridge-group",type=float,default=.01)
    p.add_argument("--ridge-feature",type=float,default=.1)
    p.add_argument("--energy-ridge",type=float,default=.1)
    p.add_argument("--interaction-ridge",type=float,default=.1)
    p.add_argument("--cross-ridge",type=float,default=.1)
    p.add_argument("--seed",type=int,default=1704)
    p.add_argument("--rounds",type=int,default=2)
    p.add_argument("--sketch-width",type=int,default=32)
    p.add_argument("--representatives",type=int,default=2)
    p.add_argument("--max-roots",type=int,default=32)
    p.add_argument("--max-suffix-calls",type=int,default=50000)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--rows",type=int,choices=[1,2,4,8],default=4)
    p.add_argument("--tile",type=int,choices=[128,256,512],default=256)
    p.add_argument("--warps",type=int,choices=[4,8],default=4)
    p.add_argument("--tiled-prefill",action="store_true")
    a=p.parse_args()
    if (a.out.exists() or a.policy_out.exists() or a.out.resolve()==a.policy_out.resolve()
            or a.calibration.resolve()==a.development.resolve() or not 8<=a.max_roots<=512
            or not 1<=a.pairs<=16 or not 1<=a.drop_groups<=16 or not 1<=a.cross_pairs<=16
            or not 1<=a.cross_dose<=16 or not 0<=a.dev_cross_pairs<=4
            or not 3<=a.audit_visits<=24 or not 2<=a.audit_edges<=len(repeated_edges(VISITS))
            or not 1<=a.rounds<=8 or a.max_suffix_calls<1
            or any(not 1<=d<=32 for d in a.diagnostic_doses) or len(set(a.diagnostic_doses))!=len(a.diagnostic_doses)
            or a.repeats<3 or not 1<=a.sketch_width<=2048 or not 1<=a.representatives<=GROUP
            or any(not math.isfinite(v) or v<=0 for v in
                   (a.ridge_group,a.ridge_feature,a.energy_ridge,a.interaction_ridge,a.cross_ridge))
            or any(not 0<f<1 for f in a.fractions) or len(set(a.fractions))!=len(a.fractions)):
        p.error("invalid bounded campaign or existing output")
    try:
        result=run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment":"DG-SASS-01-L","evidence":"failed_or_blocked",
                       "error":repr(exc),"source_sha256":digest(__file__)},f,indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    if result["evidence"]=="failed_or_blocked" or result.get("failures"):
        raise SystemExit(2)


if __name__=="__main__":
    main()
