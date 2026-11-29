"""DG-SASS-01-J: isolated downstream-loss interventions and conditional routing.

Development only; local hash-locked checkpoint/tasks, no confirmation reads.
A structural FFN-group policy inspired by BPD, not a learned factor decomposition.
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
from torch.nn import functional as F

from .bench import digest, summarize
from .checkpoint import VISITS, open_checkpoint, validate
from .conditional import ConditionalDecoder, GROUP, build_policies, exact_gate, logit_metrics, select_top, weight_work
from .fusion import FusedDecoder, regroup, unique_storage_bytes
from .graph_decode import make_packed_only
from .learned_routing import (LearnedDecoder, contribution_energy, decision, descriptive_frontier,
    disjoint, family_summary, feature, fit_policies, group_gram, load_tasks,
    paired_summary, prepare_prefix, score, targets, to_device)
from .q4_decode import storage_bytes

FEATURE_NAMES = ("static", "sketch", "sketch_square", "static_sketch")
LOSS_ARMS = ("loss_visit", "loss_physical", "loss_intercept", "loss_sign_sham")
CONTROLS = ("dense", "dense_sham", "all", "certified")
APPROX = ("random", "static", "sketch", "energy_visit", "energy_physical",
          "energy_intercept", *LOSS_ARMS)


def root_seed(root, visit, seed):
    return int.from_bytes(hashlib.sha256(f"{root}:{visit}:{seed}".encode()).digest()[:8],"little")


def sample_pairs(groups, dose, pairs, seed):
    if not 1 <= dose <= groups//2 or pairs < 1:
        raise ValueError("invalid equal-dose intervention")
    rng = random.Random(seed)
    out = []
    for _ in range(pairs):
        ids = rng.sample(range(groups), 2*dose)
        out.append((tuple(sorted(ids[:dose])), tuple(sorted(ids[dose:]))))
    return out


def center_log_positive(x):
    y = torch.log1p(x/x.mean().clamp_min(1e-20))
    return y-y.mean()


def group_features(z,p):
    """Cheap group-level features, only pre-FFN state and frozen weights."""
    vec = z.float().reshape(-1).index_select(0,p.coords)
    gate,up = p.gate_sketch@vec,p.up_sketch@vec
    raw = ((F.silu(gate)*up).abs().reshape(p.groups,-1)*p.representative_strength).sum(1)
    s = center_log_positive(p.static_scores)
    a = center_log_positive(raw)
    return torch.stack((s,a,a.square(),s*a),dim=1)


def drop_activation(act,drop):
    if not drop:
        return act
    g = act.shape[-1]//GROUP
    if act.shape[-1]%GROUP or len(set(drop))!=len(drop) or min(drop)<0 or max(drop)>=g:
        raise ValueError("invalid dropped groups")
    mask = torch.ones(g,device=act.device,dtype=torch.bool)
    mask[list(drop)] = False
    return act.masked_fill(~mask.repeat_interleave(GROUP),0.)


@dataclass
class Snapshot:
    physical: int
    residual: torch.Tensor
    activation: torch.Tensor
    x: torch.Tensor
    energy: torch.Tensor
    group_x: torch.Tensor


class CausalTeacher(FusedDecoder):
    """Capture pre-FFN residual and activation, replay just the affected suffix."""
    def __init__(self,weights,groups,structural,grams,**kwargs):
        super().__init__(weights,groups,**kwargs)
        self.structural,self.grams=structural,grams
        self.snapshots=None
        self.intervention=None
        self.cursor=0

    def residual_ffn(self,x,physical):
        if self.snapshots is None and self.intervention is None:
            return super().residual_ffn(x,physical)
        visit=self.cursor
        if x.numel()!=self.width or visit>=len(self.visits) or self.visits[visit]!=physical:
            raise ValueError("isolated logical visit mismatch")
        self.cursor+=1
        z=self.norm(x,self.w[f"blocks.{physical}.n2.weight"])
        act=self.project_swiglu(z,physical)
        if self.snapshots is not None:
            self.snapshots.append(Snapshot(physical,x.detach().clone(),act.detach().clone(),
                feature(z,self.structural[physical].coords).cpu(),
                targets(contribution_energy(act,self.grams[physical])).cpu(),
                group_features(z,self.structural[physical]).cpu()))
        if self.intervention is not None and visit==self.intervention[0]:
            act=drop_activation(act,self.intervention[1])
        return x+self.lin(act,self.w[f"blocks.{physical}.down.weight"]).float()

    def capture_dense(self,prepared):
        self.snapshots,self.cursor=[],0
        try:
            logits=self.forward(prepared.last_token,start=prepared.n,cache=prepared.cache)
            if self.cursor!=len(self.visits):
                raise ValueError("incomplete capture")
            return logits.cpu(),self.snapshots
        finally:
            self.snapshots,self.cursor=None,0

    def full_drop(self,prepared,visit,drop):
        if not 0<=visit<len(self.visits):
            raise ValueError("visit out of range")
        self.intervention,self.cursor=(visit,drop),0
        try:
            logits=self.forward(prepared.last_token,start=prepared.n,cache=prepared.cache)
            if self.cursor!=len(self.visits):
                raise ValueError("incomplete full replay")
            return logits.cpu()
        finally:
            self.intervention,self.cursor=None,0

    def suffix_drop(self,prepared,snapshots,visit,drop):
        if not 0<=visit<len(self.visits) or len(snapshots)!=len(self.visits):
            raise ValueError("invalid suffix replay")
        s=snapshots[visit]
        if s.physical!=self.visits[visit] or self.snapshots is not None or self.intervention is not None:
            raise ValueError("invalid snapshot or active capture")
        x=s.residual+self.lin(drop_activation(s.activation,drop),
                       self.w[f"blocks.{s.physical}.down.weight"]).float()
        table=self.rotary(prepared.n,1)
        # At each subsequent logical visit, block() overwrites the final KV
        # slot before reading it; no earlier-visit final slot is consumed.
        for j in range(visit+1,len(self.visits)):
            x=self.block(x,self.visits[j],prepared.n,table,prepared.cache[j])
        return self.lin(self.norm(x,self.w["norm.weight"]),self.w["embed.weight"]).float().cpu()


def pair_design(phi,a,b):
    n=phi.shape[0]
    if (phi.ndim!=2 or phi.shape[1]!=len(FEATURE_NAMES) or not len(a)
            or len(a)!=len(b) or len(set(a))!=len(a) or len(set(b))!=len(b)
            or set(a)&set(b) or min(a+b)<0 or max(a+b)>=n):
        raise ValueError("invalid pair")
    return (phi[list(a)].mean(0)-phi[list(b)].mean(0)).tolist()


@dataclass
class LossFit:
    bias: torch.Tensor
    coef: torch.Tensor

    def scores(self,phi):
        return self.bias+phi@self.coef


def design_row(row,n):
    a,b=tuple(row["drop_a"]),tuple(row["drop_b"])
    if not a or len(a)!=len(b) or len(set(a))!=len(a) or len(set(b))!=len(b) or set(a)&set(b) or min(a+b)<0 or max(a+b)>=n:
        raise ValueError("invalid design masks")
    g=torch.zeros(n,dtype=torch.float64)
    g[list(a)]=1./len(a)
    g[list(b)]=-1./len(b)
    f=torch.tensor(row["feature_delta"],dtype=torch.float64)
    if f.shape!=(len(FEATURE_NAMES),):
        raise ValueError("invalid feature delta")
    return torch.cat((g,f))


def fit_loss(rows,n,ridge_group,ridge_feature,*,intercept_only=False,signs=None):
    """Family-weighted ridge on equal-dose paired loss differences.

    No intercept on difference design; group biases regularized toward zero.
    Unobserved groups get zero learned group bias, with shared features still
    available. A multi-group dose fits an additive approximation only.
    """
    if len({r["family_id"] for r in rows})<2 or min(ridge_group,ridge_feature)<=0:
        raise ValueError("insufficient fitting families or invalid ridge")
    counts={}
    for row in rows:
        counts[row["family_id"]]=counts.get(row["family_id"],0)+1
    x=torch.stack([design_row(r,n) for r in rows])
    y=torch.tensor([r["target"]*(1 if signs is None else signs[r["family_id"]]) for r in rows],
                   dtype=torch.float64)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("nonfinite calibration design")
    w=torch.tensor([1./counts[r["family_id"]] for r in rows],dtype=torch.float64)
    w/=w.sum()
    if intercept_only:
        x=x[:,:n]
    reg=torch.full((x.shape[1],),ridge_group,dtype=torch.float64)
    if not intercept_only:
        reg[n:]=ridge_feature
    theta=torch.linalg.solve(x.T@(x*w[:,None])+torch.diag(reg),x.T@(y*w))
    coef=torch.zeros(len(FEATURE_NAMES),dtype=torch.float32) if intercept_only else theta[n:].float()
    return LossFit(theta[:n].float(),coef)


def coverage(rows,n):
    fam=[set() for _ in range(n)]
    for r in rows:
        for g in r["drop_a"]+r["drop_b"]:
            fam[g].add(r["family_id"])
    counts=[len(x) for x in fam]
    return {"groups":n,"observed_groups":sum(x>0 for x in counts),
            "families_per_group":counts,"min_families":min(counts),
            "groups_with_at_least_two_families":sum(x>=2 for x in counts)}


def fit_task_policies(rows,visits,group_counts,ridge_group,ridge_feature,seed):
    by_visit={v:[r for r in rows if r["visit"]==v] for v in range(len(visits))}
    families=sorted({r["family_id"] for r in rows})
    rng=random.Random(seed)
    rng.shuffle(families)
    # One sign per independent family, shared across visits and all pairs.
    signs={f:(1 if i%2==0 else -1) for i,f in enumerate(families)}
    fits={a:{} for a in LOSS_ARMS}
    cov={}
    for v,b in enumerate(visits):
        rs=by_visit[v]
        n=group_counts[b]
        if any(r["physical"]!=b for r in rs):
            raise ValueError("visit physical mismatch")
        fits["loss_visit"][v]=fit_loss(rs,n,ridge_group,ridge_feature)
        fits["loss_intercept"][v]=fit_loss(rs,n,ridge_group,ridge_feature,intercept_only=True)
        fits["loss_sign_sham"][v]=fit_loss(rs,n,ridge_group,ridge_feature,signs=signs)
        cov[str(v)]=coverage(rs,n)
    for b in sorted(set(visits)):
        rs=[r for r in rows if r["physical"]==b]
        fits["loss_physical"][b]=fit_loss(rs,group_counts[b],ridge_group,ridge_feature)
    return fits,signs,cov


class LossDecoder(ConditionalDecoder):
    def __init__(self,weights,groups,structural,fits,*,selector,**kwargs):
        super().__init__(weights,groups,structural,policy="sketch",**kwargs)
        self.loss_fits,self.selector=fits,selector

    def choose_ids(self,z,physical,count):
        visit=self.cursor%len(self.visits)
        if self.visits[visit]!=physical:
            raise ValueError("task-loss routing visit mismatch")
        fit=self.loss_fits[self.selector][physical if self.selector=="loss_physical" else visit]
        if self.selector=="loss_intercept":
            return select_top(fit.bias,count)
        return select_top(fit.scores(group_features(z,self.policies[physical])),count)


def choice_loss(logits,task):
    return score(logits,task)["choice_nll"]


def label_audit(a,b,task):
    metrics=exact_gate(a,b)
    err=abs(choice_loss(a,task)-choice_loss(b,task))
    if err>1e-4:
        raise ValueError(f"suffix loss numerical discrepancy: {err}")
    return {**metrics,"choice_nll_abs_error":err}


def calibrate_root(teacher,task,prepared,root_index,args):
    dense,snaps=teacher.capture_dense(prepared)
    full=teacher.full_drop(prepared,0,())
    dense_audit=label_audit(dense,full,task)
    dense_loss=choice_loss(dense,task)
    out,audits=[],[]
    audit_visits={(root_index*args.audit_visits+j)%len(teacher.visits)
                  for j in range(min(args.audit_visits,len(teacher.visits)))}
    for visit,snap in enumerate(snaps):
        n=snap.group_x.shape[0]
        pairs=sample_pairs(n,args.drop_groups,args.pairs,root_seed(task.root_id,visit,args.seed))
        if visit in audit_visits:
            sham=teacher.suffix_drop(prepared,snaps,visit,())
            audits.append({"root_id":task.root_id,"visit":visit,"kind":"no_drop",
                           **label_audit(sham,dense,task)})
        for idx,(a,b) in enumerate(pairs):
            la=teacher.suffix_drop(prepared,snaps,visit,a)
            lb=teacher.suffix_drop(prepared,snaps,visit,b)
            if idx==0 and visit in audit_visits:
                for label,ids,got in (("a",a,la),("b",b,lb)):
                    full=teacher.full_drop(prepared,visit,ids)
                    audits.append({"root_id":task.root_id,"visit":visit,"kind":label,
                                   "drop":list(ids),**label_audit(got,full,task)})
            loss_a,loss_b=choice_loss(la,task),choice_loss(lb,task)
            out.append({"root_id":task.root_id,"family_id":task.family_id,
                        "visit":visit,"physical":snap.physical,"pair":idx,
                        "drop_a":list(a),"drop_b":list(b),"dense_loss":dense_loss,
                        "loss_a":loss_a,"loss_b":loss_b,"delta_a":loss_a-dense_loss,
                        "delta_b":loss_b-dense_loss,"target":(loss_a-loss_b)/len(a),
                        "feature_delta":pair_design(snap.group_x,a,b)})
    return [(s.x,s.energy) for s in snaps],out,audits,dense_audit


def diagnostic_pairs(teacher,task,prepared,energy,loss,args):
    """Fresh development pairs; scores use the untouched dense pre-FFN state.

    This diagnostic is never used to update/select parameters in the runner.
    Numerical ties in the measured loss difference have no sign score.
    """
    _,snaps=teacher.capture_dense(prepared)
    rows=[]
    for visit,s in enumerate(snaps):
        p=teacher.structural[s.physical]
        phi=s.group_x
        # All fitted tensors have already been frozen; diagnostic math on CPU.
        predictions={
            "energy_visit":energy["learned_visit"][visit].scores(s.x),
            "energy_physical":energy["learned_physical"][s.physical].scores(s.x),
            "energy_intercept":energy["learned_visit"][visit].bias,
            "static":phi[:,0],
            "sketch":phi[:,1],
            "local_energy_oracle":s.energy,
        }
        for arm in LOSS_ARMS:
            fit=loss[arm][s.physical if arm=="loss_physical" else visit]
            predictions[arm]=fit.scores(phi)
        pairs=sample_pairs(p.groups,args.drop_groups,args.dev_pairs,
                           root_seed(task.root_id,visit,args.seed+1000003))
        for i,(a,b) in enumerate(pairs):
            la=choice_loss(teacher.suffix_drop(prepared,snaps,visit,a),task)
            lb=choice_loss(teacher.suffix_drop(prepared,snaps,visit,b),task)
            target=(la-lb)/len(a)
            pred={k:float(v[list(a)].mean()-v[list(b)].mean()) for k,v in predictions.items()}
            if not math.isfinite(target) or not all(math.isfinite(x) for x in pred.values()):
                raise ValueError("nonfinite development diagnostic")
            rows.append({"root_id":task.root_id,"family_id":task.family_id,
                         "visit":visit,"physical":s.physical,"pair":i,
                         "drop_a":list(a),"drop_b":list(b),"loss_a":la,"loss_b":lb,
                         "target":target,"predictions":pred})
    return rows


def diagnostic_summary(rows, floor=1e-4):
    # The floor applies to per-group averaged loss difference. This is an
    # engineering numerical screen, not an independently calibrated sham floor.
    families={}
    for r in rows:
        families.setdefault(r["family_id"],[]).append(r)
    by={}
    for f,rs in sorted(families.items()):
        resolved=[r for r in rs if abs(r["target"])>floor]
        result={"n_pairs":len(rs),"resolved_pairs":len(resolved),"sign_accuracy":{}}
        if resolved:
            for arm in resolved[0]["predictions"]:
                result["sign_accuracy"][arm]=sum(
                    (1. if r["predictions"][arm]*r["target"]>0 else
                     .5 if r["predictions"][arm]==0 else 0.) for r in resolved)/len(resolved)
        by[f]=result
    usable=[v for v in by.values() if v["resolved_pairs"]]
    arms=list(rows[0]["predictions"]) if rows else []
    return {"floor":floor,"families":by,"n_families":len(by),
            "resolved_families":len(usable),"n_pairs":len(rows),
            "resolved_pairs":sum(x["resolved_pairs"] for x in by.values()),
            "family_mean_sign_accuracy":{a:sum(v["sign_accuracy"][a] for v in usable)/len(usable)
                                         for a in arms} if usable else {}}


def save_policy(path,energy,loss,structural,meta):
    from safetensors.torch import save
    data={}
    for prefix,fits in (("energy",energy),("loss",loss)):
        for name,models in fits.items():
            for index,model in models.items():
                for field,value in vars(model).items():
                    data[f"{prefix}.{name}.{index}.{field}"]=value.cpu().contiguous()
    for b,p in structural.items():
        data[f"coords.{b}"]=p.coords.cpu().contiguous()
    blob=save(data,metadata=meta)
    with path.open("xb") as f:
        f.write(blob)
    return hashlib.sha256(blob).hexdigest(),len(blob)


def evaluate(base,make,development,jobs,args,*,primary="loss_visit",comparators=APPROX,
             work_fn=None,timing_audit=None):
    rows,failures=[],[]
    for task in development:
        prepared=prepare_prefix(base,task,base.device)
        dense,*_=decision(base,task,base.device,prepared=prepared)
        ds=score(dense,task)
        order=jobs.copy()
        random.Random(root_seed(task.root_id,-1,args.seed)).shuffle(order)
        for arm,fraction in order:
            try:
                model=make(arm,fraction,"compact")
                live,masks,*_=decision(model,task,base.device,capture=True,prepared=prepared)
                parity=None
                if arm not in ("dense","dense_sham"):
                    shadow=make(arm,fraction,"masked_dense")
                    ref,*_=decision(shadow,task,base.device,replay=masks,prepared=prepared)
                    parity=exact_gate(live,ref)
                if arm in CONTROLS:
                    exact_gate(live,dense)
                quality=score(live,task)
                times=[]
                for _ in range(args.repeats):
                    out,_,_,gu,hu=decision(model,task,base.device,measure=True,prepared=prepared)
                    exact_gate(out,live)
                    if timing_audit is not None:
                        timing_audit(model,masks)
                    times.append((gu,hu))
                kind=arm if arm in ("all","certified") else "all" if arm in ("dense","dense_sham") else "sketch"
                work=(weight_work(base.visits,base.w,args.structural,kind,fraction)
                      if work_fn is None else work_fn(base,arm,fraction,masks,args))
                rows.append({"root_id":task.root_id,"family_id":task.family_id,
                    "arm":arm,"fraction":fraction,"answer_id":task.answer,
                    "verification_ref":task.verification_ref,"prompt_tokens":len(task.prompt),
                    **quality,"dense_correct":ds["correct"],"accuracy_delta":int(quality["correct"])-int(ds["correct"]),
                    "choice_nll_delta":quality["choice_nll"]-ds["choice_nll"],
                    "same_mask":parity,"dense_drift":logit_metrics(live,dense),"work":work,
                    "active_masks":None if masks is None else [{"physical":b,"groups":i.cpu().tolist()} for b,i in masks],
                    "gpu_us":summarize([x[0] for x in times])["median_us"],
                    "host_us":summarize([x[1] for x in times])["median_us"],"raw_timing_us":times})
            except Exception as exc:
                failures.append({"root_id":task.root_id,"family_id":task.family_id,
                                 "arm":arm,"fraction":fraction,"error":repr(exc)})
        del prepared
    summary,complete={},{}
    for arm,fraction in jobs:
        key=f"{arm}/{fraction:g}"
        group=[r for r in rows if r["arm"]==arm and r["fraction"]==fraction]
        summary[key]=family_summary(group) if len(group)==len(development) else None
        if summary[key] is not None:
            complete[key]=group
    contrasts={}
    for key,rs in complete.items():
        if key!="dense/1" and "dense/1" in complete:
            contrasts[f"{key} vs dense/1"]=paired_summary(rs,complete["dense/1"])
        if key.startswith(primary+"/"):
            frac=key.split("/",1)[1]
            for a in comparators:
                other=f"{a}/{frac}"
                if other!=key and other in complete:
                    contrasts[f"{key} vs {other}"]=paired_summary(rs,complete[other])
    controls_complete=all(f"{a}/1" in complete for a in CONTROLS)
    return {"rows":rows,"failures":failures,"summary":summary,
            "controls_complete":controls_complete,"paired_family_contrasts":contrasts,
            "descriptive_frontier":descriptive_frontier(summary) if controls_complete else []}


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
    kwargs=dict(arm="swiglu",kernel=launch,swiglu_kernel=launch_swiglu,
                rows=args.rows,tile=args.tile,warps=args.warps)
    if args.tiled_prefill:
        kwargs.update(prefill_kernel=gemm,prefill_tile=(32,64,32,4),prefill_precision="tf32x3")
    grams={b:group_gram(weights[f"blocks.{b}.down.weight"]) for b in sorted(set(VISITS))}
    teacher=CausalTeacher(weights,groups,structural,grams,**kwargs)
    samples=[[] for _ in VISITS]
    labels,audits,failures=[],[],[]
    meta={"experiment":"DG-SASS-01-J","checkpoint_sha256":args.sha256.lower(),
          "calibration_sha256":args.calibration_sha.lower(),"tokenizer_sha256":args.tokenizer_sha.lower(),
          "source_sha256":digest(__file__),"visits":list(VISITS),"packed_weight_bytes":before,
          "drop_groups":args.drop_groups,"pairs_per_visit":args.pairs,"dev_pairs_per_visit":args.dev_pairs,"feature_names":list(FEATURE_NAMES),
          "ridge_group":args.ridge_group,"ridge_feature":args.ridge_feature,"energy_ridge":args.energy_ridge,
          "seed":args.seed,"sketch_width":args.sketch_width,"representatives":args.representatives,
          "calibration_root_order":[t.root_id for t in calibration],
          "confirmation_authorized":False,"learned_bpd_factorization":False}
    for i,task in enumerate(calibration):
        try:
            prepared=prepare_prefix(teacher,task,"cuda")
            xs,rs,checks,dense_audit=calibrate_root(teacher,task,prepared,i,args)
            if len(xs)!=len(VISITS) or len(rs)!=len(VISITS)*args.pairs:
                raise ValueError("incomplete calibration root")
            for v,x in enumerate(xs):
                samples[v].append(x)
            labels.extend(rs)
            audits.extend(checks)
            audits.append({"root_id":task.root_id,"kind":"dense_capture",**dense_audit})
            del prepared
        except Exception as exc:
            failures.append({"root_id":task.root_id,"family_id":task.family_id,"error":repr(exc)})
            return {**meta,"evidence":"failed_or_blocked","calibration_labels":labels,
                    "suffix_audits":audits,"failures":failures}
    if {a["visit"] for a in audits if a["kind"]=="a"}!=set(range(len(VISITS))):
        return {**meta,"evidence":"failed_or_blocked","calibration_labels":labels,
                "suffix_audits":audits,"failures":[{"error":"not every logical visit audited"}]}
    energy,_=fit_policies([(torch.stack([a for a,_ in xs]),torch.stack([b for _,b in xs]))
                           for xs in samples],VISITS,args.energy_ridge,args.seed,
                          [t.family_id for t in calibration])
    del samples
    loss,signs,cov=fit_task_policies(labels,VISITS,{b:p.groups for b,p in structural.items()},
                                    args.ridge_group,args.ridge_feature,args.seed)
    policy_sha,policy_bytes=save_policy(args.policy_out,energy,loss,structural,
        {k:json.dumps(v) if not isinstance(v,str) else v for k,v in meta.items()})
    torch.cuda.synchronize()
    calibration_seconds=time.monotonic()-start
    # No development reads until all calibration policies are frozen on disk.
    development=load_tasks(args.development,args.development_sha,args.tokenizer_sha,
                           "development",args.max_roots)
    disjoint(calibration,development)
    diag,diag_failures=[],[]
    if args.dev_pairs:
        for task in development:
            try:
                prepared=prepare_prefix(teacher,task,"cuda")
                rs=diagnostic_pairs(teacher,task,prepared,energy,loss,args)
                if len(rs)!=len(VISITS)*args.dev_pairs:
                    raise ValueError("incomplete development diagnostic")
                diag.extend(rs)
                del prepared
            except Exception as exc:
                diag_failures.append({"root_id":task.root_id,"family_id":task.family_id,"error":repr(exc)})
                return {**meta,"evidence":"failed_or_blocked","policy_sha256":policy_sha,
                        "calibration_labels":labels,"suffix_audits":audits,"coverage":cov,
                        "development_pair_rows":diag,"failures":diag_failures}
    del teacher,grams
    energy={a:{i:to_device(v,"cuda") for i,v in fits.items()} for a,fits in energy.items()}
    loss={a:{i:LossFit(v.bias.cuda(),v.coef.cuda()) for i,v in fits.items()} for a,fits in loss.items()}
    base=FusedDecoder(weights,groups,**kwargs)
    energy_names={"energy_visit":"learned_visit","energy_physical":"learned_physical",
                  "energy_intercept":"learned_intercept"}
    def make(arm,fraction,mode):
        if arm in ("dense","dense_sham"):
            return base
        kw=dict(fraction=fraction,mode=mode,active_kernel=active,**kwargs)
        if arm in LOSS_ARMS:
            return LossDecoder(weights,groups,structural,loss,selector=arm,**kw)
        if arm in energy_names:
            return LearnedDecoder(weights,groups,structural,energy,selector=energy_names[arm],**kw)
        return ConditionalDecoder(weights,groups,structural,policy=arm,**kw)
    jobs=[(a,1.) for a in CONTROLS]+[(a,f) for a in APPROX for f in args.fractions]
    result=evaluate(base,make,development,jobs,args)
    return {**meta,"evidence":"exposed_development_only" if result["controls_complete"] else "failed_or_blocked",
            "development_sha256":args.development_sha.lower(),"policy_sha256":policy_sha,"policy_bytes":policy_bytes,
            "gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"triton":triton.__version__,
            "cuda":torch.version.cuda,"calibration_seconds":calibration_seconds,
            "calibration_roots":len(calibration),"calibration_families":len({t.family_id for t in calibration}),
            "development_roots":len(development),"development_families":len({t.family_id for t in development}),
            "calibration_labels":labels,"suffix_audits":audits,"coverage":cov,"sham_family_signs":signs,
            "development_pair_rows":diag,"development_pair_summary":diagnostic_summary(diag),
            "dependency_sha256":{n:digest(Path(__file__).with_name(n)) for n in
              ("learned_routing.py","conditional.py","native_decode.py","graph_decode.py","fusion.py",
               "q4_decode.py","q4_kernel.py","q4_projection.py","q4_prefill_kernel.py","sparse_ffn_kernel.py","checkpoint.py")},
            "jobs":[{"arm":a,"fraction":f} for a,f in jobs],**result}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","calibration","development","policy-out","out"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("sha256","calibration-sha","development-sha","tokenizer-sha"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--fractions",type=float,nargs="+",default=[.5,.75,.875])
    p.add_argument("--pairs",type=int,default=4)
    p.add_argument("--drop-groups",type=int,default=1)
    p.add_argument("--dev-pairs",type=int,default=1,help="exposed diagnostic pairs per visit; 0 disables")
    p.add_argument("--audit-visits",type=int,default=3)
    p.add_argument("--ridge-group",type=float,default=.01)
    p.add_argument("--ridge-feature",type=float,default=.1)
    p.add_argument("--energy-ridge",type=float,default=.1)
    p.add_argument("--seed",type=int,default=1702)
    p.add_argument("--sketch-width",type=int,default=32)
    p.add_argument("--representatives",type=int,default=2)
    p.add_argument("--max-roots",type=int,default=128)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--rows",type=int,choices=[1,2,4,8],default=4)
    p.add_argument("--tile",type=int,choices=[128,256,512],default=256)
    p.add_argument("--warps",type=int,choices=[4,8],default=4)
    p.add_argument("--tiled-prefill",action="store_true")
    a=p.parse_args()
    if (a.out.exists() or a.policy_out.exists() or a.out.resolve()==a.policy_out.resolve()
            or a.calibration.resolve()==a.development.resolve() or not 8<=a.max_roots<=512
            or not 1<=a.pairs<=16 or not 0<=a.dev_pairs<=4 or not 1<=a.drop_groups<=16 or not 3<=a.audit_visits<=24
            or a.repeats<3 or not 1<=a.sketch_width<=2048 or not 1<=a.representatives<=GROUP
            or any(not math.isfinite(v) or v<=0 for v in (a.ridge_group,a.ridge_feature,a.energy_ridge))
            or any(not 0<f<1 for f in a.fractions) or len(set(a.fractions))!=len(a.fractions)):
        p.error("invalid bounded campaign or existing output")
    try:
        result=run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment":"DG-SASS-01-J","evidence":"failed_or_blocked",
                       "error":repr(exc),"source_sha256":digest(__file__)},f,indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    if result["evidence"]=="failed_or_blocked" or result.get("failures"):
        raise SystemExit(2)


if __name__=="__main__":
    main()
