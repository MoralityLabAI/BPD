"""DG-SASS-01-K: joint-ablation interaction-aware FFN group routing.

Local development-only experiment. Same Q4 weights, fixed logical visits,
same retention dose. No confirmation access and no learned BPD factor claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from .bench import digest
from .checkpoint import VISITS, open_checkpoint, validate
from .conditional import ConditionalDecoder, GROUP, build_policies, select_top
from .fusion import FusedDecoder, regroup, unique_storage_bytes
from .graph_decode import make_packed_only
from .learned_routing import (LearnedDecoder, disjoint, fit_policies, group_gram,
                              load_tasks, prepare_prefix, to_device)
from .q4_decode import storage_bytes
from .task_loss_routing import (CausalTeacher, LossDecoder, LossFit, CONTROLS,
    FEATURE_NAMES, choice_loss, coverage, evaluate, fit_task_policies,
    group_features, label_audit, pair_design, root_seed, sample_pairs)

DIM = len(FEATURE_NAMES)+1
UPPER = tuple((i,j) for i in range(DIM) for j in range(i,DIM))
INTERACTION_ARMS = ("interaction_visit","interaction_physical",
                    "interaction_zero","interaction_sign_sham")
APPROX = ("random","static","sketch","energy_visit","loss_visit",
          "loss_physical","loss_intercept",*INTERACTION_ARMS)


def augment(phi):
    if phi.ndim != 2 or phi.shape[1] != len(FEATURE_NAMES):
        raise ValueError("invalid group feature geometry")
    return torch.cat((torch.ones_like(phi[:,:1]),phi),dim=1)


def cross_design(phi,a,b):
    """Average symmetric bilinear cross-pair design for disjoint bundles."""
    a,b=tuple(a),tuple(b)
    pair_design(phi,a,b)  # validate equal-dose, unique, disjoint groups
    psi=augment(phi)
    x,y=psi[list(a)].mean(0),psi[list(b)].mean(0)
    return torch.stack([x[i]*y[j] if i==j else x[i]*y[j]+x[j]*y[i]
                        for i,j in UPPER])


def matrix_from_vector(v):
    if v.shape != (len(UPPER),):
        raise ValueError("invalid symmetric parameter vector")
    out=torch.zeros((DIM,DIM),dtype=v.dtype,device=v.device)
    for k,(i,j) in enumerate(UPPER):
        out[i,j]=out[j,i]=v[k]
    return out


def fit_interaction(rows,ridge,signs=None):
    """Family-weighted ridge, using measured joint-minus-single differences."""
    if not math.isfinite(ridge) or ridge<=0:
        raise ValueError("invalid ridge")
    counts={}
    for r in rows:
        counts[r["family_id"]]=counts.get(r["family_id"],0)+1
    if len(counts)<2:
        raise ValueError("need at least two fitting families")
    x=torch.tensor([r["cross_features"] for r in rows],dtype=torch.float64)
    y=torch.tensor([r["interaction_target"]*(1 if signs is None else signs[r["family_id"]])
                    for r in rows],dtype=torch.float64)
    if x.shape!=(len(rows),len(UPPER)) or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("invalid interaction regression data")
    w=torch.tensor([1./counts[r["family_id"]] for r in rows],dtype=torch.float64)
    w/=w.sum()
    theta=torch.linalg.solve(x.T@(x*w[:,None])+ridge*torch.eye(len(UPPER),dtype=x.dtype),
                             x.T@(y*w))
    return matrix_from_vector(theta.float())


def fit_interactions(rows,visits,ridge,signs):
    visit={i:fit_interaction([r for r in rows if r["visit"]==i],ridge)
           for i in range(len(visits))}
    physical={b:fit_interaction([r for r in rows if r["physical"]==b],ridge)
              for b in sorted(set(visits))}
    sham={i:fit_interaction([r for r in rows if r["visit"]==i],ridge,signs)
          for i in range(len(visits))}
    return {"interaction_visit":visit,"interaction_physical":physical,
            "interaction_sign_sham":sham,
            "interaction_zero":{i:torch.zeros_like(m) for i,m in visit.items()}}


def complement(ids,n,count):
    # Fixed-size output, no device-to-host scalar extraction or nonzero().
    mask=torch.ones(n,dtype=torch.int32,device=ids.device)
    mask.index_fill_(0,ids,0)
    return torch.topk(mask,count,sorted=False).indices.sort().values.contiguous()


def removal_objective(cost,psi,matrix,drop):
    z=psi.index_select(0,drop)
    s=z.sum(0)
    diagonal=((z@matrix)*z).sum()
    return cost.index_select(0,drop).sum()+.5*(s@matrix@s-diagonal)


def interaction_select(cost,phi,matrix,count,rounds=2):
    """Fixed-budget low-rank mean-field proposals with monotone acceptance.

    Minimize sum(drop costs) + sum(unordered pair interactions). Start from
    additive keep-top-k. Each proposal uses marginals at the current drop set.
    Accept only a strictly lower predicted objective; no global-optimal claim.
    """
    n=cost.numel()
    if (cost.ndim!=1 or phi.shape[0]!=n or matrix.shape!=(DIM,DIM)
            or not 1<=count<=n or rounds<1):
        raise ValueError("invalid routing geometry")
    keep=select_top(cost,count)
    if count==n:
        return keep
    nd=n-count
    drop=complement(keep,n,nd)
    psi=augment(phi)
    trans=psi@matrix
    diag=(trans*psi).sum(1)
    best=removal_objective(cost,psi,matrix,drop)
    for _ in range(rounds):
        selected=torch.zeros(n,device=cost.device,dtype=torch.float32)
        selected.index_fill_(0,drop,1.)
        s=psi.index_select(0,drop).sum(0)
        marginal=cost+trans@s-diag*selected
        trial=complement(select_top(marginal,count),n,nd)
        value=removal_objective(cost,psi,matrix,trial)
        improve=value<best
        drop=torch.where(improve,trial,drop)
        best=torch.where(improve,value,best)
    return complement(drop,n,count)


class InteractionDecoder(ConditionalDecoder):
    def __init__(self,weights,groups,structural,additive,interactions,*,selector,rounds=2,**kwargs):
        super().__init__(weights,groups,structural,policy="sketch",**kwargs)
        self.additive,self.interactions=additive,interactions
        self.selector,self.rounds=selector,rounds

    def choose_ids(self,z,physical,count):
        visit=self.cursor%len(self.visits)
        if self.visits[visit]!=physical:
            raise ValueError("interaction visit order mismatch")
        phi=group_features(z,self.policies[physical])
        cost=self.additive[visit].scores(phi)
        matrix=self.interactions[self.selector][physical if self.selector=="interaction_physical" else visit]
        return interaction_select(cost,phi,matrix,count,self.rounds)


def collect_root(teacher,task,prepared,index,args,*,development=False):
    dense,snaps=teacher.capture_dense(prepared)
    l0=choice_loss(dense,task)
    rows,audits=[],[]
    if not development:
        audits.append({"root_id":task.root_id,"kind":"dense_capture",
                       **label_audit(dense,teacher.full_drop(prepared,0,()),task)})
    audit_visits={(index*args.audit_visits+j)%len(teacher.visits)
                  for j in range(min(args.audit_visits,len(teacher.visits)))}
    doses=args.diagnostic_doses if development else [args.drop_groups]
    pairs=args.dev_pairs if development else args.pairs
    for v,s in enumerate(snaps):
        if v in audit_visits and not development:
            sham=teacher.suffix_drop(prepared,snaps,v,())
            audits.append({"root_id":task.root_id,"visit":v,"kind":"no_drop",
                           **label_audit(sham,dense,task)})
        for d in doses:
            seed=root_seed(task.root_id,v,args.seed+(1000003+d if development else 0))
            for k,(a,b) in enumerate(sample_pairs(s.group_x.shape[0],d,pairs,seed)):
                ab=tuple(sorted(a+b))
                out=[teacher.suffix_drop(prepared,snaps,v,ids) for ids in (a,b,ab)]
                if k==0 and v in audit_visits and not development:
                    for kind,ids,got in zip(("a","b","ab"),(a,b,ab),out):
                        full=teacher.full_drop(prepared,v,ids)
                        audits.append({"root_id":task.root_id,"visit":v,"kind":kind,
                                       "drop":list(ids),**label_audit(got,full,task)})
                la,lb,lab=(choice_loss(x,task) for x in out)
                interaction=lab-la-lb+l0
                rows.append({"root_id":task.root_id,"family_id":task.family_id,"visit":v,
                             "physical":s.physical,"pair":k,"dose":d,"drop_a":list(a),"drop_b":list(b),
                             "dense_loss":l0,"loss_a":la,"loss_b":lb,"loss_ab":lab,
                             "delta_a":la-l0,"delta_b":lb-l0,
                             "target":(la-lb)/d,"feature_delta":pair_design(s.group_x,a,b),
                             "interaction":interaction,"interaction_target":interaction/(d*d),
                             "cross_features":cross_design(s.group_x,a,b).tolist()})
    return [(s.x,s.energy) for s in snaps],rows,audits


def diagnose(rows,models,floor=4e-4):
    """Complete family/dose summaries of held-out interaction prediction."""
    grouped={}
    for row in rows:
        v,b,d=row["visit"],row["physical"],row["dose"]
        design=torch.tensor(row["cross_features"])
        target=row["interaction_target"]
        predictions={}
        for arm in INTERACTION_ARMS:
            matrix=models[arm][b if arm=="interaction_physical" else v]
            theta=torch.stack([matrix[i,j] for i,j in UPPER])
            predictions[arm]=float(design@theta)
        row["predictions"]=predictions
        grouped.setdefault((d,row["family_id"]),[]).append(row)
    by_dose={}
    for (d,family),rs in sorted(grouped.items()):
        # Apply numerical screen to the unnormalized measured interaction.
        resolved=[r for r in rs if abs(r["interaction"])>floor]
        metrics={}
        for arm in INTERACTION_ARMS:
            residual=[r["predictions"][arm]-r["interaction_target"] for r in rs]
            metrics[arm]={"mse":sum(x*x for x in residual)/len(residual),
                          "mae":sum(abs(x) for x in residual)/len(residual),
                          "sign_accuracy":sum(1. if r["predictions"][arm]*r["interaction_target"]>0
                                              else .5 if r["predictions"][arm]==0 else 0.
                                              for r in resolved)/len(resolved) if resolved else None}
        by_dose.setdefault(str(d),[]).append({"family_id":family,"n_pairs":len(rs),
            "resolved_pairs":len(resolved),"mean_abs_interaction":sum(abs(r["interaction"]) for r in rs)/len(rs),
            "metrics":metrics})
    result={}
    for d,fs in by_dose.items():
        summary={}
        for arm in INTERACTION_ARMS:
            valid=[f["metrics"][arm]["sign_accuracy"] for f in fs
                   if f["metrics"][arm]["sign_accuracy"] is not None]
            summary[arm]={"family_mean_mse":sum(f["metrics"][arm]["mse"] for f in fs)/len(fs),
                          "family_mean_mae":sum(f["metrics"][arm]["mae"] for f in fs)/len(fs),
                          "family_mean_sign_accuracy":sum(valid)/len(valid) if valid else None,
                          "resolved_families":len(valid)}
        result[d]={"families":fs,"n_families":len(fs),"n_pairs":sum(f["n_pairs"] for f in fs),
                   "resolved_pairs":sum(f["resolved_pairs"] for f in fs),"summary":summary}
    return {"raw_interaction_tie_floor":floor,"doses":result}


def save_models(path,energy,additive,interaction,structural,meta):
    from safetensors.torch import save
    data={}
    for prefix,fits in (("energy",energy),("additive",additive)):
        for arm,models in fits.items():
            for i,m in models.items():
                for name,tensor in vars(m).items():
                    data[f"{prefix}.{arm}.{i}.{name}"]=tensor.cpu().contiguous()
    for arm,models in interaction.items():
        for i,m in models.items():
            data[f"interaction.{arm}.{i}"]=m.cpu().contiguous()
    for b,p in structural.items():
        data[f"coords.{b}"]=p.coords.cpu().contiguous()
    blob=save(data,metadata={k:v if isinstance(v,str) else json.dumps(v) for k,v in meta.items()})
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
    # Reserve worst-case calls without opening the development manifest.
    suffix_budget=(len(calibration)*(len(VISITS)*args.pairs*3+args.audit_visits)
                   +args.max_roots*len(VISITS)*args.dev_pairs*len(args.diagnostic_doses)*3)
    if suffix_budget>args.max_suffix_calls:
        raise ValueError(f"planned suffix calls {suffix_budget} exceed cap")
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
    if any(2*d>min(p.groups for p in structural.values()) for d in [args.drop_groups,*args.diagnostic_doses]):
        raise ValueError("dose exceeds disjoint group capacity")
    kwargs=dict(arm="swiglu",kernel=launch,swiglu_kernel=launch_swiglu,
                rows=args.rows,tile=args.tile,warps=args.warps)
    if args.tiled_prefill:
        kwargs.update(prefill_kernel=gemm,prefill_tile=(32,64,32,4),prefill_precision="tf32x3")
    grams={b:group_gram(weights[f"blocks.{b}.down.weight"]) for b in sorted(set(VISITS))}
    teacher=CausalTeacher(weights,groups,structural,grams,**kwargs)
    samples=[[] for _ in VISITS]
    labels,audits,diag,failures=[],[],[],[]
    meta={"experiment":"DG-SASS-01-K","checkpoint_sha256":args.sha256.lower(),
          "calibration_sha256":args.calibration_sha.lower(),"tokenizer_sha256":args.tokenizer_sha.lower(),
          "source_sha256":digest(__file__),"visits":list(VISITS),"packed_weight_bytes":before,
          "seed":args.seed,"rounds":args.rounds,"sketch_width":args.sketch_width,
          "representatives":args.representatives,"drop_groups":args.drop_groups,
          "pairs_per_visit":args.pairs,"dev_pairs":args.dev_pairs,"diagnostic_doses":args.diagnostic_doses,
          "ridge_group":args.ridge_group,"ridge_feature":args.ridge_feature,
          "energy_ridge":args.energy_ridge,"interaction_ridge":args.interaction_ridge,
          "suffix_calls_reserved_including_no_drop_audits":suffix_budget,
          "full_forward_audits_reserved":len(calibration)*(1+3*args.audit_visits),
          "feature_names":list(FEATURE_NAMES),"calibration_root_order":[t.root_id for t in calibration],
          "learned_bpd_factorization":False,"confirmation_authorized":False}
    for i,task in enumerate(calibration):
        try:
            prepared=prepare_prefix(teacher,task,"cuda")
            xs,rs,checks=collect_root(teacher,task,prepared,i,args)
            if len(xs)!=len(VISITS) or len(rs)!=len(VISITS)*args.pairs:
                raise ValueError("incomplete calibration root")
            for v,x in enumerate(xs):
                samples[v].append(x)
            labels.extend(rs)
            audits.extend(checks)
            del prepared
        except Exception as exc:
            failures.append({"root_id":task.root_id,"family_id":task.family_id,"error":repr(exc)})
            return {**meta,"evidence":"failed_or_blocked","calibration_labels":labels,
                    "suffix_audits":audits,"failures":failures}
    if {a["visit"] for a in audits if a["kind"]=="ab"}!=set(range(len(VISITS))):
        return {**meta,"evidence":"failed_or_blocked","calibration_labels":labels,
                "suffix_audits":audits,"failures":[{"error":"not every visit union audited"}]}
    energy,_=fit_policies([(torch.stack([a for a,_ in xs]),torch.stack([b for _,b in xs]))
                            for xs in samples],VISITS,args.energy_ridge,args.seed,
                           [t.family_id for t in calibration])
    del samples
    additive,signs,cov=fit_task_policies(labels,VISITS,{b:p.groups for b,p in structural.items()},
                                        args.ridge_group,args.ridge_feature,args.seed)
    interaction=fit_interactions(labels,VISITS,args.interaction_ridge,signs)
    policy_sha,policy_bytes=save_models(args.policy_out,energy,additive,interaction,structural,meta)
    torch.cuda.synchronize()
    calibration_seconds=time.monotonic()-start
    development=load_tasks(args.development,args.development_sha,args.tokenizer_sha,
                           "development",args.max_roots)
    disjoint(calibration,development)
    if args.dev_pairs:
        for i,task in enumerate(development):
            try:
                prepared=prepare_prefix(teacher,task,"cuda")
                _,rs,_=collect_root(teacher,task,prepared,i,args,development=True)
                if len(rs)!=len(VISITS)*args.dev_pairs*len(args.diagnostic_doses):
                    raise ValueError("incomplete development diagnostic")
                diag.extend(rs)
                del prepared
            except Exception as exc:
                return {**meta,"evidence":"failed_or_blocked","policy_sha256":policy_sha,
                        "calibration_labels":labels,"suffix_audits":audits,"coverage":cov,
                        "development_pair_rows":diag,"failures":[{"root_id":task.root_id,"error":repr(exc)}]}
    diagnostics=diagnose(diag,interaction)
    del teacher,grams
    energy={a:{i:to_device(v,"cuda") for i,v in fs.items()} for a,fs in energy.items()}
    additive={a:{i:LossFit(v.bias.cuda(),v.coef.cuda()) for i,v in fs.items()} for a,fs in additive.items()}
    interaction={a:{i:m.cuda() for i,m in fs.items()} for a,fs in interaction.items()}
    base=FusedDecoder(weights,groups,**kwargs)
    def make(arm,fraction,mode):
        if arm in ("dense","dense_sham"):
            return base
        kw=dict(fraction=fraction,mode=mode,active_kernel=active,**kwargs)
        if arm in INTERACTION_ARMS:
            return InteractionDecoder(weights,groups,structural,additive["loss_visit"],interaction,
                                      selector=arm,rounds=args.rounds,**kw)
        if arm.startswith("loss_"):
            return LossDecoder(weights,groups,structural,additive,selector=arm,**kw)
        if arm=="energy_visit":
            return LearnedDecoder(weights,groups,structural,energy,selector="learned_visit",**kw)
        return ConditionalDecoder(weights,groups,structural,policy=arm,**kw)
    jobs=[(a,1.) for a in CONTROLS]+[(a,f) for a in APPROX for f in args.fractions]
    result=evaluate(base,make,development,jobs,args,primary="interaction_visit",comparators=APPROX)
    return {**meta,"evidence":"exposed_development_only" if result["controls_complete"] else "failed_or_blocked",
            "development_sha256":args.development_sha.lower(),"policy_sha256":policy_sha,"policy_bytes":policy_bytes,
            "gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"triton":triton.__version__,
            "cuda":torch.version.cuda,"calibration_seconds":calibration_seconds,
            "calibration_roots":len(calibration),"calibration_families":len({t.family_id for t in calibration}),
            "development_roots":len(development),"development_families":len({t.family_id for t in development}),
            "calibration_labels":labels,"suffix_audits":audits,"coverage":cov,"sham_family_signs":signs,
            "development_pair_rows":diag,"interaction_diagnostics":diagnostics,
            "dependency_sha256":{n:digest(Path(__file__).with_name(n)) for n in
              ("task_loss_routing.py","learned_routing.py","conditional.py","native_decode.py",
               "graph_decode.py","fusion.py","q4_decode.py","q4_kernel.py","q4_projection.py",
               "q4_prefill_kernel.py","sparse_ffn_kernel.py","checkpoint.py")},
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
    p.add_argument("--dev-pairs",type=int,default=1)
    p.add_argument("--diagnostic-doses",type=int,nargs="+",default=[1,4])
    p.add_argument("--audit-visits",type=int,default=3)
    p.add_argument("--ridge-group",type=float,default=.01)
    p.add_argument("--ridge-feature",type=float,default=.1)
    p.add_argument("--energy-ridge",type=float,default=.1)
    p.add_argument("--interaction-ridge",type=float,default=.1)
    p.add_argument("--seed",type=int,default=1703)
    p.add_argument("--rounds",type=int,default=2)
    p.add_argument("--sketch-width",type=int,default=32)
    p.add_argument("--representatives",type=int,default=2)
    p.add_argument("--max-roots",type=int,default=64)
    p.add_argument("--max-suffix-calls",type=int,default=50000)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--rows",type=int,choices=[1,2,4,8],default=4)
    p.add_argument("--tile",type=int,choices=[128,256,512],default=256)
    p.add_argument("--warps",type=int,choices=[4,8],default=4)
    p.add_argument("--tiled-prefill",action="store_true")
    a=p.parse_args()
    if (a.out.exists() or a.policy_out.exists() or a.out.resolve()==a.policy_out.resolve()
            or a.calibration.resolve()==a.development.resolve() or not 8<=a.max_roots<=512
            or not 1<=a.pairs<=16 or not 0<=a.dev_pairs<=4 or not 1<=a.drop_groups<=16
            or not 3<=a.audit_visits<=24 or not 1<=a.rounds<=8 or a.max_suffix_calls<1
            or any(not 1<=d<=32 for d in a.diagnostic_doses) or len(set(a.diagnostic_doses))!=len(a.diagnostic_doses)
            or a.repeats<3 or not 1<=a.sketch_width<=2048 or not 1<=a.representatives<=GROUP
            or any(not math.isfinite(v) or v<=0 for v in (a.ridge_group,a.ridge_feature,a.energy_ridge,a.interaction_ridge))
            or any(not 0<f<1 for f in a.fractions) or len(set(a.fractions))!=len(a.fractions)):
        p.error("invalid bounded campaign or existing output")
    try:
        result=run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment":"DG-SASS-01-K","evidence":"failed_or_blocked",
                       "error":repr(exc),"source_sha256":digest(__file__)},f,indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    if result["evidence"]=="failed_or_blocked" or result.get("failures"):
        raise SystemExit(2)


if __name__=="__main__":
    main()
