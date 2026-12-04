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
    args.drop_groups=1
    suffix_calls=len(calibration)*(len(VISITS)*args.pairs*3+args.audit_visits
                                    +len(edges)*args.cross_pairs*5+args.audit_edges)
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
    if len(set(units))!=1 or 2*args.cross_dose>min(capacities):
        raise ValueError("incompatible physical group budget or cross dose")
    kwargs=dict(arm="swiglu",kernel=launch,swiglu_kernel=launch_swiglu,
                rows=args.rows,tile=args.tile,warps=args.warps)
    if args.tiled_prefill:
        kwargs.update(prefill_kernel=gemm,prefill_tile=(32,64,32,4),prefill_precision="tf32x3")
    grams={b:group_gram(weights[f"blocks.{b}.down.weight"]) for b in sorted(set(VISITS))}
    teacher=CrossTeacher(weights,groups,structural,grams,**kwargs)
    phis=[[] for _ in VISITS]
    labels,cross_labels,audits,cross_audits=[],[],[],[]
    meta={"experiment":"DG-SASS-01-N","checkpoint_sha256":args.sha256.lower(),
          "calibration_sha256":args.calibration_sha.lower(),"tokenizer_sha256":args.tokenizer_sha.lower(),
          "source_sha256":digest(__file__),"visits":list(VISITS),"edges":[list(e) for e in edges],
          "capacities":list(capacities),"packed_weight_bytes":before,"weights_per_group":units[0],
          "seed":args.seed,"rounds":args.rounds,"sketch_width":args.sketch_width,
          "representatives":args.representatives,"count_step":args.count_step,
          "minimum_fraction":args.min_fraction,"within_pairs":args.pairs,"within_dose":1,
          "cross_pairs":args.cross_pairs,"cross_dose":args.cross_dose,
          "ridge_group":args.ridge_group,"ridge_feature":args.ridge_feature,
          "interaction_ridge":args.interaction_ridge,"cross_ridge":args.cross_ridge,
          "feature_names":list(FEATURE_NAMES),"suffix_calls_reserved":suffix_calls,
          "full_forward_audits_reserved":len(calibration)*(1+3*args.audit_visits+3*args.audit_edges),
          "extra_dense_captures_reserved":2*len(calibration),
          "calibration_root_order":[t.root_id for t in calibration],
          "learned_bpd_factorization":False,"confirmation_authorized":False}
    def blocked(error,root=None):
        return {**meta,"evidence":"failed_or_blocked","within_labels":labels,
                "cross_labels":cross_labels,"within_audits":audits,"cross_audits":cross_audits,
                "failures":[{"root_id":root,"error":error}]}
    for i,task in enumerate(calibration):
        try:
            prepared=prepare_prefix(teacher,task,"cuda")
            rs,checks,features=collect_budget_root(teacher,task,prepared,i,args)
            if len(rs)!=len(VISITS)*args.pairs or len(features)!=len(VISITS):
                raise ValueError("incomplete absolute calibration")
            for v,phi in enumerate(features):
                phis[v].append(phi)
            labels.extend(rs)
            audits.extend(checks)
            rs,checks=collect_cross(teacher,task,prepared,i,args)
            if len(rs)!=len(edges)*args.cross_pairs*2:
                raise ValueError("incomplete cross calibration")
            cross_labels.extend(rs)
            cross_audits.extend(checks)
            del prepared
        except Exception as exc:
            return blocked(repr(exc),task.root_id)
    if {a["visit"] for a in audits if a["kind"]=="ab"}!=set(range(len(VISITS))):
        return blocked("not every within-visit union audited")
    for kind in ("early_full","conditional_no_drop","joint_same","joint_disjoint"):
        if {(a["early"],a["late"]) for a in cross_audits if a["kind"]==kind}!=set(edges):
            return blocked(f"not every edge audited: {kind}")
    del teacher,grams
    fits,signs,cov=fit_task_policies(labels,VISITS,{b:p.groups for b,p in structural.items()},
                                    args.ridge_group,args.ridge_feature,args.seed)
    additive=fits["loss_visit"]
    within=fit_interactions(labels,VISITS,args.interaction_ridge,signs)["interaction_visit"]
    anchors=anchored_offsets(labels,additive,VISITS)
    # Absolute visit offsets cancel in the conditional-minus-dense shift
    # at equal drop count. Use the same relative fit for L residualization.
    residualize(cross_labels,additive,within)
    cross=fit_crosses(cross_labels,VISITS,args.cross_ridge,signs)
    families=[t.family_id for t in calibration]
    curves=expected_curves(phis,families,additive,within,anchors)
    moments=expected_moments(phis,families,additive,VISITS)
    plans={(kind,f):make_plan(cs,capacities,f,args.count_step,args.min_fraction,args.seed)
           for kind,cs in curves.items() for f in args.fractions}
    args.plans=plans
    meta["plans"]={f"{kind}/{f:g}":{"budget_groups":p.budget,"uniform":list(p.uniform),
        "allowed":[list(ks) for ks in p.allowed],"static":list(p.static)}
        for (kind,f),p in plans.items()}
    meta["absolute_anchors"]={str(v):x for v,x in anchors.items()}
    policy_sha,policy_bytes=save_policy(args.policy_out,additive,within,anchors,cross,
                                       moments,plans,structural,meta)
    del phis
    torch.cuda.synchronize()
    calibration_seconds=time.monotonic()-start
    # All weights, expected moments and DP tables frozen before dev open.
    development=load_tasks(args.development,args.development_sha,args.tokenizer_sha,
                           "development",args.max_roots)
    disjoint(calibration,development)
    additive={v:LossFit(m.bias.cuda(),m.coef.cuda()) for v,m in additive.items()}
    within={v:m.cuda() for v,m in within.items()}
    cross={a:{i:CrossFit(m.matrix.cuda(),m.overlap.cuda()) for i,m in fs.items()} for a,fs in cross.items()}
    runtime={key:(ForecastRuntime(p,"cuda",moments) if key[0]=="quad" else RuntimePlan(p,"cuda"))
             for key,p in plans.items()}
    # Exact tensor storage accounted separately from the model weights.
    forecast_tables_bytes=sum(t.numel()*t.element_size()
        for rt in runtime.values() if isinstance(rt,ForecastRuntime)
        for pair in rt.transitions for t in pair)
    forecast_moments_bytes=sum(t.numel()*t.element_size()
        for rt in runtime.values() if isinstance(rt,ForecastRuntime)
        for m in rt.moments.values() for t in (m.psi,m.inclusion))
    base=FusedDecoder(weights,groups,**kwargs)
    def make(arm,fraction,mode):
        if arm in ("dense","dense_sham"):
            return base
        kw=dict(fraction=fraction,mode=mode,active_kernel=active,**kwargs)
        if arm in HISTORY_ARMS:
            return HistoryBudgetDecoder(weights,groups,structural,additive,within,anchors,
                runtime["quad",fraction],cross,selector=arm,rounds=args.rounds,**kw)
        if arm in BASE_ARMS:
            kind="quad" if arm.endswith("_quad") else "loss"
            return BudgetDecoder(weights,groups,structural,additive,within,anchors,
                runtime[kind,fraction],selector=arm,rounds=args.rounds,**kw)
        return ConditionalDecoder(weights,groups,structural,policy=arm,**kw)
    jobs=[(a,1.) for a in CONTROLS]+[(a,f) for a in APPROX for f in args.fractions]
    result=evaluate(base,make,development,jobs,args,primary="history_forecast",comparators=APPROX,
                    work_fn=work_audit,timing_audit=timing_audit)
    complete={}
    for a,f in jobs:
        rs=[r for r in result["rows"] if r["arm"]==a and r["fraction"]==f]
        if len(rs)==len(development):
            complete[a,f]=rs
    contrasts={}
    comparisons=(("history_uniform","uniform_quad"),("history_static","static_quad"),
                 ("history_online","online_quad"),("history_online","history_online_zero"),
                 ("history_online","history_static"),("history_forecast","history_online"),
                 ("history_forecast","history_forecast_zero"),
                 ("history_forecast","history_forecast_wrong"),
                 ("history_forecast","history_forecast_sign"),
                 ("history_forecast_zero","history_online_zero"))
    for f in args.fractions:
        for a,b in comparisons:
            if (a,f) in complete and (b,f) in complete:
                contrasts[f"{a}/{f:g} vs {b}/{f:g}"]=paired_summary(complete[a,f],complete[b,f])
    audit=zero_audit(result["rows"],development,args.fractions)
    complete_campaign=len(complete)==len(jobs)
    passed=result["controls_complete"] and audit["passed"] and complete_campaign
    if not passed:
        result["descriptive_frontier"]=[]
    return {**meta,"evidence":"exposed_development_only" if passed else "failed_or_blocked",
            "development_sha256":args.development_sha.lower(),"policy_sha256":policy_sha,"policy_bytes":policy_bytes,
            "gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"triton":triton.__version__,
            "cuda":torch.version.cuda,"calibration_seconds":calibration_seconds,
            "calibration_roots":len(calibration),"calibration_families":len(set(families)),
            "development_roots":len(development),"development_families":len({t.family_id for t in development}),
            "within_labels":labels,"cross_labels":cross_labels,"within_audits":audits,
            "cross_audits":cross_audits,"coverage":cov,"sham_family_signs":signs,
            "forecast_transition_bytes":forecast_tables_bytes,"forecast_moment_bytes":forecast_moments_bytes,
            "complete_campaign":complete_campaign,"zero_audit":audit,"allocation_contrasts":contrasts,
            "dependency_sha256":{n:digest(Path(__file__).with_name(n)) for n in
              ("global_budget.py","cross_visit_routing.py","interaction_routing.py","task_loss_routing.py",
               "learned_routing.py","conditional.py","native_decode.py","graph_decode.py","fusion.py",
               "q4_decode.py","q4_kernel.py","q4_projection.py","q4_prefill_kernel.py",
               "sparse_ffn_kernel.py","checkpoint.py")},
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
    p.add_argument("--cross-pairs",type=int,default=2)
    p.add_argument("--cross-dose",type=int,default=1)
    p.add_argument("--audit-visits",type=int,default=3)
    p.add_argument("--audit-edges",type=int,default=2)
    p.add_argument("--ridge-group",type=float,default=.01)
    p.add_argument("--ridge-feature",type=float,default=.1)
    p.add_argument("--interaction-ridge",type=float,default=.1)
    p.add_argument("--cross-ridge",type=float,default=.1)
    p.add_argument("--seed",type=int,default=1706)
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
            or not 1<=a.pairs<=16 or not 1<=a.cross_pairs<=16 or not 1<=a.cross_dose<=16
            or not 3<=a.audit_visits<=24 or not 2<=a.audit_edges<=len(repeated_edges(VISITS))
            or not 1<=a.count_step<=32 or not 0<a.min_fraction<=min(a.fractions)
            or not 1<=a.rounds<=8 or a.max_suffix_calls<1 or a.repeats<3
            or not 1<=a.sketch_width<=2048 or not 1<=a.representatives<=GROUP
            or any(not 0<f<1 for f in a.fractions) or len(set(a.fractions))!=len(a.fractions)
            or any(not math.isfinite(v) or v<=0 for v in
                   (a.ridge_group,a.ridge_feature,a.interaction_ridge,a.cross_ridge))):
        p.error("invalid bounded campaign or existing output")
    try:
        result=run(a)
    except Exception as exc:
        with a.out.open("x") as f:
            json.dump({"experiment":"DG-SASS-01-N","evidence":"failed_or_blocked",
                       "error":repr(exc),"source_sha256":digest(__file__)},f,indent=2)
        raise
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    if result["evidence"]=="failed_or_blocked" or result.get("failures"):
        raise SystemExit(2)


if __name__=="__main__":
    main()
