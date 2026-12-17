"""Measure query/module-output edits at later residual read sites.

Uses the model owner's already-loaded module and deterministic forward closure.
No checkpoint loading, remote execution, or automatic model substitution.
"""
from __future__ import annotations
import numpy as np
from gym.atlas import component_write, check_geometry
from gym.atlas_native import snapshot_bpd

def capture(source, target, forward, *, position, source_call, target_calls, delta=None):
    """Capture one source output and later target layer inputs on actual calls.

    The source and target have distinct physical module identities. A target
    invocation must execute AFTER the selected source output, even for a clean
    run. The closure returns all logits at the declared final prompt position.
    """
    import torch
    if source is target or source.training or target.training or getattr(source,"mode","target")!="target" or getattr(source,"intervention",None) is not None:
        raise ValueError("distinct eval-mode sites and target-mode source required")
    target_calls=list(target_calls)
    if type(position) is not int or position<0 or type(source_call) is not int or source_call<0 or not target_calls or target_calls!=sorted(set(target_calls)) or any(type(t) is not int or t<0 for t in target_calls):
        raise ValueError("invalid source/target invocation contract")
    count=[0,0];events=[];record={};reads={}
    def vec(a):
        if a.ndim!=3 or a.shape[0]!=1 or position>=a.shape[1]:
            raise ValueError("expected one token-aligned batch")
        v=a[0,position].detach().float().cpu().numpy().copy()
        if not np.isfinite(v).all():raise ValueError("nonfinite native state")
        return v
    def source_hook(module,args,result):
        t=count[0];count[0]+=1
        if t!=source_call:return None
        if len(args)!=1 or not isinstance(result,torch.Tensor):raise ValueError("expected linear module output")
        record["input"]=vec(args[0]);record["before"]=vec(result);events.append(["source",t])
        if delta is not None:
            change=torch.as_tensor(delta,device=result.device,dtype=result.dtype)
            if change.shape!=result[0,position].shape or not torch.isfinite(change).all():raise ValueError("invalid source delta")
            result=result.clone();result[0,position]=result[0,position]+change
        record["after"]=vec(result);record["dtype"]=str(result.dtype)
        return result if delta is not None else None
    def target_hook(module,args,kwargs):
        t=count[1];count[1]+=1
        if t not in target_calls:return None
        if args and "hidden_states" in kwargs:raise ValueError("ambiguous target hidden state")
        h=args[0] if args else kwargs.get("hidden_states")
        if not isinstance(h,torch.Tensor):raise ValueError("target must expose actual layer input")
        reads[t]=vec(h);events.append(["target",t])
    handles=[]
    try:
        handles.append(source.register_forward_hook(source_hook))
        handles.append(target.register_forward_pre_hook(target_hook,with_kwargs=True))
        with torch.inference_mode():logits=forward()
    finally:
        for handle in handles:handle.remove()
    if "after" not in record or sorted(reads)!=target_calls or events!=[["source",source_call]]+[["target",t] for t in target_calls]:
        raise ValueError("source write must precede every requested residual read")
    if not isinstance(logits,torch.Tensor) or logits.ndim!=1 or logits.numel()<2 or not torch.isfinite(logits).all():raise ValueError("full final-token logits required")
    record.update(target=np.stack([reads[t] for t in target_calls]),
        probabilities=logits.detach().float().softmax(-1).cpu().numpy().copy(),
        events=events,call_counts=count,edit_count=int(delta is not None))
    return record

def check_pair(clean,edited,requested,*,parity_atol=1e-6,dose_rtol=.02):
    """Audit the actual delivered vector, not only its norm."""
    d=edited["after"].astype(float)-edited["before"].astype(float)
    requested=np.asarray(requested,dtype=float)
    if d.shape!=requested.shape or clean["target"].shape!=edited["target"].shape or clean["probabilities"].shape!=edited["probabilities"].shape:raise ValueError("paired state geometry changed")
    norm=float(np.linalg.norm(requested));error=float(np.linalg.norm(d-requested))
    before=float(np.max(np.abs(edited["before"]-clean["before"])))
    inp=float(np.max(np.abs(edited["input"]-clean["input"])))
    eligible=bool(edited["edit_count"]==1 and edited["events"]==clean["events"] and edited["call_counts"]==clean["call_counts"] and edited["dtype"]==clean["dtype"] and before<=parity_atol and inp<=parity_atol and error<=dose_rtol*norm+1e-8)
    return d,{"eligible":eligible,"requested_l2":norm,"delivered_l2":float(np.linalg.norm(d)),
              "vector_error_l2":error,"source_input_max_abs":inp,"source_baseline_max_abs":before}

def collect_panel(source,target,forward,*,position,source_call,target_calls,component,dose,
                  seed,bank=None,tangent_fraction=.01,parity_atol=1e-6):
    """Clean/sham, signed component and matched random responses.

    Central differences at a smaller dose provide a local, privileged
    finite-difference diagnostic. They are not exact autograd JVPs.
    All directions are invocation-local; the source factors stay fixed.
    """
    if not np.isfinite([dose,tangent_fraction,parity_atol]).all() or dose<=0 or not 0<tangent_fraction<1 or parity_atol<0:raise ValueError("invalid dose contract")
    if bank is None:bank,_=snapshot_bpd(source)
    args=dict(position=position,source_call=source_call,target_calls=target_calls)
    clean=capture(source,target,forward,**args)
    geometry=check_geometry(clean["input"][None,None],clean["before"][None,None],bank)
    w=component_write(clean["input"],bank,component)
    supported=min(float(np.linalg.norm(w)),dose)
    report={"complete":False,"eligible":False,"requested_l2":dose,"common_l2":supported,
        "component":component,"source_call":source_call,"target_calls":list(target_calls),
        "geometry":geometry,"native_forwards":1,"arms":{},"source_write_l2":float(np.linalg.norm(w))}
    traces={"clean":clean}
    if supported<max(dose*.5,1e-12):
        report.update(complete=True,reason="insufficient component support")
        return report,traces
    # Removal direction with symmetric signed probes; never exceed actual write.
    component_direction=-w/np.linalg.norm(w)
    random_direction=np.random.default_rng(seed).normal(size=w.shape)
    random_direction/=np.linalg.norm(random_direction)
    plan={"sham":np.zeros_like(w)}
    for arm,u in (("component",component_direction),("random",random_direction)):
        for sign,label in ((1,"plus"),(-1,"minus")):
            plan[f"{arm}_{label}"]=sign*supported*u
            plan[f"{arm}_small_{label}"]=sign*supported*tangent_fraction*u
    for name,requested in plan.items():
        report["native_forwards"]+=1
        try:
            edited=capture(source,target,forward,delta=requested,**args)
            delivered,audit=check_pair(clean,edited,requested,parity_atol=parity_atol)
            edited["delivered_delta"]=delivered
            edited["response"]=edited["target"].astype(float)-clean["target"]
            edited["probability_delta"]=edited["probabilities"].astype(float)-clean["probabilities"]
            if name=="sham":
                audit["sham_target_max_abs"]=float(np.max(np.abs(edited["response"])))
                audit["sham_full_head_max_abs"]=float(np.max(np.abs(edited["probability_delta"])))
                audit["eligible"]=bool(audit["eligible"] and audit["sham_target_max_abs"]<=parity_atol and audit["sham_full_head_max_abs"]<=parity_atol)
            else:
                audit["matched_dose_pass"]=abs(audit["delivered_l2"]-audit["requested_l2"])<=.02*audit["requested_l2"]+1e-8
                audit["eligible"]=bool(audit["eligible"] and audit["matched_dose_pass"])
            report["arms"][name]=audit;traces[name]=edited
        except Exception as exc:
            report["arms"][name]={"eligible":False,"failure_type":type(exc).__name__}
    report["complete"]=len(report["arms"])==len(plan)
    report["eligible"]=report["complete"] and all(a["eligible"] for a in report["arms"].values())
    return report,traces

def rows_from_panel(report,traces,metadata):
    """Four signed main-dose rows and privileged centered tangent references.

    Failed attempts stay in the panel report. Ineligible panels yield no
    numerical bank, preventing silent conditional-on-success rankings.
    """
    if not report["complete"] or not report["eligible"]:raise ValueError("ineligible panel; retain failed report")
    rows=[];data=[]
    for arm in ("component","random"):
        small_plus=traces[arm+"_small_plus"];small_minus=traces[arm+"_small_minus"]
        small_diff=small_plus["delivered_delta"]-small_minus["delivered_delta"]
        denominator=float(np.linalg.norm(small_diff))
        if denominator<=1e-12:raise ValueError("unresolved centered difference")
        slope=(small_plus["response"]-small_minus["response"])/denominator
        for label in ("plus","minus"):
            tr=traces[f"{arm}_{label}"]
            # Actual delivered vector projected on the measured small-dose axis.
            coefficient=float(tr["delivered_delta"]@small_diff/denominator)
            rows.append(dict(metadata,arm=arm,sign=label))
            data.append({"delta":tr["delivered_delta"],"context":traces["clean"]["input"],
                "clean":traces["clean"]["target"],"response":tr["response"],"tangent":coefficient*slope,
                "head_delta":tr["probability_delta"]})
    return rows,data
