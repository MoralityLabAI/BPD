"""Native donor projection panel at one repeated residual input.

This helper takes a model-owning forward closure. It makes no changes to
parameters, training or other tokens. It is a causal research instrument;
donor information must never enter a deployed lens.
"""
from __future__ import annotations
import numpy as np
from .semantic_basis import project_panel

def capture_read(module,forward,*,position,call,delta=None):
    import torch
    if module.training or type(position)is not int or position<0 or type(call)is not int or call<0:raise ValueError("eval site and actual token/call required")
    record={};calls=0
    def hook(mod,args,kwargs):
        nonlocal calls
        t=calls;calls+=1
        if t!=call:return None
        if args and "hidden_states" in kwargs:raise ValueError("ambiguous hidden input")
        h=args[0] if args else kwargs.get("hidden_states")
        if not isinstance(h,torch.Tensor) or h.ndim!=3 or h.shape[0]!=1 or position>=h.shape[1]:raise ValueError("single token-aligned residual required")
        old=h[0,position];record["before"]=old.detach().float().cpu().numpy().copy()
        record["dtype"]=str(h.dtype)
        if delta is None:
            record["after"]=record["before"].copy();return None
        d=torch.as_tensor(delta,dtype=h.dtype,device=h.device)
        if d.shape!=old.shape or not torch.isfinite(d).all():raise ValueError("invalid residual edit")
        edited=h.clone();edited[0,position]=old+d
        record["after"]=edited[0,position].detach().float().cpu().numpy().copy()
        if args:return (edited,*args[1:]),kwargs
        return args,dict(kwargs,hidden_states=edited)
    handle=module.register_forward_pre_hook(hook,with_kwargs=True)
    try:
        with torch.inference_mode():logits=forward()
    finally:handle.remove()
    if "after" not in record or not isinstance(logits,torch.Tensor) or logits.ndim!=1 or logits.numel()<2 or not torch.isfinite(logits).all():raise ValueError("incomplete read or full head")
    record["logits"]=logits.detach().float().cpu().numpy().copy()
    record["probabilities"]=logits.detach().float().softmax(-1).cpu().numpy().copy()
    record["calls"]=calls;record["edit_count"]=int(delta is not None)
    if not all(np.isfinite(record[k]).all() for k in ("before","after","logits","probabilities")):raise ValueError("nonfinite native arrays")
    return record

def donor_panel(module,recipient_forward,donor_forward,*,position,donor_position,call,axes,dose,
                negative_id,positive_id,recipient_truth,donor_truth,parity_atol=1e-6):
    if recipient_truth not in (0,1) or donor_truth!=1-recipient_truth or negative_id==positive_id:raise ValueError("opposite relation donor required")
    clean=capture_read(module,recipient_forward,position=position,call=call)
    donor=capture_read(module,donor_forward,position=donor_position,call=call)
    traces={"clean":clean,"donor":donor}
    if not 0<=negative_id<len(clean["probabilities"]) or not 0<=positive_id<len(clean["probabilities"]) or donor["probabilities"].shape!=clean["probabilities"].shape:raise ValueError("invalid full-head answer coordinates")
    edits,plan=project_panel(clean["before"],donor["before"],axes,dose)
    def relation(tr):
        p=tr["probabilities"];z=float(p[negative_id]+p[positive_id])
        # Full-vocabulary probability remains the causal metric; restricted
        # argmax is only a valid answer score under a qualified answer protocol.
        return {"p0":float(p[negative_id]),"p1":float(p[positive_id]),
                "answer_mass":z,"answer_argmax":int(p[positive_id]>p[negative_id]),
                "full_head_argmax":int(p.argmax())}
    r={"complete":False,"eligible":False,"plan":plan,"native_forwards":2,
       "recipient_truth":recipient_truth,"donor_truth":donor_truth,
       "clean":relation(clean),"donor":relation(donor),"arms":{}}
    if not plan["eligible"]:
        r.update(complete=True,reason="insufficient common donor projection support")
        return r,traces
    target_id=(negative_id,positive_id)[donor_truth]
    for arm,delta in edits.items():
        r["native_forwards"]+=1
        try:
            tr=capture_read(module,recipient_forward,position=position,call=call,delta=delta)
            if tr["probabilities"].shape!=clean["probabilities"].shape:raise ValueError("head changed")
            delivered=tr["after"].astype(float)-tr["before"].astype(float)
            expected=float(np.linalg.norm(delta));actual=float(np.linalg.norm(delivered))
            vector_error=float(np.linalg.norm(delivered-delta))
            baseline=float(np.max(abs(tr["before"]-clean["before"])))
            parity=float(np.max(abs(tr["probabilities"]-clean["probabilities"])))
            ok=bool(tr["edit_count"]==1 and tr["calls"]==clean["calls"] and tr["dtype"]==clean["dtype"] and baseline<=parity_atol and vector_error<=.02*expected+1e-8 and abs(actual-expected)<=.02*expected+1e-8)
            if arm=="sham":ok=ok and parity<=parity_atol
            tr["planned_delta"]=delta;tr["delivered_delta"]=delivered
            tr["probability_delta"]=tr["probabilities"].astype(float)-clean["probabilities"]
            r["arms"][arm]={"eligible":bool(ok),"requested_l2":expected,"delivered_l2":actual,
                "vector_error_l2":vector_error,"baseline_max_abs":baseline,"full_head_max_abs":parity,
                "donor_probability_gain":float(tr["probability_delta"][target_id]),**relation(tr)}
            traces[arm]=tr
        except Exception as exc:r["arms"][arm]={"eligible":False,"failure_type":type(exc).__name__}
    r["complete"]=len(r["arms"])==len(edits)
    r["eligible"]=r["complete"] and all(x["eligible"] for x in r["arms"].values())
    return r,traces
