"""Actual residual-input edits with separate complete action and belief heads."""
from __future__ import annotations
import numpy as np
from .semantic_native import capture_read
from .planning_basis import plan,ARMS
NAMES=(*ARMS,"full_donor_reference","sham")
def read(module,forward,position,call,delta=None):
    import torch
    seen=[]
    def wrapped():
        a,b=forward()
        if a.ndim!=1 or a.shape!=(3,) or b.ndim!=1 or b.shape!=(8,) or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError("complete structured action/belief heads required")
        seen.append(b.detach().float().softmax(-1).cpu().numpy().copy())
        return a
    r=capture_read(module,wrapped,position=position,call=call,delta=delta)
    if len(seen)!=1:raise ValueError("forward closure called an unexpected number of times")
    r["belief"]=seen[0];return r
def panel(module,recipient_forward,donor_forward,*,position,call,axes,radius,recipient_y,donor_y,atol=1e-6):
    y=np.asarray(recipient_y,dtype=float);dy=np.asarray(donor_y,dtype=float)
    if y.shape!=(11,) or dy.shape!=(11,) or not np.isfinite(y).all() or not np.isfinite(dy).all() or np.any(y<0) or np.any(dy<0) or not all(np.isclose(z.sum(),1.) for z in (y[:8],y[8:],dy[:8],dy[8:])):raise ValueError("oracle target geometry")
    clean=read(module,recipient_forward,position,call);donor=read(module,donor_forward,position,call)
    traces={"clean":clean,"donor":donor};edits,registration=plan(clean["before"],donor["before"],axes,radius)
    same=bool(np.array_equal(y[8:],dy[8:]))
    def tv(p,q):return float(np.abs(p-q).sum()/2)
    def score(tr):
        a=tr["probabilities"];b=tr["belief"]
        return {"recipient_correct":bool(y[8+a.argmax()]>0),"donor_correct":bool(dy[8+a.argmax()]>0),
          "action":int(a.argmax()),"recipient_action_mass":float(a[y[8:]>0].sum()),"donor_action_mass":float(a[dy[8:]>0].sum()),
          "recipient_belief_tv":tv(b,y[:8]),"donor_belief_tv":tv(b,dy[:8])}
    cs=score(clean);ds=score(donor)
    r={"complete":False,"eligible":False,"native_forwards":2,"same_action":same,"plan":registration,
       "recipient_target":y.tolist(),"donor_target":dy.tolist(),"clean":cs,"donor":ds,"arms":{}}
    if not registration["eligible"]:
        r.update(complete=True,reason="insufficient common projection support")
        return r,traces
    for arm,delta in edits.items():
        r["native_forwards"]+=1
        try:
            tr=read(module,recipient_forward,position,call,delta)
            delivered=tr["after"].astype(float)-tr["before"].astype(float)
            expected=float(np.linalg.norm(delta));actual=float(np.linalg.norm(delivered))
            vector_error=float(np.linalg.norm(delivered-delta))
            baseline=float(np.max(abs(tr["before"]-clean["before"])))
            norm_ratio=float(np.linalg.norm(tr["after"])/max(np.linalg.norm(tr["before"]),1e-30))
            parity=float(np.max(abs(tr["probabilities"]-clean["probabilities"])))
            belief_parity=float(np.max(abs(tr["belief"]-clean["belief"])))
            ok=bool(tr["edit_count"]==1 and tr["calls"]==clean["calls"] and tr["dtype"]==clean["dtype"] and baseline<=atol and vector_error<=.02*expected+1e-8 and abs(actual-expected)<=.02*expected+1e-8 and .4999<=norm_ratio<=1.5001)
            if arm=="sham":ok=ok and max(parity,belief_parity)<=atol
            tr["planned_delta"]=delta;tr["delivered_delta"]=delivered
            tr["action_delta"]=tr["probabilities"].astype(float)-clean["probabilities"]
            tr["belief_delta"]=tr["belief"].astype(float)-clean["belief"]
            s=score(tr)
            r["arms"][arm]={**s,"eligible":bool(ok),"requested_l2":expected,"delivered_l2":actual,"vector_error_l2":vector_error,
              "norm_ratio":norm_ratio,"baseline_max_abs":baseline,"action_sham_max_abs":parity if arm=="sham" else None,
              "belief_sham_max_abs":belief_parity if arm=="sham" else None,
              "donor_action_gain":s["donor_action_mass"]-cs["donor_action_mass"],
              "donor_belief_gain":cs["donor_belief_tv"]-s["donor_belief_tv"]}
            traces[arm]=tr
        except Exception as exc:r["arms"][arm]={"eligible":False,"failure_type":type(exc).__name__}
    r["complete"]=len(r["arms"])==len(edits);r["eligible"]=r["complete"] and all(x["eligible"] for x in r["arms"].values())
    return r,traces
