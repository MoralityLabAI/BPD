"""Native BPDModel bridge: signed, per-visit and tied additive perturbations."""
from __future__ import annotations
from typing import Callable
import numpy as np
import torch
from torch.nn import functional as F
from mechinterp.bpd.components import BPDModel
from .atlas import analyze,physical_gram


@torch.no_grad()
def collect(model:BPDModel,module_name:str,components:list[int],n_visits:int,
            rollout:Callable[[],dict[str,torch.Tensor]],*,identity:dict,
            dose:float=.01,max_readout:int=8192):
    """Caller supplies a deterministic full rollout, no reused generation cache.

    Named readout blocks must be fixed shape and ordering. Pass indices are
    invocation counters, whose semantics must be verified by caller. Owns
    and resets wrapper counters; no weight or factor edits are persisted.
    """
    required=("root_id","checkpoint_sha256","factor_sha256","example_id","module_name",
              "visit_ids","step_kind","readout_definition","capture_source")
    if any(k not in identity for k in required):
        raise ValueError("missing provenance field")
    if identity["module_name"]!=module_name or len(identity["visit_ids"])!=n_visits:
        raise ValueError("execution mapping mismatch")
    if len(set(identity["visit_ids"]))!=n_visits or identity["step_kind"] not in ("depth","sequence_time"):
        raise ValueError("invalid visit mapping")
    for k in ("checkpoint_sha256","factor_sha256"):
        s=identity[k]
        if not isinstance(s,str) or len(s)!=64 or any(ch not in "0123456789abcdef" for ch in s):
            raise ValueError("SHA256 required")
    if not 0<dose<=.1 or not 1<=n_visits<=64 or not 1<=len(components)<=32:
        raise ValueError("dose or resource cap")
    if module_name not in model.wrappers or model.target_model.training:
        raise ValueError("requires frozen eval-mode BPD target")
    for w in model.wrappers.values():
        if w.mode!="target" or w.schedule is not None or w.intervention is not None or w.update_running_means or w.record_inputs:
            raise ValueError("requires clean inactive wrappers")
    w=model.wrappers[module_name]
    if len(set(components))!=len(components) or any(type(k)!=int or not 0<=k<w.C for k in components):
        raise ValueError("invalid components")
    norms,gram=physical_gram(w.V[:,components].detach().double().cpu().numpy(),
                            w.U[components,:].detach().double().cpu().numpy())
    raw_runs=[]
    shapes=None
    def execute(component=None,passes=None,scale=0.,label="clean"):
        nonlocal shapes
        writes=[]
        def capture(mod,args,out):
            x=args[0]
            clean=F.linear(x,mod.W_target.to(x.dtype),mod.bias.to(x.dtype) if mod.bias is not None else None)
            delta=out.detach().float()-clean.detach().float()
            writes.append({"visit":mod.calls-1,"write_l2":float(delta.norm()),
                           "write_rms":float(delta.square().mean().sqrt()),
                           "baseline_write_l2":float(clean.detach().float().norm()),
                           "output_dtype":str(out.dtype)})
        hook=w.register_forward_hook(capture)
        try:
            ctx=model.target_capture() if component is None else model.intervene(
                module_name,component,passes=passes,mode="add_alpha",scale=scale)
            with ctx:
                result=rollout()
                if w.calls!=n_visits or [z["visit"] for z in writes]!=list(range(n_visits)):
                    raise RuntimeError("physical module call count/order mismatch")
                if not isinstance(result,dict) or not result:
                    raise ValueError("named readout tensors required")
                now={k:tuple(v.shape) for k,v in result.items()}
                if shapes is None:
                    shapes=now
                if now!=shapes:
                    raise ValueError("readout names/shapes changed")
                if sum(v.numel() for v in result.values())>max_readout:
                    raise ValueError("readout size exceeds capture budget")
                arrays={k:v.detach().double().cpu().reshape(-1).numpy().copy() for k,v in result.items()}
                if any(not np.isfinite(v).all() for v in arrays.values()):
                    raise ValueError("nonfinite readout")
        finally:
            hook.remove()
        raw_runs.append({"label":label,"component":component,"passes":None if passes is None else list(passes),
                         "alpha":scale,"delivered_writes":writes,
                         "readouts":{k:v.tolist() for k,v in arrays.items()}})
        return arrays

    clean=execute()
    replay=execute(label="clean_replay")
    if any(not np.array_equal(clean[k],replay[k]) for k in clean):
        raise RuntimeError("clean rollout is not exactly deterministic")
    # A zero alpha still executes the native intervention arithmetic. Expose
    # any cast/implementation offset before interpreting finite differences.
    zero=execute(components[0],None,0.,"zero_alpha")
    zero_max={k:float(np.max(np.abs(zero[k]-clean[k]))) for k in clean}
    if any(z>1e-6 for z in zero_max.values()):
        raise RuntimeError("native zero-alpha parity failed")
    deriv={}
    finite=[]
    for eps in (dose,dose/2):
        by={k:{"visit":np.zeros((n_visits,len(v),len(components))),
               "tied":np.zeros((len(v),len(components)))} for k,v in clean.items()}
        for col,c in enumerate(components):
            for r in list(range(n_visits))+[None]:
                passes=None if r is None else (r,)
                plus=execute(c,passes,eps/norms[col],"plus")
                minus=execute(c,passes,-eps/norms[col],"minus")
                for k in clean:
                    j=(plus[k]-minus[k])/(2*eps)
                    if r is None:
                        by[k]["tied"][:,col]=j
                    else:
                        by[k]["visit"][r,:,col]=j
                    finite.append({"readout":k,"component":c,"visit":r,"physical_parameter_dose":eps,
                        "plus_shift_rms":float(np.sqrt(np.mean((plus[k]-clean[k])**2))),
                        "minus_shift_rms":float(np.sqrt(np.mean((minus[k]-clean[k])**2))),
                        "even_residual_rms":float(np.sqrt(np.mean(((plus[k]+minus[k])/2-clean[k])**2)))})
        deriv[eps]=by
    atlases={}
    for k in clean:
        a,b=deriv[dose][k],deriv[dose/2][k]
        atlases[k]=analyze(a["visit"],a["tied"],b["visit"],b["tied"],gram)
    return {"schema":"bpd-causal-atlas/native-receipt/v1","identity":identity,
            "component_ids":components,"physical_component_norms":norms.tolist(),
            "readout_shapes":{k:list(v) for k,v in shapes.items()},
            "dose":dose,"zero_alpha_max_error":zero_max,"forward_calls":len(raw_runs),
            "atlases":atlases,"finite_dose_measurements":finite,"raw_runs":raw_runs,
            "scope":"Caller-declared capture provenance; native per-invocation physical parameter edit, not matched activation dose."}


def looped_chase_readouts(adapter,batch,n_visits):
    """Existing LoopedChaseBPDAdapter rollout: centered cursor logits per visit."""
    def run():
        readouts,_,_,_=adapter.rollout(batch,n_visits)
        return {f"logits_visit_{r}":readouts[r].float()-readouts[r].float().mean(-1,keepdim=True)
                for r in range(n_visits)}
    return run
