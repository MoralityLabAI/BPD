"""LENS-CAT-01: compositional local-loss adjoints and semantic transport.

PyTorch reference adapter. Pure, deterministic, visit-addressed transitions
on the COMPLETE recurrent state; no model download or native inverse assumed.
The caller owns model state/reset, checkpoint identity and resource supervision.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Callable, Sequence
import torch
import torch.nn.functional as F

@dataclass(frozen=True)
class AdjointResult:
    loss: float
    output: torch.Tensor
    initial_grad: torch.Tensor
    parameter_grads: tuple[torch.Tensor, ...]
    receipt: dict

def _check_state(v,like):
    if not isinstance(v,torch.Tensor) or v.shape!=like.shape or v.dtype!=like.dtype or v.device!=like.device or not torch.isfinite(v).all():
        raise ValueError("recurrent state shape, dtype, device or finiteness changed")
    return v

def _loss(loss_at,h,t):
    v=loss_at(h,t)
    if not isinstance(v,torch.Tensor) or v.ndim!=0 or v.device!=h.device or not v.is_floating_point() or not torch.isfinite(v):
        raise ValueError("finite scalar local loss required")
    return v

def _close(a,b,atol,rtol,name):
    if not torch.allclose(a,b,atol=atol,rtol=rtol):raise ValueError("replay parity failed: "+name)
    return float((a.detach().double()-b.detach().double()).abs().max())

def replay_adjoint(step:Callable,loss_at:Callable,h0:torch.Tensor,parameters:Sequence[torch.Tensor],*,depth:int,interval:int=1,atol:float=1e-10,rtol:float=1e-9,edge_loss:Callable|None=None):
    """Sum local losses at t=0..depth and differentiate exactly by local VJPs.

    step(h,t) computes h_(t+1), loss_at(h,t) is the scalar loss at that
    state. A single tensor represents ALL state required for deterministic
    replay, including full sequence positions. Captured immutable inputs,
    masks and addressed noise are permitted. Callers must disable mutable
    KV cache, running-state updates and stochastic unreplayed effects.
    Tied parameters must occur once in parameters, as trainable leaf tensors;
    closures can refer to frozen model/lens parameters too. No mutation or
    optimizer step during the forward/reverse computation.

    Optional edge_loss(h_t,h_(t+1),t) adds a scalar adjacent-state loss.
    Its pullback includes both endpoints and any explicit parameter dependence.
    It is differentiated through step, never through a guessed inverse.
    This routine returns gradients; it never writes .grad or applies updates.
    initial_grad is the pullback to h0. If h0 is parameter-dependent, the
    caller must compose that pullback into its producer. No higher-order AD.
    """
    params=tuple(parameters)
    if type(depth)is not int or type(interval)is not int or depth<1 or not 1<=interval<=depth:raise ValueError("invalid replay schedule")
    if not all(math.isfinite(v) and v>=0 for v in (atol,rtol)):raise ValueError("invalid parity tolerance")
    if not isinstance(h0,torch.Tensor) or not h0.is_floating_point() or not h0.numel() or not torch.isfinite(h0).all():raise ValueError("finite initial state required")
    if not params or len({id(p) for p in params})!=len(params) or any(not isinstance(p,torch.Tensor) or not p.is_leaf or not p.requires_grad or not p.is_floating_point() or not torch.isfinite(p).all() for p in params):
        raise ValueError("unique finite trainable leaf parameters required")
    # Reject storage aliases: the caller should pass the actual shared leaf.
    storages=[(p.device,p.untyped_storage().data_ptr()) for p in params]
    if len(set(storages))!=len(storages):raise ValueError("parameter storage aliases")
    versions=tuple(p._version for p in params)
    def unchanged():
        if tuple(p._version for p in params)!=versions:raise ValueError("parameter mutation during replay")
    h=h0.detach().clone();boundaries={0:h};values=[];edge_values=[];forward_calls=0
    with torch.no_grad():
        for t in range(depth):
            values.append(_loss(loss_at,h,t).detach().clone())
            q=_check_state(step(h,t),h);forward_calls+=1
            if edge_loss is not None:edge_values.append(_loss(lambda z,j:edge_loss(z,q,j),h,t).detach().clone())
            h=q.detach().clone()
            if (t+1)%interval==0 or t+1==depth:boundaries[t+1]=h
        values.append(_loss(loss_at,h,depth).detach().clone())
    unchanged()
    output=h.detach().clone()
    grads=[torch.zeros_like(p) for p in params]
    peak_slots=len(boundaries);replay_calls=0;vjp_calls=0;max_state_err=0.;max_loss_err=0.;max_edge_err=0.
    def add(gs):
        for i,g in enumerate(gs):
            if g is not None:
                if not torch.isfinite(g).all():raise ValueError("nonfinite parameter cotangent")
                grads[i]+=g.detach()
    # Keep local loss gradients through the frozen lens with respect to state.
    # Frozen lens parameters themselves are excluded from params.
    with torch.enable_grad():
        state=output.detach().requires_grad_(True)
        term=_loss(loss_at,state,depth)
        max_loss_err=max(max_loss_err,_close(term,values[depth],atol,rtol,"terminal loss"))
        g=torch.autograd.grad(term+state.sum()*0,(state,*params),allow_unused=True)
        adj=g[0].detach();add(g[1:])
        del state,term,g
    if not torch.isfinite(adj).all():raise ValueError("nonfinite terminal cotangent")
    ends=sorted(boundaries)
    for start,end in reversed(list(zip(ends[:-1],ends[1:]))):
        # Reconstruct one segment without retaining its internal AD graphs.
        endpoint=boundaries.pop(end);start_state=boundaries[start]
        states=[start_state]
        with torch.no_grad():
            for t in range(start,end):
                q=_check_state(step(states[-1],t),h0);replay_calls+=1
                states.append(q.detach().clone())
        max_state_err=max(max_state_err,_close(states[-1],endpoint,atol,rtol,"segment endpoint"))
        peak_slots=max(peak_slots,len(boundaries)+len(states)-1+1) # excludes alias at start
        for t in range(end-1,start-1,-1):
            next_state=states.pop()
            with torch.enable_grad():
                h=states[-1].detach().requires_grad_(True)
                nxt=_check_state(step(h,t),h0);vjp_calls+=1
                max_state_err=max(max_state_err,_close(nxt,next_state,atol,rtol,"local primal"))
                local=_loss(loss_at,h,t)
                max_loss_err=max(max_loss_err,_close(local,values[t],atol,rtol,"local loss"))
                # Treat the incoming cotangent as a constant. The VJP sums
                # the transition pullback with the local loss pullback.
                edge=h.new_zeros(()) if edge_loss is None else _loss(lambda z,j:edge_loss(z,nxt,j),h,t)
                if edge_loss is not None:max_edge_err=max(max_edge_err,_close(edge,edge_values[t],atol,rtol,"edge loss"))
                objective=(nxt*adj).sum()+local+edge+h.sum()*0
                g=torch.autograd.grad(objective,(h,*params),allow_unused=True)
                adj=g[0].detach();add(g[1:])
            if not torch.isfinite(adj).all():raise ValueError("nonfinite state cotangent")
            del h,nxt,local,edge,objective,g,next_state
        unchanged()
        del endpoint,start_state,states
    state_bytes=h0.numel()*h0.element_size()
    receipt={"depth":depth,"interval":interval,"initial_forward_calls":forward_calls,"replay_forward_calls":replay_calls,
        "local_vjp_primal_calls":vjp_calls,"total_step_calls":forward_calls+replay_calls+vjp_calls,
        "local_loss_count":depth+1,"edge_loss_count":len(edge_values),"max_edge_replay_error":max_edge_err,"peak_retained_state_slots_upper":peak_slots,
        "retained_state_bytes_upper":peak_slots*state_bytes,"max_state_replay_error":max_state_err,
        "max_loss_replay_error":max_loss_err,"gradient_kind":"exact_finite_local_loss_adjoint_subject_to_replay_parity",
        "accounting":"retained checkpoint/segment states; excludes h0/final copy, live primitive graphs and workspace, parameters, cotangents, scalar losses, allocator/RNG and input tensors"}
    return AdjointResult(math.fsum(float(v) for v in values+edge_values),output,adj,tuple(grads),receipt)

def semantic_pullback_loss(logits,allowed,*,reduction="mean"):
    """Negative log mass of verifier-admissible states.

    The last axis is a fixed training semantic-state roster, not a per-case
    candidate set for deployment. allowed may come from exact forward and
    backward reachability; it is detached evaluator supervision.
    """
    if logits.ndim<2 or allowed.shape!=logits.shape or allowed.dtype!=torch.bool or allowed.device!=logits.device or not torch.isfinite(logits).all() or not allowed.any(-1).all():raise ValueError("nonempty verified semantic support required")
    z=logits.log_softmax(dim=-1)
    loss=-torch.logsumexp(z.masked_fill(~allowed,float("-inf")),dim=-1)
    if reduction=="none":return loss
    if reduction=="mean":return loss.mean()
    if reduction=="sum":return loss.sum()
    raise ValueError("invalid reduction")

def permutation_consistency(logits_before,logits_after,permutation):
    """Symmetric KL after transporting the before distribution by an exact bijection.

    permutation[...,i] is the successor state of i. The inverse is valid
    only on the declared finite semantic domain, not on neural activations.
    Both endpoints still require independent labels or allowed-state loss;
    consistency alone admits uninformative distributions.
    """
    if logits_before.ndim!=2 or logits_before.shape!=logits_after.shape or permutation.shape!=logits_before.shape or permutation.dtype!=torch.long or any(v.device!=logits_before.device for v in (logits_after,permutation)) or not all(torch.isfinite(v).all() for v in (logits_before,logits_after)):raise ValueError("invalid semantic transition geometry")
    B,K=logits_before.shape;ids=torch.arange(K,device=permutation.device).expand(B,K)
    if not torch.equal(permutation.sort(-1).values,ids):raise ValueError("transition is not a bijection; use verified allowed states")
    inv=permutation.argsort(-1)
    a=logits_before.log_softmax(-1).gather(-1,inv);b=logits_after.log_softmax(-1)
    return .5*((a.exp()-b.exp())*(a-b)).sum(-1).mean()

def gradient_agreement(task,aux,eps=1e-30):
    """First-order gradient diagnostic in the actual tied parameter space.

    No update/selection: positive dot means decreasing aux alone locally
    tends to decrease task loss; finite steps require actual evaluation.
    """
    if len(task)!=len(aux) or not task:raise ValueError("paired parameter gradients required")
    dot=nt=na=0.
    for a,b in zip(task,aux):
        if a.shape!=b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError("gradient geometry")
        a=a.detach().double();b=b.detach().double()
        dot+=float((a*b).sum());nt+=float((a*a).sum());na+=float((b*b).sum())
    return {"dot":dot,"task_norm":math.sqrt(nt),"aux_norm":math.sqrt(na),
        "cosine":dot/math.sqrt(nt*na) if nt*na>eps else None}
