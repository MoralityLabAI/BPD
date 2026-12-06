"""Native derivative admission for frozen packed experts + one tied LoRA.

No weights downloaded; no optimizer. The actual pretrained path must pass
this gate on the owner's GPU. Checkpointing replays expert *forward*, not a
learned inverse. Tiny CI contracts exercise the same mechanism on CPU.
"""
from __future__ import annotations
from contextlib import contextmanager,nullcontext
import hashlib,json,math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

def norm(xs):
    return math.sqrt(sum(float((x.detach().double()**2).sum()) for x in xs))

def flat_dot(a,b):
    return sum(float((x.detach().double()*y.detach().double()).sum()) for x,y in zip(a,b,strict=True))

def compare(a,b):
    d=tuple(x-y for x,y in zip(a,b,strict=True))
    n=norm(a);m=norm(b)
    return {"reference_norm":n,"candidate_norm":m,"absolute_l2":norm(d),
        "relative_l2":norm(d)/max(n,1e-30),"max_abs":max(float(x.detach().abs().max()) for x in d),
        "cosine":flat_dot(a,b)/max(n*m,1e-30)}

def tensor_hash(x):
    h=hashlib.sha256()
    h.update(json.dumps([str(x.dtype),list(x.shape)],separators=(",",":")).encode())
    h.update(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def factor_hash(adapter):
    return [tensor_hash(p) for p in adapter.leaves()]

def effective_delta_norm(A0,B0,A,B):
    """Frobenius norm of A B - A0 B0 via a 2r Gram matrix.

    The actual dense projection uses the FP32 update A@B, cast to native
    output dtype after the multiplication. This norm is the unrounded
    effective weight delta, not the actual rounded activation write.
    """
    if A.ndim!=2 or B.ndim!=2 or A0.shape!=A.shape or B0.shape!=B.shape or A.shape[1]!=B.shape[0]:raise ValueError("LoRA factor geometry")
    # Difference-factor form avoids subtracting two large, nearly equal
    # products after Gram formation.
    a=torch.cat([A.detach().double()-A0.detach().double(),A0.detach().double()],dim=1)
    b=torch.cat([B.detach().double(),B.detach().double()-B0.detach().double()],dim=0)
    v=float(((a.T@a)*(b@b.T)).sum())
    return math.sqrt(max(0.,v))

class CappedReferenceTape:
    """Conservative cap on cumulative saved-tensor payload bytes.

    Offload native CUDA saved tensors, preserving their dtype/shape/values.
    CPU-only fixture mode also copies CPU tensors to exercise the hooks.
    Does not count allocator overhead, Python objects or live workspaces.
    No compression, approximation, deduplication or learned backward.
    """
    def __init__(self,cap_bytes,*,include_cpu=False):
        if type(cap_bytes)is not int or cap_bytes<1:raise ValueError("positive reference tape cap required")
        self.cap_bytes=cap_bytes;self.include_cpu=include_cpu;self.bytes=0;self.count=0;self.restores=0
    def pack(self,x):
        if x.device.type!="cuda" and not self.include_cpu:return (None,x.detach())
        n=x.numel()*x.element_size()
        if self.bytes+n>self.cap_bytes:raise RuntimeError("bounded CPU reference tape cap exceeded")
        self.bytes+=n;self.count+=1
        return (x.device,x.detach().to("cpu",copy=True))
    def unpack(self,payload):
        device,tensor=payload
        if device is None:return tensor
        self.restores+=1
        return tensor.to(device)
    def context(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack,self.unpack)
    def receipt(self):
        return {"cap_bytes":self.cap_bytes,"saved_payload_bytes_cumulative":self.bytes,
            "offloaded_tensors":self.count,"unpack_calls":self.restores,
            "scope":"cumulative tensor payload; excludes host allocator and live workspace"}

class ExpertReplay:
    """Scoped eager expert replay, non-reentrant, same routing inputs.

    Instrument actual expert forward calls. Non-reentrant checkpoint can
    stop replay early after all required saved tensors are regenerated.
    It does not prove exact native backward support; use the parity gate.
    Mutable KV caches and weight changes during a pullback are forbidden.
    """
    def __init__(self,experts,enabled):
        self.experts=tuple(experts);self.enabled=bool(enabled)
        if not self.experts or len({id(e) for e in self.experts})!=len(self.experts):raise ValueError("unique expert modules required")
        self.calls=0;self.recompute_calls=0;self._recompute=False;self._original=[]
    @contextmanager
    def phase(self,recompute):
        old=self._recompute;self._recompute=recompute
        try:yield
        finally:self._recompute=old
    def __enter__(self):
        for e in self.experts:
            orig=e.forward
            self._original.append((e,orig,"forward" in e.__dict__))
            def wrapped(*args,_orig=orig,**kwargs):
                def actual(*a,**kw):
                    self.calls+=1;self.recompute_calls+=int(self._recompute)
                    return _orig(*a,**kw)
                if self.enabled and torch.is_grad_enabled():
                    return checkpoint(actual,*args,use_reentrant=False,
                        preserve_rng_state=True,context_fn=lambda:(self.phase(False),self.phase(True)),**kwargs)
                return actual(*args,**kwargs)
            e.forward=wrapped
        return self
    def __exit__(self,*exc):
        for e,orig,had in reversed(self._original):
            if had:e.forward=orig
            else:delattr(e,"forward")
        self._original.clear()

@contextmanager
def math_rng():
    """Only Torch RNG; the native forward must be deterministic and cache-free."""
    cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:torch.cuda.set_rng_state_all(cuda)

def capture_gradient(forward,adapter,experts,row,*,replay,expected_visits,reference_tape=None,on_event=lambda *a,**k:None):
    """Differentiate actual terminal CE; retain all invocation cotangents."""
    outputs=[];leaves=adapter.leaves()
    def hook(_m,_a,out):
        if not torch.is_tensor(out) or not out.requires_grad:raise ValueError("detached shared invocation")
        outputs.append(out)
    if replay and reference_tape is not None:raise ValueError("reference tape and replay must be separate")
    before=factor_hash(adapter);handle=adapter.register_forward_hook(hook)
    tape_context=reference_tape.context() if reference_tape is not None else nullcontext()
    try:
        with math_rng(),ExpertReplay(experts,replay) as context,torch.enable_grad(),tape_context:
            on_event("gradient_forward_start",replay=replay)
            z=forward(row)
            if z.ndim!=1 or not torch.isfinite(z).all() or not z.requires_grad or row.target>=z.numel():raise ValueError("invalid differentiable terminal logits")
            if len(outputs)!=expected_visits or len({id(x) for x in outputs})!=len(outputs):raise ValueError("unexpected actual invocation count")
            loss=F.cross_entropy(z.float()[None],torch.tensor([row.target],device=z.device))
            on_event("gradient_backward_start",replay=replay,expert_calls=context.calls)
            gs=torch.autograd.grad(loss,(*leaves,*outputs),allow_unused=True)
            if any(g is None or not torch.isfinite(g).all() for g in gs):raise ValueError("missing or nonfinite native cotangent")
            # A is intentionally inactive at B=0. Every invocation needs
            # a nonzero cotangent, and the combined adapter gradient must exist.
            g=tuple(x.detach().cpu().clone() for x in gs[:len(leaves)])
            visit=tuple(x.detach().cpu().clone() for x in gs[len(leaves):])
            if norm(g)<=1e-12 or any(norm([v])<=1e-12 for v in visit):raise ValueError("unresolved native gradient path")
            out={"loss":float(loss.detach()),"logits":z.detach().cpu().float().clone(),
                "gradients":g,"visit_gradients":visit,"expert_calls":context.calls,
                "recomputed_expert_calls":context.recompute_calls,"leaf_norms":[norm([x]) for x in g],
                "visit_norms":[norm([x]) for x in visit],"reference_cpu_tape":reference_tape.receipt() if reference_tape is not None else None}
            on_event("gradient_backward_complete",replay=replay,expert_calls=context.calls,
                recomputed_expert_calls=context.recompute_calls)
    finally:handle.remove()
    if factor_hash(adapter)!=before or any(p.grad is not None for p in leaves):raise ValueError("gradient probe mutated adapter")
    return out

def direction_trials(forward,adapter,row,gradients,*,radii,minimum_signal=1e-4,
                     relative_error_limit=.35,on_event=lambda *a,**k:None):
    """Central secants in fixed FP32 factor directions, with exact rollback.

    BF16/native routing makes the finite secant noisy or piecewise constant.
    An unresolved or contradictory measurement is a failed admission,
    never silently promoted into a proof of the derivative.
    """
    leaves=adapter.leaves();old=tuple(p.detach().clone() for p in leaves)
    g=tuple(v.to(p.device,p.dtype) for p,v in zip(leaves,gradients,strict=True));gn=norm(g)
    if not math.isfinite(gn) or gn<=1e-12:raise ValueError("unsupported gradient direction")
    radii=tuple(float(r) for r in radii)
    if not radii or len(set(radii))!=len(radii) or any(not math.isfinite(r) or not 0<r<=1 for r in radii):raise ValueError("invalid finite radius roster")
    if not 0<minimum_signal or not 0<relative_error_limit<=1:raise ValueError("invalid finite difference thresholds")
    v=tuple(x/gn for x in g);before=factor_hash(adapter)
    def restore():
        with torch.no_grad():
            for p,x in zip(leaves,old):p.copy_(x)
        if factor_hash(adapter)!=before:raise RuntimeError("adapter rollback failed")
    def run(sign,r):
        restore()
        with torch.no_grad():
            for p,x,d in zip(leaves,old,v):p.copy_(x+sign*r*d)
            on_event("secant_forward",radius=r,sign=sign)
            with math_rng():
                z=forward(row)
                if z.ndim!=1 or row.target>=z.numel() or not torch.isfinite(z).all():raise ValueError("invalid secant logits")
                L=float(F.cross_entropy(z.float()[None],torch.tensor([row.target],device=z.device)))
        delta=tuple(p.detach()-x for p,x in zip(leaves,old))
        return {"loss":L,"delivered_factor_norm":norm(delta),"effective_weight_norm":effective_delta_norm(*old,*leaves),
            "linearized_loss_delta":flat_dot(g,delta)}
    results=[]
    try:
        for r in radii:
            pos=run(1,r);neg=run(-1,r)
            observed=pos["loss"]-neg["loss"];predicted=pos["linearized_loss_delta"]-neg["linearized_loss_delta"]
            err=abs(observed-predicted)/max(abs(predicted),minimum_signal)
            supported=abs(predicted)>=minimum_signal and abs(observed)>=minimum_signal
            results.append({"radius":r,"positive":pos,"negative":neg,"observed_difference":observed,
                "predicted_difference":predicted,"relative_error":err,"supported":supported,
                "admitted":bool(supported and observed*predicted>0 and err<=relative_error_limit)})
    finally:restore()
    return {"gradient_norm":gn,"minimum_signal":minimum_signal,"relative_error_limit":relative_error_limit,
        "rows":results,"any_admitted":any(r["admitted"] for r in results),"rollback_verified":True}

def qualify(forward,adapter,experts,row,*,expected_visits=3,gradient_rtol=.025,logit_atol=1e-4,
            radii=(.005,.02,.08,.32),minimum_signal=1e-4,relative_error_limit=.35,reference_tape=None,on_event=lambda *a,**k:None):
    """One actual prompt, full-tape vs expert replay and finite secants.

    No optimizer or final training permission. A replay gate failure must
    preserve the exception and stop. The thresholds are registered before
    the run, not selected from a downstream task evaluation.
    """
    before=factor_hash(adapter)
    with torch.no_grad(),math_rng():
        adapter.enabled=False
        try:base=forward(row).detach().cpu().float()
        finally:adapter.enabled=True
        initial=forward(row).detach().cpu().float()
    base_error=float((initial-base).abs().max())
    if base_error>logit_atol or not torch.equal(initial.argmax(),base.argmax()):raise ValueError("zero-adapter forward parity")
    refs=[]
    for replay in (False,True):
        if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
        q=capture_gradient(forward,adapter,experts,row,replay=replay,expected_visits=expected_visits,reference_tape=None if replay else reference_tape,on_event=on_event)
        q["peak_cuda_allocated"]=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        q["peak_cuda_reserved"]=torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None
        refs.append(q)
    a,b=refs
    logit_error=float((a["logits"]-b["logits"]).abs().max())
    gp=compare(a["gradients"],b["gradients"]);vp=compare(a["visit_gradients"],b["visit_gradients"])
    passed=bool(logit_error<=logit_atol and torch.equal(a["logits"].argmax(),b["logits"].argmax())
        and gp["relative_l2"]<=gradient_rtol and vp["relative_l2"]<=gradient_rtol
        and b["recomputed_expert_calls"]>0)
    summary={"zero_adapter_logit_error":base_error,"logit_error":logit_error,
        "gradient_comparison":gp,"invocation_cotangent_comparison":vp,"replay_parity_passed":passed,
        "full_tape":{k:v for k,v in a.items() if k not in ("logits","gradients","visit_gradients")},
        "expert_replay":{k:v for k,v in b.items() if k not in ("logits","gradients","visit_gradients")}}
    if passed:
        summary["finite_secants"]=direction_trials(forward,adapter,row,a["gradients"],radii=radii,
            minimum_signal=minimum_signal,relative_error_limit=relative_error_limit,on_event=on_event)
    summary["qualified"]=bool(passed and summary.get("finite_secants",{}).get("any_admitted"))
    summary["adapter_hashes"]=factor_hash(adapter)
    if summary["adapter_hashes"]!=before:raise RuntimeError("derivative qualification changed adapter")
    return summary
