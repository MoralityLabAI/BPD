"""GPU04: isolate input-conditioned allocation using one frozen direction lens."""
import copy
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.bpd_foundations.rlt_gpu01.gym import (
    teacher, labels, losses, score, digest, sync, REV2, transition,
)
from research.bpd_foundations.fdn03.causal import head, roster

SEEDS = tuple(range(1262401, 1262413))
SMOKE = 1262499
GRID = (0., .25, .5, .75, 1.)
FIXED = tuple(f"grid{i}" for i in range(len(GRID)))
CANDIDATES = (*FIXED, "constant")
ARMS = (*CANDIDATES, "adaptive", "shuffle", "wrong_target", "clean",
        "sham0", "sham1", "sham2", "sham3")


def steer(x, d, chord):
    """Stable exact chord, including zero-dose identity; reject infeasible arcs."""
    r = x.norm(dim=-1, keepdim=True)
    u = x / r
    t = d - (d*u).sum(-1, keepdim=True)*u
    tnorm = t.norm(dim=-1, keepdim=True)
    q = chord/r
    if not bool((torch.isfinite(q) & (q >= 0) & (q < 2) & (r > 0)
                 & ((tnorm > 1e-8) | (q == 0))).all()):
        raise ValueError("infeasible chord or degenerate tangent")
    c = 1-q.square()/2
    sin = q*(1-q.square()/4).sqrt()
    y = r*(c*u+sin*t/tnorm.clamp_min(1e-12))
    return torch.where(chord == 0, x, y)


def rollout(m, h, l, tokens, target, direction, alpha, record=False):
    """Per-recipient alpha chosen before first operation; same remainder on all branches."""
    n = len(l)
    if alpha.shape != (n,) or not bool((torch.isfinite(alpha) & (alpha >= 0) & (alpha <= 1)).all()):
        raise ValueError("invalid allocation")
    if record:
        original_h = h.clone()
        original_head = head(m, h).clone()
    rad = l.norm(dim=-1, keepdim=True)
    first = rad * alpha[:, None, None]
    second = rad * (1-alpha[:, None, None])
    if direction is None:
        first = torch.zeros_like(first)
        second = torch.zeros_like(second)
        ll = l
    else:
        ll = steer(l, direction(l, target, 0), first)
    op = tokens[2:6].repeat_interleave(n).reshape(-1, 1)
    a, b = m.act_step(h.repeat(4, 1, 1), ll.repeat(4, 1, 1), m.encode_inputs(op))
    one = head(m, a)[:, -1].reshape(4, n, -1).transpose(0, 1)
    if record:
        original_a = a.clone()
        original_a_head = head(m, a).clone()
    t = torch.cat([transition(target, i) for i in range(4)])
    bb = b if direction is None else steer(b, direction(b, t, 1), second.repeat(4, 1, 1))
    aa = a.reshape(4, n, *h.shape[1:]).repeat_interleave(4, 0).flatten(0, 1)
    b2 = bb.reshape(4, n, *l.shape[1:]).repeat_interleave(4, 0).flatten(0, 1)
    a2, _ = m.act_step(aa, b2, m.encode_inputs(op.repeat(4, 1)))
    two = head(m, a2)[:, -1].reshape(16, n, -1).transpose(0, 1)
    logits = torch.cat((one, two), 1)
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("nonfinite native logits")
    if not record:
        return logits
    d0 = (ll-l).norm(dim=-1, keepdim=True)
    d1 = (bb-b).norm(dim=-1, keepdim=True)
    errors = [(ll.norm(dim=-1, keepdim=True)-rad).abs().max(),
              (bb.norm(dim=-1)-b.norm(dim=-1)).abs().max(),
              (d0-first).abs().max(), (d1-second.repeat(4,1,1)).abs().max(),
              (d0.repeat(4,1,1)+d1-(rad.repeat(4,1,1) if direction is not None else 0)).abs().max()]
    geometry = float(torch.stack(errors).max())
    same_h = torch.equal(h, original_h) and torch.equal(a, original_a)
    head_error = float(torch.maximum((head(m,h)-original_head).abs().max(),
                                     (head(m,a)-original_a_head).abs().max()))
    if geometry > 1e-4 or not same_h or head_error != 0:
        raise ValueError("delivery certificate failed")
    return logits, dict(geometry=geometry,h_equal=same_h,head=head_error), dict(L0=ll,L1=b,L1_edit=bb)


class Allocator(nn.Module):
    """Five coefficients plus intercept from frozen rank-four z and requested bit."""
    def __init__(self, adaptive):
        super().__init__()
        self.adaptive = adaptive
        self.bias = nn.Parameter(torch.zeros(()))
        if adaptive:
            self.weight = nn.Parameter(torch.zeros(5))

    def forward(self, lens, l, target):
        value = self.bias.expand(len(l))
        if self.adaptive:
            z = lens(l, target)[0].detach()
            feat = torch.cat((z, (2*target-1).float()[:,None]),1)
            value = value + feat @ self.weight
        return .05+.9*value.sigmoid()


def select_fixed(values):
    """Fixed roster, train joint success first, then CE, then roster order."""
    return min(CANDIDATES, key=lambda name: (-values[name]["joint"], values[name]["ce"], CANDIDATES.index(name)))


def shuffle_indices(target):
    ix = torch.arange(len(target), device=target.device)
    for bit in (0,1):
        rows = torch.where(target == bit)[0]
        ix[rows] = rows.roll(1)
    return ix


def parity(m,tokens,rows,lens,device):
    """Compare actual allocator and direction gradients on synthetic smoke model."""
    def measure(dev, mode):
        model=copy.deepcopy(m).to(dev)
        a=copy.deepcopy(lens).to(dev)
        h,l,s=(x.to(dev) for x in rows)
        t=tokens.to(dev)
        alloc=Allocator(True).to(dev)
        if mode=="allocation":
            a.requires_grad_(False)
        def call():
            a.zero_grad(set_to_none=True)
            alloc.zero_grad(set_to_none=True)
            alpha=alloc(a,l,1-s) if mode=="allocation" else l.new_full((len(l),),.75)
            p=rollout(model,h,l,t,1-s,lambda x,y,j:a(x,y)[-1],alpha)
            cost=losses(p,labels(1-s,t)).mean()
            cost.backward()
            params=alloc.parameters() if mode=="allocation" else a.parameters()
            grads=[x.grad.detach().cpu() for x in params if x.grad is not None]
            return p.detach().cpu(),grads
        sync(dev); start=time.perf_counter(); p,g=call(); sync(dev)
        return p,g,time.perf_counter()-start
    result={}
    for mode in ("direction","allocation"):
        a,b=measure(torch.device("cpu"),mode),measure(device,mode)
        torch.testing.assert_close(a[0],b[0],atol=2e-4,rtol=2e-4)
        assert torch.equal(a[0].argmax(-1),b[0].argmax(-1))
        assert len(a[1])==len(b[1])>0
        for x,y in zip(a[1],b[1]):
            torch.testing.assert_close(x,y,atol=2e-4,rtol=2e-4)
        result[mode]=dict(max_logit_error=float((a[0]-b[0]).abs().max()),
                          max_grad_error=max(float((x-y).abs().max()) for x,y in zip(a[1],b[1])),
                          cpu_seconds=a[2],device_seconds=b[2],argmax_equal=True)
    return dict(argmax_equal=True,objectives=result)


def run(seed,device,smoke=False):
    if seed not in ((SMOKE,) if smoke else SEEDS):
        raise ValueError("unregistered seed")
    m,tokens,tr,dev,lens,teacher_loss,history=teacher(seed,8 if smoke else 128)
    thash=digest(m); initial=digest(lens)
    check=parity(m,tokens,tr,lens,device) if smoke else None
    m=m.to(device); tokens=tokens.to(device); lens=lens.to(device)
    h,l,s=(x.to(device) for x in tr); target=1-s; cf=labels(target,tokens)
    steps=5 if smoke else 96
    raw={"teacher_loss_history":np.asarray(history)}
    centers=torch.stack([l[s==i].mean(0) for i in range(2)])
    opt=torch.optim.AdamW(lens.parameters(),lr=.004,weight_decay=.01)
    direction=lambda x,y,j:lens(x,y)[-1]
    trace=[]
    # Identical direction lens for all arms. Cycle fixed schedules before freezing.
    for step in range(steps):
        alpha=l.new_full((len(l),),GRID[step%len(GRID)])
        z,recon,nxt,_=lens(l,target)
        obs=F.mse_loss(recon,l.flatten(1)/8)+F.mse_loss(z[:,0],(2*s-1).float())+F.mse_loss(nxt,centers[target].flatten(1)/8)
        ce=losses(rollout(m,h,l,tokens,target,direction,alpha),cf).mean()
        cost=obs+2*ce
        if not torch.isfinite(cost): raise ValueError("nonfinite direction loss")
        trace.append([float(cost.detach()),float(ce.detach())])
        opt.zero_grad(set_to_none=True); cost.backward(); opt.step()
    raw["direction_loss"]=np.asarray(trace)
    lens.eval().requires_grad_(False)
    lens_hash=digest(lens)
    allocs={}
    fits={}
    for name,adaptive in (("constant",False),("adaptive",True)):
        alloc=Allocator(adaptive).to(device)
        opt=torch.optim.AdamW(alloc.parameters(),lr=.004,weight_decay=.01)
        trace=[]
        for _ in range(steps):
            a=alloc(lens,l,target)
            cost=losses(rollout(m,h,l,tokens,target,direction,a),cf).mean()
            if not torch.isfinite(cost): raise ValueError("nonfinite allocation loss")
            trace.append(float(cost.detach()))
            opt.zero_grad(set_to_none=True); cost.backward(); opt.step()
        raw[name+"_loss"]=np.asarray(trace)
        alloc.eval().requires_grad_(False)
        allocs[name]=alloc
        fits[name]={"weight_sha256":digest(alloc)}
        raw[name+"_params"]=np.concatenate([v.detach().cpu().numpy().reshape(-1) for v in alloc.parameters()])
    def allocations(x,y):
        return {**{name:x.new_full((len(x),),v) for name,v in zip(FIXED,GRID)},
                **{name:a(lens,x,y) for name,a in allocs.items()}}
    # No held outcomes accessed until this selection is frozen.
    values={}
    with torch.no_grad():
        raw["train_z"]=lens(l,target)[0].cpu().numpy()
        train_alpha=allocations(l,target)
        for name,a in train_alpha.items():
            p=rollout(m,h,l,tokens,target,direction,a)
            raw[name+"_train_logits"]=p.cpu().numpy()
            raw[name+"_train_alpha"]=a.cpu().numpy()
            values[name]=dict(joint=int((p.argmax(-1)==cf)[:,REV2].all(1).sum()),ce=float(losses(p,cf).mean()))
    selected=select_fixed(values)
    raw["train_state"]=s.cpu().numpy(); raw["train_cf"]=cf.cpu().numpy()
    raw["train_ids"]=np.asarray([(int(bit),*map(int,w),*([-1]*(3-k))) for k in (1,2) for bit,w in roster(k)])
    h,l,s=(x.to(device) for x in dev); target=1-s
    gold,cf=labels(s,tokens),labels(target,tokens)
    g=torch.Generator().manual_seed(seed+50000)
    def noise(shape): return torch.randn(shape,generator=g).to(device)
    with torch.no_grad():
        raw["held_z"]=lens(l,target)[0].cpu().numpy()
        a=allocations(l,target)
        ix=shuffle_indices(target)
        raw["shuffle_index"]=ix.cpu().numpy()
        a["shuffle"]=a["adaptive"][ix]
        a["wrong_target"]=allocs["adaptive"](lens,l,s)
        a["clean"]=l.new_zeros(len(l))
        for j in range(4): a[f"sham{j}"]=a["adaptive"]
        clean=rollout(m,h,l,tokens,target,None,a["clean"]).argmax(-1)==gold
        arms={}; hits={}
        for name in ARMS:
            d=direction
            if name=="clean": d=None
            elif name.startswith("sham"):
                d0,d1=noise(l.shape),noise(l.repeat(4,1,1).shape)
                d=lambda x,y,j:d0 if j==0 else d1
            t=s if name=="wrong_target" else target
            p,cert,states=rollout(m,h,l,tokens,t,d,a[name],True)
            arms[name]=dict(score(p,gold,cf,clean),certificate=cert,
                            mean_alpha=float(a[name].mean()),std_alpha=float(a[name].std(unbiased=False)))
            hits[name]=(p.argmax(-1)==cf)[:,REV2].all(1).cpu().numpy()
            raw[name+"_logits"]=p.cpu().numpy(); raw[name+"_alpha"]=a[name].cpu().numpy()
            raw.update({name+"_"+k:v.cpu().numpy() for k,v in states.items()})
    if digest(lens)!=lens_hash or digest(m)!=thash: raise ValueError("frozen model changed")
    raw.update({k:x.cpu().numpy() for k,x in dict(H=h,L=l,state=s,tokens=tokens,gold=gold,counterfactual=cf).items()})
    raw["held_ids"]=np.asarray([(int(bit),*map(int,w)) for bit,w in roster(3)])
    x,y=hits["adaptive"],hits[selected]
    return dict(seed=seed,teacher_sha256=thash,teacher_loss=teacher_loss,
                initial_lens_sha256=initial,frozen_lens_sha256=lens_hash,parity=check,
                fits=fits,train_selection=values,selected_fixed=selected,arms=arms,
                primary=float(x.mean()-y.mean()),
                shams=[float(hits[f"sham{j}"].mean()-hits[f"sham{j+1}"].mean()) for j in (0,2)],
                paired_gain=int((x&~y).sum()),paired_loss=int((~x&y).sum())),raw
