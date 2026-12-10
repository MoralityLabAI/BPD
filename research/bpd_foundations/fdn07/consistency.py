"""FDN-07: direct native optimization of bounded unary behavioral consistency."""
import argparse
import hashlib
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from research.bpd_foundations.fdn03.causal import TABLE, PureSudokuTRM, roster, roll, head, norm, maximum, flat
from research.bpd_foundations.fdn05.behavior import WORDS, REV, RESET, future

SEEDS = tuple(range(1261201, 1261213))
SMOKE = 1261299
TAU = .5
ARMS = ("clean", "scalar", "mean6", "maximin6", "meanIX", "shuffled6", "sham0", "sham1", "sham2", "sham3", "full_donor", "privileged6")


def labels(s, tokens):
    out = []
    for word in WORDS:
        b = s
        for op in word:
            b = TABLE[op, b]
        out.append(tokens[b])
    return torch.stack(out, 1)


def margin(logits, gold):
    target = logits.gather(-1, gold[..., None]).squeeze(-1)
    other = logits.masked_fill(F.one_hot(gold, logits.shape[-1]).bool(), -torch.inf).amax(-1)
    return target - other


def objective(logits, gold, kind):
    loss = F.softplus(-margin(logits, gold))
    if kind == "meanIX":
        main = loss[:, :2].mean(1)
    elif kind == "mean6":
        main = loss[:, REV].mean(1)
    elif kind == "maximin6":
        main = TAU * (torch.logsumexp(loss[:, REV] / TAU, 1) - math.log(len(REV)))
    else:
        raise ValueError(kind)
    return (main + .25 * loss[:, RESET].mean(1)).mean()


def ninety(x, q, project):
    """Differentiable radius-preserving 90-degree rotation, including zero radius."""
    r = norm(x)
    u = x / r.clamp_min(1e-30)
    t = project(q)
    t = t - (t*u).sum(-1, keepdim=True)*u
    n = norm(t)
    if bool(((n < 1e-10) & (r > 1e-10)).any()):
        eye = project(torch.eye(x.shape[-1], dtype=x.dtype, device=x.device))
        c = eye[None,None,:,:] - (eye[None,None,:,:]*u[:,:,None,:]).sum(-1,keepdim=True)*u[:,:,None,:]
        idx = c.square().sum(-1).argmax(-1)
        fb = c.gather(2, idx[:,:,None,None].expand(-1,-1,1,x.shape[-1])).squeeze(2)
        assert (norm(fb)[r > 1e-10] > 1e-10).all()
        t = torch.where(n < 1e-10, fb, t)
    return torch.where(r > 1e-10, r*t/norm(t).clamp_min(1e-30), x)


def identity(x):
    return x


def edit(h, l, directions, null):
    n = null(h)
    return h-n+ninety(n, directions[:,0], null), ninety(l, directions[:,1], identity)


def outcome(logits, gold):
    hit = logits.argmax(-1) == gold
    return {"ix":int(hit[:,:2].sum()), "both":int(hit[:,:2].all(1).sum()),
            "rev":int(hit[:,REV].sum()), "rev_all":int(hit[:,REV].all(1).sum()),
            "reset":int(hit[:,RESET].sum()), "reset_all":int(hit[:,RESET].all(1).sum()),
            "full":int(hit.all(1).sum()), "per_word":hit.sum(0).tolist()}


def fit_direction(m, h, l, target, tokens, init, null, steps, kind, gold=None, privileged=False):
    """Freeze native weights; update direction policy, never recipient embeddings."""
    gold = labels(target, tokens) if gold is None else gold
    p = torch.nn.Parameter((init[target] if privileged else init).clone())
    opt = torch.optim.AdamW([p], lr=.03, weight_decay=0.)
    losses = []
    for _ in range(steps):
        eh, el = edit(h, l, p if privileged else p[target], null)
        logits = future(m, eh.float(), el.float(), tokens, WORDS)
        loss = objective(logits, gold, kind)
        assert bool(torch.isfinite(loss))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p], 2., error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        eh, el = edit(h,l,p if privileged else p[target],null)
        logits = future(m,eh.float(),el.float(),tokens,WORDS)
        assert torch.isfinite(logits).all()
    return p.detach(), dict(losses=losses, final=outcome(logits,gold))


def run(seed, teacher_steps, fit_steps, oracle_steps):
    torch.manual_seed(seed)
    tokens = torch.tensor(random.Random(seed).sample(range(1,11),6))
    m = PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
    opt = torch.optim.AdamW(m.parameters(),lr=.004)
    for _ in range(teacher_steps):
        loss = sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True); opt.step()
    m.eval(); m.requires_grad_(False)
    digest = hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        digest.update(k.encode()); digest.update(v.contiguous().numpy().tobytes())
    gen = torch.Generator().manual_seed(seed+60000)
    with torch.no_grad():
        th,tl,ts = (torch.cat(a) for a in zip(*(roll(m,roster(k),tokens)[-1] for k in range(3))))
        th,tl = th.double(),tl.double()
        delta = torch.stack((th[ts==1].mean(0)-th[ts==0].mean(0),tl[ts==1].mean(0)-tl[ts==0].mean(0)))
        delta = delta/norm(delta).clamp_min(1e-30)
        init = torch.stack((-delta,delta))
        _,sv,vh = torch.linalg.svd(m.lm_head.weight.double(),full_matrices=False)
        basis = vh[sv>1e-8*sv[0]]
        def null(x): return x-(x@basis.T)@basis
        shuffle = torch.randperm(len(ts),generator=gen)
        target = 1-ts; badgold = labels(target,tokens)[shuffle]
    fits = {}; policies = {}
    for name in ("mean6","maximin6","meanIX","shuffled6"):
        policies[name],fits[name] = fit_direction(m,th,tl,target,tokens,init,null,fit_steps,
            "maximin6" if name=="shuffled6" else name, badgold if name=="shuffled6" else None)
    with torch.no_grad():
        h,l,s = roll(m,roster(3),tokens)[-1]; h,l = h.double(),l.double(); t = 1-s
        gold,cf = labels(s,tokens),labels(t,tokens)
        assert torch.equal(gold[:,RESET],cf[:,RESET])
        arms = {"clean":(h,l),"scalar":edit(h,l,init[t],null)}
        for name,p in policies.items(): arms[name] = edit(h,l,p[t],null)
        for j in range(4):
            q = torch.randn((len(h),2,*h.shape[1:]),dtype=h.dtype,generator=gen)
            arms[f"sham{j}"] = edit(h,l,q,null)
        idx = torch.cdist(flat(h,l),flat(th,tl)).masked_fill(s[:,None]==ts[None,:],torch.inf).argmin(1)
        arms["full_donor"] = (th[idx],tl[idx])
    # The ordinary policies are fixed before reading any development futures.
    # Score them before the separate outcome-informed privileged diagnostic.
    raw = {"state":s.numpy(),"tokens":tokens.numpy(),"gold":gold.numpy(),"counterfactual":cf.numpy(),
           "train_state":ts.numpy(),"shuffle":shuffle.numpy(),"init":init.numpy(),"donor":idx.numpy(),
           **{name+"_policy":p.numpy() for name,p in policies.items()}}
    metrics = {}; allhit = {}; dh=math.sqrt(2)*norm(null(h)); dl=math.sqrt(2)*norm(l)
    def score(name, hh, ll):
        with torch.no_grad():
            hh,ll=hh.float(),ll.float(); h0,l0=h.float(),l.float()
            cert = dict(head=maximum(head(m,hh)-head(m,h0)),h_radius=maximum(norm(hh)-norm(h0)),
                        l_radius=maximum(norm(ll)-norm(l0)),h_chord=maximum(norm(hh-h0)-(0 if name=="clean" else dh)),
                        l_chord=maximum(norm(ll-l0)-(0 if name=="clean" else dl)))
            if name!="full_donor": assert max(cert.values())<=1e-4,(name,cert)
            logits=future(m,hh,ll,tokens,WORDS); assert torch.isfinite(logits).all()
            hit=logits.argmax(-1)==cf; allhit[name]=hit
            clean=allhit["clean"]
            metrics[name] = dict(**outcome(logits,cf),certificate=cert,dose=[float(norm(hh-h0).mean()),float(norm(ll-l0).mean())],
                reset_recovered=int((hit[:,RESET]&~clean[:,RESET]).sum()),reset_corrupted=int((~hit[:,RESET]&clean[:,RESET]).sum()))
            raw[name+"_logits"]=logits.numpy()
    for name,(hh,ll) in arms.items(): score(name,hh,ll)
    p,fits["privileged6"] = fit_direction(m,h,l,t,tokens,init,null,oracle_steps,"maximin6",privileged=True)
    with torch.no_grad(): score("privileged6",*edit(h,l,p,null))
    raw["privileged6_policy"]=p.numpy()
    assert set(metrics)==set(ARMS)
    a=allhit["maximin6"][:,REV].all(1); b=allhit["mean6"][:,REV].all(1)
    primary=(int(a.sum())-int(b.sum()))/len(s)
    shams=[(metrics[f"sham{j}"]["rev_all"]-metrics["clean"]["rev_all"])/len(s) for j in range(4)]
    shams += [(metrics[f"sham{j}"]["rev_all"]-metrics[f"sham{j+1}"]["rev_all"])/len(s) for j in (0,2)]
    return dict(seed=seed,tokens=tokens.tolist(),weight_sha256=digest.hexdigest(),teacher_loss=float(loss.detach()),fits=fits,
                primary=primary,paired_gain=int((a&~b).sum()),paired_loss=int((~a&b).sum()),shams=shams,arms=metrics),raw


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--out",type=Path,required=True); p.add_argument("--smoke",action="store_true"); a=p.parse_args()
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    assert len(WORDS)==20 and len(REV)==6 and len(RESET)==14
    a.out.mkdir(parents=True,exist_ok=False); roots=[]; hashes={}; start=time.monotonic()
    budgets=(8,2,2) if a.smoke else (128,32,32)
    for seed in (SMOKE,) if a.smoke else SEEDS:
        try: r,raw=run(seed,*budgets)
        except Exception as e:
            (a.out/"failure.json").write_text(json.dumps(dict(seed=seed,error=repr(e),completed=roots),indent=2)+"\n"); raise
        f=a.out/f"raw-{seed}.npz"; np.savez(f,**raw); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest(); roots.append(r)
        print(seed,r["primary"],r["arms"]["maximin6"]["rev_all"],r["arms"]["mean6"]["rev_all"],flush=True)
    receipt=dict(scope="engineering smoke only" if a.smoke else "fresh development only",python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,threads=1,
                 budgets=list(budgets),wall_seconds=time.monotonic()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),raw_sha256=hashes,roots=roots)
    (a.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    if not a.smoke:
        spec=dict(schema_version=1,experiment_id="BPD-FDN-07",independent_unit="independent fitted model/symbol environment within fixed unary algebra",
            alpha="0.05",scientific_min_effect="0.10",target_effect="0.20",measurement_resolution="1/128",sham_quantile="0.95",sham_confidence="0.95",
            planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,
            pilot=[dict(unit_id=str(r["seed"]),paired_effect=str(r["primary"]),sham_effects=list(map(str,r["shams"]))) for r in roots])
        (a.out/"pilot.json").write_text(json.dumps(spec,indent=2)+"\n")


if __name__=="__main__": main()
