"""Matched-rank continuous actuators; offline oracle and label-free policy."""
import torch
import torch.nn.functional as F


def bases_from_fit(v, tokens=16, local_rank=2, seed=0):
    """v: FIT-only orthonormal carry directions, columns. All arms rank tokens*r."""
    n, k = v.shape
    m = tokens * local_rank
    if n % tokens or k < m or m > n or not torch.isfinite(v).all():
        raise ValueError('invalid FIT basis')
    d = n // tokens
    g = v[:, :m].float().cpu()
    _, _, vh = torch.linalg.svd(g.T.reshape(m*tokens, d), full_matrices=False)
    l = torch.kron(torch.eye(tokens), vh[:local_rank].T.contiguous())
    rng = torch.Generator().manual_seed(seed)
    rnd = torch.linalg.qr(torch.randn(n, m, generator=rng), mode='reduced')[0]
    lr = torch.linalg.qr(torch.randn(d, local_rank, generator=rng), mode='reduced')[0]
    ans = {'global': g, 'local': l, 'random_global': rnd,
           'random_local': torch.kron(torch.eye(tokens), lr.contiguous())}
    for b in ans.values():
        if b.shape != (n, m) or not torch.allclose(b.T@b, torch.eye(m), atol=2e-5, rtol=0):
            raise ValueError('write basis rank/parity failure')
    return ans


def unit(c):
    norm = c.norm(dim=-1, keepdim=True)
    if not torch.isfinite(c).all() or (norm <= 1e-12).any():
        raise ValueError('invalid coefficient direction')
    return c/norm


def edit(h, c, basis, dose=.01):
    flat = h.reshape(len(h), -1)
    n = flat.norm(dim=1, keepdim=True)
    if not torch.isfinite(h).all() or (n <= 1e-12).any() or not 0 < dose < 1:
        raise ValueError('invalid state or dose')
    delta = unit(unit(c)@basis.T)*(dose*n)
    out = flat + delta
    err = ((out-flat).norm(dim=1, keepdim=True)/(dose*n)-1).abs().max().item()
    if not torch.isfinite(out).all() or err > 1e-4:
        raise ValueError('FAILED_DOSE_DELIVERY_CLOSED')
    return out.reshape_as(h), err


def losses(logits, y):
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                           reduction='none').reshape(len(y), -1).mean(1)


def search(roll, h, context, y, basis, *, seed, starts=2, steps=8, lr=.5, verify=None):
    """Offline labels allowed ONLY here. Retain best verified candidate, then CE.

    Each arm gets starts*(steps+1) forward evaluations and starts*steps backward
    evaluations per case. This search is a lower bound on sphere attainability.
    roll(h, context) returns final logits, verify(logits,y) returns per-case bits.
    """
    if verify is None or starts < 1 or steps < 1:
        raise ValueError('invalid offline search specification')
    gen = torch.Generator(device=h.device).manual_seed(seed)
    best_c = torch.zeros(len(h), basis.shape[1], device=h.device, dtype=h.dtype)
    best_ok = torch.zeros(len(h), dtype=torch.bool, device=h.device)
    best_loss = torch.full((len(h),), float('inf'), device=h.device)
    maxerr = 0.
    for _ in range(starts):
        c = unit(torch.randn(best_c.shape, generator=gen, device=h.device, dtype=h.dtype))
        for t in range(steps+1):
            c = c.detach().requires_grad_(t < steps)
            with torch.set_grad_enabled(t < steps):
                he, err = edit(h, c, basis)
                logits = roll(he, context)
                loss = losses(logits, y)
                if not torch.isfinite(loss).all():
                    raise ValueError('nonfinite candidate loss')
                ok = verify(logits.detach(), y).reshape(-1).bool()
                if ok.shape != best_ok.shape:
                    raise ValueError('verifier shape mismatch')
                pick = (ok & ~best_ok) | ((ok == best_ok) & (loss.detach() < best_loss))
                best_c = torch.where(pick[:,None], c.detach(), best_c)
                best_ok = torch.where(pick, ok, best_ok)
                best_loss = torch.where(pick, loss.detach(), best_loss)
                maxerr = max(maxerr, err)
                if t < steps:
                    grad, = torch.autograd.grad(loss.sum(), c)
                    if not torch.isfinite(grad).all():
                        raise ValueError('nonfinite search gradient')
                    tangent = grad-(grad*c).sum(1,keepdim=True)*c
                    c = unit(c-lr*tangent/tangent.norm(dim=1,keepdim=True).clamp_min(1e-12)).detach()
    return {'coefficients': best_c, 'ok': best_ok, 'loss': best_loss,
            'max_dose_error': maxerr, 'forwards_per_case': starts*(steps+1),
            'backwards_per_case': starts*steps}


def fit_policy(z, targets, ridge=1.):
    """FIT-only ridge imitation of offline actions. No query labels in predict."""
    z, targets = z.double(), unit(targets).double()
    mean, scale = z.mean(0), z.std(0, unbiased=False).clamp_min(1e-6)
    x = (z-mean)/scale
    x = torch.cat((x, torch.ones_like(x[:,:1])), 1)
    # Dual ridge solves at most N_fit square system, even for full carry.
    w = x.T@torch.linalg.solve(x@x.T+ridge*torch.eye(len(x),dtype=x.dtype,device=x.device),targets)
    return mean, scale, w


def predict(policy, z):
    mean, scale, w = policy
    x = (z.double()-mean)/scale
    c = (torch.cat((x, torch.ones_like(x[:,:1])), 1)@w).float()
    if not torch.isfinite(c).all():
        raise ValueError('nonfinite policy')
    fallback = c.norm(dim=1) <= 1e-12
    c[fallback,0] = 1.
    return unit(c), int(fallback.sum())


def metrics(prob, truth, fit_prevalence):
    """Failure classifier metrics; missing class => undefined balanced accuracy."""
    p = torch.as_tensor(prob, dtype=torch.float64).flatten()
    y = torch.as_tensor(truth).flatten().bool()
    if len(p)!=len(y) or not len(y) or not torch.isfinite(p).all() or not 0<=fit_prevalence<=1 or (p<0).any() or (p>1).any():
        raise ValueError('invalid probability data')
    pred = p >= .5
    prev = y.double().mean().item()
    tpr = (pred[y]).double().mean().item() if y.any() else None
    tnr = (~pred[~y]).double().mean().item() if (~y).any() else None
    brier = (p-y.double()).square().mean().item()
    return {'n':len(y),'prevalence':prev,'accuracy':(pred==y).double().mean().item(),
            'majority_hindsight':max(prev,1-prev),'sensitivity':tpr,'specificity':tnr,
            'balanced_accuracy':(tpr+tnr)/2 if tpr is not None and tnr is not None else None,
            'brier':brier,'fit_prevalence_brier':(fit_prevalence-y.double()).square().mean().item()}
