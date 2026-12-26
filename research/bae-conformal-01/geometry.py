"""CPU-only geometry and prospective TV policy. Axes are root, visit, coordinate."""
from dataclasses import dataclass
import numpy as np


def _matrix(a):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("expected a nonempty finite matrix")
    return a


def frame(metric):
    m = _matrix(metric)
    if m.shape[0] != m.shape[1] or not np.allclose(m, m.T, rtol=1e-12, atol=1e-14):
        raise ValueError("symmetric positive metric required")
    return np.linalg.cholesky(m).T


@dataclass
class Polar:
    rank: int
    lost: int
    sigma: np.ndarray
    scale: float | None
    defect: float | None
    partial: np.ndarray
    stretch: np.ndarray
    projector: np.ndarray
    cut: float


def polar(j, m, n, rtol=1e-9, atol=0.0):
    """Input already restricted to the declared spaces. Keep every output row in them."""
    if not (0 <= rtol < 1 and 0 <= atol < np.inf):
        raise ValueError("invalid spectral cutoff")
    w, z = frame(m), frame(n)
    a = np.linalg.solve(w.T, (z @ _matrix(j)).T).T
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    cut = max(atol, rtol * s[0])
    keep = s > cut
    u, s, vt = u[:, keep], s[keep], vt[keep]
    scale = defect = None
    if len(s):
        hi, lo = np.log(s[[0, -1]])
        scale, defect = float(np.exp((hi + lo) / 2)), float((hi - lo) / 2)
    q = np.linalg.solve(z, (u @ vt) @ w)
    h = np.linalg.solve(w, (vt.T * (s / (scale or 1))) @ vt @ w)
    p = np.linalg.solve(w, (vt.T @ vt) @ w)
    return Polar(len(s), w.shape[0] - len(s), s, scale, defect, q, h, p, float(cut))


def adjoint(j, m, n):
    frame(m)
    frame(n)
    return np.linalg.solve(m, _matrix(j).T @ n)


def bound_steps(steps):
    if not steps or any(s.lost for s in steps):
        raise ValueError("lower bound requires injection on each propagated space")
    for s, t in zip(steps, steps[1:]):
        if s.partial.shape[0] != t.partial.shape[1]:
            raise ValueError("step dimension mismatch")
    return (float(np.prod([s.sigma[-1] for s in steps])),
            float(np.prod([s.sigma[0] for s in steps])))


def noise_bounds(e_in, e_out):
    if not (0 <= e_in < 1 and 0 <= e_out < 1):
        raise ValueError("relative Loewner errors must be in [0,1)")
    a = np.sqrt((1 - e_out) / (1 + e_in))
    b = np.sqrt((1 + e_out) / (1 - e_in))
    return a, b, np.log(b / a) / 2


def erank(x):
    x = _matrix(x)
    e = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
    if e.sum() == 0:
        return 0.
    p = e[e > 0] / e.sum()
    return float(np.exp(-p @ np.log(p)))


def kappa(x):
    """Mean within-row excess. Constant rows have no kurtosis."""
    y = x - x.mean(-1, keepdims=True)
    v = (y ** 2).mean(-1)
    valid = v > 0
    if not valid.any():
        return None
    return float(np.mean((y[valid] ** 4).mean(-1) / v[valid] ** 2 - 3))


def describe(x, budget):
    x = np.asarray(x, float)
    n, r, d = x.shape
    if n < 2 or r < 2 or d < 2 or budget not in (256, 512) or not np.isfinite(x).all():
        raise ValueError("bad sample or budget")
    mu = x.mean(0)
    e = x - mu
    norm = np.linalg.norm(e, axis=2)
    if np.any(norm == 0) or np.any(np.var(e, axis=-1) == 0):
        raise ValueError("degenerate residual, abstain")
    energy = (norm ** 2).sum(0)
    bal = e / np.sqrt(energy)[None, :, None]
    ranks = np.array([erank(a) for a in e.transpose(1, 0, 2)])
    stack = erank(e.reshape(n, -1))
    balanced = erank(bal.reshape(n, -1))
    # Entropy deficit in nats relative to independent, equal-trace visits.
    reuse = 1 + (np.log(ranks).mean() - np.log(balanced)) / np.log(r)
    ks = np.array([budget // 4 // r + int(i < budget // 4 % r) for i in range(r)])
    captured = [np.sort(e[:, i] ** 2, axis=-1)[:, -k:].sum(-1) / norm[:, i] ** 2
                for i, k in enumerate(ks)]
    raw = [kappa(a) for a in x.transpose(1, 0, 2)]
    ctr = [kappa(a) for a in e.transpose(1, 0, 2)]
    return dict(n=n, visits=r, width=d, raw=raw, centered=ctr,
                static_fraction=float(n * ((mu - mu.mean(0)) ** 2).sum()
                                      / ((x - x.mean((0, 1))) ** 2).sum()),
                ranks=ranks.tolist(), stack=stack, balanced=balanced,
                legacy_ratio=float(ranks.sum() / stack),
                reuse=float(np.clip(reuse, 0., 1.)),
                radius_cv=float(np.median(norm.std(0) / norm.mean(0))),
                concentration=float(np.median(captured)), kurt=float(np.median(ctr)))


# v1. Pre-fit ordinal policy. No supervised outcomes, calibration fits or model IDs.
def predict(g, budget, defect, loss, stable=True):
    """loss is maximum fractional rank loss. defect is max half-log spread.
    Missing derivatives can only support the explicitly labeled ablation.
    """
    if budget not in (256, 512):
        raise ValueError("unregistered budget")
    keys = ("reuse", "radius_cv", "concentration", "kurt")
    vals = [g.get(k) for k in keys] + [defect, loss]
    if not stable or any(v is None or not np.isfinite(v) for v in vals):
        return ["UNKNOWN"]
    u, cv, c, k, delta, lost = vals
    if min(u, c, cv, delta, lost) < 0 or max(u, c, lost) > 1:
        raise ValueError("invalid features")
    if lost > 0 or g.get("n", 0) < 32:
        return ["UNKNOWN"]
    heavy = k >= 8 and c >= .55
    coupled = u >= .55
    angular = delta <= .20 and cv >= .25 and coupled
    if heavy and (not coupled or c >= .85):
        return ["SAE", "SCT", "Dense", "PCA", "C", "Bi"]
    if heavy or (coupled and c >= .50 and delta > .20):
        return ["SCT", "Dense", "SAE", "PCA", "C", "Bi"]
    if angular:
        return ["C", "Dense", "PCA", "SCT", "Bi", "SAE"]
    if coupled and (delta > .20 or budget == 256):
        return ["Dense", "PCA", "SCT", "C", "Bi", "SAE"]
    return ["PCA", "Dense", "SCT", "Bi", "C", "SAE"]
