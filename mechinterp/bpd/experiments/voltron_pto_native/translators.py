"""Stage E: Cross-model BPD translators and causal recurrence interventions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def fit_ridge_map(
    x: torch.Tensor,
    y: torch.Tensor,
    lam: float = 10.0,
    center: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form float64 ridge map predicting y from x: y_hat = (x - mx) @ W + my."""
    xf = x.detach().to(torch.float64)
    yf = y.detach().to(torch.float64)
    mx = xf.mean(dim=0, keepdim=True) if center else torch.zeros((1, xf.shape[1]), dtype=torch.float64)
    my = yf.mean(dim=0, keepdim=True) if center else torch.zeros((1, yf.shape[1]), dtype=torch.float64)
    xc = xf - mx
    yc = yf - my
    eye = torch.eye(xc.shape[1], dtype=torch.float64, device=xc.device)
    w = torch.linalg.solve(xc.T @ xc + lam * eye, xc.T @ yc)
    return w.to(torch.float32), mx.squeeze(0).to(torch.float32), my.squeeze(0).to(torch.float32)


class LinearAffineTranslator(nn.Module):
    """Unified linear/procrustes/low-rank/subspace translator y_hat = (x - mx) @ W + my."""

    def __init__(self, w: torch.Tensor, mx: torch.Tensor, my: torch.Tensor, name: str):
        super().__init__()
        self.name = name
        self.register_buffer("w", w.float())
        self.register_buffer("mx", mx.float())
        self.register_buffer("my", my.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        out = (x.float() - self.mx) @ self.w + self.my
        return out.to(orig_dtype)


class GatedMLPTranslator(nn.Module):
    """Compact SwiGLU-gated translator with zero-initialized output residual."""

    def __init__(self, d_in: int, d_out: int, hidden: int = 256):
        super().__init__()
        self.name = "gated_mlp"
        self.in_norm = nn.LayerNorm(d_in)
        self.up = nn.Linear(d_in, hidden)
        self.gate = nn.Linear(d_in, hidden)
        self.down = nn.Linear(hidden, d_out)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.in_norm(x.float())
        out = self.down(F.silu(self.gate(z)) * self.up(z))
        return out.to(x.dtype)


def fit_procrustes_translator(x: torch.Tensor, y: torch.Tensor, scaled: bool = True) -> LinearAffineTranslator:
    """Orthogonal Procrustes translator when d_in == d_out (with optional global scale)."""
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"Procrustes requires matching widths, got {x.shape[1]} vs {y.shape[1]}")
    xf = x.detach().to(torch.float64)
    yf = y.detach().to(torch.float64)
    mx = xf.mean(dim=0, keepdim=True)
    my = yf.mean(dim=0, keepdim=True)
    xc = xf - mx
    yc = yf - my
    u, _, vt = torch.linalg.svd(xc.T @ yc, full_matrices=False)
    q = u @ vt
    if scaled:
        denom = (xc * xc).sum().clamp_min(1e-12)
        s = ((xc @ q) * yc).sum() / denom
        w = q * s
    else:
        w = q
    return LinearAffineTranslator(w, mx.squeeze(0), my.squeeze(0), name="procrustes")


def fit_low_rank_translator(x: torch.Tensor, y: torch.Tensor, rank: int = 32, lam: float = 10.0) -> LinearAffineTranslator:
    """Reduced-rank ridge regression by SVD truncation of the fitted ridge operator."""
    w, mx, my = fit_ridge_map(x, y, lam=lam)
    r = max(1, min(rank, min(w.shape)))
    u, s, vt = torch.linalg.svd(w.double(), full_matrices=False)
    w_lr = (u[:, :r] * s[:r].unsqueeze(0)) @ vt[:r, :]
    return LinearAffineTranslator(w_lr, mx, my, name=f"low_rank_{r}")


def fit_bpd_subspace_translator(
    x: torch.Tensor,
    y: torch.Tensor,
    y_right_mask: torch.Tensor,
    subspace_k: int = 32,
    lam: float = 10.0,
) -> tuple[LinearAffineTranslator, torch.Tensor]:
    """Fit ridge map restricted to top-k discriminative target subspace U_k (right vs wrong states)."""
    w_full, mx, my = fit_ridge_map(x, y, lam=lam)
    yf = y.detach().to(torch.float64)
    yc = yf - my.double().unsqueeze(0)
    mask = y_right_mask.bool()
    if mask.any() and (~mask).any():
        # Contrast between correct and incorrect trajectories + within-target repair variance
        diff = yf[mask].mean(dim=0, keepdim=True) - yf[~mask].mean(dim=0, keepdim=True)
        yc_aug = torch.cat([diff * math.sqrt(len(yf)), yc[mask] - yf[mask].mean(dim=0, keepdim=True)], dim=0)
    else:
        yc_aug = yc
    _, _, vt = torch.linalg.svd(yc_aug, full_matrices=False)
    k = max(1, min(subspace_k, vt.shape[0]))
    u_k = vt[:k, :].T  # [d_out, k]
    proj = u_k @ u_k.T
    w_sub = w_full.double() @ proj
    return LinearAffineTranslator(w_sub, mx, my, name=f"bpd_subspace_{k}"), u_k.float()


def fit_gated_mlp_translator(
    x: torch.Tensor,
    y: torch.Tensor,
    hidden: int = 128,
    steps: int = 250,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    seed: int = 20261207,
) -> GatedMLPTranslator:
    """Train a compact gated MLP predicting target residual delta around target mean."""
    torch.manual_seed(seed)
    mod = GatedMLPTranslator(x.shape[1], y.shape[1], hidden=hidden)
    xf = x.detach().float()
    yf = y.detach().float()
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad()
        pred = mod(xf)
        mse = F.mse_loss(pred, yf)
        cos = 1.0 - F.cosine_similarity(pred, yf, dim=-1).mean()
        loss = mse + 0.1 * cos
        loss.backward()
        opt.step()
    mod.eval()
    return mod


def build_all_translators(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    y_right_mask: torch.Tensor,
    rank: int = 24,
    lam: float = 10.0,
) -> dict[str, nn.Module]:
    """Fit all 5 Stage E translator architectures on identical development trajectories."""
    w_r, mx_r, my_r = fit_ridge_map(x_train, y_train, lam=lam)
    translators: dict[str, nn.Module] = {
        "ridge": LinearAffineTranslator(w_r, mx_r, my_r, name="ridge"),
        "low_rank": fit_low_rank_translator(x_train, y_train, rank=rank, lam=lam),
        "bpd_subspace": fit_bpd_subspace_translator(x_train, y_train, y_right_mask, subspace_k=rank, lam=lam)[0],
        "gated_mlp": fit_gated_mlp_translator(x_train, y_train, hidden=max(64, rank * 4)),
    }
    if x_train.shape[1] == y_train.shape[1]:
        translators["procrustes"] = fit_procrustes_translator(x_train, y_train, scaled=True)
    return translators


def fit_error_probe_and_incremental_value(
    x_goblin: torch.Tensor,
    x_voltron: torch.Tensor,
    y_correct: torch.Tensor,
    x_goblin_eval: torch.Tensor,
    x_voltron_eval: torch.Tensor,
    y_correct_eval: torch.Tensor,
    lam: float = 25.0,
) -> dict[str, float]:
    """Test whether Voltron representations predict Goblin errors beyond Goblin's own state."""
    def _score(x_tr: torch.Tensor, x_ev: torch.Tensor) -> dict[str, float]:
        # Logistic regression / regularized linear probability probe
        mx = x_tr.mean(0, keepdim=True)
        sd = x_tr.std(0, keepdim=True).clamp_min(1e-4)
        z_tr = (x_tr - mx) / sd
        z_ev = (x_ev - mx) / sd
        z_tr_b = torch.cat([torch.ones(len(z_tr), 1, dtype=torch.float64), z_tr.double()], dim=1)
        z_ev_b = torch.cat([torch.ones(len(z_ev), 1, dtype=torch.float64), z_ev.double()], dim=1)
        eye = torch.eye(z_tr_b.shape[1], dtype=torch.float64)
        eye[0, 0] = 0.0
        w = torch.linalg.solve(z_tr_b.T @ z_tr_b + lam * eye, z_tr_b.T @ y_correct.double())
        pred = torch.clamp(z_ev_b @ w, 0.0, 1.0)
        brier = float(((pred - y_correct_eval.double()) ** 2).mean().item())
        acc = float(((pred >= 0.5) == y_correct_eval.bool()).float().mean().item())
        # Exact pairwise AUROC
        pos = pred[y_correct_eval.bool()]
        neg = pred[~y_correct_eval.bool()]
        if len(pos) > 0 and len(neg) > 0:
            diff = pos[:, None] - neg[None, :]
            auroc = float(((diff > 0).double().sum() + 0.5 * (diff == 0).double().sum()) / (len(pos) * len(neg)))
        else:
            auroc = float("nan")
        return {"acc": round(acc, 4), "brier": round(brier, 4), "auroc": round(auroc, 4)}

    m_g = _score(x_goblin, x_goblin_eval)
    m_v = _score(x_voltron, x_voltron_eval)
    m_gv = _score(torch.cat([x_goblin, x_voltron], dim=1), torch.cat([x_goblin_eval, x_voltron_eval], dim=1))
    delta_auroc = round(m_gv["auroc"] - m_g["auroc"], 4) if (not math.isnan(m_gv["auroc"]) and not math.isnan(m_g["auroc"])) else float("nan")
    return {
        "goblin_only": m_g,
        "voltron_only": m_v,
        "combined": m_gv,
        "incremental_auroc_over_goblin": delta_auroc,
    }


def make_matched_dose_random_delta(delta: torch.Tensor, seed: int) -> torch.Tensor:
    """Isotropic random vector matching exact per-row L2 norm of delta."""
    g = torch.Generator(device=delta.device).manual_seed(seed)
    r = torch.randn(delta.shape, generator=g, device=delta.device, dtype=torch.float32)
    r_norm = r.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    d_norm = delta.float().norm(dim=-1, keepdim=True)
    return (r / r_norm * d_norm).to(delta.dtype)
