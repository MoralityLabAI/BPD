#!/usr/bin/env python3
"""BAE-HARDEN-01 Part B: Information-Matched Adversarial Observers, Controls & Shams.

Pure-PyTorch implementations safe for BOTH local CPU replay (Part B) and remote NDIF GPU
execution inside `model.session(remote=True)` (Part C).

Enforces strict fairness invariants:
  - ZERO privileged evaluation directions: every observer receives ONLY `(H_tr, L_tr, M_tr)`
    for supervised arms, or `(H_tr,)` ONLY for unsupervised arms.
  - Exact matched per-pass standardization `(mu_p, sc_p)` across ALL arms (eliminating the
    global-vs-per-visit normalization confound exposed in #481).
  - Exact bit-level `fp16` (2 B/coord) & `u16+fp16` (4 B/sparse entry) wire quantization.
  - Explicit separation of:
      * Equal wire-byte budget (`256 B`, `512 B`, plus `2 B` direct margin floor),
      * Equal active-dimension control (`k_active = 64` vs `126`),
      * Equal parameter-count control (`~600K` params vs `LoopedBidirBAE`),
      * True sample-permuted shuffled-visit sham (preserving per-pass marginals!),
      * Label/adjoint-permutation sham.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def fp16_roundtrip(z: torch.Tensor) -> torch.Tensor:
    return z.clamp(-65000.0, 65000.0).to(torch.float16).to(z.dtype)


def split_evenly(total: int, parts: int) -> list[int]:
    base = total // parts
    rem = total % parts
    return [base + (1 if i < rem else 0) for i in range(parts)]


def fit_per_pass_standardizer(H_tr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pass mean `mu [1, P, D]` and RMS scale `sc [1, P, 1]` fitted strictly on train."""
    mu = H_tr.float().mean(dim=0, keepdim=True)
    sc = torch.sqrt(((H_tr.float() - mu) ** 2).mean(dim=(0, 2), keepdim=True)).clamp_min(1e-6)
    return mu, sc


def compute_orthogonal_subspace_r2(
    H_true_n: torch.Tensor,
    H_hat_n: torch.Tensor,
    L_ref: torch.Tensor,
    top_r: int = 4,
) -> dict[str, float]:
    """Decompose reconstruction R^2 into readout-aligned subspace (top-r SVD of L_ref) vs orthogonal complement."""
    n = H_true_n.shape[0]
    Ht = H_true_n.float().reshape(n, -1)
    Hh = H_hat_n.float().reshape(n, -1)
    Ht_c = Ht - Ht.mean(dim=0, keepdim=True)
    Hh_c = Hh - Ht.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(L_ref.float().reshape(L_ref.shape[0], -1), full_matrices=False)
    r = min(top_r, vh.shape[0])
    Q = vh[:r, :].T  # [D_tot, r]

    # Parallel component
    Ht_par = (Ht_c @ Q) @ Q.T
    Hh_par = (Hh_c @ Q) @ Q.T
    # Orthogonal complement
    Ht_perp = Ht_c - Ht_par
    Hh_perp = Hh_c - Hh_par

    r2_all = float(1.0 - ((Hh - Ht) ** 2).sum() / (Ht_c**2).sum().clamp_min(1e-12))
    r2_par = float(1.0 - ((Hh_par - Ht_par) ** 2).sum() / (Ht_par**2).sum().clamp_min(1e-12))
    r2_perp = float(1.0 - ((Hh_perp - Ht_perp) ** 2).sum() / (Ht_perp**2).sum().clamp_min(1e-12))
    return {
        "r2_total": round(r2_all, 5),
        "r2_readout_top4_subspace": round(r2_par, 5),
        "r2_orthogonal_complement": round(r2_perp, 5),
    }


# =============================================================================
# 1. Exact Closed-Form Linear / Supervised Baselines (PCA, Dense BAE, 2B Margin, Margin+PCA)
# =============================================================================


def fit_trajectory_pca(
    Hn_tr: torch.Tensor,
    k_req: int,
    *,
    L_tr: torch.Tensor | None = None,
    lam_g: float = 0.0,
) -> dict[str, Any]:
    """Fit exact trajectory PCA (`lam_g=0`) or trace-normalized Gramian Dense BAE (`lam_g>0`) on standardized Hn_tr."""
    n, p, d = Hn_tr.shape
    d_tot = p * d
    X = Hn_tr.float().reshape(n, d_tot)
    kk = min(int(k_req), max(1, n - 1), d_tot)

    if lam_g <= 0.0 or L_tr is None:
        _, _, vh = torch.linalg.svd(X, full_matrices=False)
        V = vh[:kk, :].T.contiguous()  # [d_tot, kk]
        P_enc = V.clone()
        U_dec = V.clone()
    else:
        Lam = L_tr.float().reshape(n, d_tot)
        lam_sq = (Lam**2).sum().clamp_min(1e-12)
        scale = math.sqrt(float(lam_g) * float(d_tot) / float(lam_sq.item()))
        Wg = Lam.T * scale  # [d_tot, n]
        Q, sg, _ = torch.linalg.svd(Wg, full_matrices=False)
        sq_p = torch.sqrt(1.0 + sg**2) - 1.0
        sq_m = (1.0 / torch.sqrt(1.0 + sg**2)) - 1.0

        def _mul_mh(A: torch.Tensor) -> torch.Tensor:
            return A + ((A @ Q) * sq_p.unsqueeze(0)) @ Q.T

        def _mul_mih(A: torch.Tensor) -> torch.Tensor:
            return A + ((A @ Q) * sq_m.unsqueeze(0)) @ Q.T

        Xw = _mul_mh(X)
        _, _, vh = torch.linalg.svd(Xw, full_matrices=False)
        Vk = vh[:kk, :].T.contiguous()
        P_enc = _mul_mh(Vk.T).T.contiguous()
        U_dec = _mul_mih(Vk.T).T.contiguous()

    return {
        "kind": "dense_traj",
        "P_enc": P_enc,
        "U_dec": U_dec,
        "k_eff": int(kk),
        "actual_wire_bytes": int(kk * 2),
        "params": int(P_enc.numel() + U_dec.numel()) if lam_g > 0 else int(U_dec.numel()),
        "enc_mflops": round(2 * d_tot * kk / 1e6, 4),
        "dec_mflops": round(2 * d_tot * kk / 1e6, 4),
    }


def fit_per_visit_pca(Hn_tr: torch.Tensor, k_per_pass: list[int]) -> dict[str, Any]:
    """Fit independent per-pass SVD on standardized Hn_tr [N, P, D]."""
    n, p, d = Hn_tr.shape
    Vs = []
    k_effs = []
    for pi in range(p):
        Xp = Hn_tr[:, pi, :].float()
        _, _, vh = torch.linalg.svd(Xp, full_matrices=False)
        kk = min(int(k_per_pass[pi]), max(1, n - 1), d)
        Vs.append(vh[:kk, :].T.contiguous())
        k_effs.append(kk)
    tot_k = sum(k_effs)
    return {
        "kind": "pca_per_visit",
        "Vs": Vs,
        "k_effs": k_effs,
        "k_eff": int(tot_k),
        "actual_wire_bytes": int(tot_k * 2),
        "params": int(sum(v.numel() for v in Vs)),
        "enc_mflops": round(2 * d * tot_k / 1e6, 4),
        "dec_mflops": round(2 * d * tot_k / 1e6, 4),
    }


def fit_direct_margin_2b(
    Hn_tr: torch.Tensor,
    M_tr: torch.Tensor,
    *,
    L_tr: torch.Tensor | None = None,
    ridge_alpha: float = 10.0,
    mode: str = "ridge_margin",
) -> dict[str, Any]:
    """2-BYTE direct margin adversarial baseline (1 fp16 scalar = 2 B total wire code!).

    - `mode == "ridge_margin"`: fits linear readout `w_enc` predicting `M_tr` from `Hn_tr` via
      closed-form dual Ridge regression, and decodes along the empirical covariance-optimal rank-1
      direction `u_dec = Cov(X_tr) w_enc / (w_enc^T Cov(X_tr) w_enc)` so `w_enc^T u_dec == 1`!
    - `mode == "adjoint_mean"`: uses the unit-normalized mean train adjoint `w_enc = mean(L_tr)`
      and covariance-optimal rank-1 decoder `u_dec`.
    Zero privileged eval information: uses ONLY `(Hn_tr, M_tr)` or `(Hn_tr, L_tr)`.
    """
    n, p, d = Hn_tr.shape
    d_tot = p * d
    X = Hn_tr.float().reshape(n, d_tot)
    y = M_tr.float().reshape(n) - M_tr.float().mean()

    if mode == "adjoint_mean" and L_tr is not None:
        w = L_tr.float().reshape(n, d_tot).mean(dim=0)
        w = w / w.norm().clamp_min(1e-12)
    else:
        # Dual ridge: w = X^T (X X^T + alpha I)^{-1} y
        K = X @ X.T
        a = torch.linalg.solve(K + float(ridge_alpha) * torch.eye(n, device=X.device, dtype=torch.float32), y)
        w = X.T @ a
        w = w / w.norm().clamp_min(1e-12)

    # Covariance-optimal rank-1 decoder vector minimizing E[||X - (X w) u^T||^2]:
    # u_dec = (X^T (X w)) / ||X w||^2  (exact OLS slope from 1D scalar z = X w to full state X!)
    z_tr = X @ w  # [n]
    denom = (z_tr**2).sum().clamp_min(1e-12)
    u_dec = (X.T @ z_tr) / denom  # [d_tot]
    # Also store scalar linear predictor slope from z to margin (purely diagnostic!)
    m_slope = float((z_tr @ y).item() / denom.item())

    return {
        "kind": "direct_margin_2b",
        "mode": mode,
        "P_enc": w.unsqueeze(1).contiguous(),       # [d_tot, 1]
        "U_dec": u_dec.unsqueeze(1).contiguous(),   # [d_tot, 1]
        "m_slope": m_slope,
        "k_eff": 1,
        "actual_wire_bytes": 2,
        "params": int(2 * d_tot),
        "enc_mflops": round(2 * d_tot / 1e6, 4),
        "dec_mflops": round(2 * d_tot / 1e6, 4),
    }


def fit_margin_plus_pca(
    Hn_tr: torch.Tensor,
    M_tr: torch.Tensor,
    total_k_req: int,
    *,
    Ln_tr: torch.Tensor | None = None,
    L_tr: torch.Tensor | None = None,
    ridge_alpha: float = 10.0,
) -> dict[str, Any]:
    """Equal-wire-budget adversarial baseline: 2 B direct margin coord + (budget-2) B orthogonal PCA!

    Coordinate 0 is the exact train-fitted supervised margin coordinate `z_0 = w^T x`, decoded via
    `u_0 = (X^T z_0) / ||z_0||^2`. Coordinates `1..k-1` are the exact top SVD components of the
    residual `X_res = X - z_0 u_0^T`!
    Also fits a train-only linear adjoint decoder `U_lam` from `[z_0, z_1..z_{k-1}]` to standardized
    `Ln_tr` (falling back to `L_tr` if `Ln_tr` omitted) so `margin_plus_pca` has 100% matched
    supervision & coordinate selection parity with `BiBAE`!
    """
    n, p, d = Hn_tr.shape
    d_tot = p * d
    X = Hn_tr.float().reshape(n, d_tot)
    m2b = fit_direct_margin_2b(Hn_tr, M_tr, L_tr=L_tr, ridge_alpha=ridge_alpha, mode="ridge_margin")
    w0 = m2b["P_enc"][:, 0]     # [d_tot]
    u0 = m2b["U_dec"][:, 0]     # [d_tot]

    z0 = X @ w0  # [n]
    X_res = X - torch.outer(z0, u0)
    k_pca = min(max(1, int(total_k_req) - 1), max(1, n - 2), d_tot)
    _, _, vh = torch.linalg.svd(X_res, full_matrices=False)
    V_res = vh[:k_pca, :].T.contiguous()  # [d_tot, k_pca]

    # Exact linear encoding of residual coords directly from X:
    # z_res = (X - (X w0) u0^T) V_res = X (V_res - outer(w0, u0^T V_res))
    P_res = V_res - torch.outer(w0, u0 @ V_res)
    P_enc = torch.cat([w0.unsqueeze(1), P_res], dim=1).contiguous()   # [d_tot, 1 + k_pca]
    U_dec = torch.cat([u0.unsqueeze(1), V_res], dim=1).contiguous()   # [d_tot, 1 + k_pca]
    k_tot = int(P_enc.shape[1])

    # Optional closed-form Ridge adjoint decoder (U_lam + intercept b_lam) from Z_tr -> Ln_tr (0 extra wire bytes!)
    U_lam = None
    b_lam = None
    L_target = Ln_tr if Ln_tr is not None else L_tr
    if L_target is not None:
        Z_tr = X @ P_enc  # [n, k_tot]
        Lf = L_target.float().reshape(n, d_tot)
        b_lam = Lf.mean(dim=0).contiguous()
        Lf_c = Lf - b_lam.unsqueeze(0)
        lam_reg = float(ridge_alpha) * float((Z_tr**2).mean().clamp_min(1.0).item())
        ztz = Z_tr.T @ Z_tr + lam_reg * torch.eye(k_tot, device=X.device, dtype=torch.float32)
        U_lam = torch.linalg.solve(ztz, Z_tr.T @ Lf_c).T.contiguous()  # [d_tot, k_tot]

    return {
        "kind": "margin_plus_pca",
        "P_enc": P_enc,
        "U_dec": U_dec,
        "U_lam": U_lam,
        "b_lam": b_lam,
        "k_eff": k_tot,
        "actual_wire_bytes": int(k_tot * 2),
        "params": int(P_enc.numel() + U_dec.numel() + (U_lam.numel() + b_lam.numel() if U_lam is not None and b_lam is not None else 0)),
        "enc_mflops": round(2 * d_tot * k_tot / 1e6, 4),
        "dec_mflops": round(2 * d_tot * k_tot / 1e6, 4),
    }


def apply_linear_observer(
    obs: dict[str, Any],
    Hn: torch.Tensor,
    *,
    quantize_fp16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Encode & decode standardized Hn [N, P, D] through PCA / Dense BAE / Direct Margin / Margin+PCA."""
    n, p, d = Hn.shape
    d_tot = p * d
    kind = obs["kind"]
    if kind == "pca_per_visit":
        zs, hs = [], []
        for pi in range(p):
            Vp = obs["Vs"][pi]
            zp = Hn[:, pi, :].float() @ Vp
            if quantize_fp16:
                zp = fp16_roundtrip(zp)
            zs.append(zp)
            hs.append(zp @ Vp.T)
        return torch.cat(zs, dim=-1), torch.stack(hs, dim=1), None

    X = Hn.float().reshape(n, d_tot)
    Z = X @ obs["P_enc"]
    if quantize_fp16:
        Z = fp16_roundtrip(Z)
    H_hat = (Z @ obs["U_dec"].T).reshape(n, p, d)
    if obs.get("U_lam") is not None:
        L_flat = Z @ obs["U_lam"].T
        if obs.get("b_lam") is not None:
            L_flat = L_flat + obs["b_lam"].unsqueeze(0)
        L_hat = L_flat.reshape(n, p, d)
    else:
        L_hat = None
    return Z, H_hat, L_hat


# =============================================================================
# 2. Trained Neural Observers: Per-Visit SAE, Hardened VJP-SAE (Full & Iso-Param), LoopedBiBAE
# =============================================================================


class LoopedBiBAEModel(nn.Module):
    """Exact BAE-04 weight-tied bidirectional gated BAE across P passes."""

    def __init__(self, d_pass: int, k_lat: int, with_adjoint: bool = True) -> None:
        super().__init__()
        self.d_pass = int(d_pass)
        self.k_lat = int(k_lat)
        self.with_adjoint = bool(with_adjoint)
        self.enc = nn.Linear(d_pass, k_lat, bias=True)
        self.fg = nn.Linear(2 * k_lat, k_lat, bias=True)
        self.fu = nn.Linear(2 * k_lat, k_lat, bias=True)
        self.bg = nn.Linear(2 * k_lat, k_lat, bias=True)
        self.bu = nn.Linear(2 * k_lat, k_lat, bias=True)
        self.dh = nn.Linear(k_lat, d_pass, bias=True)
        self.dl = nn.Linear(k_lat, d_pass, bias=False) if with_adjoint else None
        nn.init.constant_(self.fg.bias, -1.0)
        nn.init.constant_(self.bg.bias, -1.0)

    def forward(
        self, Hn: torch.Tensor, quantize_fp16: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        _, p, _ = Hn.shape
        es = [self.enc(Hn[:, pi, :].float()) for pi in range(p)]
        zf = [es[0]]
        for pi in range(1, p):
            inp = torch.cat([zf[-1], es[pi]], dim=-1)
            zf.append(zf[-1] + torch.sigmoid(self.fg(inp)) * torch.tanh(self.fu(inp)))
        zb_r = [es[p - 1]]
        for pi in range(p - 2, -1, -1):
            inp = torch.cat([zb_r[-1], es[pi]], dim=-1)
            zb_r.append(zb_r[-1] + torch.sigmoid(self.bg(inp)) * torch.tanh(self.bu(inp)))
        zb = list(reversed(zb_r))
        Z = torch.stack([0.5 * (zf[pi] + zb[pi]) for pi in range(p)], dim=1)
        if quantize_fp16:
            Z = fp16_roundtrip(Z)
        Hh = torch.stack([self.dh(Z[:, pi, :]) for pi in range(p)], dim=1)
        Lh = torch.stack([self.dl(Z[:, pi, :]) for pi in range(p)], dim=1) if self.dl is not None else None
        return Z, Hh, Lh


def fit_looped_bibae(
    Hn_tr: torch.Tensor,
    Ln_tr: torch.Tensor | None,
    L_tr_raw: torch.Tensor | None,
    dH_tr_pair: torch.Tensor | None,
    sc_L: torch.Tensor | None,
    *,
    k_per_pass: int = 42,
    steps: int = 450,
    lr: float = 1.5e-3,
    w_lam: float = 1.5,
    w_lt: float = 0.5,
    seed: int = 303,
) -> dict[str, Any]:
    """Train LoopedBiBAE (supports full w_lt=0.5, ablated w_lt=0.0, or unsupervised w_lam=0)."""
    torch.manual_seed(seed)
    dev = Hn_tr.device
    _, p, d_pass = Hn_tr.shape
    with_adj = (Ln_tr is not None) and (w_lam > 0.0)
    mod = LoopedBiBAEModel(d_pass, k_per_pass, with_adjoint=with_adj).to(dev)
    opt = torch.optim.Adam(mod.parameters(), lr=lr)

    t_true = None
    t_var = None
    if with_adj and w_lt > 0.0 and L_tr_raw is not None and dH_tr_pair is not None:
        t_true = (0.5 * (L_tr_raw[0::2] + L_tr_raw[1::2]) * dH_tr_pair).sum(dim=(1, 2))
        t_var = (t_true**2).mean().clamp_min(1e-8)

    curve = []
    for st in range(steps):
        _, Hh, Lh = mod(Hn_tr, quantize_fp16=False)
        loss = ((Hh - Hn_tr) ** 2).mean()
        if with_adj and Lh is not None and Ln_tr is not None:
            loss = loss + float(w_lam) * ((Lh - Ln_tr) ** 2).mean()
            if t_true is not None and t_var is not None and sc_L is not None and dH_tr_pair is not None:
                L_mid = 0.5 * (Lh[0::2] + Lh[1::2]) * sc_L
                t_p = (L_mid * dH_tr_pair).sum(dim=(1, 2))
                loss = loss + float(w_lt) * (((t_p - t_true) ** 2).mean() / t_var)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if st in (0, steps // 2, steps - 1):
            curve.append(round(float(loss.item()), 5))

    mod.eval()
    n_params = int(sum(param.numel() for param in mod.parameters()))
    enc_flops = p * (2 * d_pass * k_per_pass + 8 * k_per_pass * k_per_pass)
    dec_flops = p * (2 * d_pass * k_per_pass * (2 if with_adj else 1))
    return {
        "kind": "looped_bibae",
        "model": mod,
        "k_per_pass": int(k_per_pass),
        "k_eff": int(p * k_per_pass),
        "actual_wire_bytes": int(p * k_per_pass * 2),
        "params": n_params,
        "enc_mflops": round(enc_flops / 1e6, 4),
        "dec_mflops": round(dec_flops / 1e6, 4),
        "loss_curve": curve,
    }


class MultiPassTopKSAE(nn.Module):
    """Per-pass (or shared-across-pass iso-param) Top-K SAE with optional FULL-RANK VJP head!"""

    def __init__(
        self,
        n_passes: int,
        d_pass: int,
        m_atoms: int,
        k_per_pass: list[int],
        *,
        shared_across_passes: bool = False,
        with_vjp: bool = False,
        seed: int = 6000,
    ) -> None:
        super().__init__()
        self.n_passes = int(n_passes)
        self.d_pass = int(d_pass)
        self.m_atoms = int(m_atoms)
        self.k_per_pass = [min(int(k), int(m_atoms)) for k in k_per_pass]
        self.shared_across_passes = bool(shared_across_passes)
        self.with_vjp = bool(with_vjp)

        n_banks = 1 if shared_across_passes else n_passes
        self.We = nn.ParameterList()
        self.be = nn.ParameterList()
        self.Wd = nn.ParameterList()
        self.bd = nn.ParameterList()
        self.Wl = nn.ParameterList() if with_vjp else None

        for bi in range(n_banks):
            gen = torch.Generator(device="cpu").manual_seed(seed + bi * 41)
            Wd0 = torch.randn(d_pass, m_atoms, generator=gen)
            Wd0 = Wd0 / Wd0.norm(dim=0, keepdim=True).clamp_min(1e-8)
            self.Wd.append(nn.Parameter(Wd0.clone()))
            self.We.append(nn.Parameter(Wd0.T.clone()))
            self.be.append(nn.Parameter(torch.zeros(m_atoms)))
            self.bd.append(nn.Parameter(torch.zeros(d_pass)))
            if self.Wl is not None:
                # Full-rank unbottlenecked adjoint decoder (eliminates BAE-04's r_vjp=32 handicap!)
                Wl0 = torch.zeros(d_pass, m_atoms)
                self.Wl.append(nn.Parameter(Wl0))

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        for W in self.Wd:
            W.div_(W.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def bank_idx(self, p_i: int) -> int:
        return 0 if self.shared_across_passes else p_i

    def forward(
        self, Hn: torch.Tensor, quantize_fp16: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        fs, hs, ls = [], [], []
        for pi in range(self.n_passes):
            bi = self.bank_idx(pi)
            pre = F.relu(F.linear(Hn[:, pi, :].float() - self.bd[bi], self.We[bi], self.be[bi]))
            vals, idx = torch.topk(pre, k=self.k_per_pass[pi], dim=-1)
            if quantize_fp16:
                vals = fp16_roundtrip(vals)
            f = torch.zeros_like(pre)
            f.scatter_(-1, idx, vals)
            fs.append(f)
            hs.append(F.linear(f, self.Wd[bi], self.bd[bi]))
            if self.Wl is not None:
                ls.append(F.linear(f, self.Wl[bi]))
        F_all = torch.stack(fs, dim=1)
        H_hat = torch.stack(hs, dim=1)
        L_hat = torch.stack(ls, dim=1) if self.Wl is not None else None
        return F_all, H_hat, L_hat


def fit_multipass_topk_sae(
    Hn_tr: torch.Tensor,
    k_per_pass: list[int],
    m_atoms: int,
    *,
    shared_across_passes: bool = False,
    Ln_tr: torch.Tensor | None = None,
    L_tr_raw: torch.Tensor | None = None,
    dH_tr_pair: torch.Tensor | None = None,
    sc_L: torch.Tensor | None = None,
    w_lam: float = 1.5,
    w_lt: float = 0.5,
    steps: int = 450,
    lr: float = 2e-3,
    seed: int = 6000,
) -> dict[str, Any]:
    """Train per-pass or shared iso-param Top-K SAE (unsupervised or full-rank VJP-supervised)."""
    dev = Hn_tr.device
    _, p, d_pass = Hn_tr.shape
    with_vjp = (Ln_tr is not None) and (w_lam > 0.0)
    mod = MultiPassTopKSAE(
        p, d_pass, m_atoms, k_per_pass, shared_across_passes=shared_across_passes, with_vjp=with_vjp, seed=seed
    ).to(dev)
    opt = torch.optim.Adam(mod.parameters(), lr=lr)

    t_true = None
    t_var = None
    if with_vjp and w_lt > 0.0 and L_tr_raw is not None and dH_tr_pair is not None:
        t_true = (0.5 * (L_tr_raw[0::2] + L_tr_raw[1::2]) * dH_tr_pair).sum(dim=(1, 2))
        t_var = (t_true**2).mean().clamp_min(1e-8)

    curve = []
    for st in range(steps):
        _, Hh, Lh = mod(Hn_tr, quantize_fp16=False)
        loss = ((Hh - Hn_tr) ** 2).mean()
        if with_vjp and Lh is not None and Ln_tr is not None:
            loss = loss + float(w_lam) * ((Lh - Ln_tr) ** 2).mean()
            if t_true is not None and t_var is not None and sc_L is not None and dH_tr_pair is not None:
                L_mid = 0.5 * (Lh[0::2] + Lh[1::2]) * sc_L
                t_p = (L_mid * dH_tr_pair).sum(dim=(1, 2))
                loss = loss + float(w_lt) * (((t_p - t_true) ** 2).mean() / t_var)
        opt.zero_grad()
        loss.backward()
        opt.step()
        mod.normalize_decoder_()
        if st in (0, steps // 2, steps - 1):
            curve.append(round(float(loss.item()), 5))

    mod.eval()
    tot_k = sum(mod.k_per_pass)
    return {
        "kind": "topk_sae",
        "model": mod,
        "m_atoms": int(m_atoms),
        "shared_across_passes": bool(shared_across_passes),
        "k_per_pass": list(mod.k_per_pass),
        "k_eff": int(tot_k),
        "actual_wire_bytes": int(tot_k * 4),
        "params": int(sum(param.numel() for param in mod.parameters())),
        "enc_mflops": round(p * 2 * d_pass * m_atoms / 1e6, 4),
        "dec_mflops": round(2 * d_pass * tot_k / 1e6, 4),
        "loss_curve": curve,
    }


# =============================================================================
# 3. Unified Fair Swap Delta Construction (Full-Code Swap AND Top-k Swap!)
# =============================================================================


def build_counterfactual_swap_delta(
    obs: dict[str, Any],
    Hn_src: torch.Tensor,
    Hn_tgt: torch.Tensor,
    sc_H: torch.Tensor,
    sc_L: torch.Tensor,
    *,
    k_swap: int | None = None,
    use_self_adjoint_selection: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute standardized-unscaled intervention delta `dH [N, P, D]` moving `src -> tgt`.

    - If `k_swap is None`: **full-code wire-budget counterfactual delta** `dH = (Ĥ_tgt - Ĥ_src) * sc_H`!
    - If `k_swap` is an int (e.g. `8`): swaps ONLY top-`k_swap` coordinates selected strictly
      from observer's OWN forward codes & OWN predicted adjoint (ZERO test-time backward!).
      For `direct_margin_2b`, `k_swap` is capped at `k_eff = 1` (exact 2-byte scalar swap).
    Returns `(dH_raw, H_hat_src_n, L_hat_src_n)`.
    """
    n, p, d = Hn_src.shape
    kind = obs["kind"]

    if kind in ("dense_traj", "pca_per_visit", "direct_margin_2b", "margin_plus_pca"):
        Z_s, Hh_s, Lh_s = apply_linear_observer(obs, Hn_src, quantize_fp16=True)
        Z_t, Hh_t, Lh_t = apply_linear_observer(obs, Hn_tgt, quantize_fp16=True)
        if k_swap is None or kind == "direct_margin_2b":
            return (Hh_t - Hh_s) * sc_H.float(), Hh_s, Lh_s
        if kind == "pca_per_visit":
            # Select top-k across per-pass PCA coords by |dZ| * sc_H
            dZ_all = Z_t - Z_s  # [N, sum_k]
            scales = []
            for pi, kp in enumerate(obs["k_effs"]):
                scales.append(sc_H[0, pi, 0].expand(kp))
            sc_vec = torch.cat(scales, dim=0).unsqueeze(0)
            sal = dZ_all.abs() * sc_vec
            kk = min(int(k_swap), dZ_all.shape[1])
            _, top_i = torch.topk(sal, k=kk, dim=-1)
            mask = torch.zeros_like(sal)
            mask.scatter_(-1, top_i, 1.0)
            dZ_m = dZ_all * mask
            dhs = []
            off = 0
            for pi, kp in enumerate(obs["k_effs"]):
                Vp = obs["Vs"][pi]
                dhs.append((dZ_m[:, off : off + kp] @ Vp.T) * sc_H[:, pi, :])
                off += kp
            return torch.stack(dhs, dim=1), Hh_s, None

        # dense_traj or margin_plus_pca
        dZ = Z_t - Z_s  # [N, k]
        U_dec = obs["U_dec"].float()  # [P*D, k]
        if use_self_adjoint_selection and Lh_s is not None and Lh_t is not None:
            L_mid_raw = (0.5 * (Lh_s + Lh_t) * sc_L.float() * sc_H.float()).reshape(n, p * d)
            sal = (dZ * (L_mid_raw @ U_dec)).abs()
        else:
            col_n = (U_dec.reshape(p, d, -1) * sc_H.float().squeeze(0).unsqueeze(-1)).reshape(p * d, -1).norm(dim=0)
            sal = dZ.abs() * col_n.unsqueeze(0)
        kk = min(int(k_swap), dZ.shape[1])
        _, top_i = torch.topk(sal, k=kk, dim=-1)
        mask = torch.zeros_like(sal)
        mask.scatter_(-1, top_i, 1.0)
        dH = ((dZ * mask) @ U_dec.T).reshape(n, p, d) * sc_H.float()
        return dH, Hh_s, Lh_s

    if kind == "looped_bibae":
        mod: LoopedBiBAEModel = obs["model"]
        with torch.no_grad():
            Z_s, Hh_s, Lh_s = mod(Hn_src, quantize_fp16=True)
            Z_t, Hh_t, Lh_t = mod(Hn_tgt, quantize_fp16=True)
        if k_swap is None:
            return (Hh_t - Hh_s) * sc_H.float(), Hh_s, Lh_s
        W_dh = mod.dh.weight.detach().float()  # [D, k_lat]
        dZ = Z_t - Z_s  # [N, P, k_lat]
        if use_self_adjoint_selection and Lh_s is not None and Lh_t is not None:
            L_mid = 0.5 * (Lh_s + Lh_t) * sc_L.float()
            sens = torch.matmul(L_mid * sc_H.float(), W_dh)
            sal = (dZ * sens).abs().reshape(n, p * mod.k_lat)
        else:
            col_n = W_dh.norm(dim=0).view(1, 1, mod.k_lat)
            sal = (dZ.abs() * col_n * sc_H.float()).reshape(n, p * mod.k_lat)
        kk = min(int(k_swap), sal.shape[1])
        _, top_i = torch.topk(sal, k=kk, dim=-1)
        mask = torch.zeros_like(sal)
        mask.scatter_(-1, top_i, 1.0)
        dH = torch.matmul(dZ * mask.reshape(n, p, mod.k_lat), W_dh.T) * sc_H.float()
        return dH, Hh_s, Lh_s

    if kind == "topk_sae":
        mod_s: MultiPassTopKSAE = obs["model"]
        with torch.no_grad():
            F_s, Hh_s, Lh_s = mod_s(Hn_src, quantize_fp16=True)
            F_t, Hh_t, Lh_t = mod_s(Hn_tgt, quantize_fp16=True)
        if k_swap is None:
            return (Hh_t - Hh_s) * sc_H.float(), Hh_s, Lh_s
        dF = F_t - F_s  # [N, P, M]
        if use_self_adjoint_selection and Lh_s is not None and Lh_t is not None:
            L_mid = 0.5 * (Lh_s + Lh_t) * sc_L.float() * sc_H.float()
            sal_l = []
            for pi in range(p):
                W_p = mod_s.Wd[mod_s.bank_idx(pi)].detach().float()
                sal_l.append((dF[:, pi, :] * (L_mid[:, pi, :] @ W_p)).abs())
            sal = torch.stack(sal_l, dim=1).reshape(n, p * mod_s.m_atoms)
        else:
            sal = (dF.abs() * sc_H.float()).reshape(n, p * mod_s.m_atoms)
        kk = min(int(k_swap), sal.shape[1])
        _, top_i = torch.topk(sal, k=kk, dim=-1)
        mask = torch.zeros_like(sal)
        mask.scatter_(-1, top_i, 1.0)
        dF_m = dF * mask.reshape(n, p, mod_s.m_atoms)
        dH = (
            torch.stack(
                [dF_m[:, pi, :] @ mod_s.Wd[mod_s.bank_idx(pi)].detach().float().T for pi in range(p)], dim=1
            )
            * sc_H.float()
        )
        return dH, Hh_s, Lh_s

    raise ValueError(f"Unknown observer kind: {kind}")


def apply_observer(
    obs: dict[str, Any],
    Hn: torch.Tensor,
    *,
    quantize_fp16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Unified forward encode/decode wrapper across linear, LoopedBiBAE, and Top-K SAE observers."""
    kind = obs["kind"]
    if kind in ("dense_traj", "pca_per_visit", "direct_margin_2b", "margin_plus_pca"):
        return apply_linear_observer(obs, Hn, quantize_fp16=quantize_fp16)
    with torch.no_grad():
        return obs["model"](Hn, quantize_fp16=quantize_fp16)
