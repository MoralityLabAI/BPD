"""Matched-storage representation arms, baselines, random controls, and conformal certifier for BAE-01.

Implements at strictly matched serialized code bytes per token-trajectory:
- TopKSAE: Sparse Autoencoder (Prelude SAE, Coda SAE, and Ordinary Per-Visit Core SAE)
- CoreBAE: Bounded Autoencoder for coupled 4-visit recurrent trajectories (no sparsity penalty,
  no task oracle labels; visit-balanced anchor+increment decomposition + frozen-readout sensitivity
  alignment + smooth tail/minimax excess-distortion hinge)
- PerVisitPCA & TrajectoryPCA: Euclidean low-rank baselines
- HaarRandomDenseControl & RandomDictionarySparseControl: Equal-capacity random controls
- SplitConformalCertifier: Distribution-free finite-sample distortion envelope & Clopper-Pearson UCBs,
  applied identically across all arms so no arm wins by wrapper asymmetry.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import beta as scipy_beta


@dataclass(frozen=True)
class StorageAccounting:
    arm_name: str
    family: str  # "sae" | "bae" | "pca" | "random_dense" | "random_sparse"
    n_visits: int
    dim: int
    code_bytes_per_unit: int      # exact serialized BF16/uint16 code bytes per token (single) or 4-visit trajectory
    raw_bytes_per_unit: int       # n_visits * dim * 2 (BF16)
    compression_ratio: float
    param_count: int
    param_bytes_bf16: int
    encode_flops_per_unit: int
    decode_flops_per_unit: int
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assert_matched_code_bytes(accounts: list[StorageAccounting], expected_bytes: int) -> None:
    """Hard invariant asserting exact code-byte parity across every compared arm."""
    for acc in accounts:
        if acc.code_bytes_per_unit != expected_bytes:
            raise AssertionError(
                f"Code storage mismatch on {acc.arm_name}: got {acc.code_bytes_per_unit} B, "
                f"expected {expected_bytes} B"
            )


def _quantize_bf16_roundtrip(x: torch.Tensor) -> torch.Tensor:
    """Enforce exact BF16 code serialization fidelity on dense latent codes."""
    return x.to(torch.bfloat16).to(x.dtype)


# ============================================================================
# 1. TopK Sparse Autoencoder (Prelude SAE, Coda SAE, Ordinary Per-Visit SAE)
# ============================================================================

class TopKSAE(nn.Module):
    """Top-K Sparse Autoencoder (Gao et al. 2024 convention) with exact serialized byte accounting.

    Serialization per single state (dim D): k uint16 indices (2k B) + k bf16 values (2k B) = 4k B.
    When applied independently across R visits (Ordinary Per-Visit SAE): R * 4k B per trajectory.
    """

    def __init__(self, dim: int, dict_size: int, k: int, *, seed: int = 0):
        super().__init__()
        if dict_size > 65535:
            raise ValueError("dict_size must fit in uint16 indices (<= 65535)")
        if not (1 <= k <= dict_size):
            raise ValueError(f"Invalid k={k} for dict_size={dict_size}")
        self.dim = int(dim)
        self.dict_size = int(dict_size)
        self.k = int(k)

        gen = torch.Generator().manual_seed(seed)
        w_dec = torch.randn(dict_size, dim, generator=gen)
        w_dec = F.normalize(w_dec, dim=-1)
        self.b_pre = nn.Parameter(torch.zeros(dim))
        self.W_enc = nn.Parameter(w_dec.clone())   # (M, D)
        self.b_enc = nn.Parameter(torch.zeros(dict_size))
        self.W_dec = nn.Parameter(w_dec.clone())   # (M, D), unit-norm rows

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec.data.copy_(F.normalize(self.W_dec.data, dim=-1, eps=1e-8))

    def encode_sparse(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (topk_vals, topk_idx, pre_acts) for x of shape (..., D)."""
        xc = x - self.b_pre
        pre = F.linear(xc, self.W_enc, self.b_enc)
        vals, idx = torch.topk(F.relu(pre), self.k, dim=-1)
        return vals, idx, pre

    def decode_sparse(self, vals: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Reconstruct from serialized (bf16 vals, uint16 idx)."""
        vals_q = _quantize_bf16_roundtrip(vals)
        flat_vals = vals_q.reshape(-1, self.k)
        flat_idx = idx.reshape(-1, self.k)
        # Gather active decoder atoms (N, k, D) and contract
        atoms = self.W_dec[flat_idx]  # (N, k, D)
        rec = torch.einsum("nk,nkd->nd", flat_vals, atoms) + self.b_pre
        return rec.reshape(*vals.shape[:-1], self.dim)

    def forward_with_aux(self, x: torch.Tensor, dead_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vals, idx, pre = self.encode_sparse(x)
        # Differentiable reconstruction (straight-through bf16 during eval only)
        flat_vals = vals.reshape(-1, self.k)
        flat_idx = idx.reshape(-1, self.k)
        atoms = self.W_dec[flat_idx]
        rec = torch.einsum("nk,nkd->nd", flat_vals, atoms) + self.b_pre
        rec = rec.reshape_as(x)
        aux_loss = x.new_zeros(())
        if dead_mask is not None and bool(dead_mask.any()):
            k_aux = min(self.k * 2, int(dead_mask.sum().item()))
            if k_aux > 0:
                dead_pre = F.relu(pre).masked_fill(~dead_mask, -1.0)
                aux_vals, aux_idx = torch.topk(dead_pre, k_aux, dim=-1)
                aux_atoms = self.W_dec[aux_idx.reshape(-1, k_aux)]
                aux_rec = torch.einsum("nk,nkd->nd", aux_vals.reshape(-1, k_aux), aux_atoms).reshape_as(x)
                residual = (x - rec).detach()
                aux_loss = F.mse_loss(aux_rec, residual)
        return rec, idx, aux_loss

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        vals, idx, _ = self.encode_sparse(x)
        return self.decode_sparse(vals, idx)

    @torch.no_grad()
    def encode_dense_features(self, x: torch.Tensor) -> torch.Tensor:
        """Scatter Top-K code into dense (..., M) feature matrix for read-only linear probing."""
        vals, idx, _ = self.encode_sparse(x)
        vals_q = _quantize_bf16_roundtrip(vals)
        out = torch.zeros(*x.shape[:-1], self.dict_size, dtype=x.dtype, device=x.device)
        out.scatter_(-1, idx, vals_q)
        return out

    def storage_accounting(self, arm_name: str, n_visits: int = 1) -> StorageAccounting:
        code_bytes = n_visits * self.k * 4  # 2B uint16 idx + 2B bf16 val per active atom
        raw_bytes = n_visits * self.dim * 2
        params = sum(p.numel() for p in self.parameters())
        enc_flops = n_visits * (2 * self.dim * self.dict_size)
        dec_flops = n_visits * (2 * self.k * self.dim)
        return StorageAccounting(
            arm_name=arm_name,
            family="sae",
            n_visits=n_visits,
            dim=self.dim,
            code_bytes_per_unit=code_bytes,
            raw_bytes_per_unit=raw_bytes,
            compression_ratio=round(raw_bytes / code_bytes, 4),
            param_count=params,
            param_bytes_bf16=params * 2,
            encode_flops_per_unit=enc_flops,
            decode_flops_per_unit=dec_flops,
            details={"dict_size": self.dict_size, "k_per_visit": self.k, "idx_bytes": 2, "val_bytes": 2},
        )


def fit_topk_sae(
    X_train: torch.Tensor,
    dict_size: int,
    k: int,
    *,
    steps: int = 1200,
    batch_size: int = 512,
    lr: float = 1e-3,
    aux_coef: float = 1 / 32,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[TopKSAE, dict[str, Any]]:
    """Fit TopKSAE on flattened single-visit states (N, D) strictly unsupervised."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    X_flat = X_train.reshape(-1, X_train.shape[-1]).float().to(device)
    N, D = X_flat.shape
    model = TopKSAE(D, dict_size, k, seed=seed).to(device)
    with torch.no_grad():
        model.b_pre.copy_(X_flat.mean(dim=0))
        model.normalize_decoder_()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    gen = torch.Generator(device=device).manual_seed(seed + 101)
    last_active = torch.zeros(dict_size, dtype=torch.long, device=device)

    final_mse = 0.0
    for step in range(1, steps + 1):
        idx_b = torch.randint(0, N, (min(batch_size, N),), generator=gen, device=device)
        xb = X_flat[idx_b]
        dead_mask = (step - last_active) > 150
        rec, act_idx, aux_loss = model.forward_with_aux(xb, dead_mask=dead_mask)
        mse = F.mse_loss(rec, xb)
        loss = mse + aux_coef * aux_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.normalize_decoder_()
        with torch.no_grad():
            last_active[act_idx.reshape(-1)] = step
        final_mse = float(mse.item())

    with torch.no_grad():
        dead_frac = float(((steps - last_active) > 150).float().mean().item())
    model.eval()
    out_model = model.cpu()
    del X_flat, opt, sched, last_active
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_model, {
        "train_time_s": round(time.perf_counter() - t0, 3),
        "steps": steps,
        "final_batch_mse": round(final_mse, 6),
        "dead_latent_frac": round(dead_frac, 4),
    }


# ============================================================================
# 2. Core BAE — Bounded Autoencoder for Coupled Recurrent Trajectories
# ============================================================================

class CoreBAE(nn.Module):
    """Compact Bounded Autoencoder for R-visit recurrent trajectories (N, R, D).

    Architecture (strictly unsupervised, zero oracle labels):
    1. Per-visit standardization (mu_r, rms_r) preventing cross-visit norm starvation.
    2. Invertible trajectory transform Psi: maps standardized visits (s_0..s_{R-1}) to
       [terminal anchor s_{R-1}, backward increments (s_r - s_{r-1})].
    3. SVD-initialized linear trajectory backbone + low-overhead nonlinear bottleneck residual
       projecting into exact compact code z in R^{d_z} (BF16 serialized: 2 * d_z bytes).
    4. Trained under a bounded-distortion objective: visit-balanced MSE + recurrent increment MSE
       + frozen-readout sensitivity-subspace distortion + smooth tail/minimax hinge penalty.
    """

    def __init__(
        self,
        n_visits: int,
        dim: int,
        code_dim: int,
        *,
        hidden_mult: int = 2,
        seed: int = 0,
    ):
        super().__init__()
        self.n_visits = int(n_visits)
        self.dim = int(dim)
        self.traj_dim = int(n_visits * dim)
        self.code_dim = int(code_dim)
        hidden_dim = int(code_dim * hidden_mult)

        self.register_buffer("visit_mean", torch.zeros(n_visits, dim))
        self.register_buffer("visit_scale", torch.ones(n_visits, 1))
        # Linear backbone (initialized from visit-balanced trajectory SVD)
        self.W_enc = nn.Linear(self.traj_dim, code_dim, bias=True)
        self.W_dec = nn.Linear(code_dim, self.traj_dim, bias=True)
        # Compact nonlinear residual in code space (adds tiny parameter & FLOP overhead)
        self.enc_nl = nn.Sequential(
            nn.LayerNorm(code_dim),
            nn.Linear(code_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, code_dim),
        )
        self.dec_nl = nn.Sequential(
            nn.LayerNorm(code_dim),
            nn.Linear(code_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, code_dim),
        )
        # Zero-init residual projections so BAE starts at the exact visit-balanced trajectory SVD
        nn.init.zeros_(self.enc_nl[-1].weight)
        nn.init.zeros_(self.enc_nl[-1].bias)
        nn.init.zeros_(self.dec_nl[-1].weight)
        nn.init.zeros_(self.dec_nl[-1].bias)
        # Optional frozen-model readout sensitivity basis (D, r_sens) registered as buffer (0 learned params)
        self.register_buffer("sens_basis", torch.zeros(dim, 0))

    def _to_anchor_increments(self, x_std: torch.Tensor) -> torch.Tensor:
        """Invertible transform: (..., R, D) -> (..., R*D) = [s_{R-1}, s_1-s_0, ..., s_{R-1}-s_{R-2}]."""
        anchor = x_std[..., -1:, :]
        incs = x_std[..., 1:, :] - x_std[..., :-1, :]
        return torch.cat([anchor, incs], dim=-2).reshape(*x_std.shape[:-2], self.traj_dim)

    def _from_anchor_increments(self, y: torch.Tensor) -> torch.Tensor:
        """Exact inverse of _to_anchor_increments: (..., R*D) -> (..., R, D)."""
        blocks = y.reshape(*y.shape[:-1], self.n_visits, self.dim)
        anchor = blocks[..., 0, :]  # s_{R-1}
        incs = blocks[..., 1:, :]   # d_1..d_{R-1} where d_r = s_r - s_{r-1}
        # Reconstruct backwards from s_{R-1}: s_{r-1} = s_r - d_r
        visits = [None] * self.n_visits
        visits[self.n_visits - 1] = anchor
        for r in range(self.n_visits - 2, -1, -1):
            visits[r] = visits[r + 1] - incs[..., r, :]
        return torch.stack(visits, dim=-2)

    def standardize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.visit_mean) / self.visit_scale.clamp(min=1e-6)

    def destandardize(self, x_std: torch.Tensor) -> torch.Tensor:
        return x_std * self.visit_scale + self.visit_mean

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_std = self.standardize(x)
        psi = self._to_anchor_increments(x_std)
        z0 = self.W_enc(psi)
        return z0 + self.enc_nl(z0)

    def decode(self, z: torch.Tensor, *, quantize_code: bool = True) -> torch.Tensor:
        zq = _quantize_bf16_roundtrip(z) if quantize_code else z
        z_ref = zq + self.dec_nl(zq)
        psi_hat = self.W_dec(z_ref)
        x_std_hat = self._from_anchor_increments(psi_hat)
        return self.destandardize(x_std_hat)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z, quantize_code=False)
        return x_hat, z

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decode(z, quantize_code=True)

    @torch.no_grad()
    def certificate_score(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        """Purely read-only self-certificate score per trajectory (no downstream replay, no labels).

        Combines:
        - relative terminal-visit state error,
        - worst-visit relative error across r=0..R-1,
        - frozen-model readout-subspace aligned terminal error (when sens_basis is provided).
        """
        diff = (x_hat - x).float()
        norms = x.float().norm(dim=-1).clamp(min=1e-6)  # (N, R)
        per_visit_rel = diff.norm(dim=-1) / norms        # (N, R)
        term_rel = per_visit_rel[:, -1]
        worst_rel = per_visit_rel.max(dim=-1).values
        if self.sens_basis.shape[1] > 0:
            sb = self.sens_basis.to(diff.device, dtype=torch.float32)
            proj_err = (diff[:, -1, :] @ sb).norm(dim=-1) / norms[:, -1]
            return 0.45 * term_rel + 0.35 * proj_err + 0.20 * worst_rel
        return 0.60 * term_rel + 0.40 * worst_rel

    def storage_accounting(self, arm_name: str = "core_bae") -> StorageAccounting:
        code_bytes = self.code_dim * 2  # BF16 dense coordinates
        raw_bytes = self.n_visits * self.dim * 2
        params = sum(p.numel() for p in self.parameters())
        h = self.enc_nl[1].out_features
        nl_flops = 2 * (self.code_dim * h + h * self.code_dim)
        enc_flops = 2 * self.traj_dim * self.code_dim + nl_flops
        dec_flops = 2 * self.code_dim * self.traj_dim + nl_flops
        return StorageAccounting(
            arm_name=arm_name,
            family="bae",
            n_visits=self.n_visits,
            dim=self.dim,
            code_bytes_per_unit=code_bytes,
            raw_bytes_per_unit=raw_bytes,
            compression_ratio=round(raw_bytes / code_bytes, 4),
            param_count=params,
            param_bytes_bf16=params * 2,
            encode_flops_per_unit=enc_flops,
            decode_flops_per_unit=dec_flops,
            details={"code_dim": self.code_dim, "code_dtype": "bfloat16", "hidden_dim": h},
        )


def fit_core_bae(
    X_train: torch.Tensor,
    code_dim: int,
    *,
    sens_basis: torch.Tensor | None = None,
    steps: int = 800,
    batch_size: int = 256,
    lr: float = 5e-4,
    inc_weight: float = 0.5,
    sens_weight: float = 2.0,
    tail_weight: float = 4.0,
    tail_quantile: float = 0.85,
    visit_weights: tuple[float, ...] = (1.15, 1.05, 1.0, 1.5),
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[CoreBAE, dict[str, Any]]:
    """Fit CoreBAE strictly unsupervised on 4-visit trajectories (N, R, D) + frozen model geometry."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    X = X_train.float().to(device)
    N, R, D = X.shape
    model = CoreBAE(R, D, code_dim, seed=seed).to(device)

    with torch.no_grad():
        v_mean = X.mean(dim=0)  # (R, D)
        v_centered = X - v_mean
        v_rms = v_centered.pow(2).mean(dim=(0, 2), keepdim=False).sqrt().unsqueeze(-1).clamp(min=1e-6)  # (R, 1)
        model.visit_mean.copy_(v_mean)
        model.visit_scale.copy_(v_rms)

        # Initialize linear backbone from exact weighted trajectory PCA in Psi coordinates
        X_std = model.standardize(X)
        Psi = model._to_anchor_increments(X_std)  # (N, R*D)
        psi_mean = Psi.mean(dim=0)
        Psi_c = Psi - psi_mean
        # Weight sensitivity subspace slightly higher during initial SVD if available
        # Use randomized/truncated SVD on CPU/GPU cleanly via Gram or svd_lowrank
        q_rank = min(code_dim + 16, min(N, R * D))
        _, _, V = torch.svd_lowrank(Psi_c, q=q_rank, niter=4)
        U_init = V[:, :code_dim]  # (R*D, code_dim)
        model.W_enc.weight.copy_(U_init.T)
        model.W_enc.bias.copy_(-(psi_mean @ U_init))
        model.W_dec.weight.copy_(U_init)
        model.W_dec.bias.copy_(psi_mean)

        if sens_basis is not None and sens_basis.numel() > 0:
            sb = sens_basis.float().to(device)
            # Orthonormalize columns defensively
            q_sb, _ = torch.linalg.qr(sb)
            model.sens_basis = q_sb

    vw = torch.tensor(visit_weights[:R], dtype=torch.float32, device=device)
    vw = vw / vw.mean()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    gen = torch.Generator(device=device).manual_seed(seed + 202)

    final_loss = 0.0
    for _ in range(steps):
        idx_b = torch.randint(0, N, (min(batch_size, N),), generator=gen, device=device)
        xb = X[idx_b]
        x_hat, _ = model(xb)

        # 1. Visit-balanced relative MSE
        xb_std = model.standardize(xb)
        xh_std = model.standardize(x_hat)
        per_visit_mse = (xh_std - xb_std).pow(2).mean(dim=-1)  # (B, R)
        loss_visit = (per_visit_mse * vw[None, :]).mean()

        # 2. Recurrent increment consistency MSE
        inc_true = xb_std[:, 1:, :] - xb_std[:, :-1, :]
        inc_hat = xh_std[:, 1:, :] - xh_std[:, :-1, :]
        loss_inc = (inc_hat - inc_true).pow(2).mean()

        # 3. Frozen readout-sensitivity subspace distortion (unsupervised: frozen model geometry only)
        if model.sens_basis.shape[1] > 0:
            term_diff = xh_std[:, -1, :] - xb_std[:, -1, :]
            proj_diff = term_diff @ model.sens_basis
            loss_sens = proj_diff.pow(2).mean() * (D / model.sens_basis.shape[1])
        else:
            loss_sens = xb.new_zeros(())

        # 4. Bounded-distortion tail/CVaR hinge penalty directly suppressing worst-case outliers
        per_sample_err = (per_visit_mse * vw[None, :]).mean(dim=-1).sqrt()
        if model.sens_basis.shape[1] > 0:
            sens_err = ((xh_std[:, -1, :] - xb_std[:, -1, :]) @ model.sens_basis).pow(2).mean(dim=-1).sqrt()
            per_sample_err = per_sample_err + 0.5 * sens_err
        tau_q = torch.quantile(per_sample_err.detach(), tail_quantile)
        loss_tail = F.relu(per_sample_err - tau_q).pow(2).mean()

        loss = loss_visit + inc_weight * loss_inc + sens_weight * loss_sens + tail_weight * loss_tail
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        final_loss = float(loss.item())

    model.eval()
    out_model = model.cpu()
    del X, opt, sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_model, {
        "train_time_s": round(time.perf_counter() - t0, 3),
        "steps": steps,
        "final_loss": round(final_loss, 6),
        "sens_basis_rank": int(model.sens_basis.shape[1]),
    }


# ============================================================================
# 3. PCA Baselines (Single-State, Per-Visit, and Joint-Trajectory)
# ============================================================================

class LinearSubspaceCompressor:
    """Exact orthogonal linear compressor (PCA or Haar Random Dense Control)."""

    def __init__(
        self,
        arm_name: str,
        family: str,
        n_visits: int,
        dim: int,
        mode: str,  # "single" | "per_visit" | "trajectory"
        code_dim_total: int,
        mean: torch.Tensor,
        basis: torch.Tensor,  # (in_dim, r)
    ):
        self.arm_name = arm_name
        self.family = family
        self.n_visits = int(n_visits)
        self.dim = int(dim)
        self.mode = mode
        self.code_dim_total = int(code_dim_total)
        self.mean = mean.float().cpu()
        self.basis = basis.float().cpu()  # orthonormal columns

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float().cpu()
        if self.mode == "single":
            return (xf - self.mean) @ self.basis
        if self.mode == "per_visit":
            # xf: (N, R, D) -> (N, R, r)
            return (xf - self.mean) @ self.basis
        if self.mode == "trajectory":
            N = xf.shape[0]
            flat = xf.reshape(N, -1)
            return (flat - self.mean) @ self.basis
        raise ValueError(self.mode)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        zq = _quantize_bf16_roundtrip(z.float().cpu())
        if self.mode == "single":
            return zq @ self.basis.T + self.mean
        if self.mode == "per_visit":
            return zq @ self.basis.T + self.mean
        if self.mode == "trajectory":
            N = zq.shape[0]
            rec = zq @ self.basis.T + self.mean
            return rec.reshape(N, self.n_visits, self.dim)
        raise ValueError(self.mode)

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    @torch.no_grad()
    def certificate_score(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        diff = (x_hat - x).float()
        if x.ndim == 2:
            return diff.norm(dim=-1) / x.float().norm(dim=-1).clamp(min=1e-6)
        per_visit = diff.norm(dim=-1) / x.float().norm(dim=-1).clamp(min=1e-6)
        return 0.60 * per_visit[:, -1] + 0.40 * per_visit.max(dim=-1).values

    def storage_accounting(self) -> StorageAccounting:
        code_bytes = self.code_dim_total * 2
        raw_bytes = self.n_visits * self.dim * 2
        params = int(self.basis.numel() + self.mean.numel())
        if self.mode == "per_visit":
            r = self.basis.shape[1]
            enc_flops = self.n_visits * 2 * self.dim * r
            dec_flops = enc_flops
        else:
            in_d, r = self.basis.shape
            enc_flops = 2 * in_d * r
            dec_flops = enc_flops
        return StorageAccounting(
            arm_name=self.arm_name,
            family=self.family,
            n_visits=self.n_visits,
            dim=self.dim,
            code_bytes_per_unit=code_bytes,
            raw_bytes_per_unit=raw_bytes,
            compression_ratio=round(raw_bytes / code_bytes, 4),
            param_count=params,
            param_bytes_bf16=params * 2,
            encode_flops_per_unit=enc_flops,
            decode_flops_per_unit=dec_flops,
            details={"mode": self.mode, "code_dim_total": self.code_dim_total, "code_dtype": "bfloat16"},
        )


def fit_pca(
    X_train: torch.Tensor,
    code_dim_total: int,
    *,
    arm_name: str,
    mode: str,
) -> tuple[LinearSubspaceCompressor, dict[str, Any]]:
    t0 = time.perf_counter()
    X = X_train.float().cpu()
    if mode == "single":
        N, D = X.shape
        n_visits = 1
        r = code_dim_total
        mean = X.mean(dim=0)
        Xc = X - mean
        _, S, V = torch.svd_lowrank(Xc, q=min(r + 16, min(N, D)), niter=4)
        basis = V[:, :r]
        tot_var = float(Xc.pow(2).sum().item())
        cap_var = float((S[:r].pow(2).sum()).item())
    elif mode == "per_visit":
        N, R, D = X.shape
        n_visits = R
        if code_dim_total % R != 0:
            raise ValueError(f"code_dim_total={code_dim_total} not divisible by n_visits={R}")
        r = code_dim_total // R
        flat = X.reshape(-1, D)
        mean = flat.mean(dim=0)
        Xc = flat - mean
        _, S, V = torch.svd_lowrank(Xc, q=min(r + 16, min(flat.shape[0], D)), niter=4)
        basis = V[:, :r]
        tot_var = float(Xc.pow(2).sum().item())
        cap_var = float((S[:r].pow(2).sum()).item())
    elif mode == "trajectory":
        N, R, D = X.shape
        n_visits = R
        r = code_dim_total
        flat = X.reshape(N, R * D)
        mean = flat.mean(dim=0)
        Xc = flat - mean
        _, S, V = torch.svd_lowrank(Xc, q=min(r + 16, min(N, R * D)), niter=4)
        basis = V[:, :r]
        tot_var = float(Xc.pow(2).sum().item())
        cap_var = float((S[:r].pow(2).sum()).item())
    else:
        raise ValueError(mode)

    comp = LinearSubspaceCompressor(
        arm_name=arm_name,
        family="pca",
        n_visits=n_visits,
        dim=X.shape[-1],
        mode=mode,
        code_dim_total=code_dim_total,
        mean=mean,
        basis=basis,
    )
    return comp, {
        "train_time_s": round(time.perf_counter() - t0, 3),
        "explained_var_frac": round(cap_var / max(tot_var, 1e-12), 5),
    }


def make_haar_random_control(
    X_train: torch.Tensor,
    code_dim_total: int,
    *,
    arm_name: str,
    mode: str,
    seed: int = 777,
) -> LinearSubspaceCompressor:
    """Equal-capacity random Haar orthogonal projection (centered on train mean, zero basis learning)."""
    X = X_train.float().cpu()
    gen = torch.Generator().manual_seed(seed)
    if mode == "single":
        D = X.shape[-1]
        mean = X.mean(dim=0)
        raw = torch.randn(D, code_dim_total, generator=gen)
        basis, _ = torch.linalg.qr(raw)
        n_visits = 1
    elif mode == "per_visit":
        R, D = X.shape[1], X.shape[2]
        r = code_dim_total // R
        mean = X.reshape(-1, D).mean(dim=0)
        raw = torch.randn(D, r, generator=gen)
        basis, _ = torch.linalg.qr(raw)
        n_visits = R
    elif mode == "trajectory":
        R, D = X.shape[1], X.shape[2]
        mean = X.reshape(X.shape[0], R * D).mean(dim=0)
        raw = torch.randn(R * D, code_dim_total, generator=gen)
        basis, _ = torch.linalg.qr(raw)
        n_visits = R
    else:
        raise ValueError(mode)
    return LinearSubspaceCompressor(
        arm_name=arm_name,
        family="random_dense",
        n_visits=n_visits,
        dim=X.shape[-1],
        mode=mode,
        code_dim_total=code_dim_total,
        mean=mean,
        basis=basis,
    )


def make_random_sparse_control(
    X_train: torch.Tensor,
    dict_size: int,
    k: int,
    *,
    arm_name: str,
    n_visits: int = 1,
    seed: int = 888,
) -> tuple[TopKSAE, StorageAccounting]:
    """Equal-capacity fixed random-dictionary TopK sparse control (no dictionary learning)."""
    X_flat = X_train.reshape(-1, X_train.shape[-1]).float().cpu()
    sae = TopKSAE(X_flat.shape[-1], dict_size, k, seed=seed)
    with torch.no_grad():
        sae.b_pre.copy_(X_flat.mean(dim=0))
        sae.normalize_decoder_()
    sae.eval()
    acc = sae.storage_accounting(arm_name=arm_name, n_visits=n_visits)
    acc = StorageAccounting(
        arm_name=acc.arm_name,
        family="random_sparse",
        n_visits=acc.n_visits,
        dim=acc.dim,
        code_bytes_per_unit=acc.code_bytes_per_unit,
        raw_bytes_per_unit=acc.raw_bytes_per_unit,
        compression_ratio=acc.compression_ratio,
        param_count=acc.param_count,
        param_bytes_bf16=acc.param_bytes_bf16,
        encode_flops_per_unit=acc.encode_flops_per_unit,
        decode_flops_per_unit=acc.decode_flops_per_unit,
        details=acc.details,
    )
    return sae, acc


# ============================================================================
# 4. Split-Conformal Distortion Envelope & Clopper-Pearson Selective Risk
# ============================================================================

def clopper_pearson_upper(k_viol: int, n_total: int, beta: float = 0.05) -> float:
    """Exact one-sided (1 - beta) Clopper-Pearson upper confidence bound on violation rate."""
    if n_total <= 0:
        return 1.0
    if k_viol >= n_total:
        return 1.0
    return float(scipy_beta.ppf(1.0 - beta, k_viol + 1, n_total - k_viol))


@dataclass
class ConformalEnvelope:
    alpha: float
    slope: float
    intercept: float
    q_hat: float
    n_cal: int

    def upper_bound(self, cert_scores: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, self.slope * cert_scores + self.intercept + self.q_hat)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calibrate_split_conformal(
    train_cert: np.ndarray,
    train_true_err: np.ndarray,
    cal_cert: np.ndarray,
    cal_true_err: np.ndarray,
    *,
    alpha: float = 0.10,
) -> ConformalEnvelope:
    """Fit monotone affine predictor on TRAIN, calibrate exact finite-sample quantile on CAL.

    Strictly separates fitting from calibration so Theorem 3 holds with zero reuse bias.
    """
    tc = np.asarray(train_cert, dtype=np.float64)
    te = np.asarray(train_true_err, dtype=np.float64)
    cc = np.asarray(cal_cert, dtype=np.float64)
    ce = np.asarray(cal_true_err, dtype=np.float64)

    # Fit non-negative slope affine predictor strictly on train split
    var_c = float(np.var(tc))
    if var_c > 1e-12:
        slope = max(0.0, float(np.cov(tc, te, ddof=0)[0, 1] / var_c))
        intercept = float(np.mean(te) - slope * np.mean(tc))
    else:
        slope = 0.0
        intercept = float(np.mean(te))

    # Conformal residuals strictly on independent cal split
    cal_pred = slope * cc + intercept
    residuals = ce - cal_pred
    n_cal = len(residuals)
    if n_cal == 0:
        raise ValueError("Calibration split must be non-empty")
    rank = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n_cal)
    q_hat = float(np.sort(residuals)[rank - 1])
    return ConformalEnvelope(
        alpha=float(alpha),
        slope=round(slope, 6),
        intercept=round(intercept, 6),
        q_hat=round(q_hat, 6),
        n_cal=int(n_cal),
    )


def evaluate_conformal_envelope(
    env: ConformalEnvelope,
    eval_cert: np.ndarray,
    eval_true_err: np.ndarray,
    eps_bounds: tuple[float, ...],
    *,
    beta: float = 0.05,
) -> dict[str, Any]:
    """Evaluate empirical bound validity, unconditional pass rate, certified selective coverage & risk."""
    ec = np.asarray(eval_cert, dtype=np.float64)
    ee = np.asarray(eval_true_err, dtype=np.float64)
    n = len(ee)
    u_hat = env.upper_bound(ec)
    envelope_valid_rate = float(np.mean(ee <= u_hat + 1e-12))
    by_eps: dict[str, Any] = {}
    for eps in eps_bounds:
        uncond_pass = float(np.mean(ee <= eps))
        accepted = u_hat <= eps
        n_acc = int(np.sum(accepted))
        cov = float(n_acc / max(n, 1))
        n_viol_acc = int(np.sum(accepted & (ee > eps)))
        joint_viol = float(n_viol_acc / max(n, 1))
        sel_viol = float(n_viol_acc / n_acc) if n_acc > 0 else 0.0
        by_eps[f"{eps:.4f}"] = {
            "eps": float(eps),
            "unconditional_pass_rate": round(uncond_pass, 5),
            "certified_coverage": round(cov, 5),
            "n_accepted": n_acc,
            "n_total": n,
            "accepted_violations": n_viol_acc,
            "joint_accept_and_violate_rate": round(joint_viol, 5),
            "selective_violation_rate": round(sel_viol, 5),
            "clopper_pearson_95_ucb_selective": round(clopper_pearson_upper(n_viol_acc, n_acc, beta=beta), 5),
            "clopper_pearson_95_ucb_joint": round(clopper_pearson_upper(n_viol_acc, n, beta=beta), 5),
        }
    return {
        "n_eval_units": n,
        "target_alpha": env.alpha,
        "envelope_empirical_validity": round(envelope_valid_rate, 5),
        "envelope_mean_upper_bound": round(float(np.mean(u_hat)), 6),
        "envelope_p95_upper_bound": round(float(np.quantile(u_hat, 0.95)), 6),
        "by_eps": by_eps,
    }
