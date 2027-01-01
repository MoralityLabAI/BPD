"""Single-base circuit-local nonlinear delta decoder, exact matched-ray dose delivery, and BPD weighting.

Implements the registered BPD-THETA-03 decoder family:
    D(z) = B z + U * tanh(A z)^2   (elementwise square)
where:
  - B in R^{d x k} is the frozen orthonormal PCA/SVD basis on the root's own donor bank (B^T B = I_k).
  - U in R^{d x m} is the frozen orthonormal residual basis orthogonal to span(B) (U^T U = I_m, B^T U = 0).
  - A in R^{m x k} is the trainable nonlinear coordinate interaction matrix.
  - Exact parameter count for d=2304, k=16, m=8: 36,864 + 18,432 + 128 = 55,424 FP32 floats (221,696 bytes).
  - Exact zero anchor: D(0) = 0 -> W0 + D(0) == W0 bit-identically in FP32.
  - Exact initial tangent equality: dD/dz|_{z=0} == B (identical to linear PCA at initialization!).

Also implements:
  - Storage-matched learned linear delta decoder: D_lin(z) = (B + U A_lin) z (exact 55,424 FP32 floats).
  - Exact FP32 on-manifold matched-ray dose search auditing actual post-addition `(W0 + delta) - W0` norm.
  - Frozen BPD causal donor weighting rule (`q = max(0, recovery - corruption)`, capped at 3x, mean-normalized).
  - Comprehensive engineering verification (anchor, tangent parity, 2-step FD, outside-tensor bit identity, CPU/CUDA FP32 parity).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.bpd_foundations.theta02_functional.models import forward_with_override

TARGET_KEY_PRIMARY = "core.inj_proj.weight"


class SingleBaseNonlinearDecoder(nn.Module):
    """D(z) = B z + U * tanh(A z)^2 with frozen orthonormal B and orthogonal residual U."""

    def __init__(self, B: torch.Tensor, U: torch.Tensor, init_A: torch.Tensor | None = None) -> None:
        super().__init__()
        if B.ndim != 2 or U.ndim != 2:
            raise ValueError("B and U must be 2D matrices")
        if B.shape[0] != U.shape[0]:
            raise ValueError(f"Row mismatch: B={B.shape}, U={U.shape}")
        self.d_param, self.k = int(B.shape[0]), int(B.shape[1])
        self.m = int(U.shape[1])
        self.register_buffer("B", B.detach().float().contiguous())
        self.register_buffer("U", U.detach().float().contiguous())
        if init_A is not None:
            a_t = init_A.detach().float().clone()
            if tuple(a_t.shape) != (self.m, self.k):
                raise ValueError(f"init_A shape {tuple(a_t.shape)} != {(self.m, self.k)}")
        else:
            a_t = torch.zeros(self.m, self.k, dtype=torch.float32)
        self.A = nn.Parameter(a_t)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent z of shape (k,) or (batch, k) to weight delta of shape (d,) or (batch, d)."""
        if z.ndim == 1:
            return self.B @ z + self.U @ torch.tanh(self.A @ z).square()
        return z @ self.B.T + torch.tanh(z @ self.A.T).square() @ self.U.T

    def exact_storage_accounting(self) -> dict[str, int]:
        n_B = int(self.B.numel())
        n_U = int(self.U.numel())
        n_A = int(self.A.numel())
        total = n_B + n_U + n_A
        return {
            "d_param": self.d_param,
            "k": self.k,
            "m": self.m,
            "n_floats_B": n_B,
            "n_floats_U": n_U,
            "n_floats_A": n_A,
            "total_decoder_floats": total,
            "total_decoder_fp32_bytes": total * 4,
            "pca_only_floats": n_B,
            "pca_only_fp32_bytes": n_B * 4,
            "trainable_adaptation_coords": self.k,
            "trainable_adaptation_fp32_bytes": self.k * 4,
        }


class LearnedLinearDeltaDecoder(nn.Module):
    """Storage-matched linear factorization D_lin(z) = (B + U A) z (same 55,424 floats; tangent B + UA != B)."""

    def __init__(self, B: torch.Tensor, U: torch.Tensor, init_A: torch.Tensor | None = None) -> None:
        super().__init__()
        self.d_param, self.k = int(B.shape[0]), int(B.shape[1])
        self.m = int(U.shape[1])
        self.register_buffer("B", B.detach().float().contiguous())
        self.register_buffer("U", U.detach().float().contiguous())
        a_t = init_A.detach().float().clone() if init_A is not None else torch.zeros(self.m, self.k, dtype=torch.float32)
        self.A = nn.Parameter(a_t)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        eff = self.B + self.U @ self.A
        if z.ndim == 1:
            return eff @ z
        return z @ eff.T

    def exact_storage_accounting(self) -> dict[str, int]:
        total = int(self.B.numel() + self.U.numel() + self.A.numel())
        return {
            "d_param": self.d_param,
            "k": self.k,
            "m": self.m,
            "total_decoder_floats": total,
            "total_decoder_fp32_bytes": total * 4,
            "trainable_adaptation_coords": self.k,
            "trainable_adaptation_fp32_bytes": self.k * 4,
            "initial_tangent_equals_B": bool(self.A.detach().abs().max().item() == 0.0),
        }


def compute_bpd_donor_weights(
    recovery_rates: np.ndarray,
    corruption_rates: np.ndarray,
    cap: float = 3.0,
    eps: float = 1e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Registered bounded BPD donor weighting rule from PROTOCOL.md Stage 2.

    q_i = max(0, recovery_rate_i - corruption_rate_i).
    If max(q) == 0 -> fall back to uniform weights and explicitly flag `bpd_signal_present = False`.
    Otherwise: raw_i = min(cap, 1.0 + q_i / (mean(q) + eps)), then mean-normalize to mean(w) == 1.0.
    """
    rec = np.asarray(recovery_rates, dtype=np.float64)
    cor = np.asarray(corruption_rates, dtype=np.float64)
    q = np.maximum(0.0, rec - cor)
    n = len(q)
    if n == 0:
        raise ValueError("Empty donor weight array")
    if float(np.max(q)) <= 1e-12:
        w = np.ones(n, dtype=np.float64)
        return w, {
            "bpd_signal_present": False,
            "fallback_uniform": True,
            "n_positive_q": 0,
            "mean_q": 0.0,
            "max_q": 0.0,
            "weight_min": 1.0,
            "weight_max": 1.0,
            "weight_std": 0.0,
        }
    mean_q = float(np.mean(q))
    raw = np.minimum(cap, 1.0 + q / (mean_q + eps))
    w = raw / float(np.mean(raw))
    return w, {
        "bpd_signal_present": True,
        "fallback_uniform": False,
        "n_positive_q": int(np.sum(q > 0)),
        "mean_q": round(mean_q, 6),
        "max_q": round(float(np.max(q)), 6),
        "weight_min": round(float(np.min(w)), 6),
        "weight_max": round(float(np.max(w)), 6),
        "weight_std": round(float(np.std(w)), 6),
    }


def compute_gradient_donor_weights(grad_scores: np.ndarray, cap: float = 3.0, eps: float = 1e-6) -> np.ndarray:
    """Bounded gradient-magnitude donor weighting matching the exact normalization/cap of BPD weights."""
    g = np.maximum(0.0, np.asarray(grad_scores, dtype=np.float64))
    if float(np.max(g)) <= 1e-12:
        return np.ones(len(g), dtype=np.float64)
    raw = np.minimum(cap, 1.0 + g / (float(np.mean(g)) + eps))
    return raw / float(np.mean(raw))


def fit_orthonormal_pca_and_residual(
    donor_matrix: torch.Tensor,  # (N_donors, d_param)
    k: int = 16,
    m: int = 8,
    donor_weights: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Fit uncentered zero-anchored SVD basis B (d, k) and strictly orthogonal residual U (d, m).

    Uncentered SVD preserves the zero anchor (`delta = 0 <-> z = 0`) cleanly!
    Columns of U are oriented so weighted donor projections have non-negative mean, matching
    the non-negative range of `tanh(A z)^2`.
    Fails closed if donor bank rank < k + m.
    """
    X = donor_matrix.detach().float().cpu()
    if X.ndim != 2:
        raise ValueError(f"Expected 2D donor_matrix, got {X.shape}")
    n_rows, d_param = X.shape
    if n_rows < k + m:
        raise ValueError(f"Insufficient donor rows {n_rows} for k={k} + m={m}")

    # Compute rank & effective rank (Shannon entropy of normalized singular value spectrum)
    _, s_all, vh_all = torch.linalg.svd(X, full_matrices=False)
    s_np = s_all.numpy().astype(np.float64)
    s_pos = s_np[s_np > 1e-7 * max(float(s_np[0]), 1e-12)]
    num_rank = int(len(s_pos))
    if num_rank < k:
        raise ValueError(f"Donor bank rank deficient: numerical rank {num_rank} < k={k}")
    p = (s_pos**2) / max(float(np.sum(s_pos**2)), 1e-24)
    eff_rank = float(math.exp(-np.sum(p * np.log(np.maximum(p, 1e-30)))))

    B = vh_all[:k].T.contiguous()  # (d_param, k), orthonormal
    # Residual strictly in orthogonal complement of B: R = X - (X B) B^T
    R = X - (X @ B) @ B.T
    _, s_res, vh_res = torch.linalg.svd(R, full_matrices=False)
    # Re-orthogonalize U against B via modified Gram-Schmidt + QR for FP32 precision
    m_avail = min(m, vh_res.shape[0])
    if m_avail < m:
        raise ValueError(f"Residual subspace rank {m_avail} < m={m}")
    U_raw = vh_res[:m].T.contiguous()
    U_orth = U_raw - B @ (B.T @ U_raw)
    U, _ = torch.linalg.qr(U_orth, mode="reduced")
    if U.shape[1] < m:
        raise ValueError(f"Orthogonal residual QR collapsed: {U.shape[1]} < {m}")

    # Orient each residual column u_j toward the positive weighted donor mean (so tanh(Az)^2 >= 0 aligns!)
    w_vec = (
        torch.ones(n_rows, dtype=torch.float32)
        if donor_weights is None
        else torch.tensor(donor_weights, dtype=torch.float32)
    )
    proj_u = X @ U  # (N, m)
    weighted_mean = (w_vec[:, None] * proj_u).sum(dim=0)
    signs = torch.where(weighted_mean >= 0, torch.ones_like(weighted_mean), -torch.ones_like(weighted_mean))
    U = (U * signs[None, :]).contiguous()

    # Audit orthonormality & orthogonality
    bt_b_err = float((B.T @ B - torch.eye(k)).abs().max().item())
    ut_u_err = float((U.T @ U - torch.eye(m)).abs().max().item())
    bt_u_err = float((B.T @ U).abs().max().item())
    var_total = float((s_np**2).sum())
    var_B = float((s_np[:k] ** 2).sum()) / max(var_total, 1e-24)
    var_U = float((s_res[:m].numpy().astype(np.float64) ** 2).sum()) / max(var_total, 1e-24)

    return B, U, {
        "n_donors": int(n_rows),
        "d_param": int(d_param),
        "k": int(k),
        "m": int(m),
        "numerical_rank": num_rank,
        "effective_rank": round(eff_rank, 4),
        "explained_energy_B": round(var_B, 6),
        "explained_energy_U": round(var_U, 6),
        "bt_b_max_err": round(bt_b_err, 8),
        "ut_u_max_err": round(ut_u_err, 8),
        "bt_u_max_err": round(bt_u_err, 8),
    }


def matched_ray_fp32(
    decode_fn: Callable[[torch.Tensor], torch.Tensor],
    w0_tensor: torch.Tensor,
    direction: torch.Tensor,
    target_rel_to_tensor: float = 0.01,
    abs_rel_err_max: float = 1e-5,
    rel_to_target_max: float = 1e-3,
    max_bracket: int = 28,
    max_bisect: int = 44,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Find on-manifold `z = t * d` whose ACTUAL FP32 post-addition weight difference matches target dose.

    Audits `||(w0 + fp32(decode_fn(z)).reshape_as(w0)) - w0||_F` directly (not nominal delta norm).
    Fails closed (raises ValueError) on zero, nonfinite, unbracketable, or tolerance-violating directions.
    """
    if target_rel_to_tensor <= 0.0 or not math.isfinite(target_rel_to_tensor):
        raise ValueError(f"Invalid target_rel_to_tensor={target_rel_to_tensor}")
    if not torch.isfinite(direction).all():
        raise ValueError("Nonfinite latent direction for matched ray")
    d_norm = float(direction.detach().float().norm().item())
    if d_norm <= 1e-12:
        raise ValueError("Zero latent direction for matched ray")

    w0_fp32 = w0_tensor.detach().float()
    w0_norm = float(w0_fp32.norm().item())
    if w0_norm <= 1e-12 or not math.isfinite(w0_norm):
        raise ValueError("Base target tensor has zero or nonfinite norm")
    target_abs = target_rel_to_tensor * w0_norm

    d_unit = (direction.detach().float() / d_norm)
    z_zero = torch.zeros_like(d_unit)
    with torch.no_grad():
        anchor_delta = decode_fn(z_zero).float().reshape_as(w0_fp32)
        if not torch.equal(w0_fp32 + anchor_delta, w0_fp32):
            raise ValueError("Non-zero anchor detected in matched_ray_fp32")

    def actual_fp32_diff_norm(t: float) -> float:
        with torch.no_grad():
            delta = decode_fn(t * d_unit).float().reshape_as(w0_fp32)
            if not torch.isfinite(delta).all():
                raise ValueError("Nonfinite decoded delta on ray")
            w_new = w0_fp32 + delta
            actual_diff = w_new - w0_fp32
            n = float(actual_diff.norm().item())
            if not math.isfinite(n):
                raise ValueError("Nonfinite actual weight difference norm")
            return n

    lo = 0.0
    hi = target_abs  # exact starting guess when ||B d|| == 1!
    d_hi = actual_fp32_diff_norm(hi)
    if d_hi < target_abs:
        for _ in range(max_bracket):
            lo = hi
            hi *= 2.0
            d_hi = actual_fp32_diff_norm(hi)
            if d_hi >= target_abs:
                break
        else:
            raise ValueError(
                f"Dose not bracketed on ray: max realized rel={d_hi / w0_norm:.6e} < target={target_rel_to_tensor:.6e}"
            )
    else:
        # Shrink hi tightly if already above target
        pass

    best_t = hi
    best_abs = d_hi
    for _ in range(max_bisect):
        mid = 0.5 * (lo + hi)
        d_mid = actual_fp32_diff_norm(mid)
        if abs(d_mid - target_abs) < abs(best_abs - target_abs):
            best_t, best_abs = mid, d_mid
        realized_rel_mid = d_mid / w0_norm
        if abs(realized_rel_mid - target_rel_to_tensor) <= min(abs_rel_err_max * 0.25, 1e-6):
            best_t, best_abs = mid, d_mid
            break
        if d_mid < target_abs:
            lo = mid
        else:
            hi = mid

    z_final = best_t * d_unit
    with torch.no_grad():
        delta_final = decode_fn(z_final).float().reshape_as(w0_fp32)
        w_final = w0_fp32 + delta_final
        actual_abs = float((w_final - w0_fp32).norm().item())
        nominal_abs = float(delta_final.norm().item())

    realized_rel = actual_abs / w0_norm
    abs_rel_err = abs(realized_rel - target_rel_to_tensor)
    rel_to_target_err = abs(actual_abs - target_abs) / target_abs
    if abs_rel_err > abs_rel_err_max or rel_to_target_err > rel_to_target_max:
        raise ValueError(
            f"FP32 dose audit failed: realized_rel={realized_rel:.8f} vs target={target_rel_to_tensor:.8f} "
            f"(abs_err={abs_rel_err:.2e}, rel_to_target={rel_to_target_err:.2e})"
        )

    return z_final, w_final, {
        "target_rel_to_tensor": target_rel_to_tensor,
        "realized_rel_to_tensor": round(realized_rel, 8),
        "actual_fp32_abs_diff": round(actual_abs, 8),
        "nominal_delta_abs": round(nominal_abs, 8),
        "w0_tensor_norm": round(w0_norm, 6),
        "abs_rel_err": abs_rel_err,
        "rel_to_target_err": rel_to_target_err,
        "ray_scalar_t": best_t,
    }


def fit_single_base_decoder(
    model: nn.Module,
    target_key: str,
    B: torch.Tensor,
    U: torch.Tensor,
    donor_deltas: torch.Tensor,         # (N_donors, d_param)
    donor_weights: np.ndarray,          # (N_donors,) mean == 1.0
    donor_episodes: list[dict[str, torch.Tensor]],
    donor_episode_ids: list[int],
    device: torch.device,
    mode: str = "nonlinear",            # "nonlinear" or "learned_linear"
    n_fit_steps: int = 80,
    lr: float = 0.03,
    func_weight: float = 0.25,
    steps: int = 4,
    seed: int = 1337,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train ONLY `A` (with B, U, W0 strictly frozen!) on donor_fit delta MSE + donor_fit functional CE.

    All competing arms (`uniform`, `gradient`, `bpd`, `shuffled_bpd`, `learned_linear`) call this
    exact same function with identical `n_fit_steps`, `lr`, `func_weight`, and donor bank!
    """
    B_dev = B.to(device)
    U_dev = U.to(device)
    X_dev = donor_deltas.to(device)  # (N, d)
    w_dev = torch.tensor(donor_weights, dtype=torch.float32, device=device)
    w_norm = w_dev / w_dev.sum().clamp_min(1e-12)

    # Exact donor coordinates z_i = B^T delta_i and target residuals r_i = U^T delta_i (since U perp B)
    Z_don = X_dev @ B_dev  # (N, k)
    R_don = X_dev @ U_dev  # (N, m)
    z_rms = float(Z_don.pow(2).mean().sqrt().clamp_min(1e-4).item())

    gen = torch.Generator().manual_seed(seed)
    if mode == "nonlinear":
        # Scale init A inversely with z_rms so tanh(A z)^2 starts right at physical donor residual scale (~0.01-0.02)!
        init_scale = 0.15 / (z_rms * math.sqrt(B.shape[1]))
        init_A = torch.randn(U.shape[1], B.shape[1], generator=gen) * init_scale
        dec: nn.Module = SingleBaseNonlinearDecoder(B_dev, U_dev, init_A=init_A.to(device)).to(device)
    elif mode == "learned_linear":
        init_A = torch.zeros(U.shape[1], B.shape[1], dtype=torch.float32)
        dec = LearnedLinearDeltaDecoder(B_dev, U_dev, init_A=init_A.to(device)).to(device)
    else:
        raise ValueError(f"Unknown decoder mode: {mode}")

    # Pre-move donor episode batches to device (tiny: 32 * 32 * 16 ints = 130 KB!)
    ep_dev = [
        {k: v.to(device) for k, v in ep.items()}
        for ep in donor_episodes
    ]
    w0_t = model.state_dict()[target_key].detach().to(device).float()
    n_don = X_dev.shape[0]
    rng_np = np.random.default_rng(seed + 19)

    opt = torch.optim.Adam([dec.A], lr=lr)
    loss_hist = []
    mse_hist = []
    func_hist = []

    for st in range(n_fit_steps):
        opt.zero_grad(set_to_none=True)
        # 1. Weighted orthogonal-residual delta prediction loss (normalized by residual variance!)
        if mode == "nonlinear":
            r_hat = torch.tanh(Z_don @ dec.A.T).square()  # (N, m)
        else:
            r_hat = Z_don @ dec.A.T
        res_scale = R_don.pow(2).mean().clamp_min(1e-8)
        mse_loss = ((r_hat - R_don).pow(2).mean(dim=-1) * w_norm).sum() / res_scale

        # 2. Weighted donor-fit functional loss on 2 sampled donor indices (using ONLY donor_fit episodes!)
        # Sample proportionally to donor_weights so BPD-weighted arms emphasize high-utility causal donors!
        probs = (donor_weights / float(np.sum(donor_weights))).astype(np.float64)
        pick = rng_np.choice(n_don, size=2, replace=True, p=probs)
        f_loss = torch.zeros((), device=device)
        for idx in pick:
            z_i = Z_don[int(idx)]
            delta_i = dec(z_i).reshape_as(w0_t)
            ep = ep_dev[donor_episode_ids[int(idx)]]
            ov = {target_key: w0_t + delta_i}
            lg_r = forward_with_override(model, ov, ep["x_rep"], steps=steps)
            lg_c = forward_with_override(model, ov, ep["x_cln"], steps=steps)
            ce_r = F.cross_entropy(lg_r.reshape(-1, lg_r.shape[-1]), ep["y_rep"].reshape(-1))
            ce_c = F.cross_entropy(lg_c.reshape(-1, lg_c.shape[-1]), ep["y_cln"].reshape(-1))
            f_loss = f_loss + 0.5 * (ce_r + ce_c)

        total_loss = mse_loss + func_weight * f_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_([dec.A], 5.0)
        opt.step()

        if st in (0, n_fit_steps - 1):
            loss_hist.append(round(float(total_loss.item()), 6))
            mse_hist.append(round(float(mse_loss.item()), 6))
            func_hist.append(round(float(f_loss.item()), 6))

    dec.eval()
    dec.A.requires_grad_(False)
    # Audit nonlinear residual fraction at typical donor norm
    with torch.no_grad():
        lin_part = Z_don @ dec.B.T
        full_part = dec(Z_don)
        nonlin_part = full_part - lin_part
        nonlin_ratio = float(nonlin_part.norm().item() / lin_part.norm().clamp_min(1e-12).item())
        A_norm = float(dec.A.detach().norm().item())

    return dec, {
        "mode": mode,
        "n_fit_steps": n_fit_steps,
        "lr": lr,
        "func_weight": func_weight,
        "loss_start_end": loss_hist,
        "mse_norm_start_end": mse_hist,
        "func_ce_start_end": func_hist,
        "A_frob_norm": round(A_norm, 6),
        "nonlin_to_linear_donor_ratio": round(nonlin_ratio, 6),
        "storage": dec.exact_storage_accounting(),
    }


def verify_local_decoder_engineering(
    model: nn.Module,
    decoder: SingleBaseNonlinearDecoder,
    target_key: str,
    x_sample: torch.Tensor,
    y_sample: torch.Tensor,
    steps: int = 4,
    target_rel_dose: float = 0.01,
) -> dict[str, Any]:
    """Full Stage 0 / Phase C native engineering verification (CPU FP32 + CUDA FP32 parity)."""
    model_cpu = model.eval().cpu()
    dec_cpu = SingleBaseNonlinearDecoder(decoder.B.cpu(), decoder.U.cpu(), init_A=decoder.A.detach().cpu()).eval()
    dec_cpu.A.requires_grad_(False)
    x_cpu = x_sample[:8].cpu()
    y_cpu = y_sample[:8].cpu()

    w0_cpu = model_cpu.state_dict()[target_key].detach().float().clone()
    z0 = torch.zeros(dec_cpu.k, dtype=torch.float32, requires_grad=True)

    # 1. Exact zero anchor & bit-identical outside-tensor check
    d0 = dec_cpu(z0).reshape_as(w0_cpu)
    anchor_exact = bool(torch.equal(w0_cpu + d0.detach(), w0_cpu))

    # 2. Exact tangent parity at z=0: J_D(0) == B
    j0 = torch.autograd.functional.jacobian(lambda q: dec_cpu(q), torch.zeros(dec_cpu.k, dtype=torch.float32))
    tangent_max_abs = float((j0 - dec_cpu.B).abs().max().item())
    tangent_exact = tangent_max_abs == 0.0

    # 3. Full-head and every-loop zero-edit parity
    with torch.no_grad():
        lg_orig, st_orig, _ = model_cpu(x_cpu, steps=steps, return_trajectory=True)
        lg_anc, st_anc, _ = forward_with_override(
            model_cpu, {target_key: w0_cpu + d0.detach()}, x_cpu, steps=steps, return_trajectory=True
        )
    full_head_parity_max_abs = float((lg_orig - lg_anc).abs().max().item())
    loop_parity_max_abs = max(float((a - b).abs().max().item()) for a, b in zip(st_orig, st_anc))

    # 4. Two-step central finite differences at nonzero z through FULL recurrent network loss!
    gen = torch.Generator().manual_seed(303099)
    z_test = torch.randn(dec_cpu.k, generator=gen, dtype=torch.float32) * 0.02
    u_dir = torch.randn(dec_cpu.k, generator=gen, dtype=torch.float32)
    u_dir = u_dir / u_dir.norm()

    def loss_at(z_in: torch.Tensor) -> torch.Tensor:
        ov = {target_key: w0_cpu + dec_cpu(z_in).reshape_as(w0_cpu)}
        lg = forward_with_override(model_cpu, ov, x_cpu, steps=steps)
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y_cpu.reshape(-1))

    z_req = z_test.detach().clone().requires_grad_(True)
    l_val = loss_at(z_req)
    (g_analytic,) = torch.autograd.grad(l_val, z_req)
    dd_analytic = float(torch.dot(g_analytic.detach(), u_dir).item())

    eps1, eps2 = 2e-3, 1e-3
    with torch.no_grad():
        fd1 = float((loss_at(z_test + eps1 * u_dir) - loss_at(z_test - eps1 * u_dir)).item()) / (2.0 * eps1)
        fd2 = float((loss_at(z_test + eps2 * u_dir) - loss_at(z_test - eps2 * u_dir)).item()) / (2.0 * eps2)
    denom = max(abs(dd_analytic), 1e-6)
    fd_rel_err_1 = abs(fd1 - dd_analytic) / denom
    fd_rel_err_2 = abs(fd2 - dd_analytic) / denom

    # 5. Matched-ray FP32 dose delivery + outside-tensor bit-identity + fail-closed invalid direction rejection
    z_m, w_m, dose_meta = matched_ray_fp32(
        lambda q: dec_cpu(q), w0_cpu, u_dir, target_rel_to_tensor=target_rel_dose
    )
    patched_sd = {k: v.clone() for k, v in model_cpu.state_dict().items()}
    patched_sd[target_key] = w_m
    outside_identical = all(
        torch.equal(patched_sd[k], model_cpu.state_dict()[k])
        for k in model_cpu.state_dict().keys()
        if k != target_key
    )

    invalid_rejected = True
    for bad in (torch.zeros(dec_cpu.k), torch.full((dec_cpu.k,), float("nan"))):
        try:
            matched_ray_fp32(lambda q: dec_cpu(q), w0_cpu, bad, target_rel_to_tensor=target_rel_dose)
            invalid_rejected = False
        except ValueError:
            pass

    # 6. CPU FP32 vs CUDA FP32 parity (when CUDA is available!)
    cuda_parity: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        m_gpu = model.to(dev).eval()
        dec_gpu = SingleBaseNonlinearDecoder(decoder.B.to(dev), decoder.U.to(dev), init_A=decoder.A.detach().to(dev)).eval()
        dec_gpu.A.requires_grad_(False)
        w0_gpu = m_gpu.state_dict()[target_key].detach().float()
        zg_req = z_test.to(dev).detach().clone().requires_grad_(True)
        ov_g = {target_key: w0_gpu + dec_gpu(zg_req).reshape_as(w0_gpu)}
        lg_g = forward_with_override(m_gpu, ov_g, x_cpu.to(dev), steps=steps)
        loss_g = F.cross_entropy(lg_g.reshape(-1, lg_g.shape[-1]), y_cpu.to(dev).reshape(-1))
        (gg_analytic,) = torch.autograd.grad(loss_g, zg_req)

        with torch.no_grad():
            d_cpu_out = dec_cpu(z_test)
            d_gpu_out = dec_gpu(z_test.to(dev)).cpu()
            dec_max_abs = float((d_cpu_out - d_gpu_out).abs().max().item())
            grad_rel_l2 = float((g_analytic - gg_analytic.cpu()).norm().item() / g_analytic.norm().clamp_min(1e-12).item())
            loss_abs_diff = abs(float(l_val.item()) - float(loss_g.item()))
        cuda_parity.update(
            {
                "decoder_cpu_vs_cuda_fp32_max_abs": dec_max_abs,
                "loss_cpu_vs_cuda_fp32_abs_diff": loss_abs_diff,
                "grad_cpu_vs_cuda_fp32_rel_l2": grad_rel_l2,
                "passed": bool(dec_max_abs <= 1e-5 and loss_abs_diff <= 1e-4 and grad_rel_l2 <= 1e-3),
            }
        )

    passed = (
        anchor_exact
        and tangent_exact
        and full_head_parity_max_abs == 0.0
        and loop_parity_max_abs == 0.0
        and fd_rel_err_1 <= 0.05
        and fd_rel_err_2 <= 0.05
        and outside_identical
        and invalid_rejected
        and (cuda_parity.get("passed", True))
    )
    return {
        "passed": passed,
        "anchor_exact_bit_identical": anchor_exact,
        "tangent_at_zero_max_abs_vs_B": tangent_max_abs,
        "tangent_exact": tangent_exact,
        "full_head_parity_max_abs": full_head_parity_max_abs,
        "loop_trajectory_parity_max_abs": loop_parity_max_abs,
        "fd_analytic_directional_deriv": round(dd_analytic, 8),
        "fd_eps1_rel_err": round(fd_rel_err_1, 6),
        "fd_eps2_rel_err": round(fd_rel_err_2, 6),
        "matched_ray_dose": dose_meta,
        "outside_tensors_bit_identical": outside_identical,
        "invalid_directions_rejected": invalid_rejected,
        "cuda_fp32_parity": cuda_parity,
        "storage": dec_cpu.exact_storage_accounting(),
    }
