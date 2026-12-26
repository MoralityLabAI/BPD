#!/usr/bin/env python3
"""BAE-05-NANBEIGE WP2: Matched-Convention Geometry, Jacobian Conformal Distortion & Selector.

Measures on matched calibration conventions across Basil-1B (BAE-01), Qwen3.5-0.8B (BAE-03),
Inkling-2-Mini (BAE-04-INKY), and (once Astra's prediction is frozen) Nanbeige4.3-3B (BAE-05):
  1. Activation scale (RMS), raw & post-mean centered excess kurtosis (`kurt_rawD`, `kurt_ctrD`),
     Hoyer sparsity (`hoyer_raw`, `hoyer_ctr`), Roy-Vetterli spectral entropy effective rank,
     and cross-visit trajectory redundancy ratio.
  2. Polar-decomposition Jacobian Conformal Distortion strictly separating:
       - Pure Rotation / Orthogonal Transport `Q` (Procrustes departure `||Q - I||_F / sqrt(r)`,
         mean/max eigenangle in degrees, pass cosine)
       - Pure Isotropic Scale `s_iso = exp(mean(log sigma))`
       - Pure Anisotropy / Conformal Distortion (`D_conf = std(log sigma)`, `K_cond = s_1/s_r`,
         `K_90_10`, `C_AG = (mean(s^2) / geom_mean(s^2))`, `eRank(J)/r`) — 100% invariant to
         ANY orthogonal rotation `U J V^T` and ANY uniform positive scaling `c * J`!
  3. Exact Inter-Loop RMSNorm Jacobian conformal distortion (`NanbeigeRMSNorm` rank-1 radial
     contraction + diagonal weight anisotropy).
  4. Geometry-based observer selector (pre-registered baseline selector, kept separate from
     Astra's conformal-distortion prediction slot for prospective head-to-head testing).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"


# =============================================================================
# 1. Matched-Convention State Geometry (BAE-03 / BAE-04 Convention)
# =============================================================================

def geometry_stats_np(X: np.ndarray) -> dict[str, float]:
    """Matched calibration geometry: RMS, kurt_rawD, kurt_ctrD, Hoyer, Roy-Vetterli eRank."""
    Xf = np.asarray(X, dtype=np.float64)
    assert Xf.ndim == 2 and Xf.shape[0] >= 2 and Xf.shape[1] >= 2
    n, d = Xf.shape
    rms = float(np.sqrt(np.mean(Xf**2)))

    # Raw across-channel excess kurtosis
    xr = Xf - Xf.mean(axis=1, keepdims=True)
    m2_raw = np.mean(xr**2, axis=1).clip(1e-12)
    m4_raw = np.mean(xr**4, axis=1)
    kurt_raw = float(np.mean(m4_raw / (m2_raw**2) - 3.0))

    # Post-mean centered across-channel excess kurtosis (subtract static per-channel mean mu!)
    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    xcc = Xc - Xc.mean(axis=1, keepdims=True)
    m2_ctr = np.mean(xcc**2, axis=1).clip(1e-12)
    m4_ctr = np.mean(xcc**4, axis=1)
    kurt_ctr = float(np.mean(m4_ctr / (m2_ctr**2) - 3.0))

    # Hoyer sparsity (raw and centered)
    sqd = math.sqrt(d)
    hoyer_raw = float(np.mean((sqd - np.sum(np.abs(Xf), axis=1) / np.sqrt(np.sum(Xf**2, axis=1)).clip(1e-12)) / (sqd - 1.0)))
    hoyer_ctr = float(np.mean((sqd - np.sum(np.abs(Xc), axis=1) / np.sqrt(np.sum(Xc**2, axis=1)).clip(1e-12)) / (sqd - 1.0)))

    # Roy-Vetterli spectral entropy effective rank
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    ev = s**2
    ev_sum = float(ev.sum())
    if ev_sum <= 1e-15:
        erank = 0.0
    else:
        p = ev / ev_sum
        p = p[p > 1e-15]
        erank = float(math.exp(-np.sum(p * np.log(p))))

    return {
        "n_samples": int(n),
        "dim": int(d),
        "rms": round(rms, 5),
        "kurt_rawD": round(kurt_raw, 4),
        "kurt_ctrD": round(kurt_ctr, 4),
        "hoyer_raw": round(hoyer_raw, 4),
        "hoyer_ctr": round(hoyer_ctr, 4),
        "effective_rank": round(erank, 4),
    }


def trajectory_redundancy_np(H: np.ndarray) -> dict[str, Any]:
    """Compute cross-visit redundancy & variance decomposition for H of shape [N, V, D]."""
    Hf = np.asarray(H, dtype=np.float64)
    assert Hf.ndim == 3
    n, v, d = Hf.shape
    per_visit = [geometry_stats_np(Hf[:, vi, :]) for vi in range(v)]
    sum_erank = float(sum(st["effective_rank"] for st in per_visit))
    stacked = geometry_stats_np(Hf.reshape(n, v * d))
    red_ratio = sum_erank / max(stacked["effective_rank"], 1e-9)

    # Visit main-effect vs token x visit residual variance fraction
    mu_global = Hf.mean(axis=(0, 1), keepdims=True)
    mu_visit = Hf.mean(axis=0, keepdims=True)
    tot_var = float(np.mean((Hf - mu_global) ** 2))
    visit_var = float(np.mean((mu_visit - mu_global) ** 2))
    resid_var = float(np.mean((Hf - mu_visit) ** 2))

    # Consecutive visit cosines
    consec_cos = []
    for vi in range(v - 1):
        a = Hf[:, vi, :]
        b = Hf[:, vi + 1, :]
        num = np.sum(a * b, axis=1)
        den = (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)).clip(1e-12)
        consec_cos.append(round(float(np.mean(num / den)), 5))

    return {
        "n_samples": int(n),
        "n_visits": int(v),
        "dim_per_visit": int(d),
        "per_visit": per_visit,
        "sum_single_visit_erank": round(sum_erank, 4),
        "stacked_trajectory_erank": stacked["effective_rank"],
        "stacked_kurt_ctrD": stacked["kurt_ctrD"],
        "trajectory_redundancy_ratio": round(red_ratio, 4),
        "visit_main_effect_var_frac": round(visit_var / max(tot_var, 1e-12), 5),
        "token_x_visit_residual_var_frac": round(resid_var / max(tot_var, 1e-12), 5),
        "consecutive_visit_cosine_mean": consec_cos,
    }


# =============================================================================
# 2. Polar-Decomposition Jacobian Conformal Distortion (Rotation != Anisotropy)
# =============================================================================

def jacobian_conformal_metrics(J: np.ndarray, *, eps_floor: float = 1e-9) -> dict[str, float]:
    """Decompose linear operator J = Q S (polar decomposition) into strictly orthogonal factors:

      1. Rotation (pure orthogonal factor Q = U V^T in O(r)):
           - `rot_procrustes_dist` = ||Q - I_r||_F / sqrt(r) in [0, 2]
           - `rot_mean_angle_deg`  = mean_j |angle(eig_j(Q))| in [0, 180]
           - `rot_max_angle_deg`   = max_j  |angle(eig_j(Q))| in [0, 180]
           - `rot_det_sign`        = det(Q) in {-1, +1} (improper reflection vs proper SO(r))
      2. Isotropic Scale (scalar s_iso):
           - `isotropic_scale`     = exp(mean(log sigma))
           - `spectral_norm`       = sigma_1
      3. Conformal Distortion / Anisotropy (100% invariant to c > 0 and ANY orthogonal U, V!):
           - `conformal_log_std`   = std(log sigma) >= 0 (0.0 iff strictly conformal J = c Q!)
           - `conformal_cond_full` = sigma_1 / sigma_r >= 1 (1.0 iff strictly conformal!)
           - `conformal_cond_90_10`= sigma_{10%} / sigma_{90%} >= 1
           - `conformal_ag_ratio`  = (mean(sigma^2) / geom_mean(sigma^2)) >= 1
           - `anisotropy_erank_ratio` = eRank(J) / r in (0, 1] (1.0 iff strictly conformal!)
    """
    Jf = np.asarray(J, dtype=np.float64)
    assert Jf.ndim == 2 and Jf.shape[0] == Jf.shape[1] and Jf.shape[0] >= 2
    r = Jf.shape[0]
    U, s, Vt = np.linalg.svd(Jf, full_matrices=True)

    # Polar orthogonal factor Q = U @ Vt (closest orthogonal matrix in Frobenius norm)
    Q = U @ Vt
    procrustes_dist = float(np.linalg.norm(Q - np.eye(r), ord="fro") / math.sqrt(r))
    eigs = np.linalg.eigvals(Q)
    angles_rad = np.abs(np.angle(eigs))
    rot_mean_deg = float(np.degrees(np.mean(angles_rad)))
    rot_max_deg = float(np.degrees(np.max(angles_rad)))
    det_sign = float(np.sign(np.linalg.det(Q)))

    # Singular-value conformal distortion (strictly invariant to Q and positive scale c!)
    s_pos = np.maximum(s, eps_floor)
    log_s = np.log(s_pos)
    mean_log_s = float(np.mean(log_s))
    iso_scale = float(math.exp(mean_log_s))
    log_std = float(np.sqrt(np.mean((log_s - mean_log_s) ** 2)))
    cond_full = float(s_pos[0] / s_pos[-1])

    idx_hi = min(r - 1, int(math.floor(0.10 * (r - 1))))
    idx_lo = max(idx_hi, int(math.ceil(0.90 * (r - 1))))
    cond_90_10 = float(s_pos[idx_hi] / s_pos[idx_lo])

    # Arithmetic-to-geometric mean ratio of squared singular values: (||J||_F^2 / r) / |det J|^(2/r)
    arith_s2 = float(np.mean(s_pos**2))
    geom_s2 = float(math.exp(2.0 * mean_log_s))
    ag_ratio = float(arith_s2 / max(geom_s2, 1e-30))

    # Spectral entropy effective rank ratio
    ev = s_pos**2
    p = ev / np.sum(ev)
    erank_j = float(math.exp(-np.sum(p * np.log(p.clip(1e-15)))))
    erank_ratio = erank_j / float(r)

    return {
        "subspace_dim": int(r),
        # Rotation (pure Q)
        "rot_procrustes_dist": round(procrustes_dist, 6),
        "rot_mean_angle_deg": round(rot_mean_deg, 4),
        "rot_max_angle_deg": round(rot_max_deg, 4),
        "rot_det_sign": round(det_sign, 1),
        # Scale (pure c)
        "isotropic_scale": round(iso_scale, 6),
        "spectral_norm": round(float(s_pos[0]), 6),
        # Anisotropy / Conformal Distortion (pure S, invariant to Q and c)
        "conformal_log_std": round(log_std, 6),
        "conformal_cond_full": round(cond_full, 4),
        "conformal_cond_90_10": round(cond_90_10, 4),
        "conformal_ag_ratio": round(ag_ratio, 6),
        "anisotropy_erank_ratio": round(erank_ratio, 6),
    }


def empirical_transition_jacobian_conformal(
    X_in: np.ndarray,
    X_out: np.ndarray,
    *,
    subspace_rank: int = 16,
    ridge: float = 1e-3,
    shared_basis: bool = True,
) -> dict[str, Any]:
    """Estimate local transition Jacobian J_sub in a calibrated r-dim tangent subspace from paired states.

    IMPORTANT: When `shared_basis=True`, both X_in and X_out are projected into the SAME
    orthonormal basis `U in R^{D x r}` (top-r SVD of pooled centered `[X_in; X_out]`).
    Using a single shared coordinate frame is REQUIRED so that rotation `Q` reflects genuine
    geometric rotation in ambient state space rather than arbitrary basis sign/alignment drift!
    """
    A = np.asarray(X_in, dtype=np.float64)
    B = np.asarray(X_out, dtype=np.float64)
    assert A.shape == B.shape and A.ndim == 2
    n, d = A.shape
    Ac = A - A.mean(axis=0, keepdims=True)
    Bc = B - B.mean(axis=0, keepdims=True)

    r = min(subspace_rank, n - 2, d)
    if shared_basis:
        pooled = np.vstack([Ac, Bc])
        _, _, Vt = np.linalg.svd(pooled, full_matrices=False)
        U = Vt[:r, :].T  # [D, r]
        Za = Ac @ U      # [N, r]
        Zb = Bc @ U      # [N, r]
    else:
        _, _, Vt_a = np.linalg.svd(Ac, full_matrices=False)
        _, _, Vt_b = np.linalg.svd(Bc, full_matrices=False)
        Za = Ac @ Vt_a[:r, :].T
        Zb = Bc @ Vt_b[:r, :].T

    # Ridge-regularized linear transition operator Zb ≈ Za @ J^T  =>  J = (Zb^T Za)(Za^T Za + lam I)^{-1}
    gram = Za.T @ Za
    lam = ridge * (np.trace(gram) / float(r) + 1e-12)
    J_T = np.linalg.solve(gram + lam * np.eye(r), Za.T @ Zb)
    J = J_T.T  # maps input tangent vector delta_z_in -> delta_z_out

    # Fit quality (R^2 in the r-dim tangent subspace)
    Zb_hat = Za @ J_T
    r2_sub = float(1.0 - np.sum((Zb - Zb_hat) ** 2) / max(float(np.sum(Zb**2)), 1e-12))

    # Mean state cosine (ambient)
    cos_raw = float(
        np.mean(
            np.sum(A * B, axis=1)
            / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)).clip(1e-12)
        )
    )
    cos_ctr = float(
        np.mean(
            np.sum(Ac * Bc, axis=1)
            / (np.linalg.norm(Ac, axis=1) * np.linalg.norm(Bc, axis=1)).clip(1e-12)
        )
    )
    metrics = jacobian_conformal_metrics(J)
    metrics["estimator"] = "empirical_subspace_ridge_shared_basis" if shared_basis else "empirical_dual_basis"
    metrics["subspace_linear_r2"] = round(r2_sub, 5)
    metrics["ambient_cosine_raw_mean"] = round(cos_raw, 5)
    metrics["ambient_cosine_ctr_mean"] = round(cos_ctr, 5)
    return metrics


def rmsnorm_jacobian_conformal(
    h_vec: np.ndarray,
    weight: np.ndarray,
    *,
    eps: float = 1e-5,
    subspace_U: np.ndarray | None = None,
) -> dict[str, float]:
    """Exact analytic Jacobian of NanbeigeRMSNorm(h) = w * h / sqrt(mean(h^2) + eps).

    J_norm(h) = (1 / rms) * diag(w) * (I - (h h^T) / (D * rms^2)).
    Projecting into subspace U (or evaluating on ambient dim if D <= 256) reveals BOTH
    the rank-1 radial contraction along h and diagonal weight anisotropy max(|w|)/min(|w|).
    """
    h = np.asarray(h_vec, dtype=np.float64).reshape(-1)
    w = np.asarray(weight, dtype=np.float64).reshape(-1)
    d = h.size
    rms2 = float(np.mean(h**2) + eps)
    rms = math.sqrt(rms2)
    inv_rms = 1.0 / rms

    if subspace_U is not None:
        U = np.asarray(subspace_U, dtype=np.float64)  # [D, r]
        # Exact J_sub = U^T J_norm U = (1/rms) * (U^T diag(w) U - (U^T (w * h)) (U^T h)^T / (D * rms^2))
        Uh = U.T @ h
        Uwh = U.T @ (w * h)
        J_sub = inv_rms * ((U.T * w[None, :]) @ U - np.outer(Uwh, Uh) / (float(d) * rms2))
    else:
        J_sub = inv_rms * (np.diag(w) - np.outer(w * h, h) / (float(d) * rms2))

    res = jacobian_conformal_metrics(J_sub)
    w_abs = np.abs(w).clip(1e-12)
    res["rmsnorm_weight_max_over_min"] = round(float(np.max(w_abs) / np.min(w_abs)), 4)
    res["rmsnorm_input_rms"] = round(rms, 5)
    return res


# =============================================================================
# 2B. Astra BAE-CONFORMAL-01 Exact Metrics (e6d14ff7424ce52bf536dfdc4594f32d00cc1c4f)
# =============================================================================

def astra_polar_metric(
    J: np.ndarray,
    M: np.ndarray | None = None,
    N: np.ndarray | None = None,
    *,
    rtol: float = 1e-6,
    atol: float = 0.0,
) -> dict[str, Any]:
    """Astra THEORY.md §2 exact whitened polar decomposition J = s Q H with independent metrics M, N.

    Separates:
      - `rank` k and `rank_loss` (p - k) reported strictly separately (no silent collapse!)
      - `astra_scale` s = sqrt(sigma_1 * sigma_k)
      - `astra_conformal_defect_delta` = 0.5 * log(sigma_1 / sigma_k) >= 0 (0 iff strictly conformal!)
      - Pure rotation/partial-isometry angle from Q = Z^{-1} U V^T W (kept distinct from anisotropy!)
    """
    Jf = np.asarray(J, dtype=np.float64)
    assert Jf.ndim == 2 and np.isfinite(Jf).all()
    q_dim, p_dim = Jf.shape
    M_mat = np.eye(p_dim, dtype=np.float64) if M is None else np.asarray(M, dtype=np.float64)
    N_mat = np.eye(q_dim, dtype=np.float64) if N is None else np.asarray(N, dtype=np.float64)
    W = np.linalg.cholesky(M_mat).T
    Z = np.linalg.cholesky(N_mat).T
    A = np.linalg.solve(W.T, (Z @ Jf).T).T
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    cut = max(float(atol), float(rtol) * float(s[0]) if len(s) else 0.0)
    keep = s > cut
    U_k, s_k, Vt_k = U[:, keep], s[keep], Vt[keep]
    rank = int(len(s_k))
    lost = int(p_dim - rank)
    frac_loss = float(lost) / float(max(p_dim, 1))

    if rank >= 2:
        hi, lo = float(np.log(s_k[0])), float(np.log(s_k[-1]))
        scale = float(math.exp(0.5 * (hi + lo)))
        delta = float(0.5 * (hi - lo))
        log_std = float(np.std(np.log(s_k)))
    elif rank == 1:
        scale = float(s_k[0])
        delta = 0.0
        log_std = 0.0
    else:
        scale = None
        delta = None
        log_std = None

    # Rotation angle of square partial isometry Q_white = U_k @ Vt_k when square & full rank
    rot_mean_deg = None
    if p_dim == q_dim and rank == p_dim:
        Q_w = U_k @ Vt_k
        eigs = np.linalg.eigvals(Q_w)
        rot_mean_deg = round(float(np.degrees(np.mean(np.abs(np.angle(eigs))))), 4)

    return {
        "input_dim": p_dim,
        "output_dim": q_dim,
        "rank": rank,
        "rank_loss": lost,
        "fractional_rank_loss": round(frac_loss, 6),
        "cutoff": cut,
        "astra_scale_s": round(scale, 6) if scale is not None else None,
        "astra_conformal_defect_delta": round(delta, 6) if delta is not None else None,
        "conformal_log_std": round(log_std, 6) if log_std is not None else None,
        "whitened_rot_mean_angle_deg": rot_mean_deg,
        "sigma_max": round(float(s_k[0]), 6) if rank else 0.0,
        "sigma_min_kept": round(float(s_k[-1]), 6) if rank else 0.0,
    }


def astra_describe_trajectory(H: np.ndarray, budget: int) -> dict[str, Any]:
    """Astra BAE-CONFORMAL-01 geometry.py:describe() — bounded reuse U, concentration C, radius CV V, kurtosis K."""
    x = np.asarray(H, dtype=np.float64)
    assert x.ndim == 3 and budget in (256, 512)
    n, r, d = x.shape
    mu = x.mean(axis=0)
    e = x - mu
    norm = np.linalg.norm(e, axis=2).clip(1e-12)
    energy = (norm**2).sum(axis=0).clip(1e-12)
    bal = e / np.sqrt(energy)[None, :, None]

    def _erank(mat: np.ndarray) -> float:
        ev = np.linalg.svd(mat - mat.mean(axis=0), compute_uv=False) ** 2
        s_tot = float(ev.sum())
        if s_tot <= 1e-15:
            return 0.0
        p = ev[ev > 1e-15] / s_tot
        return float(math.exp(-np.sum(p * np.log(p))))

    def _kappa(mat: np.ndarray) -> float:
        y = mat - mat.mean(axis=-1, keepdims=True)
        v = (y**2).mean(axis=-1)
        valid = v > 1e-15
        if not valid.any():
            return 0.0
        return float(np.mean((y[valid] ** 4).mean(axis=-1) / (v[valid] ** 2) - 3.0))

    ranks = np.array([_erank(e[:, i, :]) for i in range(r)], dtype=np.float64)
    stack = _erank(e.reshape(n, -1))
    balanced = _erank(bal.reshape(n, -1))
    reuse = float(np.clip(1.0 + (np.mean(np.log(ranks.clip(1e-12))) - math.log(max(balanced, 1e-12))) / math.log(r), 0.0, 1.0))

    # Top-k native coordinate concentration C at exact sparse slot allocation floor(B/4R)
    ks = [budget // 4 // r + int(i < (budget // 4) % r) for i in range(r)]
    captured = [
        np.sort(e[:, i, :] ** 2, axis=-1)[:, -k:].sum(axis=-1) / (norm[:, i] ** 2)
        for i, k in enumerate(ks)
    ]
    raw_k = [_kappa(x[:, i, :]) for i in range(r)]
    ctr_k = [_kappa(e[:, i, :]) for i in range(r)]
    static_frac = float(n * np.sum((mu - mu.mean(axis=0)) ** 2) / max(float(np.sum((x - x.mean(axis=(0, 1))) ** 2)), 1e-12))

    return {
        "n": int(n),
        "visits": int(r),
        "width": int(d),
        "budget": int(budget),
        "raw_kurt_per_visit": [round(v, 4) for v in raw_k],
        "ctr_kurt_per_visit": [round(v, 4) for v in ctr_k],
        "static_visit_mean_fraction": round(static_frac, 5),
        "ranks": [round(float(v), 4) for v in ranks],
        "stack_erank": round(stack, 4),
        "balanced_stack_erank": round(balanced, 4),
        "legacy_ratio": round(float(ranks.sum() / max(stack, 1e-12)), 4),
        "reuse_U": round(reuse, 5),
        "radius_cv_V": round(float(np.median(norm.std(axis=0) / norm.mean(axis=0))), 5),
        "concentration_C": round(float(np.median(captured)), 5),
        "kurt_K": round(float(np.median(ctr_k)), 4),
    }


def astra_ordinal_predict(
    g: dict[str, Any],
    budget: int,
    defect: float | None,
    loss: float | None,
    *,
    stable: bool = True,
) -> list[str]:
    """Exact frozen Astra BAE-CONFORMAL-01 v1 ordinal policy (`e6d14ff7:geometry.py:predict`)."""
    assert budget in (256, 512)
    vals = [g.get("reuse_U"), g.get("radius_cv_V"), g.get("concentration_C"), g.get("kurt_K"), defect, loss]
    if (not stable) or any(v is None or (not np.isfinite(v)) for v in vals):
        return ["UNKNOWN"]
    u, cv, c, k, delta, lost = [float(v) for v in vals]
    if lost > 0.0 or int(g.get("n", 0)) < 32:
        return ["UNKNOWN"]
    heavy = (k >= 8.0) and (c >= 0.55)
    coupled = u >= 0.55
    angular = (delta <= 0.20) and (cv >= 0.25) and coupled
    if heavy and ((not coupled) or c >= 0.85):
        return ["SAE", "SCT", "Dense", "PCA", "C", "Bi"]
    if heavy or (coupled and c >= 0.50 and delta > 0.20):
        return ["SCT", "Dense", "SAE", "PCA", "C", "Bi"]
    if angular:
        return ["C", "Dense", "PCA", "SCT", "Bi", "SAE"]
    if coupled and (delta > 0.20 or budget == 256):
        return ["Dense", "PCA", "SCT", "C", "Bi", "SAE"]
    return ["PCA", "Dense", "SCT", "Bi", "C", "SAE"]


def astra_defect_ablation_predict(g: dict[str, Any], budget: int) -> list[str]:
    """Astra PREDICTIONS.md §5 defect ablation: suppress conformal derivative by fixing delta=0.21, loss=0."""
    return astra_ordinal_predict(g, budget, defect=0.21, loss=0.0, stable=True)


# =============================================================================
# 3. Geometry-Based Observer Selector (Pre-Registered Baseline Rule)
# =============================================================================

def predict_observer_regime(
    *,
    kurt_ctrD: float,
    trajectory_redundancy: float,
    conformal_log_std: float | None = None,
    rot_mean_angle_deg: float | None = None,
) -> dict[str, Any]:
    """Deterministic geometry-based observer selector calibrated on Basil, Qwen, and Inky.

    Separately predicts:
      1. `fixed_byte_recon_regime`:
           - `SPARSE_PER_VISIT_SAE` if `kurt_ctrD >= 15.0` (heavy-tailed dynamic outliers, e.g. Basil)
           - `DENSE_COUPLED_TRAJECTORY_BAE_OR_PCA` if `kurt_ctrD < 15.0` and `trajectory_redundancy >= 1.8`
             (smooth dynamic residuals + cross-visit redundancy, e.g. Qwen & Inky)
           - `UNCOUPLED_DENSE_PCA` otherwise.
      2. `causal_counterfactual_regime`:
           - `WEIGHT_TIED_LOOPED_BIBAE` if `trajectory_redundancy >= 1.8` and
             (non-trivial pass rotation `rot_mean_angle_deg >= 15` OR conformal anisotropy `conformal_log_std >= 0.30`
              OR deep recurrent pass structure)
           - `FLAT_POSITRON_OR_LOOPED_BIBAE` if smooth & near-conformal (`conformal_log_std < 0.30`).
    """
    if kurt_ctrD >= 15.0:
        recon_pred = "SPARSE_PER_VISIT_SAE"
    elif trajectory_redundancy >= 1.8:
        recon_pred = "DENSE_COUPLED_TRAJECTORY_BAE_OR_PCA"
    else:
        recon_pred = "UNCOUPLED_DENSE_PCA"

    high_warp = (
        (conformal_log_std is not None and conformal_log_std >= 0.30)
        or (rot_mean_angle_deg is not None and rot_mean_angle_deg >= 15.0)
    )
    if trajectory_redundancy >= 1.8 and (high_warp or conformal_log_std is None):
        causal_pred = "WEIGHT_TIED_LOOPED_BIBAE"
    elif trajectory_redundancy >= 1.8:
        causal_pred = "FLAT_POSITRON_OR_LOOPED_BIBAE"
    else:
        causal_pred = "SUPERVISED_SAE_VJP_HEAD"

    return {
        "inputs": {
            "kurt_ctrD": kurt_ctrD,
            "trajectory_redundancy": trajectory_redundancy,
            "conformal_log_std": conformal_log_std,
            "rot_mean_angle_deg": rot_mean_angle_deg,
        },
        "predicted_fixed_byte_recon_winner": recon_pred,
        "predicted_causal_counterfactual_winner": causal_pred,
        "rotation_kept_distinct_from_anisotropy": True,
    }


# =============================================================================
# 4. Matched Cross-Architecture Calibration Table (Basil, Qwen, Inky -> Nanbeige)
# =============================================================================

def compute_inky_empirical_geometry_and_conformal(inky_pt_path: Path) -> dict[str, Any]:
    """Compute matched WP2 geometry + empirical polar-decomposition conformal distortion on Inkling-2-Mini."""
    import torch

    z = torch.load(inky_pt_path, map_location="cpu", weights_only=False)
    tr = z["train"]
    B1 = tr["B1"].float().numpy()  # [144, 3, 2304]
    B2 = tr["B2"].float().numpy()  # [144, 3, 2304]
    G1 = tr["G1"].float().numpy()  # [144, 3, 2304]
    G2 = tr["G2"].float().numpy()  # [144, 3, 2304]
    H_full = np.concatenate([B1, B2], axis=-1)  # [144, 3, 4608]

    geom_b1 = trajectory_redundancy_np(B1)
    geom_b2 = trajectory_redundancy_np(B2)
    geom_full = trajectory_redundancy_np(H_full)

    # Empirical transition Jacobian polar decomposition across Inkling's 3 passes (r=16 shared tangent basis)
    trans = {
        "B1_pass0_to_pass1": empirical_transition_jacobian_conformal(B1[:, 0, :], B1[:, 1, :], subspace_rank=16),
        "B1_pass1_to_pass2": empirical_transition_jacobian_conformal(B1[:, 1, :], B1[:, 2, :], subspace_rank=16),
        "B2_pass0_to_pass1": empirical_transition_jacobian_conformal(B2[:, 0, :], B2[:, 1, :], subspace_rank=16),
        "B2_pass1_to_pass2": empirical_transition_jacobian_conformal(B2[:, 1, :], B2[:, 2, :], subspace_rank=16),
        "full_B1B2_pass0_to_pass1": empirical_transition_jacobian_conformal(H_full[:, 0, :], H_full[:, 1, :], subspace_rank=16),
        "full_B1B2_pass1_to_pass2": empirical_transition_jacobian_conformal(H_full[:, 1, :], H_full[:, 2, :], subspace_rank=16),
    }

    # Adjoint manifold stats
    adj_rms = {
        "B1_passes": [round(float(np.sqrt(np.mean(G1[:, p, :] ** 2))), 6) for p in range(3)],
        "B2_passes": [round(float(np.sqrt(np.mean(G2[:, p, :] ** 2))), 6) for p in range(3)],
    }

    # Selector back-test on Inkling (median kurt_ctrD across B1/B2 passes = 3.06; stacked=5.74)
    med_kurt = float(np.median([v["kurt_ctrD"] for v in geom_b1["per_visit"] + geom_b2["per_visit"]]))
    mean_conf = float(np.mean([trans["full_B1B2_pass0_to_pass1"]["conformal_log_std"], trans["full_B1B2_pass1_to_pass2"]["conformal_log_std"]]))
    mean_rot = float(np.mean([trans["full_B1B2_pass0_to_pass1"]["rot_mean_angle_deg"], trans["full_B1B2_pass1_to_pass2"]["rot_mean_angle_deg"]]))
    sel = predict_observer_regime(
        kurt_ctrD=round(med_kurt, 4),
        trajectory_redundancy=geom_full["trajectory_redundancy_ratio"],
        conformal_log_std=round(mean_conf, 5),
        rot_mean_angle_deg=round(mean_rot, 4),
    )

    # Also compute Astra BAE-CONFORMAL-01 exact bounded reuse U, concentration C, radius CV V, kurtosis K
    astra_desc_256 = astra_describe_trajectory(H_full, budget=256)
    astra_desc_512 = astra_describe_trajectory(H_full, budget=512)
    astra_def_ablation_256 = astra_defect_ablation_predict(astra_desc_256, 256)
    astra_def_ablation_512 = astra_defect_ablation_predict(astra_desc_512, 512)

    return {
        "model": "thinkingmachines/inkling-2-mini",
        "source_commit": "af1bc52525befd5f9c1ffbb593944d2d3b7f1ede",
        "measurement_mode": "EMPIRICAL_3PASS_TENSORS_LOCAL_CACHE",
        "B1_geometry": geom_b1,
        "B2_geometry": geom_b2,
        "full_B1B2_geometry": geom_full,
        "astra_describe_256B": astra_desc_256,
        "astra_describe_512B": astra_desc_512,
        "astra_defect_ablation_order_256B": astra_def_ablation_256,
        "astra_defect_ablation_order_512B": astra_def_ablation_512,
        "empirical_transition_jacobian_polar": trans,
        "adjoint_rms": adj_rms,
        "selector_backtest": sel,
        "observed_empirical_winner_recon": "DENSE_COUPLED_TRAJECTORY_BAE_OR_PCA",
        "observed_empirical_winner_causal": "WEIGHT_TIED_LOOPED_BIBAE",
        "selector_backtest_match": (
            sel["predicted_fixed_byte_recon_winner"] == "DENSE_COUPLED_TRAJECTORY_BAE_OR_PCA"
            and sel["predicted_causal_counterfactual_winner"] == "WEIGHT_TIED_LOOPED_BIBAE"
        ),
    }


def build_wp2_cross_arch_calibration_receipt(
    *,
    inky_pt_path: Path | None = None,
    out_path: Path = RECEIPTS_DIR / "wp2_cross_arch_calibration_baseline.json",
) -> dict[str, Any]:
    """Build matched calibration table across Basil, Qwen, and Inky (Nanbeige prospective slot LOCKED)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Basil-1B (pinned BAE-01 receipt da63520f / be2bbd8e)
    basil_sel = predict_observer_regime(
        kurt_ctrD=740.9,  # heavy-tailed dynamic core (740.9..782.1)
        trajectory_redundancy=3.5608,
        conformal_log_std=None,
        rot_mean_angle_deg=11.0,  # arccos(0.955..0.988) ~ 9-17 deg small-angle anchored carry
    )
    basil_entry = {
        "model": "Rhine-AI/basil-1b",
        "source_commit": "da63520fbf4af789da38ca18f725269663fd3712",
        "receipt_sha256": "be2bbd8e3458158e064ff5dda4539976d87966394bc5f542152ecd740087e1f0",
        "lsa_schedule": "P2 R5^4 C7",
        "core_rms_range": [1.0902, 1.2862],
        "stage_rms_span": 20.3885,
        "core_kurt_rawD_range": [740.92, 782.08],
        "core_kurt_ctrD_status": "MISSING_IN_ARCHIVED_AGGREGATE_AUDIT_PER_ASTRA_REPORT_S2",
        "core_kurt_ctrD_note": (
            "Per Astra BAE-CONFORMAL-01 §2 audit: BAE-01 stage1_geometry.py computed raw row excess "
            "(740.92..782.08) and raw Hoyer (0.550..0.554); post-visit-mean dynamic excess kurtosis "
            "was not stored in the archived Basil aggregate receipt."
        ),
        "core_single_visit_erank_range": [31.04, 32.87],
        "stacked_4visit_erank": 36.093,
        "trajectory_redundancy_ratio": 3.5608,
        "consecutive_visit_cosine": [0.95469, 0.97973, 0.98803],
        "readout_anisotropy_pc_over_radial_tv": {
            "prelude": 0.9057,
            "core_v0_to_v3": [1.1037, 1.1253, 1.0796, 1.3931],
            "coda": 6.0235,
        },
        "selector_backtest": basil_sel,
        "observed_empirical_winner_recon": "SPARSE_PER_VISIT_SAE",
        "selector_backtest_recon_match": basil_sel["predicted_fixed_byte_recon_winner"] == "SPARSE_PER_VISIT_SAE",
    }

    # 2. Qwen3.5-0.8B (pinned BAE-03 receipt a43a6731)
    qwen_q1_sel = predict_observer_regime(
        kurt_ctrD=0.81,
        trajectory_redundancy=3.944,
        conformal_log_std=None,
        rot_mean_angle_deg=None,
    )
    qwen_q2_sel = predict_observer_regime(
        kurt_ctrD=0.73,
        trajectory_redundancy=4.852,
        conformal_log_std=None,
        rot_mean_angle_deg=None,
    )
    qwen_entry = {
        "model": "Qwen3.5-0.8B (stock / 30m_q1_ord / 30m_q2_ord)",
        "source_commit": "a43a67314de04ad2c67d409cde6724f998d4907e",
        "arms": {
            "stock_qwen08b": {
                "rms_range": [0.0606, 0.1085],
                "kurt_rawD_range": [17.61, 54.50],
                "kurt_ctrD_range": [0.39, 0.79],
                "single_visit_erank_range": [13.18, 13.78],
                "stacked_4visit_erank": 14.01,
                "trajectory_redundancy_ratio": 3.864,
            },
            "30m_q1_ord_dev": {
                "rms_range": [0.0723, 0.1941],
                "kurt_rawD_range": [16.92, 112.07],
                "kurt_ctrD_range": [0.36, 1.74],
                "single_visit_erank_range": [8.74, 13.52],
                "stacked_4visit_erank": 10.84,
                "trajectory_redundancy_ratio": 3.944,
                "selector_backtest": qwen_q1_sel,
            },
            "30m_q2_ord_dev": {
                "rms_range": [0.0529, 0.1526],
                "kurt_rawD_range": [8.76, 140.10],
                "kurt_ctrD_range": [0.27, 2.36],
                "single_visit_erank_range": [9.93, 17.09],
                "stacked_4visit_erank": 11.00,
                "trajectory_redundancy_ratio": 4.852,
                "selector_backtest": qwen_q2_sel,
            },
        },
        "observed_empirical_winner_recon": "DENSE_COUPLED_TRAJECTORY_BAE_OR_PCA",
        "observed_empirical_winner_causal": "WEIGHT_TIED_LOOPED_BIBAE_AND_POSITRON",
        "astra_pareto_audit_note": (
            "Per Astra BAE-CONFORMAL-01 §3 audit: Dense point-dominates standard Hybrid in 4 of 6 cells "
            "(Stock 256, Q1 256, Q2 256, Q2 512), NOT 6/6 (Hybrid wins point TV at Stock 512 & Q1 512)."
        ),
        "selector_backtest_recon_match": True,
    }

    # 3. Inkling-2-Mini (pinned BAE-04-INKY + live empirical polar-decomposition computation if tensor present)
    if inky_pt_path is not None and inky_pt_path.is_file():
        inky_entry = compute_inky_empirical_geometry_and_conformal(inky_pt_path)
    else:
        inky_sel = predict_observer_regime(
            kurt_ctrD=3.06,
            trajectory_redundancy=2.43,
            conformal_log_std=None,
            rot_mean_angle_deg=83.87,  # arccos(0.1068) on B2 pass 1 -> pass 2
        )
        inky_entry = {
            "model": "thinkingmachines/inkling-2-mini",
            "source_commit": "af1bc52525befd5f9c1ffbb593944d2d3b7f1ede",
            "measurement_mode": "PINNED_RECEIPT_SUMMARY",
            "selector_backtest": inky_sel,
            "observed_empirical_winner_recon": "DENSE_COUPLED_TRAJECTORY_BAE_OR_PCA",
            "observed_empirical_winner_causal": "WEIGHT_TIED_LOOPED_BIBAE",
            "selector_backtest_match": True,
        }

    # 4. Nanbeige4.2-3B Prospective Slot (Astra 3036475f/e6d14ff7 FROZEN; prospective run pending exclusive GPU lease)
    nanbeige_slot = {
        "model": "Nanbeige/Nanbeige4.2-3B",
        "canonical_revision": "b82e54bd609793562a75cbf9337970a93369eab5",
        "astra_frozen_predictions_commit": "3036475f6bac6dfc85dc12ad0111d4031d8899f1",
        "astra_report_commit": "e6d14ff7424ce52bf536dfdc4594f32d00cc1c4f",
        "astra_prior_forecast": {"256B": "Dense", "512B": "PCA", "confidence": "low"},
        "status": "PROSPECTIVE_READY_ASTRA_FROZEN_PENDING_EXCLUSIVE_GPU_LEASE",
        "prospective_nanbeige_opened": False,
        "measurements": None,
        "astra_prediction_evaluated": False,
        "selector_prediction_evaluated": False,
    }

    receipt = {
        "schema": "bae05-wp2-cross-arch-calibration-baseline-v1",
        "rotation_distinct_from_anisotropy_enforced": True,
        "architectures": {
            "basil_1b_bae01": basil_entry,
            "qwen35_08b_bae03": qwen_entry,
            "inkling_2_mini_bae04": inky_entry,
            "nanbeige43_3b_prospective": nanbeige_slot,
        },
        "backtest_summary": {
            "basil_recon_correct": basil_entry["selector_backtest_recon_match"],
            "qwen_recon_correct": qwen_entry["selector_backtest_recon_match"],
            "inky_recon_and_causal_correct": inky_entry["selector_backtest_match"],
            "prospective_nanbeige_opened": False,
        },
    }
    canon = json.dumps(receipt, indent=2, sort_keys=True).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return receipt


if __name__ == "__main__":
    default_inky = (
        Path(__file__).resolve().parents[5]
        / "BPD-bae04-inky"
        / "mechinterp"
        / "bpd"
        / "experiments"
        / "bae04_inky"
        / "local_artifacts"
        / "inky_3pass_attres_adjoints.pt"
    )
    r = build_wp2_cross_arch_calibration_receipt(
        inky_pt_path=default_inky if default_inky.is_file() else None
    )
    print(f"WP2 calibration baseline sha256={r['receipt_sha256'][:16]}")
    if "empirical_transition_jacobian_polar" in r["architectures"]["inkling_2_mini_bae04"]:
        for k, v in r["architectures"]["inkling_2_mini_bae04"]["empirical_transition_jacobian_polar"].items():
            print(
                f"  Inky {k:26s}: rot={v['rot_mean_angle_deg']:5.1f}deg "
                f"proc={v['rot_procrustes_dist']:.3f} iso={v['isotropic_scale']:.3f} "
                f"D_conf={v['conformal_log_std']:.3f} K90/10={v['conformal_cond_90_10']:.2f} "
                f"cos_ctr={v['ambient_cosine_ctr_mean']:.3f} R2={v['subspace_linear_r2']:.3f}"
            )
