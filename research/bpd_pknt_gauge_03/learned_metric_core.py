"""Core intrinsic geometry & finite-sample uncertainty engine for BPD-PKNT-GAUGE-03.

Implements:
- Readout-blind visit-indexed calibration covariance & local reachability fitting,
- Rank, eigenspectrum, conditioning, and effective excited dimension (PR, 99% dim, GL-invariant dim),
- Inversion-free contravariant output-space observability O Sigma O^T,
- GL_d-covariant Schur-complement dark-fiber conditional covariance Sigma_{|C},
- GL_d-invariant finite-sample calibration CIs (analytical Matrix-Hoeffding/Weyl + root-level bootstrap),
- Covariant regularization control (1-alpha)*Sigma + alpha*Ctrl vs. rejected ad hoc Euclidean ridge,
- Supported-subspace Mahalanobis & invariant output-leakage diagnostics,
- Nonlinear + quantization multi-visit enclosure and decision-margin interval propagation.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
from scipy.linalg import eigh


def symmetrize(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)


def random_nonorthogonal_gauge(rng: np.random.Generator, d: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate a well-conditioned, genuinely non-orthogonal GL_d gauge (shear + anisotropic scale)."""
    # Orthogonal base via QR
    Q1, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Q2, _ = np.linalg.qr(rng.normal(size=(d, d)))
    # Anisotropic positive scales in [0.25, 4.0]
    scales = np.exp(np.linspace(-1.2, 1.2, d))
    rng.shuffle(scales)
    # Add upper-triangular shear
    U = np.eye(d, dtype=np.float64)
    for i in range(d - 1):
        U[i, i + 1] = float(rng.choice([-1.5, -0.75, 0.75, 1.5]))
    G = Q1 @ np.diag(scales) @ U @ Q2
    G_inv = np.linalg.inv(G)
    assert np.max(np.abs(G @ G_inv - np.eye(d))) < 1e-11
    return G, G_inv


def participation_ratio(eigs: np.ndarray) -> float:
    pos = np.maximum(eigs, 0.0)
    s1 = float(np.sum(pos))
    s2 = float(np.sum(pos * pos))
    if s2 <= 1e-30:
        return 0.0
    return (s1 * s1) / s2


def variance_dim_at_threshold(eigs: np.ndarray, frac: float = 0.99) -> int:
    pos = np.sort(np.maximum(eigs, 0.0))[::-1]
    tot = float(np.sum(pos))
    if tot <= 1e-30:
        return 0
    csum = np.cumsum(pos) / tot
    return int(np.searchsorted(csum, frac) + 1)


def fit_readout_blind_visit_metric(
    H_cal: np.ndarray,
    C_reach: np.ndarray | None = None,
    rel_support_tol: float = 1e-4,
    num_rank_tol: float = 1e-12,
    n_boot: int = 200,
    boot_seed: int = 202603,
) -> dict[str, Any]:
    """Fit readout-blind calibration covariance & spectral diagnostics at a single recurrent visit.

    Parameters
    ----------
    H_cal : (N_cal, d) array of hidden states collected EXCLUSIVELY from frozen readout-blind calibration roots.
    C_reach : optional (d, d) contravariant local input-reachability Gramian (also strictly readout-blind).
    """
    H = np.asarray(H_cal, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] < 4:
        raise ValueError("Need at least 4 independent calibration roots")
    n_cal, d = H.shape
    mean_h = np.mean(H, axis=0)
    Xc = H - mean_h[None, :]
    Sigma = symmetrize((Xc.T @ Xc) / float(n_cal - 1))

    evals_asc, evecs_asc = eigh(Sigma)
    evals = np.maximum(evals_asc[::-1], 0.0)
    evecs = evecs_asc[:, ::-1]

    lam_max = float(evals[0]) if d > 0 else 0.0
    lam_min = float(evals[-1]) if d > 0 else 0.0
    num_rank = int(np.sum(evals > num_rank_tol * max(lam_max, 1e-30)))
    supp_mask = evals > rel_support_tol * max(lam_max, 1e-30)
    supp_rank = int(np.sum(supp_mask))
    if supp_rank == 0 and lam_max > 0:
        supp_mask[0] = True
        supp_rank = 1

    E_supp = evecs[:, supp_mask]          # (d, r)
    lam_supp = evals[supp_mask]           # (r,)
    Sigma_supp = symmetrize((E_supp * lam_supp[None, :]) @ E_supp.T)

    cond_full = float(lam_max / lam_min) if lam_min > 1e-30 else float("inf")
    cond_supp = float(lam_supp[0] / lam_supp[-1]) if (supp_rank > 0 and lam_supp[-1] > 1e-30) else float("inf")

    d_eff_pr = participation_ratio(evals)
    d_99 = variance_dim_at_threshold(evals, 0.99)

    # GL_d-invariant generalized eigendecomposition against reachability tensor C_reach (if available)
    # By polar decomposition (C')^{-1/2} G C^{1/2} in O(d), every generalized eigenvalue gamma_i
    # and the truncated supported tensor Sigma_supp_cov = E_cov diag(gamma_r) E_cov^T are 100% GL_d-covariant!
    d_eff_gl_inv = None
    E_cov = E_supp
    gamma_cov = lam_supp
    Q_cov = None
    Cr_inv_sqrt = None
    Sigma_supp_cov = Sigma_supp
    cov_supp_rank = supp_rank
    cov_cond_supp = cond_supp
    if C_reach is not None:
        Cr = symmetrize(np.asarray(C_reach, dtype=np.float64))
        cr_eigs, cr_vecs = eigh(Cr)
        cr_max = float(np.max(cr_eigs))
        cr_keep = cr_eigs > 1e-10 * max(cr_max, 1e-30)
        if int(np.sum(cr_keep)) == d:
            Cr_inv_sqrt = (cr_vecs * (1.0 / np.sqrt(cr_eigs))[None, :]) @ cr_vecs.T
            Cr_sqrt = (cr_vecs * np.sqrt(cr_eigs)[None, :]) @ cr_vecs.T
            W_rel = symmetrize(Cr_inv_sqrt @ Sigma @ Cr_inv_sqrt)
            g_asc, q_asc = eigh(W_rel)
            g_vals = np.maximum(g_asc[::-1], 0.0)
            q_vecs = q_asc[:, ::-1]
            d_eff_gl_inv = participation_ratio(g_vals)
            g_max = float(g_vals[0]) if len(g_vals) else 0.0
            g_mask = g_vals > rel_support_tol * max(g_max, 1e-30)
            if not np.any(g_mask) and g_max > 0:
                g_mask[0] = True
            cov_supp_rank = int(np.sum(g_mask))
            Q_cov = q_vecs[:, g_mask]                  # (d, r_cov) orthonormal in whitened space
            gamma_cov = g_vals[g_mask]                 # (r_cov,) strictly GL_d-invariant!
            E_cov = Cr_sqrt @ Q_cov                    # (d, r_cov) transports as E'_cov = G E_cov!
            Sigma_supp_cov = symmetrize((E_cov * gamma_cov[None, :]) @ E_cov.T)
            cov_cond_supp = float(gamma_cov[0] / gamma_cov[-1]) if gamma_cov[-1] > 1e-30 else float("inf")
        elif np.any(cr_keep):
            inv_sqrt = (cr_vecs[:, cr_keep] * (1.0 / np.sqrt(cr_eigs[cr_keep]))[None, :])
            W_rel = symmetrize(inv_sqrt.T @ Sigma @ inv_sqrt)
            rel_eigs = np.maximum(eigh(W_rel, eigvals_only=True), 0.0)
            d_eff_gl_inv = participation_ratio(rel_eigs)

    # Root-level bootstrap uncertainty on trace, top eigenvalue, and effective dimension
    rng = np.random.default_rng(boot_seed)
    boot_idx = rng.integers(0, n_cal, size=(n_boot, n_cal))
    boot_lam1 = np.empty(n_boot, dtype=np.float64)
    boot_pr = np.empty(n_boot, dtype=np.float64)
    boot_rel_op_err = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        Hb = H[boot_idx[b]]
        Xcb = Hb - np.mean(Hb, axis=0, keepdims=True)
        Sb = symmetrize((Xcb.T @ Xcb) / float(n_cal - 1))
        eb = np.maximum(eigh(Sb, eigvals_only=True), 0.0)
        boot_lam1[b] = float(eb[-1])
        boot_pr[b] = participation_ratio(eb)
        diff_eigs = np.abs(eigh(symmetrize(Sb - Sigma), eigvals_only=True))
        boot_rel_op_err[b] = float(np.max(diff_eigs) / max(lam_max, 1e-30))

    # Calibrated 95% Mahalanobis radius envelope on covariant supported subspace (100% GL_d-invariant!)
    if Q_cov is not None and Cr_inv_sqrt is not None:
        coords_cal = ((Xc @ Cr_inv_sqrt.T) @ Q_cov) / np.sqrt(np.maximum(gamma_cov, 1e-30))[None, :]
    else:
        coords_cal = (Xc @ E_supp) / np.sqrt(np.maximum(lam_supp, 1e-30))[None, :]
    maha_cal = np.sqrt(np.sum(coords_cal * coords_cal, axis=1))
    maha_q95 = float(np.quantile(maha_cal, 0.95))
    maha_max = float(np.max(maha_cal))

    return {
        "n_cal": n_cal,
        "state_dim": d,
        "mean_h": mean_h,
        "Xc": Xc,
        "Sigma": Sigma,
        "Sigma_supp": Sigma_supp_cov,
        "Sigma_supp_eucl_naive": Sigma_supp,
        "E_supp": E_cov,
        "lam_supp": gamma_cov,
        "Q_cov": Q_cov,
        "Cr_inv_sqrt": Cr_inv_sqrt,
        "eigenspectrum": [float(x) for x in evals],
        "numerical_rank": num_rank,
        "supported_rank": cov_supp_rank,
        "eucl_supported_rank": supp_rank,
        "cond_full": cond_full,
        "cond_supp": cov_cond_supp,
        "effective_dim_pr": float(d_eff_pr),
        "effective_dim_99": int(d_99),
        "effective_dim_gl_invariant": float(d_eff_gl_inv) if d_eff_gl_inv is not None else None,
        "maha_cal_q95": maha_q95,
        "maha_cal_max": maha_max,
        "boot_indices": boot_idx,
        "calibration_uncertainty": {
            "n_boot": n_boot,
            "lam1_ci95": [float(np.quantile(boot_lam1, 0.025)), float(np.quantile(boot_lam1, 0.975))],
            "effective_dim_pr_ci95": [float(np.quantile(boot_pr, 0.025)), float(np.quantile(boot_pr, 0.975))],
            "rel_spectral_err_q95": float(np.quantile(boot_rel_op_err, 0.95)),
            "rel_spectral_err_median": float(np.median(boot_rel_op_err)),
        },
    }


def compute_schur_dark_covariance(
    Sigma: np.ndarray,
    C_vis: np.ndarray,
    visible_tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute GL_d-covariant Schur conditional covariance Sigma_{|C} = Sigma - Sigma C^T (C Sigma C^T)^{-1} C Sigma."""
    S = symmetrize(np.asarray(Sigma, dtype=np.float64))
    C = np.asarray(C_vis, dtype=np.float64)
    if C.ndim == 1:
        C = C[None, :]
    V = symmetrize(C @ S @ C.T)
    v_eigs = eigh(V, eigvals_only=True)
    if float(np.min(v_eigs)) <= visible_tol:
        return {
            "degenerate_visible": True,
            "Sigma_dark": np.zeros_like(S),
            "visible_min_eig": float(np.min(v_eigs)),
            "annihilation_err": 0.0,
        }
    V_inv = np.linalg.inv(V)
    SCt = S @ C.T
    S_dark = symmetrize(S - SCt @ V_inv @ SCt.T)
    ann_err = float(np.linalg.norm(C @ S_dark))
    return {
        "degenerate_visible": False,
        "Sigma_dark": S_dark,
        "visible_min_eig": float(np.min(v_eigs)),
        "annihilation_err": ann_err,
    }


def compute_contravariant_dark_observability_ci(
    O_del: np.ndarray,
    C_vis: np.ndarray,
    Xc_cal: np.ndarray,
    Sigma_cov: np.ndarray,
    boot_indices: np.ndarray,
    alpha: float = 0.05,
    extra_cov_term: np.ndarray | None = None,
    blend_alpha: float = 0.0,
    compute_bootstrap: bool = True,
) -> dict[str, Any]:
    """Compute GL_d-invariant Schur dark-fiber observability & finite-sample CI entirely in output space.

    When blend_alpha > 0 and extra_cov_term is provided (covariant reachability tensor Ctrl),
    uses Sigma_blend = (1 - blend_alpha) * Sigma_cov + blend_alpha * Ctrl and explicitly tracks
    the declared covariant regularization bias bound.
    """
    O = np.asarray(O_del, dtype=np.float64)
    if O.ndim == 1:
        O = O[None, :]
    C = np.asarray(C_vis, dtype=np.float64)
    if C.ndim == 1:
        C = C[None, :]

    m_out = O.shape[0]
    n_cal = Xc_cal.shape[0]

    S_base = symmetrize(Sigma_cov)
    if blend_alpha > 0.0 and extra_cov_term is not None:
        S_ctrl = symmetrize(extra_cov_term)
        S_eff = symmetrize((1.0 - blend_alpha) * S_base + blend_alpha * S_ctrl)
        reg_bias_mat = blend_alpha * (O @ (S_ctrl - S_base) @ O.T)
        reg_bias_bound = float(np.max(np.abs(eigh(symmetrize(reg_bias_mat), eigvals_only=True))))
    else:
        S_eff = S_base
        reg_bias_bound = 0.0

    schur = compute_schur_dark_covariance(S_eff, C)
    if schur["degenerate_visible"]:
        return {
            "degenerate_visible": True,
            "lam_dark_top": 0.0,
            "lam_dark_trace": 0.0,
            "obs_effective_dim": 0.0,
            "weyl_radius": float("inf"),
            "boot_ci95": [0.0, 0.0],
            "combined_lam_ci": [0.0, float("inf")],
            "reg_bias_bound": reg_bias_bound,
            "annihilation_err": 0.0,
        }

    S_out = symmetrize(O @ schur["Sigma_dark"] @ O.T)
    out_eigs = np.maximum(eigh(S_out, eigvals_only=True)[::-1], 0.0)
    lam_top = float(out_eigs[0])
    lam_trace = float(np.sum(out_eigs))
    d_eff_obs = participation_ratio(out_eigs)

    if not compute_bootstrap:
        return {
            "degenerate_visible": False,
            "lam_dark_top": lam_top,
            "lam_dark_trace": lam_trace,
            "obs_effective_dim": float(d_eff_obs),
            "weyl_radius": 0.0,
            "boot_ci95": [lam_top, lam_top],
            "weyl_ci95": [lam_top, lam_top],
            "combined_lam_ci": [lam_top, lam_top],
            "reg_bias_bound": reg_bias_bound,
            "annihilation_err": schur["annihilation_err"],
        }

    # Strictly GL_d-invariant output-space calibration projections!
    Y_cal = Xc_cal @ O.T          # (N_cal, m_out) — invariant under G!
    U_cal = Xc_cal @ C.T          # (N_cal, d_y)   — invariant under G!
    Suu = symmetrize((U_cal.T @ U_cal) / float(n_cal - 1))
    Syu = (Y_cal.T @ U_cal) / float(n_cal - 1)
    if float(np.min(eigh(Suu, eigvals_only=True))) > 1e-12:
        beta_yu = Syu @ np.linalg.inv(Suu)
        Y_res = Y_cal - U_cal @ beta_yu.T
    else:
        Y_res = Y_cal

    # Analytical Matrix-Hoeffding / Weyl spectral uncertainty radius (GL_d-invariant!)
    norms_y = np.linalg.norm(Y_res, axis=1)
    B_y = float(np.max(norms_y)) if len(norms_y) > 0 else 0.0
    weyl_radius = float((B_y * B_y) * math.sqrt(2.0 * math.log(2.0 * max(m_out, 1) / alpha) / float(n_cal)))

    # Vectorized root-level nonparametric bootstrap over invariant output-space projections (GL_d-invariant!)
    Yb = Y_cal[boot_indices]                                  # (B, N_cal, m_out)
    Ub = U_cal[boot_indices]                                  # (B, N_cal, d_y)
    Yb_c = Yb - np.mean(Yb, axis=1, keepdims=True)
    Ub_c = Ub - np.mean(Ub, axis=1, keepdims=True)
    denom = float(n_cal - 1)
    Syy_b = np.einsum("bni,bnj->bij", Yb_c, Yb_c) / denom     # (B, m_out, m_out)
    Suu_b = np.einsum("bni,bnj->bij", Ub_c, Ub_c) / denom     # (B, d_y, d_y)
    Syu_b = np.einsum("bni,bnj->bij", Yb_c, Ub_c) / denom     # (B, m_out, d_y)
    if C.shape[0] == 1:
        u_var = Suu_b[:, 0, 0]                                # (B,)
        good = u_var > 1e-12
        inv_u = np.where(good, 1.0 / np.where(good, u_var, 1.0), 0.0)
        schur_corr = np.einsum("bi,bj,b->bij", Syu_b[:, :, 0], Syu_b[:, :, 0], inv_u)
        S_b = 0.5 * ((Syy_b - schur_corr) + np.swapaxes(Syy_b - schur_corr, -1, -2))
    else:
        S_b = np.empty_like(Syy_b)
        for b in range(boot_indices.shape[0]):
            if float(np.min(np.linalg.eigvalsh(Suu_b[b]))) > 1e-12:
                sb = Syy_b[b] - Syu_b[b] @ np.linalg.inv(Suu_b[b]) @ Syu_b[b].T
            else:
                sb = Syy_b[b]
            S_b[b] = symmetrize(sb)
    if blend_alpha > 0.0 and extra_cov_term is not None:
        S_ctrl_dark = compute_schur_dark_covariance(extra_cov_term, C)
        S_ctrl_out = symmetrize(O @ S_ctrl_dark["Sigma_dark"] @ O.T)
        S_b = 0.5 * (((1.0 - blend_alpha) * S_b + blend_alpha * S_ctrl_out[None, :, :])
                     + np.swapaxes((1.0 - blend_alpha) * S_b + blend_alpha * S_ctrl_out[None, :, :], -1, -2))
    eb = np.maximum(np.linalg.eigvalsh(S_b), 0.0)             # (B, m_out)
    boot_lams = eb[:, -1]

    boot_lo = float(np.quantile(boot_lams, alpha / 2.0))
    boot_hi = float(np.quantile(boot_lams, 1.0 - alpha / 2.0))

    # Conservative envelope combining Weyl and bootstrap + declared covariant bias
    weyl_lo = max(0.0, lam_top - weyl_radius)
    weyl_hi = lam_top + weyl_radius
    comb_lo = max(0.0, min(boot_lo, weyl_lo) - reg_bias_bound)
    comb_hi = max(boot_hi, weyl_hi) + reg_bias_bound

    return {
        "degenerate_visible": False,
        "lam_dark_top": lam_top,
        "lam_dark_trace": lam_trace,
        "obs_effective_dim": float(d_eff_obs),
        "weyl_radius": weyl_radius,
        "boot_ci95": [boot_lo, boot_hi],
        "weyl_ci95": [weyl_lo, weyl_hi],
        "combined_lam_ci": [comb_lo, comb_hi],
        "reg_bias_bound": reg_bias_bound,
        "annihilation_err": schur["annihilation_err"],
    }


def compute_euclidean_dark_observability(O_del: np.ndarray, C_vis: np.ndarray) -> dict[str, Any]:
    """Coordinate-dependent ordinary Euclidean baseline: max eigenvalue of P_K^T O_del^T O_del P_K."""
    O = np.asarray(O_del, dtype=np.float64)
    if O.ndim == 1:
        O = O[None, :]
    C = np.asarray(C_vis, dtype=np.float64)
    if C.ndim == 1:
        C = C[None, :]
    # Euclidean orthonormal basis of ker(C) via SVD
    _, s, Vt = np.linalg.svd(C, full_matrices=True)
    rank_c = int(np.sum(s > 1e-12 * max(float(s[0]) if len(s) else 1.0, 1e-30)))
    P_K = Vt[rank_c:].T  # (d, d - rank_c)
    if P_K.shape[1] == 0:
        return {"lam_dark_eucl_top": 0.0, "lam_dark_eucl_trace": 0.0}
    G_dark = symmetrize(P_K.T @ (O.T @ O) @ P_K)
    eigs = np.maximum(eigh(G_dark, eigvals_only=True)[::-1], 0.0)
    return {
        "lam_dark_eucl_top": float(eigs[0]),
        "lam_dark_eucl_trace": float(np.sum(eigs)),
    }


def intrinsic_supported_distance_and_leakage(
    delta_h: np.ndarray,
    fit: dict[str, Any],
    O_probe: np.ndarray | None = None,
    C_reach: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute GL_d-invariant supported-subspace Mahalanobis distance & invariant leakage of a state vector/diff."""
    dh = np.asarray(delta_h, dtype=np.float64).reshape(-1)
    E = fit["E_supp"]           # (d, r)
    lam = fit["lam_supp"]       # (r,)
    Q_cov = fit.get("Q_cov")
    Cr_inv_sqrt = fit.get("Cr_inv_sqrt")

    # Preferred 100% GL_d-invariant path via reachability-whitened covariant support (polar-decomposition invariant!)
    if Q_cov is not None and Cr_inv_sqrt is not None:
        z = Cr_inv_sqrt @ dh                      # whitened vector (transforms orthogonally under G!)
        c_proj = Q_cov.T @ z                      # supported coordinates
        z_perp = z - Q_cov @ c_proj               # orthogonal complement in reachability metric
        maha_sq = float(np.sum((c_proj * c_proj) / np.maximum(lam, 1e-30)))
        num_perp = float(np.linalg.norm(z_perp))
        den_tot = max(float(np.linalg.norm(z)), 1e-30)
        leak_rel = num_perp / den_tot
        dh_perp = dh - E @ c_proj
        leak_obs = float(np.linalg.norm(O_probe @ dh_perp)) if O_probe is not None else num_perp
        return {
            "intrinsic_dist": math.sqrt(max(0.0, maha_sq)),
            "unsupported_leakage_obs": leak_obs,
            "unsupported_leakage_rel": float(leak_rel),
            "in_supported_subspace": leak_rel <= 0.15,
        }

    # Exact full-rank SPD path when no reachability whitener is present
    Sigma = fit["Sigma"]
    d = dh.shape[0]
    if fit["supported_rank"] == d and fit["cond_full"] < 1e12:
        inv_s_dh = np.linalg.solve(Sigma, dh)
        maha_sq = float(max(0.0, dh @ inv_s_dh))
        return {
            "intrinsic_dist": math.sqrt(maha_sq),
            "unsupported_leakage_obs": 0.0,
            "unsupported_leakage_rel": 0.0,
            "in_supported_subspace": True,
        }

    # Fallback: Euclidean supported-subspace projection + invariant output residual
    c_euc = E.T @ dh
    dh_supp = E @ c_euc
    dh_perp = dh - dh_supp
    maha_sq = float(np.sum((c_euc * c_euc) / np.maximum(lam, 1e-30)))
    leak_obs = float(np.linalg.norm(O_probe @ dh_perp)) if O_probe is not None else float(np.linalg.norm(dh_perp))
    tot_obs = float(np.linalg.norm(O_probe @ dh)) if O_probe is not None else float(np.linalg.norm(dh))
    leak_rel = leak_obs / max(tot_obs, 1e-12)
    return {
        "intrinsic_dist": math.sqrt(max(0.0, maha_sq)),
        "unsupported_leakage_obs": leak_obs,
        "unsupported_leakage_rel": float(leak_rel),
        "in_supported_subspace": leak_rel <= 0.15,
    }


def propagate_nonlinear_enclosure(
    L_M: float,
    H_M: float,
    L_q: float,
    rho: float,
    horizon_steps: int,
    eps_quant: float = 1e-6,
    eps_q_quant: float = 1e-6,
) -> dict[str, float]:
    """Propagate GAUGE-02 Prop. 2 multi-visit nonlinear + quantization remainder R_k(rho)."""
    s = float(rho)
    r = 0.0
    sum_sq = 0.0
    max_s = s
    for _ in range(horizon_steps):
        r = L_M * r + 0.5 * H_M * (s * s) + eps_quant
        s = L_M * s + eps_quant
        max_s = max(max_s, s)
        step_obs_err = L_q * r + eps_q_quant
        sum_sq += step_obs_err * step_obs_err
    R_k = math.sqrt(sum_sq)
    return {
        "R_k": float(R_k),
        "R_k_over_rho": float(R_k / max(rho, 1e-30)),
        "final_state_rem": float(r),
        "max_tube_radius": float(max_s),
    }


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1-alpha) upper confidence bound for Binomial(n, p) given k successes."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return float(1.0 - (alpha ** (1.0 / n)))
    from scipy.stats import beta as beta_dist
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def binary_auroc(scores: list[float] | np.ndarray, labels: list[int] | np.ndarray) -> float | None:
    """Exact Mann-Whitney AUROC (returns None if labels are constant)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Exact tie-aware U statistic
    diff = pos[:, None] - neg[None, :]
    u = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
    return u / float(len(pos) * len(neg))
