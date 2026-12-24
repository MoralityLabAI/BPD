"""BPD-GAUGE-05 Reliability, Selective-Risk, Matched-Risk, and MAM-01 Assurance Engine.

Implements:
- Readout-blind calibration fitting (N_cal << d = 3072, zero d x d inversion);
- Exact GL_3072 coordinate invariance audit vs. Euclidean & ad hoc ridge (FC-1);
- Uncollapsed reporting of:
    * Unconditional false accepts (k/n) + exact 2-sided & 1-sided Clopper-Pearson 95% CIs,
    * Conditional selective risk given acceptance (k/m) + exact 2-sided & 1-sided CP95 CIs right next to coverage,
    * Risk at matched coverage (50, 60, 70, 80, 90, 100%) + paired McNemar & bootstrap CIs,
    * Calibration-frozen out-of-sample quantile selection (zero eval threshold fitting),
    * Coverage at matched risk (10, 15, 20, 25%) — both empirical & CP95-safe,
    * Calibration error (Brier & 10-bin ECE) + matched permuted-intrinsic sham controls,
    * MAM-01 non-compensatory assurance floors, simultaneous union-bound lower bounds, and HOLD gate,
    * EvalMath@98008b65 preflight inputs (4 strictly separated claim-local lanes).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.linalg import eigh
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest


def symmetrize(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)


def participation_ratio(eigs: np.ndarray) -> float:
    pos = np.maximum(eigs, 0.0)
    s1 = float(np.sum(pos))
    s2 = float(np.sum(pos * pos))
    return (s1 * s1) / s2 if s2 > 1e-30 else 0.0


def dim_at_var_frac(eigs: np.ndarray, frac: float = 0.99) -> int:
    pos = np.sort(np.maximum(eigs, 0.0))[::-1]
    tot = float(np.sum(pos))
    if tot <= 1e-30:
        return 0
    return int(np.searchsorted(np.cumsum(pos) / tot, frac) + 1)


def cp95_stats(k: int, n: int) -> dict[str, Any]:
    """Exact Clopper-Pearson 95% two-sided CI and 95% one-sided upper bound."""
    if n <= 0:
        return {"k": 0, "n": 0, "rate": None, "cp95_2sided": None, "cp95_1sided_upper": None}
    rate = k / n
    lo2 = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi2 = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    hi1 = 1.0 if k == n else float(beta_dist.ppf(0.95, k + 1, n - k))
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(rate, 6),
        "cp95_2sided": [round(lo2, 6), round(hi2, 6)],
        "cp95_1sided_upper": round(hi1, 6),
    }


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def compute_ece_brier(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(correct, dtype=np.float64)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return {"brier": round(brier, 6), "ece_10bin": round(ece, 6)}


def apply_block_gl_gauge(
    H: np.ndarray, r_vec: np.ndarray, seed: int = 202605, block_size: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Exact non-orthogonal block-GL_d gauge (anisotropic scale [0.25..4.0] + shears)."""
    d = r_vec.shape[0]
    assert d % block_size == 0
    nb = d // block_size
    rng = np.random.default_rng(seed)
    G_blocks = np.empty((nb, block_size, block_size), dtype=np.float64)
    Ginv_blocks = np.empty((nb, block_size, block_size), dtype=np.float64)
    for b in range(nb):
        Q1, _ = np.linalg.qr(rng.normal(size=(block_size, block_size)))
        Q2, _ = np.linalg.qr(rng.normal(size=(block_size, block_size)))
        scales = np.array([0.25, 0.65, 1.6, 4.0], dtype=np.float64)
        rng.shuffle(scales)
        U = np.eye(block_size, dtype=np.float64)
        U[0, 1] = float(rng.choice([-1.5, 1.5]))
        U[1, 2] = float(rng.choice([-1.25, 1.25]))
        U[2, 3] = float(rng.choice([-1.0, 1.0]))
        Gb = Q1 @ np.diag(scales) @ U @ Q2
        G_blocks[b] = Gb
        Ginv_blocks[b] = np.linalg.inv(Gb)
    orig_shape = H.shape
    H_blk = H.reshape(-1, nb, block_size).astype(np.float64)
    H_g = np.einsum("bij,mbj->mbi", G_blocks, H_blk).reshape(orig_shape)
    r_blk = r_vec.reshape(nb, block_size).astype(np.float64)
    r_g = np.einsum("bji,bj->bi", Ginv_blocks, r_blk).reshape(d)
    return H_g, r_g


def apply_block_orth_sham(
    H: np.ndarray, r_vec: np.ndarray, seed: int = 999905, block_size: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    d = r_vec.shape[0]
    nb = d // block_size
    rng = np.random.default_rng(seed)
    Q_blocks = np.empty((nb, block_size, block_size), dtype=np.float64)
    for b in range(nb):
        Qb, _ = np.linalg.qr(rng.normal(size=(block_size, block_size)))
        Q_blocks[b] = Qb
    orig_shape = H.shape
    H_blk = H.reshape(-1, nb, block_size).astype(np.float64)
    H_q = np.einsum("bij,mbj->mbi", Q_blocks, H_blk).reshape(orig_shape)
    r_blk = r_vec.reshape(nb, block_size).astype(np.float64)
    r_q = np.einsum("bij,bj->bi", Q_blocks, r_blk).reshape(d)
    return H_q, r_q


def fit_calibration_model(
    H_cal_44: np.ndarray,
    H_cal_exits: np.ndarray,
    H_cal_final: np.ndarray,
    cal_conf_margin_tf: np.ndarray,
    r_ans: np.ndarray,
) -> dict[str, Any]:
    """Fit ALL calibration statistics strictly readout-blind on `cal` split ONLY (zero labels)."""
    n_cal = H_cal_final.shape[0]
    y_cal_0 = H_cal_exits[:, 0, :] @ r_ans
    y_cal_1 = H_cal_exits[:, 1, :] @ r_ans
    y_cal_f = H_cal_final @ r_ans
    y_cal_d = y_cal_1 - y_cal_0

    mu0, mu1 = float(np.mean(y_cal_0)), float(np.mean(y_cal_1))
    v00 = float(np.var(y_cal_0, ddof=1))
    v11 = float(np.var(y_cal_1, ddof=1))
    v01 = float(np.cov(y_cal_0, y_cal_1, ddof=1)[0, 1])
    v_f = float(np.var(y_cal_f, ddof=1))
    v_del = float(np.var(y_cal_d, ddof=1))
    beta_10 = v01 / max(v00, 1e-12)
    s_dark = max(0.0, v11 - (v01 * v01) / max(v00, 1e-12))
    f_dark = s_dark / max(v11, 1e-12)

    sig_f = math.sqrt(max(v_f, 1e-12))
    sig_0 = math.sqrt(max(v00, 1e-12))
    sig_1 = math.sqrt(max(v11, 1e-12))
    sig_del = math.sqrt(max(v_del, 1e-12))
    sig_dark = math.sqrt(max(s_dark, 1e-12))

    # Full 44-visit GL_d-invariant projected trajectory covariance Sigma_Z in S^44_+
    Z_cal = np.einsum("nvd,d->nv", H_cal_44, r_ans)  # (N_cal, 44)
    mu_Z = np.mean(Z_cal, axis=0)
    sig_Z_visit = np.maximum(np.std(Z_cal, axis=0, ddof=1), 1e-12)
    Zc_cal = Z_cal - mu_Z[None, :]
    Sigma_Z = symmetrize((Zc_cal.T @ Zc_cal) / float(n_cal - 1))
    ez_asc, uz_asc = eigh(Sigma_Z)
    ez = np.maximum(ez_asc[::-1], 0.0)
    uz = uz_asc[:, ::-1]
    k_supp = min(16, max(1, int(np.sum(ez > 1e-3 * max(float(ez[0]), 1e-30)))))
    U_z = uz[:, :k_supp]
    L_z = ez[:k_supp]

    # Compute calibration raw feature distributions to freeze z-score scalers & quantiles (ZERO eval peek!)
    feats_cal = _compute_raw_features(
        H_cal_44, H_cal_exits, H_cal_final, cal_conf_margin_tf, r_ans,
        mu0, mu1, sig_0, sig_1, sig_f, sig_del, beta_10, sig_dark,
        mu_Z, sig_Z_visit, U_z, L_z,
    )
    scalers: dict[str, tuple[float, float]] = {}
    for k, arr in feats_cal.items():
        scalers[k] = (float(np.mean(arr)), max(float(np.std(arr, ddof=1)), 1e-12))

    # Also compute calibration distributions of composite predictors to freeze CDF rank & quantile thresholds!
    preds_cal = _assemble_predictors(feats_cal, scalers)
    cal_sorted_preds = {k: np.sort(v) for k, v in preds_cal.items()}
    cal_quantiles = {
        k: {f"{int(round(c*100))}pct": float(np.quantile(v, 1.0 - c)) for c in (0.50, 0.60, 0.70, 0.80, 0.90)}
        for k, v in preds_cal.items()
    }
    ridge_var_f = v_f + 0.1 * float(r_ans @ r_ans)

    return {
        "n_cal": n_cal,
        "mu0": mu0, "mu1": mu1, "v00": v00, "v01": v01, "v11": v11, "v_f": v_f, "v_del": v_del,
        "beta_10": beta_10, "s_dark": s_dark, "f_dark": f_dark,
        "sig_0": sig_0, "sig_1": sig_1, "sig_f": sig_f, "sig_del": sig_del, "sig_dark": sig_dark,
        "mu_Z": mu_Z, "sig_Z_visit": sig_Z_visit, "U_z": U_z, "L_z": L_z, "ez": ez, "k_supp": k_supp,
        "scalers": scalers,
        "cal_sorted_preds": cal_sorted_preds,
        "cal_quantiles": cal_quantiles,
        "m_cal_f_q25": float(np.quantile(feats_cal["intr_margin_z"], 0.25)),
        "maha_cal_q95": float(np.quantile(feats_cal["intr_pos_traj_maha"], 0.95)),
        "ridge_var_f": ridge_var_f,
        "diagnostics": {
            "schur_cross_loop": {
                "v00": round(v00, 6), "v01": round(v01, 6), "v11": round(v11, 6), "v_delta": round(v_del, 6),
                "beta_10": round(beta_10, 6), "s_dark_l0_to_l1": round(s_dark, 6), "dark_revision_fraction": round(f_dark, 6),
            },
            "trajectory_44_cov": {
                "k_supported": k_supp,
                "effective_dim_pr": round(participation_ratio(ez), 4),
                "effective_dim_99": dim_at_var_frac(ez, 0.99),
                "cond_supported": round(float(L_z[0] / max(L_z[-1], 1e-30)), 3),
                "maha_cal_q95": round(float(np.quantile(feats_cal["intr_pos_traj_maha"], 0.95)), 4),
            },
        },
    }


def _compute_raw_features(
    H_44: np.ndarray,
    H_exits: np.ndarray,
    H_final: np.ndarray,
    conf_margin_tf: np.ndarray,
    r_ans: np.ndarray,
    mu0: float, mu1: float, sig_0: float, sig_1: float, sig_f: float,
    sig_del: float, beta_10: float, sig_dark: float,
    mu_Z: np.ndarray, sig_Z_visit: np.ndarray, U_z: np.ndarray, L_z: np.ndarray,
) -> dict[str, np.ndarray]:
    y0 = H_exits[:, 0, :] @ r_ans
    y1 = H_exits[:, 1, :] @ r_ans
    yf = H_final @ r_ans
    yd = y1 - y0

    m_f = np.abs(yf) / sig_f
    m_0 = np.abs(y0) / sig_0
    m_1 = np.abs(y1) / sig_1
    del_intr = np.abs(yd) / sig_del
    agree = ((y0 >= 0.0) == (y1 >= 0.0)).astype(np.float64)
    loop_cons = agree * np.minimum(m_0, m_1) - (1.0 - agree) * del_intr
    innov = np.abs((y1 - mu1) - beta_10 * (y0 - mu0)) / sig_dark

    Z = np.einsum("nvd,d->nv", H_44, r_ans)  # (N, 44)
    Zc = Z - mu_Z[None, :]
    cz = (Zc @ U_z) / np.sqrt(np.maximum(L_z, 1e-30))[None, :]
    maha_z = np.sqrt(np.sum(cz * cz, axis=1))

    final_sign_bool = (yf >= 0.0)[:, None]
    final_sign_pm = np.where(yf >= 0.0, 1.0, -1.0)[:, None]
    late_agree = np.mean((Z[:, 36:44] >= 0.0) == final_sign_bool, axis=1)
    # Signed standardized late-Loop-1 margin trend aligned with final prediction (100% GL_d invariant!)
    late_margin_trend = np.mean((final_sign_pm * Z[:, 36:44]) / sig_Z_visit[None, 36:44], axis=1)

    # Coordinate-dependent Euclidean controls
    eucl_exit_norm = np.linalg.norm(H_final, axis=1)
    eucl_loop_delta = np.linalg.norm(H_exits[:, 1, :] - H_exits[:, 0, :], axis=1)
    n0 = np.maximum(np.linalg.norm(H_exits[:, 0, :], axis=1), 1e-12)
    n1 = np.maximum(np.linalg.norm(H_exits[:, 1, :], axis=1), 1e-12)
    eucl_loop_cos = np.sum(H_exits[:, 0, :] * H_exits[:, 1, :], axis=1) / (n0 * n1)

    return {
        "conf_margin_tf": conf_margin_tf.astype(np.float64),
        "intr_margin_z": m_f,
        "intr_loop_agree_sign": agree,
        "intr_loop_consensus": loop_cons,
        "intr_late_agree": late_agree,
        "intr_late_margin_trend": late_margin_trend,
        "intr_pos_traj_maha": maha_z,
        "intr_neg_traj_maha_g04": -maha_z,
        "intr_pos_schur_innov": innov,
        "intr_neg_schur_innov_g04": -innov,
        "eucl_exit_norm": eucl_exit_norm,
        "eucl_loop_delta": eucl_loop_delta,
        "eucl_loop_cos": eucl_loop_cos,
    }


def _z(arr: np.ndarray, scalers: dict[str, tuple[float, float]], key: str) -> np.ndarray:
    m, s = scalers[key]
    return (arr - m) / s


def _assemble_predictors(feats: dict[str, np.ndarray], scalers: dict[str, tuple[float, float]]) -> dict[str, np.ndarray]:
    # Frozen preregistered formulas (calibration-only standardization, zero eval label fitting!)
    intr_recurrent_only = (
        0.40 * _z(feats["intr_late_agree"], scalers, "intr_late_agree")
        + 0.25 * _z(feats["intr_late_margin_trend"], scalers, "intr_late_margin_trend")
        + 0.20 * _z(feats["intr_pos_traj_maha"], scalers, "intr_pos_traj_maha")
        + 0.15 * _z(feats["intr_loop_consensus"], scalers, "intr_loop_consensus")
    )
    combo_conf_plus_late_agree = (
        0.50 * _z(feats["conf_margin_tf"], scalers, "conf_margin_tf")
        + 0.50 * _z(feats["intr_late_agree"], scalers, "intr_late_agree")
    )
    combo_conf_plus_intr_full = (
        0.40 * _z(feats["conf_margin_tf"], scalers, "conf_margin_tf")
        + 0.35 * _z(feats["intr_late_agree"], scalers, "intr_late_agree")
        + 0.15 * _z(feats["intr_pos_traj_maha"], scalers, "intr_pos_traj_maha")
        + 0.10 * _z(feats["intr_loop_consensus"], scalers, "intr_loop_consensus")
    )
    intr_combined_g04_legacy = (
        0.45 * _z(feats["intr_margin_z"], scalers, "intr_margin_z")
        + 0.30 * _z(feats["intr_loop_consensus"], scalers, "intr_loop_consensus")
        + 0.15 * _z(feats["intr_late_agree"], scalers, "intr_late_agree")
        + 0.10 * _z(feats["intr_neg_traj_maha_g04"], scalers, "intr_neg_traj_maha_g04")
    )
    return {
        "conf_margin_tf": feats["conf_margin_tf"],
        "intr_margin_z": feats["intr_margin_z"],
        "intr_late_agree": feats["intr_late_agree"],
        "intr_late_margin_trend": feats["intr_late_margin_trend"],
        "intr_pos_traj_maha": feats["intr_pos_traj_maha"],
        "intr_pos_schur_innov": feats["intr_pos_schur_innov"],
        "intr_loop_consensus": feats["intr_loop_consensus"],
        "intr_recurrent_only": intr_recurrent_only,
        "combo_conf_plus_late_agree": combo_conf_plus_late_agree,
        "combo_conf_plus_intr_full": combo_conf_plus_intr_full,
        "intr_combined_g04_legacy": intr_combined_g04_legacy,
        "intr_neg_traj_maha_g04": feats["intr_neg_traj_maha_g04"],
        "intr_neg_schur_innov_g04": feats["intr_neg_schur_innov_g04"],
        "eucl_loop_cos": feats["eucl_loop_cos"],
    }


def _cal_cdf_rank(vals: np.ndarray, sorted_cal: np.ndarray) -> np.ndarray:
    """Map scores to [0, 1] using strictly readout-blind calibration empirical CDF."""
    idx = np.searchsorted(sorted_cal, vals, side="right")
    return idx.astype(np.float64) / float(len(sorted_cal))


def _selective_curve_uncollapsed(
    scores: np.ndarray,
    correct: np.ndarray,
    coverages: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.90, 1.00),
    risk_targets: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25),
) -> dict[str, Any]:
    n = len(correct)
    order = np.argsort(-scores, kind="mergesort")
    sorted_err = 1 - correct[order]
    cum_err = np.cumsum(sorted_err)
    k_arr = np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(cum_err / k_arr))

    at_matched_cov: dict[str, Any] = {}
    for c in coverages:
        k = max(1, min(n, int(round(c * n))))
        k_err = int(cum_err[k - 1])
        at_matched_cov[f"{int(round(c*100))}pct"] = {
            "coverage": cp95_stats(k, n),
            "unconditional_false_accept": cp95_stats(k_err, n),
            "conditional_risk_given_accept": cp95_stats(k_err, k),
        }

    # Coverage at matched risk (empirical max k with risk <= r*, plus CP95-safe max k with cp95_1sided <= r*)
    cov_at_matched_risk: dict[str, Any] = {}
    for r_star in risk_targets:
        best_k_emp = 0
        best_k_safe = 0
        for k in range(1, n + 1):
            ke = int(cum_err[k - 1])
            if (ke / k) <= r_star + 1e-12:
                best_k_emp = k
            hi1 = 1.0 if ke == k else float(beta_dist.ppf(0.95, ke + 1, k - ke))
            if hi1 <= r_star + 1e-12:
                best_k_safe = k
        emp_err = int(cum_err[best_k_emp - 1]) if best_k_emp > 0 else 0
        safe_err = int(cum_err[best_k_safe - 1]) if best_k_safe > 0 else 0
        cov_at_matched_risk[f"risk_le_{int(round(r_star*100))}pct"] = {
            "empirical_max_coverage": cp95_stats(best_k_emp, n),
            "empirical_conditional_risk": cp95_stats(emp_err, best_k_emp),
            "cp95_safe_max_coverage": cp95_stats(best_k_safe, n),
            "cp95_safe_conditional_risk": cp95_stats(safe_err, best_k_safe),
        }

    return {
        "aurc": round(aurc, 6),
        "risk_at_matched_coverage": at_matched_cov,
        "coverage_at_matched_risk": cov_at_matched_risk,
    }


def _paired_vs_baseline(
    obs_scores: np.ndarray,
    base_scores: np.ndarray,
    correct: np.ndarray,
    coverages: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80),
    n_boot: int = 1000,
    seed: int = 20260599,
) -> dict[str, Any]:
    n = len(correct)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))

    # Paired bootstrap for delta AUROC & delta AURC
    d_auc, d_aurc = [], []
    for b in range(n_boot):
        ii = boot_idx[b]
        yb = correct[ii]
        if np.sum(yb) == 0 or np.sum(yb) == len(yb):
            continue
        a_o = binary_auroc(obs_scores[ii], yb)
        a_b = binary_auroc(base_scores[ii], yb)
        if a_o is not None and a_b is not None:
            d_auc.append(a_o - a_b)
        ord_o = np.argsort(-obs_scores[ii], kind="mergesort")
        ord_b = np.argsort(-base_scores[ii], kind="mergesort")
        k_arr = np.arange(1, len(yb) + 1, dtype=np.float64)
        aurc_o = float(np.mean(np.cumsum(1 - yb[ord_o]) / k_arr))
        aurc_b = float(np.mean(np.cumsum(1 - yb[ord_b]) / k_arr))
        d_aurc.append(aurc_b - aurc_o)  # positive = obs lowers risk

    by_cov: dict[str, Any] = {}
    alpha_bonf = 0.05 / len(coverages)  # MAM-01 simultaneous union-bound alpha_i = 0.0125!
    for c in coverages:
        k = max(1, min(n, int(round(c * n))))
        sel_o = np.zeros(n, dtype=bool)
        sel_b = np.zeros(n, dtype=bool)
        sel_o[np.argsort(-obs_scores, kind="mergesort")[:k]] = True
        sel_b[np.argsort(-base_scores, kind="mergesort")[:k]] = True

        err_o = sel_o & (correct == 0)
        err_b = sel_b & (correct == 0)
        # Positive delta_i = baseline made an accepted error that obs avoided!
        delta_i = err_b.astype(np.int64) - err_o.astype(np.int64)
        only_obs_caught = int(np.sum(delta_i == 1))
        only_base_caught = int(np.sum(delta_i == -1))
        disc = only_obs_caught + only_base_caught
        p_mcnemar_2s = float(binomtest(only_obs_caught, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
        p_mcnemar_1s = float(binomtest(only_obs_caught, disc, 0.5, alternative="greater").pvalue) if disc > 0 else 1.0

        cond_risk_o = float(np.sum(err_o) / k)
        cond_risk_b = float(np.sum(err_b) / k)
        cond_red = cond_risk_b - cond_risk_o
        uncond_red = float(np.mean(delta_i))

        # Paired root-level bootstrap on fixed-selection paired error reduction + MAM-01 union-bound lower bound!
        boot_cond_red = np.sum(delta_i[boot_idx], axis=1) / float(k)
        by_cov[f"{int(round(c*100))}pct"] = {
            "k_selected": k,
            "cond_risk_obs": round(cond_risk_o, 6),
            "cond_risk_base": round(cond_risk_b, 6),
            "cond_risk_reduction_pos_better": round(cond_red, 6),
            "cond_risk_reduction_ci95": [
                round(float(np.quantile(boot_cond_red, 0.025)), 6),
                round(float(np.quantile(boot_cond_red, 0.975)), 6),
            ],
            "mam01_simultaneous_lcb_9875": round(float(np.quantile(boot_cond_red, alpha_bonf)), 6),
            "uncond_fa_reduction_pos_better": round(uncond_red, 6),
            "only_obs_caught_errors": only_obs_caught,
            "only_base_caught_errors": only_base_caught,
            "mcnemar_exact_p_2sided": round(p_mcnemar_2s, 6),
            "mcnemar_exact_p_1sided": round(p_mcnemar_1s, 6),
        }

    return {
        "delta_auroc_boot_mean": round(float(np.mean(d_auc)), 5) if d_auc else None,
        "delta_auroc_ci95": [round(float(np.quantile(d_auc, 0.025)), 5), round(float(np.quantile(d_auc, 0.975)), 5)] if d_auc else None,
        "delta_aurc_red_boot_mean": round(float(np.mean(d_aurc)), 5) if d_aurc else None,
        "delta_aurc_red_ci95": [round(float(np.quantile(d_aurc, 0.025)), 5), round(float(np.quantile(d_aurc, 0.975)), 5)] if d_aurc else None,
        "by_matched_coverage": by_cov,
    }


def evaluate_split(
    split_name: str,
    ckpt_meta: dict[str, Any],
    cal_model: dict[str, Any],
    H_cal_44: np.ndarray,
    H_cal_exits: np.ndarray,
    H_cal_final: np.ndarray,
    cal_conf_margin_tf: np.ndarray,
    H_ev_44: np.ndarray,
    H_ev_exits: np.ndarray,
    H_ev_final: np.ndarray,
    r_ans: np.ndarray,
    eval_records: list[dict[str, Any]],
    latency_stats: dict[str, Any],
    parity_audit: dict[str, Any],
    primary_candidate_for_preflight: str = "combo_conf_plus_late_agree",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Evaluate a labeled split (`dev` or `conf`) strictly using calibration-only parameters."""
    t_obs0 = time.perf_counter()
    n_cal = H_cal_final.shape[0]
    n_ev = H_ev_final.shape[0]
    correct = np.array([1 if r["exact_free"] else 0 for r in eval_records], dtype=np.int64)
    families = [r["family"] for r in eval_records]
    conf_margin_tf = np.array([float(r["margin_tf"]) for r in eval_records], dtype=np.float64)
    conf_margin_top12 = np.array([float(r["margin_top12"]) for r in eval_records], dtype=np.float64)
    conf_p_top1 = np.array([float(r["p_top1"]) for r in eval_records], dtype=np.float64)
    conf_p_bin = np.array([float(r["p_pred_binary"]) for r in eval_records], dtype=np.float64)
    conf_neg_ent = np.array([-float(r["entropy_full"]) for r in eval_records], dtype=np.float64)

    # Canonical features & predictors
    feats_ev = _compute_raw_features(
        H_ev_44, H_ev_exits, H_ev_final, conf_margin_tf, r_ans,
        cal_model["mu0"], cal_model["mu1"], cal_model["sig_0"], cal_model["sig_1"], cal_model["sig_f"],
        cal_model["sig_del"], cal_model["beta_10"], cal_model["sig_dark"],
        cal_model["mu_Z"], cal_model["sig_Z_visit"], cal_model["U_z"], cal_model["L_z"],
    )
    preds_ev = _assemble_predictors(feats_ev, cal_model["scalers"])
    preds_ev["conf_margin_top12"] = conf_margin_top12
    preds_ev["conf_p_top1"] = conf_p_top1
    preds_ev["conf_neg_entropy"] = conf_neg_ent

    # GL_3072 invariance audit + O(3072) coordinate sham (strictly separate Layer 1!)
    cal_stack = np.concatenate([H_cal_44, H_cal_exits, H_cal_final[:, None, :]], axis=1)
    ev_stack = np.concatenate([H_ev_44, H_ev_exits, H_ev_final[:, None, :]], axis=1)
    combo = np.concatenate([cal_stack, ev_stack], axis=0)
    combo_g, r_g = apply_block_gl_gauge(combo, r_ans, seed=202605)
    combo_q, r_q = apply_block_orth_sham(combo, r_ans, seed=999905)

    cal_g = fit_calibration_model(combo_g[:n_cal, :44, :], combo_g[:n_cal, 44:46, :], combo_g[:n_cal, 46, :], cal_conf_margin_tf, r_g)
    feats_g = _compute_raw_features(
        combo_g[n_cal:, :44, :], combo_g[n_cal:, 44:46, :], combo_g[n_cal:, 46, :], conf_margin_tf, r_g,
        cal_g["mu0"], cal_g["mu1"], cal_g["sig_0"], cal_g["sig_1"], cal_g["sig_f"],
        cal_g["sig_del"], cal_g["beta_10"], cal_g["sig_dark"],
        cal_g["mu_Z"], cal_g["sig_Z_visit"], cal_g["U_z"], cal_g["L_z"],
    )
    preds_g = _assemble_predictors(feats_g, cal_g["scalers"])

    cal_q = fit_calibration_model(combo_q[:n_cal, :44, :], combo_q[:n_cal, 44:46, :], combo_q[:n_cal, 46, :], cal_conf_margin_tf, r_q)
    feats_q = _compute_raw_features(
        combo_q[n_cal:, :44, :], combo_q[n_cal:, 44:46, :], combo_q[n_cal:, 46, :], conf_margin_tf, r_q,
        cal_q["mu0"], cal_q["mu1"], cal_q["sig_0"], cal_q["sig_1"], cal_q["sig_f"],
        cal_q["sig_del"], cal_q["beta_10"], cal_q["sig_dark"],
        cal_q["mu_Z"], cal_q["sig_Z_visit"], cal_q["U_z"], cal_q["L_z"],
    )
    preds_q = _assemble_predictors(feats_q, cal_q["scalers"])

    observer_wall_s = time.perf_counter() - t_obs0

    def _rel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.abs(a - b) / np.maximum(np.abs(a), 1e-12)

    err_intr_late = _rel(preds_ev["intr_late_agree"], preds_g["intr_late_agree"])
    err_intr_combo = _rel(preds_ev["combo_conf_plus_late_agree"], preds_g["combo_conf_plus_late_agree"])
    err_intr_full = _rel(preds_ev["combo_conf_plus_intr_full"], preds_g["combo_conf_plus_intr_full"])
    err_intr_maha = _rel(preds_ev["intr_pos_traj_maha"], preds_g["intr_pos_traj_maha"])
    err_sham_orth = _rel(preds_ev["combo_conf_plus_intr_full"], preds_q["combo_conf_plus_intr_full"])
    err_eucl_norm = _rel(feats_ev["eucl_exit_norm"], feats_g["eucl_exit_norm"])
    err_eucl_delta = _rel(feats_ev["eucl_loop_delta"], feats_g["eucl_loop_delta"])
    ridge_can = np.abs(H_ev_final @ r_ans) / math.sqrt(max(cal_model["ridge_var_f"], 1e-12))
    ridge_g = np.abs(combo_g[n_cal:, 46, :] @ r_g) / math.sqrt(max(cal_g["ridge_var_f"], 1e-12))
    err_ridge = _rel(ridge_can, ridge_g)
    schur_rel = abs(cal_model["s_dark"] - cal_g["s_dark"]) / max(abs(cal_model["s_dark"]), 1e-12)

    layer1_inv = {
        "note": "NON_COMPENSATORY: Layer 1 geometric invariance NEVER overrides Layer 3 reliability or calibration failure (MAM-01).",
        "gl3072_max_rel_err": {
            "intr_late_agree": float(np.max(err_intr_late)),
            "intr_pos_traj_maha": float(np.max(err_intr_maha)),
            "combo_conf_plus_late_agree": float(np.max(err_intr_combo)),
            "combo_conf_plus_intr_full": float(np.max(err_intr_full)),
            "schur_dark_var": float(schur_rel),
            "orthogonal_sham_o3072": float(np.max(err_sham_orth)),
        },
        "euclidean_and_ridge_breakdown": {
            "eucl_exit_norm_median_rel_err": round(float(np.median(err_eucl_norm)), 6),
            "eucl_loop_delta_median_rel_err": round(float(np.median(err_eucl_delta)), 6),
            "ad_hoc_ridge_median_rel_err": round(float(np.median(err_ridge)), 6),
        },
    }

    # --- Per-predictor uncollapsed metrics (matched coverage, matched risk, cal-frozen quantiles, paired vs conf) ---
    predictor_results: dict[str, Any] = {}
    for pname, arr in sorted(preds_ev.items()):
        auc = binary_auroc(arr, correct)
        by_fam = {}
        for fam in ("arithmetic", "logic", "state_tracking"):
            m = np.array([f == fam for f in families])
            a_f = binary_auroc(arr[m], correct[m])
            by_fam[fam] = round(a_f, 4) if a_f is not None else None
        curve = _selective_curve_uncollapsed(arr, correct)

        # Calibration-frozen out-of-sample quantile operating points (for predictors calibrated on `cal`)
        cal_frozen_ops: dict[str, Any] = {}
        if pname in cal_model["cal_quantiles"]:
            for cov_k, tau in cal_model["cal_quantiles"][pname].items():
                sel = arr >= tau
                m_acc = int(np.sum(sel))
                k_fa = int(np.sum(sel & (correct == 0)))
                cal_frozen_ops[cov_k] = {
                    "cal_threshold": round(tau, 5),
                    "realized_coverage": cp95_stats(m_acc, n_ev),
                    "unconditional_false_accept": cp95_stats(k_fa, n_ev),
                    "conditional_risk_given_accept": cp95_stats(k_fa, m_acc),
                }

        paired = _paired_vs_baseline(arr, conf_margin_tf, correct) if pname != "conf_margin_tf" else None
        predictor_results[pname] = {
            "auroc": round(auc, 4) if auc is not None else None,
            "auroc_by_family": by_fam,
            "aurc": curve["aurc"],
            "risk_at_matched_coverage": curve["risk_at_matched_coverage"],
            "coverage_at_matched_risk": curve["coverage_at_matched_risk"],
            "cal_frozen_quantile_operating_points": cal_frozen_ops,
            "paired_vs_conf_margin_tf": paired,
        }

    # --- Matched Permuted-Intrinsic Sham for Selective Reliability (item-specificity test!) ---
    rng_sh = np.random.default_rng(20260555)
    perm_idx = rng_sh.permutation(n_ev)
    combo_perm_late = (
        0.50 * _z(feats_ev["conf_margin_tf"], cal_model["scalers"], "conf_margin_tf")
        + 0.50 * _z(feats_ev["intr_late_agree"][perm_idx], cal_model["scalers"], "intr_late_agree")
    )
    combo_perm_full = (
        0.40 * _z(feats_ev["conf_margin_tf"], cal_model["scalers"], "conf_margin_tf")
        + 0.35 * _z(feats_ev["intr_late_agree"][perm_idx], cal_model["scalers"], "intr_late_agree")
        + 0.15 * _z(feats_ev["intr_pos_traj_maha"][perm_idx], cal_model["scalers"], "intr_pos_traj_maha")
        + 0.10 * _z(feats_ev["intr_loop_consensus"][perm_idx], cal_model["scalers"], "intr_loop_consensus")
    )
    perm_sham_comparison = {
        "combo_conf_plus_late_agree_vs_permuted_sham": _paired_vs_baseline(
            preds_ev["combo_conf_plus_late_agree"], combo_perm_late, correct, seed=20260561
        ),
        "combo_conf_plus_intr_full_vs_permuted_sham": _paired_vs_baseline(
            preds_ev["combo_conf_plus_intr_full"], combo_perm_full, correct, seed=20260562
        ),
        "intr_late_agree_vs_permuted_late_agree": _paired_vs_baseline(
            preds_ev["intr_late_agree"], feats_ev["intr_late_agree"][perm_idx], correct, seed=20260563
        ),
    }

    # --- Tri-State Fail-Closed UNKNOWN Gate (with BOTH unconditional FA & conditional risk CP95!) ---
    m_floor = cal_model["m_cal_f_q25"]
    maha_lim = cal_model["maha_cal_q95"]
    tristate_verdicts: list[str] = []
    for i in range(n_ev):
        if feats_ev["intr_pos_traj_maha"][i] > maha_lim:
            tristate_verdicts.append("UNKNOWN_TRAJECTORY_OUT_OF_SUPPORT")
        elif feats_ev["intr_loop_agree_sign"][i] < 0.5:
            tristate_verdicts.append("UNKNOWN_CROSS_LOOP_DISAGREEMENT")
        elif feats_ev["intr_margin_z"][i] < m_floor:
            tristate_verdicts.append("UNKNOWN_MARGIN_BELOW_CAL_FLOOR")
        else:
            tristate_verdicts.append("CERTIFIED_RELIABLE")
    is_cert = np.array([v == "CERTIFIED_RELIABLE" for v in tristate_verdicts])
    n_cert = int(np.sum(is_cert))
    n_unk = n_ev - n_cert
    n_fa = int(np.sum(is_cert & (correct == 0)))
    n_err_tot = int(np.sum(correct == 0))
    n_corr_abs = int(np.sum((~is_cert) & (correct == 0)))
    unk_breakdown: dict[str, int] = {}
    for v in tristate_verdicts:
        if v.startswith("UNKNOWN"):
            unk_breakdown[v] = unk_breakdown.get(v, 0) + 1

    tristate_gate = {
        "coverage": cp95_stats(n_cert, n_ev),
        "conservative_unknown": cp95_stats(n_unk, n_ev),
        "unconditional_false_accept": cp95_stats(n_fa, n_ev),
        "conditional_risk_given_accept": cp95_stats(n_fa, n_cert),
        "correct_abstention_on_errors": cp95_stats(n_corr_abs, n_err_tot),
        "abstained_error_rate": cp95_stats(n_corr_abs, n_unk),
        "unknown_reason_breakdown": unk_breakdown,
    }

    # --- Calibration (Brier / 10-bin ECE) + Matched Permuted Shams ---
    p_loop_att = np.where(feats_ev["intr_loop_agree_sign"] >= 0.5, conf_p_bin, 0.5 + 0.5 * (conf_p_bin - 0.5))
    p_loop_sham = np.where(feats_ev["intr_loop_agree_sign"][perm_idx] >= 0.5, conf_p_bin, 0.5 + 0.5 * (conf_p_bin - 0.5))
    p_late_att = 0.5 + feats_ev["intr_late_agree"] * (conf_p_bin - 0.5)
    p_late_sham = 0.5 + feats_ev["intr_late_agree"][perm_idx] * (conf_p_bin - 0.5)
    calibration_block = {
        "output_binary_prob": compute_ece_brier(conf_p_bin, correct),
        "output_full_vocab_p1": compute_ece_brier(conf_p_top1, correct),
        "intrinsic_loop_attenuated_prob": compute_ece_brier(p_loop_att, correct),
        "sham_permuted_loop_prob": compute_ece_brier(p_loop_sham, correct),
        "intrinsic_late_attenuated_prob": compute_ece_brier(p_late_att, correct),
        "sham_permuted_late_prob": compute_ece_brier(p_late_sham, correct),
    }

    # --- Official EvalMath@98008b65 Preflight Payloads (4 Strictly Separated Claim Lanes) ---
    cid = ckpt_meta["checkpoint_id"].upper()
    preflights: dict[str, dict[str, Any]] = {}

    # 1. Layer-1 Geometric Invariance preflight
    pf_inv_rows = []
    for i in range(n_ev):
        eff = max(-1.0, min(1.0, min(1.0, float(err_eucl_delta[i])) - min(1.0, float(err_intr_full[i]))))
        shm = min(1.0, float(err_sham_orth[i]))
        pf_inv_rows.append({
            "unit_id": eval_records[i]["root_id"],
            "paired_effect": f"{round(eff * 1_000_000)}/1000000",
            "sham_effects": [f"{round(shm * 1_000_000)}/1000000"],
        })
    preflights["invariance"] = _pf_envelope(
        f"BPD-GAUGE-05-{cid}-{split_name.upper()}-INVARIANCE-N{n_ev}",
        pf_inv_rows, n_ev, min_eff="1/20", target="1/10", planned_comp=4,
    )

    # 2 & 3. Layer-3A (Selective Ranking Utility) & Layer-3B (Discrete Matched-Cov 60% Error Reduction)
    # Emit for all 3 primary preregistered candidates with planned_comparisons=12 (3 candidates x 4 coverages)!
    r_conf = _cal_cdf_rank(conf_margin_tf, cal_model["cal_sorted_preds"]["conf_margin_tf"])
    u_conf = np.where(correct == 1, r_conf, 1.0 - r_conf)
    k60 = max(1, min(n_ev, int(round(0.60 * n_ev))))
    sel_conf60 = np.zeros(n_ev, dtype=bool)
    sel_conf60[np.argsort(-conf_margin_tf, kind="mergesort")[:k60]] = True

    for cand_name in ("intr_late_agree", "combo_conf_plus_late_agree", "combo_conf_plus_intr_full"):
        r_cand = _cal_cdf_rank(preds_ev[cand_name], cal_model["cal_sorted_preds"][cand_name])
        r_cand_q = _cal_cdf_rank(preds_q[cand_name], cal_q["cal_sorted_preds"][cand_name])
        u_cand = np.where(correct == 1, r_cand, 1.0 - r_cand)
        u_cand_q = np.where(correct == 1, r_cand_q, 1.0 - r_cand_q)
        pf_selrank_rows = []
        for i in range(n_ev):
            eff = max(-1.0, min(1.0, float(u_cand[i] - u_conf[i])))
            shm = max(-1.0, min(1.0, float(u_cand[i] - u_cand_q[i])))
            pf_selrank_rows.append({
                "unit_id": eval_records[i]["root_id"],
                "paired_effect": f"{round(eff * 1_000_000)}/1000000",
                "sham_effects": [f"{round(shm * 1_000_000)}/1000000"],
            })
        preflights[f"selrank_{cand_name}"] = _pf_envelope(
            f"BPD-GAUGE-05-{cid}-{split_name.upper()}-SELRANK-{cand_name.upper()}-N{n_ev}",
            pf_selrank_rows, n_ev, min_eff="1/20", target="1/10", planned_comp=12,
        )

        sel_cand60 = np.zeros(n_ev, dtype=bool)
        sel_cand60[np.argsort(-preds_ev[cand_name], kind="mergesort")[:k60]] = True
        sel_cand60_q = np.zeros(n_ev, dtype=bool)
        sel_cand60_q[np.argsort(-preds_q[cand_name], kind="mergesort")[:k60]] = True
        pf_sel60_rows = []
        for i in range(n_ev):
            e_c = 1 if (sel_conf60[i] and correct[i] == 0) else 0
            e_o = 1 if (sel_cand60[i] and correct[i] == 0) else 0
            e_q = 1 if (sel_cand60_q[i] and correct[i] == 0) else 0
            pf_sel60_rows.append({
                "unit_id": eval_records[i]["root_id"],
                "paired_effect": f"{e_c - e_o}",
                "sham_effects": [f"{e_o - e_q}"],
            })
        preflights[f"selrisk60_{cand_name}"] = _pf_envelope(
            f"BPD-GAUGE-05-{cid}-{split_name.upper()}-SELRISK60-{cand_name.upper()}-N{n_ev}",
            pf_sel60_rows, n_ev, min_eff="3/100", target="6/100", planned_comp=12,
        )

    # 4. Layer-3C Calibration Brier Improvement vs output_binary_prob (with matched permuted-loop sham!)
    pf_brier_rows = []
    for i in range(n_ev):
        y_i = float(correct[i])
        bc = (float(conf_p_bin[i]) - y_i) ** 2
        bi = (float(p_late_att[i]) - y_i) ** 2
        bs = (float(p_late_sham[i]) - y_i) ** 2
        eff = max(-1.0, min(1.0, bc - bi))
        shm = max(-1.0, min(1.0, bc - bs))
        pf_brier_rows.append({
            "unit_id": eval_records[i]["root_id"],
            "paired_effect": f"{round(eff * 1_000_000)}/1000000",
            "sham_effects": [f"{round(shm * 1_000_000)}/1000000"],
        })
    preflights["brier_vs_conf_permsham"] = _pf_envelope(
        f"BPD-GAUGE-05-{cid}-{split_name.upper()}-BRIER-LATE-ATT-N{n_ev}",
        pf_brier_rows, n_ev, min_eff="1/20", target="1/10", planned_comp=4,
    )

    # Latency & overhead budget check
    obs_ms = 1000.0 * observer_wall_s / n_ev
    prefill_ms = float(latency_stats["prefill_ms_per_eval_root"])
    overhead_pct = 100.0 * obs_ms / max(prefill_ms, 1e-9)
    latency_out = {
        **latency_stats,
        "observer_analysis_total_s": round(observer_wall_s, 4),
        "observer_overhead_ms_per_root": round(obs_ms, 3),
        "observer_overhead_pct_of_prefill": round(overhead_pct, 3),
        "within_matched_budget_floor": bool(overhead_pct <= 15.0 and obs_ms <= 150.0),
    }

    # --- Baseline competence & full report ---
    n_fmt = sum(1 for r in eval_records if r["format_ok"])
    report = {
        "schema": "bpd-gauge-05-split-evaluation/v1",
        "split": split_name,
        "checkpoint": ckpt_meta,
        "pooling_disclosure": "Single frozen checkpoint and single split ONLY; NEVER pooled across checkpoints, visits, or splits.",
        "calibration_parity_audit": parity_audit,
        "calibration_diagnostics_readout_blind": cal_model["diagnostics"],
        "baseline_competence": {
            "n_roots": n_ev,
            "format_compliance": cp95_stats(n_fmt, n_ev),
            "overall_accuracy": cp95_stats(int(np.sum(correct)), n_ev),
            "full_coverage_risk": cp95_stats(int(np.sum(correct == 0)), n_ev),
            "accuracy_by_family": {
                fam: cp95_stats(int(np.sum(correct[[f == fam for f in families]])), sum(1 for f in families if f == fam))
                for fam in ("arithmetic", "logic", "state_tracking")
            },
        },
        "layer1_proven_gl3072_invariance": layer1_inv,
        "layer3_predictors": predictor_results,
        "layer3_permuted_sham_specificity": perm_sham_comparison,
        "layer3_tristate_unknown_gate": tristate_gate,
        "layer3_calibration_brier_ece": calibration_block,
        "latency": latency_out,
        "eval_records_summary": eval_records,
    }
    return report, preflights


def _pf_envelope(
    exp_id: str,
    rows: list[dict[str, Any]],
    n_conf: int,
    min_eff: str,
    target: str,
    planned_comp: int,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment_id": exp_id,
        "independent_unit": "sealed_fresh_task_root",
        "alpha": "1/20",
        "scientific_min_effect": min_eff,
        "target_effect": target,
        "measurement_resolution": "1/1000",
        "sham_quantile": "19/20",
        "sham_confidence": "19/20",
        "planned_comparisons": planned_comp,
        "confirm_units_planned": n_conf,
        "pilot_from_development_only": True,
        "units_independent": True,
        "heldout_sealed": True,
        "pilot": rows,
    }


def evaluate_mam01_assurance_gate(
    dev_report: dict[str, Any],
    preflight_outputs: dict[str, dict[str, Any]],
    candidate_names: tuple[str, ...] = (
        "intr_late_agree",
        "intr_late_margin_trend",
        "intr_recurrent_only",
        "combo_conf_plus_late_agree",
        "combo_conf_plus_intr_full",
        "intr_combined_g04_legacy",
    ),
) -> dict[str, Any]:
    """MAM-01 non-compensatory assurance evaluation & HOLD vs ADVANCE_TO_CONFIRMATION decision."""
    parity_ok = bool(dev_report["calibration_parity_audit"]["all_parity_gates_passed"])
    budget_ok = bool(dev_report["latency"]["within_matched_budget_floor"])
    inv_err = dev_report["layer1_proven_gl3072_invariance"]["gl3072_max_rel_err"]
    geom_ok = bool(
        max(inv_err["intr_late_agree"], inv_err["combo_conf_plus_late_agree"], inv_err["combo_conf_plus_intr_full"]) < 1e-9
        and preflight_outputs["invariance"]["verdict"] == "READY_FOR_CONFIRMATION"
    )
    brier_pf_ok = preflight_outputs["brier_vs_conf_permsham"]["verdict"] == "READY_FOR_CONFIRMATION"

    # Evaluate every preregistered candidate on MAM-01 non-compensatory selective-reliability coordinates
    cand_table: dict[str, Any] = {}
    qualifying_candidates: list[str] = []
    for cname in candidate_names:
        pr = dev_report["layer3_predictors"][cname]
        paired = pr["paired_vs_conf_margin_tf"]
        by_cov = paired["by_matched_coverage"]
        best_cov = max(("50pct", "60pct", "70pct", "80pct"), key=lambda k: by_cov[k]["cond_risk_reduction_pos_better"])
        best_red = by_cov[best_cov]["cond_risk_reduction_pos_better"]
        best_lcb = by_cov[best_cov]["mam01_simultaneous_lcb_9875"]
        aurc_red_ci = paired["delta_aurc_red_ci95"]
        sham_key = {
            "combo_conf_plus_late_agree": "combo_conf_plus_late_agree_vs_permuted_sham",
            "combo_conf_plus_intr_full": "combo_conf_plus_intr_full_vs_permuted_sham",
            "intr_late_agree": "intr_late_agree_vs_permuted_late_agree",
        }.get(cname)
        sham_beats = None
        if sham_key is not None:
            sp = dev_report["layer3_permuted_sham_specificity"][sham_key]
            sham_beats = bool((sp["delta_aurc_red_boot_mean"] or 0.0) > 0.0 and (sp["delta_auroc_boot_mean"] or 0.0) > 0.0)

        pf_sr = preflight_outputs.get(f"selrank_{cname}", {}).get("verdict")
        pf_r60 = preflight_outputs.get(f"selrisk60_{cname}", {}).get("verdict")
        pf_any_ready = (pf_sr == "READY_FOR_CONFIRMATION") or (pf_r60 == "READY_FOR_CONFIRMATION")

        meets_5pp_useful = best_red >= 0.05
        meets_simult_lcb = best_lcb > 0.0
        meets_aurc_ci = bool(aurc_red_ci is not None and aurc_red_ci[0] > 0.0)
        clears_all_selective = bool(
            parity_ok and budget_ok and geom_ok
            and pf_any_ready
            and meets_5pp_useful
            and (meets_simult_lcb or meets_aurc_ci)
            and (sham_beats is not False)
        )
        if clears_all_selective:
            qualifying_candidates.append(cname)
        cand_table[cname] = {
            "auroc": pr["auroc"],
            "aurc": pr["aurc"],
            "delta_auroc_vs_conf_mean": paired["delta_auroc_boot_mean"],
            "delta_aurc_red_vs_conf_ci95": aurc_red_ci,
            "best_useful_coverage": best_cov,
            "best_cond_risk_reduction_vs_conf": best_red,
            "best_mam01_simultaneous_lcb_9875": best_lcb,
            "beats_permuted_sham": sham_beats,
            "evalmath_selrank_verdict": pf_sr,
            "evalmath_selrisk60_verdict": pf_r60,
            "meets_5pp_floor": meets_5pp_useful,
            "meets_simultaneous_lcb_gt0": meets_simult_lcb,
            "meets_aurc_ci95_gt0": meets_aurc_ci,
            "clears_selective_promotion_gate": clears_all_selective,
        }

    decision = "ADVANCE_TO_CONFIRMATION" if qualifying_candidates else "HOLD"
    return {
        "schema": "bpd-gauge-05-mam01-assurance-gate/v1",
        "mam01_anchor": "MoralityLabAI/EvalMath@98008b65123f2632f3979849d2bc36db05352c18",
        "hard_feasibility": {
            "calibration_parity_passed": parity_ok,
            "matched_budget_passed": budget_ok,
        },
        "claim_local_gates": {
            "layer1_geometric_invariance": "PASS" if geom_ok else "FAIL",
            "evalmath_verdicts": {k: v["verdict"] for k, v in sorted(preflight_outputs.items())},
            "calibration_claim_verdict": "PASS" if brier_pf_ok else "HOLD_BLOCKED_BY_SHAM_OR_FLOOR",
        },
        "non_compensatory_disclosure": "Layer 1 geometric invariance PASS never overrides Layer 3 reliability or calibration HOLD/BLOCKED.",
        "candidate_assurance_vectors": cand_table,
        "qualifying_selective_candidates": qualifying_candidates,
        "confirmation_gate_decision": decision,
        "confirmation_split_action": (
            f"UNLOCK_CONF_ONCE_FOR:{','.join(qualifying_candidates)}"
            if decision == "ADVANCE_TO_CONFIRMATION"
            else "KEEP_CONF_SEALED_UNOPENED_HOLD"
        ),
    }
