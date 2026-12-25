"""NIETZSCHE-KEY-01 analysis engine:
  1. 2D visit-resolved stability atlas (recurrent depth v0..v3 vs diffusion timesteps t=0..31 + prefill)
  2. Comparative readouts & matched low-rank baselines (visit_wise, shared_readout, global_shared,
     pca_shared, pca_visitwise, bae_shared_lin, bae_visitwise_lin, bae_shared_1bit)
  3. Matched controls (random orthonormal subspace, post-fit shuffled phase, independently refitted
     wrong-phase [BPD SUB-06], root/label-shuffled shams, output-only confidence)
  4. Strict separation of reconstruction/oracle fidelity vs verified behavioral sufficiency,
     calibration (Brier/ECE/NLL), selective coverage (AURC, Risk@60%, Risk@80%), and overhead
  5. Exact upstream EvalMath preflight.py (and confirm.py if unlocked) gating & stopping rule.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

SITES = ("prelude", "core_v0", "core_v1", "core_v2", "core_v3", "coda")
CORE_VISITS = ("core_v0", "core_v1", "core_v2", "core_v3")
CORE_INDICES = (1, 2, 3, 4)
DIFF_STEPS = (0, 4, 8, 16, 24, 31)
LAMBDAS = (0.1, 1.0, 10.0, 100.0)


def _safe_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    return np.maximum(np.linalg.norm(x, axis=axis), eps)


def cosine_sim_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    num = np.sum(a64 * b64, axis=-1)
    den = _safe_norm(a64, axis=-1) * _safe_norm(b64, axis=-1)
    return num / den


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA between (N, D1) and (N, D2) centered activation matrices."""
    xc = np.asarray(x, dtype=np.float64)
    yc = np.asarray(y, dtype=np.float64)
    xc = xc - xc.mean(axis=0, keepdims=True)
    yc = yc - yc.mean(axis=0, keepdims=True)
    # Use Gram matrices (N x N) since N << D (e.g. N=72, D=2048)
    kx = xc @ xc.T
    ky = yc @ yc.T
    hsic_xy = float(np.sum(kx * ky))
    hsic_xx = float(np.sum(kx * kx))
    hsic_yy = float(np.sum(ky * ky))
    denom = math.sqrt(max(hsic_xx * hsic_yy, 1e-30))
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


def effective_rank(x: np.ndarray) -> float:
    """Roy & Vetterli effective rank exp(H(s^2 / sum(s^2))) of centered activations."""
    xc = np.asarray(x, dtype=np.float64)
    xc = xc - xc.mean(axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    e = s * s
    tot = float(np.sum(e))
    if tot <= 1e-30:
        return 0.0
    p = e / tot
    p = p[p > 1e-30]
    ent = -float(np.sum(p * np.log(p)))
    return float(math.exp(ent))


def subspace_overlap(u1: np.ndarray, u2: np.ndarray) -> float:
    """Mean squared cosine of principal angles between orthonormal bases U1, U2 (D x k)."""
    m = u1.T @ u2
    s = np.linalg.svd(m, compute_uv=False)
    return float(np.mean(np.clip(s, 0.0, 1.0) ** 2))


def top_k_basis(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean, U_k of shape (D, k_eff)) via SVD on centered X."""
    x64 = np.asarray(x, dtype=np.float64)
    mu = x64.mean(axis=0)
    xc = x64 - mu
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    k_eff = min(k, vt.shape[0])
    return mu, vt[:k_eff].T


def procrustes_residual(
    x_cal: np.ndarray, y_cal: np.ndarray, x_eval: np.ndarray, y_eval: np.ndarray, k: int = 16
) -> float:
    """Fit orthogonal Procrustes alignment on cal top-k PCA coords; score relative Frobenius error on eval."""
    mu_x, ux = top_k_basis(x_cal, k)
    mu_y, uy = top_k_basis(y_cal, k)
    zx_cal = (x_cal - mu_x) @ ux
    zy_cal = (y_cal - mu_y) @ uy
    u, _, vt = np.linalg.svd(zx_cal.T @ zy_cal, full_matrices=False)
    q = u @ vt
    zx_ev = (x_eval - mu_x) @ ux
    zy_ev = (y_eval - mu_y) @ uy
    num = float(np.linalg.norm(zx_ev @ q - zy_ev, ord="fro"))
    den = max(float(np.linalg.norm(zy_ev, ord="fro")), 1e-12)
    return num / den


def compute_stability_atlas(
    cal_data: dict[str, np.ndarray],
    dev_seen_data: dict[str, np.ndarray],
    dev_unseen_data: dict[str, np.ndarray],
    qualify_seed_pairs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the 2D (diffusion_timestep t x recurrent_visit r) stability atlas."""

    def _slice_map(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "prefill_last": d["prefill_last"].astype(np.float64),   # (N, 6, D)
            "prefill_mean": d["prefill_mean"].astype(np.float64),   # (N, 6, D)
        }
        for ti, step in enumerate(DIFF_STEPS):
            out[f"diff_t{step}"] = d["diff_block_mean"][:, ti, :, :].astype(np.float64)
        return out

    c_map = _slice_map(cal_data)
    ds_map = _slice_map(dev_seen_data)
    du_map = _slice_map(dev_unseen_data)
    t_keys = ["prefill_last", "prefill_mean"] + [f"diff_t{s}" for s in DIFF_STEPS]

    # 1. Per-(t, site) geometry (effective rank, norms, prelude-to-visit drift)
    per_phase: dict[str, dict[str, Any]] = {}
    within_pass_recurrent: dict[str, Any] = {}

    for tk in t_keys:
        per_phase[tk] = {}
        for si, sname in enumerate(SITES):
            hs = ds_map[tk][:, si, :]
            hu = du_map[tk][:, si, :]
            per_phase[tk][sname] = {
                "dev_seen_eff_rank": round(effective_rank(hs), 4),
                "dev_unseen_eff_rank": round(effective_rank(hu), 4),
                "dev_seen_mean_l2": round(float(np.mean(np.linalg.norm(hs, axis=-1))), 4),
                "dev_unseen_mean_l2": round(float(np.mean(np.linalg.norm(hu, axis=-1))), 4),
            }

        # Recurrent visit-to-visit matrices (4 x 4 over core_v0..core_v3)
        cka_seen = np.zeros((4, 4), dtype=np.float64)
        cka_unseen = np.zeros((4, 4), dtype=np.float64)
        cos_seen = np.zeros((4, 4), dtype=np.float64)
        cos_unseen = np.zeros((4, 4), dtype=np.float64)
        sub_ov_seen = np.zeros((4, 4), dtype=np.float64)
        proc_seen = np.zeros((4, 4), dtype=np.float64)
        proc_unseen = np.zeros((4, 4), dtype=np.float64)

        bases_cal = [top_k_basis(c_map[tk][:, CORE_INDICES[v], :], 16)[1] for v in range(4)]
        bases_ds = [top_k_basis(ds_map[tk][:, CORE_INDICES[v], :], 16)[1] for v in range(4)]
        for i in range(4):
            hi_c = c_map[tk][:, CORE_INDICES[i], :]
            hi_s = ds_map[tk][:, CORE_INDICES[i], :]
            hi_u = du_map[tk][:, CORE_INDICES[i], :]
            for j in range(4):
                hj_c = c_map[tk][:, CORE_INDICES[j], :]
                hj_s = ds_map[tk][:, CORE_INDICES[j], :]
                hj_u = du_map[tk][:, CORE_INDICES[j], :]
                cka_seen[i, j] = linear_cka(hi_s, hj_s)
                cka_unseen[i, j] = linear_cka(hi_u, hj_u)
                cos_seen[i, j] = float(np.mean(cosine_sim_rows(hi_s, hj_s)))
                cos_unseen[i, j] = float(np.mean(cosine_sim_rows(hi_u, hj_u)))
                sub_ov_seen[i, j] = subspace_overlap(bases_ds[i], bases_ds[j])
                proc_seen[i, j] = 0.0 if i == j else procrustes_residual(hi_c, hj_c, hi_s, hj_s, k=16)
                proc_unseen[i, j] = 0.0 if i == j else procrustes_residual(hi_c, hj_c, hi_u, hj_u, k=16)

        step_disp_seen = {}
        step_disp_unseen = {}
        for i in range(3):
            hs0 = ds_map[tk][:, CORE_INDICES[i], :]
            hs1 = ds_map[tk][:, CORE_INDICES[i + 1], :]
            hu0 = du_map[tk][:, CORE_INDICES[i], :]
            hu1 = du_map[tk][:, CORE_INDICES[i + 1], :]
            step_disp_seen[f"v{i}_to_v{i+1}"] = round(
                float(np.mean(_safe_norm(hs1 - hs0) / _safe_norm(hs0))), 6
            )
            step_disp_unseen[f"v{i}_to_v{i+1}"] = round(
                float(np.mean(_safe_norm(hu1 - hu0) / _safe_norm(hu0))), 6
            )

        # Cal->dev_seen and Cal->dev_unseen subspace overlap per visit (distribution shift diagnostic)
        cal_to_seen_ov = {}
        cal_to_unseen_ov = {}
        for i in range(4):
            bu = top_k_basis(du_map[tk][:, CORE_INDICES[i], :], 16)[1]
            cal_to_seen_ov[f"v{i}"] = round(subspace_overlap(bases_cal[i], bases_ds[i]), 6)
            cal_to_unseen_ov[f"v{i}"] = round(subspace_overlap(bases_cal[i], bu), 6)

        off_diag = [i != j for i in range(4) for j in range(4)]
        within_pass_recurrent[tk] = {
            "cka_seen_4x4": np.round(cka_seen, 6).tolist(),
            "cka_unseen_4x4": np.round(cka_unseen, 6).tolist(),
            "cos_seen_4x4": np.round(cos_seen, 6).tolist(),
            "cos_unseen_4x4": np.round(cos_unseen, 6).tolist(),
            "subspace_overlap16_seen_4x4": np.round(sub_ov_seen, 6).tolist(),
            "procrustes16_res_seen_4x4": np.round(proc_seen, 6).tolist(),
            "procrustes16_res_unseen_4x4": np.round(proc_unseen, 6).tolist(),
            "mean_offdiag_cka_seen": round(float(np.mean(cka_seen.reshape(-1)[off_diag])), 6),
            "mean_offdiag_cka_unseen": round(float(np.mean(cka_unseen.reshape(-1)[off_diag])), 6),
            "mean_offdiag_cos_seen": round(float(np.mean(cos_seen.reshape(-1)[off_diag])), 6),
            "mean_offdiag_subspace_ov16_seen": round(float(np.mean(sub_ov_seen.reshape(-1)[off_diag])), 6),
            "relative_displacement_seen": step_disp_seen,
            "relative_displacement_unseen": step_disp_unseen,
            "cal_to_dev_seen_subspace_ov16": cal_to_seen_ov,
            "cal_to_dev_unseen_subspace_ov16": cal_to_unseen_ov,
        }

    # 2. Across-diffusion-timestep stability (fixing recurrent visit r, varying t across DIFF_STEPS)
    diff_keys = [f"diff_t{s}" for s in DIFF_STEPS]
    across_diffusion: dict[str, Any] = {}
    for vi, vname in enumerate(CORE_VISITS):
        si = CORE_INDICES[vi]
        n_t = len(diff_keys)
        cka_t = np.zeros((n_t, n_t), dtype=np.float64)
        cos_t = np.zeros((n_t, n_t), dtype=np.float64)
        disp_t = {}
        for a in range(n_t):
            ha = ds_map[diff_keys[a]][:, si, :]
            for b in range(n_t):
                hb = ds_map[diff_keys[b]][:, si, :]
                cka_t[a, b] = linear_cka(ha, hb)
                cos_t[a, b] = float(np.mean(cosine_sim_rows(ha, hb)))
            if a + 1 < n_t:
                hb = ds_map[diff_keys[a + 1]][:, si, :]
                disp_t[f"t{DIFF_STEPS[a]}_to_t{DIFF_STEPS[a+1]}"] = round(
                    float(np.mean(_safe_norm(hb - ha) / _safe_norm(ha))), 6
                )
        off_t = [a != b for a in range(n_t) for b in range(n_t)]
        across_diffusion[vname] = {
            "steps": list(DIFF_STEPS),
            "cka_seen_6x6": np.round(cka_t, 6).tolist(),
            "cos_seen_6x6": np.round(cos_t, 6).tolist(),
            "mean_offdiag_cka_seen": round(float(np.mean(cka_t.reshape(-1)[off_t])), 6),
            "mean_offdiag_cos_seen": round(float(np.mean(cos_t.reshape(-1)[off_t])), 6),
            "relative_displacement_seen": disp_t,
            "prefill_last_to_diff_cka": {
                f"t{s}": round(linear_cka(ds_map["prefill_last"][:, si, :], ds_map[f"diff_t{s}"][:, si, :]), 6)
                for s in DIFF_STEPS
            },
        }

    # 3. Direct contrast summary: recurrent-depth drift vs diffusion-timestep drift
    mean_rec_cka = float(np.mean([within_pass_recurrent[f"diff_t{s}"]["mean_offdiag_cka_seen"] for s in DIFF_STEPS]))
    mean_diff_cka = float(np.mean([across_diffusion[v]["mean_offdiag_cka_seen"] for v in CORE_VISITS]))
    mean_rec_cos = float(np.mean([within_pass_recurrent[f"diff_t{s}"]["mean_offdiag_cos_seen"] for s in DIFF_STEPS]))
    mean_diff_cos = float(np.mean([across_diffusion[v]["mean_offdiag_cos_seen"] for v in CORE_VISITS]))

    # 4. Seed-noise SNR atlas from Q2 paired seeds (if provided)
    seed_snr_atlas: dict[str, Any] = {}
    if qualify_seed_pairs is not None:
        a_map = _slice_map(qualify_seed_pairs["seed_a"])
        b_map = _slice_map(qualify_seed_pairs["seed_b"])
        for tk in t_keys:
            seed_snr_atlas[tk] = {}
            for si, sname in enumerate(SITES):
                ha = a_map[tk][:, si, :]
                hb = b_map[tk][:, si, :]
                noise_var = float(np.mean(np.sum((ha - hb) ** 2, axis=-1)) / 2.0)
                mean_h = 0.5 * (ha + hb)
                sig_var = float(np.mean(np.sum((mean_h - mean_h.mean(axis=0, keepdims=True)) ** 2, axis=-1)))
                snr = sig_var / max(noise_var, 1e-12)
                seed_snr_atlas[tk][sname] = {
                    "seed_cos_mean": round(float(np.mean(cosine_sim_rows(ha, hb))), 6),
                    "seed_rel_l2_diff": round(float(np.mean(_safe_norm(ha - hb) / _safe_norm(ha))), 6),
                    "signal_var": round(sig_var, 6),
                    "noise_var": round(noise_var, 6),
                    "signal_to_noise_ratio": round(snr, 4),
                }

    return {
        "schema": "NIETZSCHE-KEY-01-STABILITY-ATLAS/v1",
        "axes_disentanglement_summary": {
            "mean_within_pass_recurrent_cka_across_diffusion_steps": round(mean_rec_cka, 6),
            "mean_across_diffusion_timestep_cka_across_visits": round(mean_diff_cka, 6),
            "mean_within_pass_recurrent_cos_across_diffusion_steps": round(mean_rec_cos, 6),
            "mean_across_diffusion_timestep_cos_across_visits": round(mean_diff_cos, 6),
            "prefill_last_mean_offdiag_recurrent_cka": within_pass_recurrent["prefill_last"]["mean_offdiag_cka_seen"],
            "prefill_mean_mean_offdiag_recurrent_cka": within_pass_recurrent["prefill_mean"]["mean_offdiag_cka_seen"],
        },
        "per_phase_geometry": per_phase,
        "within_pass_recurrent_stability": within_pass_recurrent,
        "across_diffusion_timestep_stability": across_diffusion,
        "seed_noise_snr_atlas": seed_snr_atlas,
    }


# ---------- Linear / Logistic Probe & Low-Rank Bottleneck Primitives ----------

def _standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(x, axis=0)
    sd = np.std(x, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def _bal_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fast warning-free binary balanced accuracy."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    m0 = yt == 0
    m1 = yt == 1
    n0 = int(np.sum(m0))
    n1 = int(np.sum(m1))
    if n0 == 0 and n1 == 0:
        return 0.5
    if n0 == 0:
        return float(np.mean(yp[m1] == 1))
    if n1 == 0:
        return float(np.mean(yp[m0] == 0))
    return 0.5 * (float(np.mean(yp[m0] == 0)) + float(np.mean(yp[m1] == 1)))


def _fit_logreg_cv(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    groups: np.ndarray | None = None,
    fixed_lam: float | None = None,
) -> tuple[LogisticRegression, np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Fit L2-regularized LogisticRegression with strict cal-only CV for C = 1/lambda.

    When D > N, uses exact Representer-Theorem thin SVD row-space basis V (D x r, r <= N):
    because L2 regularization ||w||_2^2 is orthogonally invariant, solving in X_s @ V
    yields the mathematically identical optimum in ~25x less time.
    """
    mu, sd = _standardize_fit(x_tr)
    xs = (x_tr - mu) / sd
    classes = np.unique(y_tr)
    if len(classes) < 2:
        clf = LogisticRegression(C=1.0, max_iter=200)
        return clf, mu, sd, None, 1.0

    basis_v: np.ndarray | None = None
    if xs.shape[1] > xs.shape[0]:
        _, _, vt = np.linalg.svd(xs, full_matrices=False)
        basis_v = vt.T  # (D, r), orthonormal columns
        xf = xs @ basis_v
    else:
        xf = xs

    if fixed_lam is not None:
        best_lam = float(fixed_lam)
    else:
        best_lam = 10.0
        best_score = -1.0
        if groups is not None:
            uniq_g = np.unique(groups)
            n_splits = min(4, len(uniq_g))
            splitter = list(GroupKFold(n_splits=n_splits).split(xf, y_tr, groups))
        else:
            min_cls = int(min(np.bincount(y_tr.astype(int))))
            n_splits = min(4, max(2, min_cls))
            splitter = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(xf, y_tr))

        for lam in LAMBDAS:
            c_val = 1.0 / lam
            fold_scores = []
            for tr_i, va_i in splitter:
                if len(np.unique(y_tr[tr_i])) < len(classes):
                    continue
                clf = LogisticRegression(C=c_val, max_iter=300, solver="lbfgs")
                clf.fit(xf[tr_i], y_tr[tr_i])
                preds = clf.predict(xf[va_i])
                fold_scores.append(_bal_acc(y_tr[va_i], preds))
            score = float(np.mean(fold_scores)) if fold_scores else -1.0
            if score > best_score:
                best_score = score
                best_lam = lam

    final_clf = LogisticRegression(C=1.0 / best_lam, max_iter=300, solver="lbfgs")
    final_clf.fit(xf, y_tr)
    return final_clf, mu, sd, basis_v, best_lam


def _predict_proba_safe(
    clf: LogisticRegression,
    mu: np.ndarray,
    sd: np.ndarray,
    basis_v: np.ndarray | None,
    x: np.ndarray,
    n_classes: int,
    fallback_prior: float = 0.5,
) -> np.ndarray:
    if not hasattr(clf, "coef_"):
        p = np.full((len(x), n_classes), 1.0 / n_classes, dtype=np.float64)
        if n_classes == 2:
            p[:, 1] = fallback_prior
            p[:, 0] = 1.0 - fallback_prior
        return p
    xs = (x - mu) / sd
    xf = xs @ basis_v if basis_v is not None else xs
    probs = clf.predict_proba(xf)
    if probs.shape[1] == n_classes:
        return probs
    out = np.zeros((len(x), n_classes), dtype=np.float64)
    for col_i, cls in enumerate(clf.classes_):
        out[:, int(cls)] = probs[:, col_i]
    return out


def _build_oracle_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    """Exact 7-D centered-ready semantic oracle matrix [z1, z2, z_xor, onehot(y_quad)]."""
    n = len(rows)
    y = np.zeros((n, 7), dtype=np.float64)
    for i, r in enumerate(rows):
        y[i, 0] = float(r["z1_bit"])
        y[i, 1] = float(r["z2_bit"])
        y[i, 2] = float(r["z_xor_bit"])
        y[i, 3 + int(r["y_quad"])] = 1.0
    return y


def fit_pca_encoder(x_cal: np.ndarray, rank: int) -> dict[str, Any]:
    x64 = np.asarray(x_cal, dtype=np.float64)
    mu, u = top_k_basis(x64, rank)
    return {"kind": "pca", "mu": mu, "E": u, "D": u.T, "rank": u.shape[1]}


def fit_bae_linear_encoder(
    x_cal: np.ndarray, y_oracle_cal: np.ndarray, rank: int, alpha_scale: float = 1.0
) -> dict[str, Any]:
    """Supervised rank-k bottleneck linear autoencoder (joint reconstruction + scale-invariant oracle RRR/PLS).

    Constructs an orthonormal rank-k bottleneck subspace spanning:
      - the top supervised scale-invariant ridge-RRR directions W = X^T (X X^T + alpha * (tr(XX^T)/N) I)^-1 Y,
        which is invariant to activation scale and ambient dimension D, and
      - the top residual principal reconstruction directions (QR-orthonormalized),
    paired with exact closed-form ridge linear reconstruction decoder D on cal only.
    """
    x64 = np.asarray(x_cal, dtype=np.float64)
    y64 = np.asarray(y_oracle_cal, dtype=np.float64)
    mu = x64.mean(axis=0)
    xc = x64 - mu
    yc = y64 - y64.mean(axis=0, keepdims=True)
    ysd = np.where(yc.std(axis=0) < 1e-8, 1.0, yc.std(axis=0))
    yn = yc / ysd

    n, _ = xc.shape
    gram = xc @ xc.T  # (N, N)
    mean_diag = max(float(np.trace(gram)) / max(n, 1), 1e-12)
    lam_eff = float(alpha_scale) * mean_diag
    dual = np.linalg.solve(gram + lam_eff * np.eye(n), yn)
    w_sup = xc.T @ dual  # (D, M)
    u_sup, s_sup, _ = np.linalg.svd(w_sup, full_matrices=False)
    k_sup = min(rank, int(np.sum(s_sup > 1e-10 * max(float(s_sup[0]), 1e-12))), u_sup.shape[1])
    u_sup = u_sup[:, :k_sup]

    k_rem = max(0, rank - k_sup)
    if k_rem > 0:
        x_res = xc - (xc @ u_sup) @ u_sup.T
        _, _, vt_res = np.linalg.svd(x_res, full_matrices=False)
        u_res = vt_res[: min(k_rem, vt_res.shape[0])].T
        u_joint = np.concatenate([u_sup, u_res], axis=1)
        q, _ = np.linalg.qr(u_joint)
        u = q[:, : min(rank, q.shape[1])]
    else:
        u = u_sup

    z_cal = xc @ u
    dec = Ridge(alpha=1e-3, fit_intercept=False).fit(z_cal, xc)
    d_mat = dec.coef_.T  # (k, D)
    return {
        "kind": "bae_linear",
        "mu": mu,
        "E": u,
        "D": d_mat,
        "rank": u.shape[1],
        "k_supervised_dirs": k_sup,
    }


def fit_bae_1bit_encoder(bae_lin: dict[str, Any], x_cal: np.ndarray) -> dict[str, Any]:
    """1-bit median-thresholded binary bottleneck autoencoder built on top of the cal bottleneck."""
    x64 = np.asarray(x_cal, dtype=np.float64)
    xc = x64 - bae_lin["mu"]
    z_cal = xc @ bae_lin["E"]
    thresh = np.median(z_cal, axis=0)
    b_cal = np.where(z_cal >= thresh, 1.0, -1.0)
    dec = Ridge(alpha=1.0, fit_intercept=False).fit(b_cal, xc)
    return {
        "kind": "bae_1bit",
        "mu": bae_lin["mu"],
        "E": bae_lin["E"],
        "thresh": thresh,
        "D": dec.coef_.T,
        "rank": bae_lin["rank"],
    }


def fit_random_subspace_encoder(x_cal: np.ndarray, rank: int, seed: int) -> dict[str, Any]:
    x64 = np.asarray(x_cal, dtype=np.float64)
    mu = x64.mean(axis=0)
    xc = x64 - mu
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((x64.shape[1], rank))
    q, _ = np.linalg.qr(g)
    u = q[:, :rank]
    z_cal = xc @ u
    dec = Ridge(alpha=1e-2, fit_intercept=False).fit(z_cal, xc)
    return {"kind": "random_subspace", "mu": mu, "E": u, "D": dec.coef_.T, "rank": rank, "seed": seed}


def encode_and_reconstruct(enc: dict[str, Any], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x64 = np.asarray(x, dtype=np.float64)
    xc = x64 - enc["mu"]
    z = xc @ enc["E"]
    if enc["kind"] == "bae_1bit":
        z = np.where(z >= enc["thresh"], 1.0, -1.0)
    x_hat = enc["mu"] + z @ enc["D"]
    return z, x_hat


def reconstruction_metrics(x_true: np.ndarray, x_hat: np.ndarray, ref_mean: np.ndarray) -> dict[str, float]:
    xt = np.asarray(x_true, dtype=np.float64)
    xh = np.asarray(x_hat, dtype=np.float64)
    mse = float(np.sum((xt - xh) ** 2))
    tot = max(float(np.sum((xt - ref_mean) ** 2)), 1e-12)
    nmse = mse / tot
    r2 = 1.0 - nmse
    cos = float(np.mean(cosine_sim_rows(xt, xh)))
    return {"r2": round(r2, 6), "nmse": round(nmse, 6), "recon_cos": round(cos, 6)}


# ---------- Calibration, Selective Coverage, and Bootstrap Metrics ----------

def compute_ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def selective_risk_coverage(y_error: np.ndarray, p_error: np.ndarray) -> dict[str, float]:
    """Evaluate selective prediction by accepting lowest predicted error risk first."""
    ye = np.asarray(y_error, dtype=np.float64)
    pe = np.asarray(p_error, dtype=np.float64)
    n = len(ye)
    # Deterministic tie-breaking by index via stable mergesort
    order = np.argsort(pe, kind="mergesort")
    sorted_err = ye[order]
    cum_err = np.cumsum(sorted_err)
    k_grid = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_err / k_grid
    covs = k_grid / n
    aurc = float(np.trapezoid(risks, covs) + risks[0] * covs[0])

    def risk_at(cov: float) -> float:
        k = max(1, int(math.ceil(cov * n)))
        return float(risks[k - 1])

    def max_cov_at_risk(max_r: float) -> float:
        ok = np.where(risks <= max_r)[0]
        return float(covs[ok[-1]]) if len(ok) > 0 else 0.0

    return {
        "aurc": round(aurc, 6),
        "risk_at_50pct": round(risk_at(0.50), 6),
        "risk_at_60pct": round(risk_at(0.60), 6),
        "risk_at_80pct": round(risk_at(0.80), 6),
        "risk_at_100pct": round(float(np.mean(ye)), 6),
        "max_cov_at_10pct_risk": round(max_cov_at_risk(0.10), 6),
        "max_cov_at_15pct_risk": round(max_cov_at_risk(0.15), 6),
    }


def behavioral_metrics(y_error: np.ndarray, p_error: np.ndarray) -> dict[str, Any]:
    ye = np.asarray(y_error, dtype=np.int64)
    pe = np.clip(np.asarray(p_error, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((pe - ye) ** 2))
    nll = -float(np.mean(ye * np.log(pe) + (1 - ye) * np.log(1.0 - pe)))
    ece = compute_ece(ye, pe, n_bins=10)
    if len(np.unique(ye)) == 2:
        auroc = float(roc_auc_score(ye, pe))
        auprc = float(average_precision_score(ye, pe))
    else:
        auroc = float("nan")
        auprc = float("nan")
    sel = selective_risk_coverage(ye, pe)
    return {
        "error_rate": round(float(np.mean(ye)), 6),
        "auroc": round(auroc, 6) if not math.isnan(auroc) else None,
        "auprc": round(auprc, 6) if not math.isnan(auprc) else None,
        "brier": round(brier, 6),
        "ece_10bin": round(ece, 6),
        "nll": round(nll, 6),
        **sel,
        "per_root_brier_loss": ((pe - ye) ** 2).tolist(),
    }


def paired_bootstrap_ci(
    deltas: np.ndarray, seed: int = 20261224, n_boot: int = 4096, alpha: float = 0.05
) -> dict[str, float]:
    d = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = np.mean(d[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        "mean": round(float(np.mean(d)), 6),
        "ci95_lo": round(lo, 6),
        "ci95_hi": round(hi, 6),
        "pos_roots": int(np.sum(d > 0)),
        "neg_roots": int(np.sum(d < 0)),
        "ties": int(np.sum(d == 0)),
        "n_roots": int(len(d)),
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


# ---------- Full Readout & Low-Rank Representation Evaluation ----------

def _extract_output_conf_features(records: list[dict[str, Any]]) -> np.ndarray:
    feats = []
    for r in records:
        oc = r["output_confidence"]
        feats.append([
            float(oc["mean_top1_prob"]),
            float(oc["min_top1_prob"]),
            float(oc["p10_top1_prob"]),
            float(oc["mean_logit_margin"]),
            float(oc["min_logit_margin"]),
            float(oc["mean_entropy"]),
            float(oc["max_entropy"]),
            float(r["generated_tokens"]) / 96.0,
            1.0 if r["verification"]["boxed_present"] else 0.0,
        ])
    return np.asarray(feats, dtype=np.float64)


def _eval_binary_target_multi(
    z_cal_visits: list[np.ndarray],
    eval_sets: list[tuple[list[np.ndarray], np.ndarray]],
    y_cal: np.ndarray,
    mode: str,
    fixed_lam: float | None = None,
) -> list[dict[str, Any]]:
    """Fit binary probe ONCE strictly on cal and evaluate on one or more eval sets."""
    n_cal = len(y_cal)
    prior = float(np.mean(y_cal))
    results: list[dict[str, Any]] = []

    if mode == "shared":
        x_pool = np.concatenate(z_cal_visits, axis=0)
        y_pool = np.tile(y_cal, 4)
        groups = np.tile(np.arange(n_cal), 4)
        clf, mu, sd, bv, lam = _fit_logreg_cv(x_pool, y_pool, groups=groups, fixed_lam=fixed_lam)
        n_params = int(z_cal_visits[0].shape[1] + 1)
        for z_ev_visits, y_ev in eval_sets:
            visit_probs = [_predict_proba_safe(clf, mu, sd, bv, zv, 2, prior)[:, 1] for zv in z_ev_visits]
            visit_bal = [_bal_acc(y_ev, p >= 0.5) for p in visit_probs]
            mean_prob = np.mean(np.stack(visit_probs, axis=0), axis=0)
            per_root_acc = np.mean([(p >= 0.5).astype(np.float64) == y_ev for p in visit_probs], axis=0)
            results.append({
                "per_visit_bal_acc": [round(v, 6) for v in visit_bal],
                "mean_visit_bal_acc": round(float(np.mean(visit_bal)), 6),
                "pooled_vote_bal_acc": round(_bal_acc(y_ev, mean_prob >= 0.5), 6),
                "cross_visit_agreement": round(_cross_visit_agreement(visit_probs), 6),
                "mean_prob": mean_prob,
                "visit_probs": visit_probs,
                "per_root_acc": per_root_acc,
                "lambda": lam,
                "n_params": n_params,
            })
        return results

    if mode == "shuffled_phase_refit":
        rng = np.random.default_rng(2026122499)
        z_cal_scram = [np.empty_like(z_cal_visits[0]) for _ in range(4)]
        for i in range(n_cal):
            perm = rng.permutation(4)
            for slot in range(4):
                z_cal_scram[slot][i] = z_cal_visits[int(perm[slot])][i]
        fit_visits = z_cal_scram
    else:
        fit_visits = z_cal_visits

    models = [_fit_logreg_cv(fit_visits[v], y_cal, fixed_lam=fixed_lam) for v in range(4)]
    n_params = int(4 * (z_cal_visits[0].shape[1] + 1))

    for z_ev_visits, y_ev in eval_sets:
        if mode == "shuffled_phase_postfit":
            shift_bal = []
            shift_root_acc = []
            shift_probs = []
            for s in (1, 2, 3):
                vp = [
                    _predict_proba_safe(
                        models[v][0], models[v][1], models[v][2], models[v][3], z_ev_visits[(v + s) % 4], 2, prior
                    )[:, 1]
                    for v in range(4)
                ]
                shift_bal.append([_bal_acc(y_ev, p >= 0.5) for p in vp])
                shift_root_acc.append(np.mean([(p >= 0.5).astype(np.float64) == y_ev for p in vp], axis=0))
                shift_probs.append(np.mean(np.stack(vp, axis=0), axis=0))
            per_visit = np.mean(np.asarray(shift_bal), axis=0)
            mean_prob = np.mean(np.stack(shift_probs, axis=0), axis=0)
            results.append({
                "per_visit_bal_acc": [round(float(v), 6) for v in per_visit],
                "mean_visit_bal_acc": round(float(np.mean(per_visit)), 6),
                "pooled_vote_bal_acc": round(_bal_acc(y_ev, mean_prob >= 0.5), 6),
                "cross_visit_agreement": 0.0,
                "mean_prob": mean_prob,
                "visit_probs": None,
                "per_root_acc": np.mean(np.stack(shift_root_acc, axis=0), axis=0),
                "n_params": n_params,
            })
        else:
            visit_probs = [
                _predict_proba_safe(models[v][0], models[v][1], models[v][2], models[v][3], z_ev_visits[v], 2, prior)[:, 1]
                for v in range(4)
            ]
            visit_bal = [_bal_acc(y_ev, p >= 0.5) for p in visit_probs]
            mean_prob = np.mean(np.stack(visit_probs, axis=0), axis=0)
            per_root_acc = np.mean([(p >= 0.5).astype(np.float64) == y_ev for p in visit_probs], axis=0)
            transfer_4x4 = np.zeros((4, 4), dtype=np.float64)
            for src in range(4):
                clf, mu, sd, bv, _ = models[src]
                for dst in range(4):
                    pdst = _predict_proba_safe(clf, mu, sd, bv, z_ev_visits[dst], 2, prior)[:, 1]
                    transfer_4x4[src, dst] = _bal_acc(y_ev, pdst >= 0.5)
            results.append({
                "per_visit_bal_acc": [round(v, 6) for v in visit_bal],
                "mean_visit_bal_acc": round(float(np.mean(visit_bal)), 6),
                "pooled_vote_bal_acc": round(_bal_acc(y_ev, mean_prob >= 0.5), 6),
                "cross_visit_agreement": round(_cross_visit_agreement(visit_probs), 6),
                "transfer_4x4": np.round(transfer_4x4, 6).tolist(),
                "mean_prob": mean_prob,
                "visit_probs": visit_probs,
                "per_root_acc": per_root_acc,
                "n_params": n_params,
            })
    return results


def _eval_binary_target_from_features(
    z_cal_visits: list[np.ndarray],
    z_ev_visits: list[np.ndarray],
    y_cal: np.ndarray,
    y_ev: np.ndarray,
    mode: str,
    fixed_lam: float | None = None,
) -> dict[str, Any]:
    return _eval_binary_target_multi(z_cal_visits, [(z_ev_visits, y_ev)], y_cal, mode, fixed_lam=fixed_lam)[0]


def _cross_visit_agreement(visit_probs: list[np.ndarray]) -> float:
    """Mean pairwise binary decision agreement across the 6 pairs of visits (v_i, v_j)."""
    preds = [(p >= 0.5).astype(np.int64) for p in visit_probs]
    pairs = []
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            pairs.append(float(np.mean(preds[i] == preds[j])))
    return float(np.mean(pairs)) if pairs else 1.0


def evaluate_phase_suite(
    *,
    phase_name: str,
    x_cal_4: list[np.ndarray],        # 4 visits x (N_cal, D)
    x_ev_seen_4: list[np.ndarray],    # 4 visits x (N_seen, D)
    x_ev_unseen_4: list[np.ndarray],  # 4 visits x (N_unseen, D)
    cal_rows: list[dict[str, Any]],
    ev_seen_rows: list[dict[str, Any]],
    ev_unseen_rows: list[dict[str, Any]],
    cal_recs: list[dict[str, Any]],
    ev_seen_recs: list[dict[str, Any]],
    ev_unseen_recs: list[dict[str, Any]],
    ranks: tuple[int, ...] = (4, 8, 16, 32),
    primary_rank: int = 16,
    n_random_draws: int = 16,
    n_label_shams: int = 16,
) -> dict[str, Any]:
    """Compare all readouts, matched low-rank baselines, and controls at one phase-time slice."""
    t0 = time.perf_counter()
    y_cal_oracle = _build_oracle_matrix(cal_rows)
    cal_targets = {
        "z1_bit": np.array([r["z1_bit"] for r in cal_rows], dtype=np.int64),
        "z2_bit": np.array([r["z2_bit"] for r in cal_rows], dtype=np.int64),
        "z_xor_bit": np.array([r["z_xor_bit"] for r in cal_rows], dtype=np.int64),
    }
    seen_targets = {
        "z1_bit": np.array([r["z1_bit"] for r in ev_seen_rows], dtype=np.int64),
        "z2_bit": np.array([r["z2_bit"] for r in ev_seen_rows], dtype=np.int64),
        "z_xor_bit": np.array([r["z_xor_bit"] for r in ev_seen_rows], dtype=np.int64),
    }
    unseen_targets = {
        "z1_bit": np.array([r["z1_bit"] for r in ev_unseen_rows], dtype=np.int64),
        "z2_bit": np.array([r["z2_bit"] for r in ev_unseen_rows], dtype=np.int64),
        "z_xor_bit": np.array([r["z_xor_bit"] for r in ev_unseen_rows], dtype=np.int64),
    }
    y_err_cal = np.array([r["verification"]["behavioral_error"] for r in cal_recs], dtype=np.int64)
    y_err_seen = np.array([r["verification"]["behavioral_error"] for r in ev_seen_recs], dtype=np.int64)
    y_err_unseen = np.array([r["verification"]["behavioral_error"] for r in ev_unseen_recs], dtype=np.int64)

    x_cal_pool = np.concatenate(x_cal_4, axis=0)
    y_cal_oracle_pool = np.tile(y_cal_oracle, (4, 1))
    ref_mean_pool = x_cal_pool.mean(axis=0)
    ref_means_v = [xv.mean(axis=0) for xv in x_cal_4]

    def _run_method_oracle_and_behav(
        z_c4: list[np.ndarray],
        z_s4: list[np.ndarray],
        z_u4: list[np.ndarray],
        mode: str,
        recon_seen: dict[str, float] | None,
        recon_unseen: dict[str, float] | None,
        extra_params: int = 0,
        fixed_lam: float | None = None,
    ) -> dict[str, Any]:
        # Oracle binary targets (z1, z2, z_xor) - fit ONCE on cal, score on both seen & unseen
        oracle_seen = {}
        oracle_unseen = {}
        for tname in ("z1_bit", "z2_bit", "z_xor_bit"):
            rs, ru = _eval_binary_target_multi(
                z_c4,
                [(z_s4, seen_targets[tname]), (z_u4, unseen_targets[tname])],
                cal_targets[tname],
                mode,
                fixed_lam=fixed_lam,
            )
            oracle_seen[tname] = {k: v for k, v in rs.items() if k not in ("mean_prob", "visit_probs", "per_root_acc")}
            oracle_seen[tname]["per_root_acc"] = rs["per_root_acc"].tolist()
            oracle_unseen[tname] = {k: v for k, v in ru.items() if k not in ("mean_prob", "visit_probs", "per_root_acc")}
            oracle_unseen[tname]["per_root_acc"] = ru["per_root_acc"].tolist()

        seen_root_mean_acc = np.mean(
            [np.asarray(oracle_seen[t]["per_root_acc"]) for t in ("z1_bit", "z2_bit", "z_xor_bit")], axis=0
        )
        unseen_root_mean_acc = np.mean(
            [np.asarray(oracle_unseen[t]["per_root_acc"]) for t in ("z1_bit", "z2_bit", "z_xor_bit")], axis=0
        )

        # Independent behavioral error prediction (fit ONCE on cal, score on both seen & unseen)
        bs, bu = _eval_binary_target_multi(
            z_c4,
            [(z_s4, y_err_seen), (z_u4, y_err_unseen)],
            y_err_cal,
            mode,
            fixed_lam=fixed_lam,
        )
        beh_seen = behavioral_metrics(y_err_seen, bs["mean_prob"])
        beh_unseen = behavioral_metrics(y_err_unseen, bu["mean_prob"])

        return {
            "mode": mode,
            "param_count": int(extra_params + bs["n_params"]),
            "reconstruction_seen": recon_seen,
            "reconstruction_unseen": recon_unseen,
            "oracle_seen": {
                "mean_bit_bal_acc": round(
                    float(np.mean([oracle_seen[t]["mean_visit_bal_acc"] for t in ("z1_bit", "z2_bit", "z_xor_bit")])),
                    6,
                ),
                "mean_cross_visit_agreement": round(
                    float(np.mean([oracle_seen[t]["cross_visit_agreement"] for t in ("z1_bit", "z2_bit", "z_xor_bit")])),
                    6,
                ),
                "per_target": {t: {k: v for k, v in oracle_seen[t].items() if k != "per_root_acc"} for t in oracle_seen},
                "per_root_oracle_acc": seen_root_mean_acc.tolist(),
            },
            "oracle_unseen": {
                "mean_bit_bal_acc": round(
                    float(np.mean([oracle_unseen[t]["mean_visit_bal_acc"] for t in ("z1_bit", "z2_bit", "z_xor_bit")])),
                    6,
                ),
                "mean_cross_visit_agreement": round(
                    float(np.mean([oracle_unseen[t]["cross_visit_agreement"] for t in ("z1_bit", "z2_bit", "z_xor_bit")])),
                    6,
                ),
                "per_target": {t: {k: v for k, v in oracle_unseen[t].items() if k != "per_root_acc"} for t in oracle_unseen},
                "per_root_oracle_acc": unseen_root_mean_acc.tolist(),
            },
            "behavioral_seen": beh_seen,
            "behavioral_unseen": beh_unseen,
            "_beh_prob_seen": bs["mean_prob"].tolist(),
            "_beh_prob_unseen": bu["mean_prob"].tolist(),
        }

    methods: dict[str, Any] = {}
    # 1. Full-dimension ordinary visit-wise readout & shared readout & shuffled-phase controls
    methods["visit_wise"] = _run_method_oracle_and_behav(
        x_cal_4, x_ev_seen_4, x_ev_unseen_4, "visit_wise", None, None, extra_params=0
    )
    methods["shared_readout"] = _run_method_oracle_and_behav(
        x_cal_4, x_ev_seen_4, x_ev_unseen_4, "shared", None, None, extra_params=0
    )
    methods["ctrl_shuffled_phase_postfit"] = _run_method_oracle_and_behav(
        x_cal_4, x_ev_seen_4, x_ev_unseen_4, "shuffled_phase_postfit", None, None, extra_params=0
    )
    methods["ctrl_shuffled_phase_refit"] = _run_method_oracle_and_behav(
        x_cal_4, x_ev_seen_4, x_ev_unseen_4, "shuffled_phase_refit", None, None, extra_params=0
    )

    # 2. Matched low-rank representation baselines & BAE candidates across rank sweep
    rank_sweep: dict[str, Any] = {}
    d_dim = x_cal_4[0].shape[1]

    for k in ranks:
        # 2a. PCA shared
        pca_sh = fit_pca_encoder(x_cal_pool, k)
        zc_p = [encode_and_reconstruct(pca_sh, xv)[0] for xv in x_cal_4]
        zs_p_pairs = [encode_and_reconstruct(pca_sh, xv) for xv in x_ev_seen_4]
        zu_p_pairs = [encode_and_reconstruct(pca_sh, xv) for xv in x_ev_unseen_4]
        rec_s = reconstruction_metrics(
            np.concatenate(x_ev_seen_4, 0), np.concatenate([p[1] for p in zs_p_pairs], 0), ref_mean_pool
        )
        rec_u = reconstruction_metrics(
            np.concatenate(x_ev_unseen_4, 0), np.concatenate([p[1] for p in zu_p_pairs], 0), ref_mean_pool
        )
        res_pca_sh = _run_method_oracle_and_behav(
            zc_p, [p[0] for p in zs_p_pairs], [p[0] for p in zu_p_pairs], "shared", rec_s, rec_u, extra_params=d_dim * k
        )

        # 2b. PCA visit-wise
        pca_vw = [fit_pca_encoder(x_cal_4[v], k) for v in range(4)]
        zc_pv = [encode_and_reconstruct(pca_vw[v], x_cal_4[v])[0] for v in range(4)]
        zs_pv = [encode_and_reconstruct(pca_vw[v], x_ev_seen_4[v]) for v in range(4)]
        zu_pv = [encode_and_reconstruct(pca_vw[v], x_ev_unseen_4[v]) for v in range(4)]
        rec_sv = {
            "r2": round(float(np.mean([reconstruction_metrics(x_ev_seen_4[v], zs_pv[v][1], ref_means_v[v])["r2"] for v in range(4)])), 6),
            "nmse": round(float(np.mean([reconstruction_metrics(x_ev_seen_4[v], zs_pv[v][1], ref_means_v[v])["nmse"] for v in range(4)])), 6),
            "recon_cos": round(float(np.mean([reconstruction_metrics(x_ev_seen_4[v], zs_pv[v][1], ref_means_v[v])["recon_cos"] for v in range(4)])), 6),
        }
        rec_uv = {
            "r2": round(float(np.mean([reconstruction_metrics(x_ev_unseen_4[v], zu_pv[v][1], ref_means_v[v])["r2"] for v in range(4)])), 6),
            "nmse": round(float(np.mean([reconstruction_metrics(x_ev_unseen_4[v], zu_pv[v][1], ref_means_v[v])["nmse"] for v in range(4)])), 6),
            "recon_cos": round(float(np.mean([reconstruction_metrics(x_ev_unseen_4[v], zu_pv[v][1], ref_means_v[v])["recon_cos"] for v in range(4)])), 6),
        }
        res_pca_vw = _run_method_oracle_and_behav(
            zc_pv, [p[0] for p in zs_pv], [p[0] for p in zu_pv], "visit_wise", rec_sv, rec_uv, extra_params=4 * d_dim * k
        )

        # 2c. Supervised shared bottleneck linear BAE
        bae_sh = fit_bae_linear_encoder(x_cal_pool, y_cal_oracle_pool, k)
        zc_b = [encode_and_reconstruct(bae_sh, xv)[0] for xv in x_cal_4]
        zs_b = [encode_and_reconstruct(bae_sh, xv) for xv in x_ev_seen_4]
        zu_b = [encode_and_reconstruct(bae_sh, xv) for xv in x_ev_unseen_4]
        rec_bs = reconstruction_metrics(
            np.concatenate(x_ev_seen_4, 0), np.concatenate([p[1] for p in zs_b], 0), ref_mean_pool
        )
        rec_bu = reconstruction_metrics(
            np.concatenate(x_ev_unseen_4, 0), np.concatenate([p[1] for p in zu_b], 0), ref_mean_pool
        )
        res_bae_sh = _run_method_oracle_and_behav(
            zc_b, [p[0] for p in zs_b], [p[0] for p in zu_b], "shared", rec_bs, rec_bu, extra_params=2 * d_dim * k
        )

        # 2d. Supervised visit-wise bottleneck linear BAE
        bae_vw = [fit_bae_linear_encoder(x_cal_4[v], y_cal_oracle, k) for v in range(4)]
        zc_bv = [encode_and_reconstruct(bae_vw[v], x_cal_4[v])[0] for v in range(4)]
        zs_bv = [encode_and_reconstruct(bae_vw[v], x_ev_seen_4[v]) for v in range(4)]
        zu_bv = [encode_and_reconstruct(bae_vw[v], x_ev_unseen_4[v]) for v in range(4)]
        rec_bvs = {
            "r2": round(float(np.mean([reconstruction_metrics(x_ev_seen_4[v], zs_bv[v][1], ref_means_v[v])["r2"] for v in range(4)])), 6),
            "nmse": round(float(np.mean([reconstruction_metrics(x_ev_seen_4[v], zs_bv[v][1], ref_means_v[v])["nmse"] for v in range(4)])), 6),
            "recon_cos": round(float(np.mean([reconstruction_metrics(x_ev_seen_4[v], zs_bv[v][1], ref_means_v[v])["recon_cos"] for v in range(4)])), 6),
        }
        rec_bvu = {
            "r2": round(float(np.mean([reconstruction_metrics(x_ev_unseen_4[v], zu_bv[v][1], ref_means_v[v])["r2"] for v in range(4)])), 6),
            "nmse": round(float(np.mean([reconstruction_metrics(x_ev_unseen_4[v], zu_bv[v][1], ref_means_v[v])["nmse"] for v in range(4)])), 6),
            "recon_cos": round(float(np.mean([reconstruction_metrics(x_ev_unseen_4[v], zu_bv[v][1], ref_means_v[v])["recon_cos"] for v in range(4)])), 6),
        }
        res_bae_vw = _run_method_oracle_and_behav(
            zc_bv, [p[0] for p in zs_bv], [p[0] for p in zu_bv], "visit_wise", rec_bvs, rec_bvu, extra_params=8 * d_dim * k
        )

        # 2e. 1-bit Binary Bottleneck AE (BAE-1bit)
        bae_1b = fit_bae_1bit_encoder(bae_sh, x_cal_pool)
        zc_1b = [encode_and_reconstruct(bae_1b, xv)[0] for xv in x_cal_4]
        zs_1b = [encode_and_reconstruct(bae_1b, xv) for xv in x_ev_seen_4]
        zu_1b = [encode_and_reconstruct(bae_1b, xv) for xv in x_ev_unseen_4]
        rec_1bs = reconstruction_metrics(
            np.concatenate(x_ev_seen_4, 0), np.concatenate([p[1] for p in zs_1b], 0), ref_mean_pool
        )
        rec_1bu = reconstruction_metrics(
            np.concatenate(x_ev_unseen_4, 0), np.concatenate([p[1] for p in zu_1b], 0), ref_mean_pool
        )
        res_bae_1b = _run_method_oracle_and_behav(
            zc_1b, [p[0] for p in zs_1b], [p[0] for p in zu_1b], "shared", rec_1bs, rec_1bu, extra_params=2 * d_dim * k + k
        )

        # 2f. Matched Random Orthonormal Subspace Control (n_random_draws draws)
        rand_seen_oracle = []
        rand_unseen_oracle = []
        rand_seen_brier = []
        rand_unseen_brier = []
        rand_seen_r2 = []
        rand_unseen_r2 = []
        rand_seen_root_acc = []
        rand_unseen_root_acc = []
        rand_seen_root_brier = []
        rand_unseen_root_brier = []

        for m_i in range(n_random_draws):
            renc = fit_random_subspace_encoder(x_cal_pool, k, seed=20261224 + 1000 * k + m_i)
            zc_r = [encode_and_reconstruct(renc, xv)[0] for xv in x_cal_4]
            zs_r = [encode_and_reconstruct(renc, xv) for xv in x_ev_seen_4]
            zu_r = [encode_and_reconstruct(renc, xv) for xv in x_ev_unseen_4]
            rr_s = reconstruction_metrics(
                np.concatenate(x_ev_seen_4, 0), np.concatenate([p[1] for p in zs_r], 0), ref_mean_pool
            )
            rr_u = reconstruction_metrics(
                np.concatenate(x_ev_unseen_4, 0), np.concatenate([p[1] for p in zu_r], 0), ref_mean_pool
            )
            rm = _run_method_oracle_and_behav(
                zc_r, [p[0] for p in zs_r], [p[0] for p in zu_r], "shared", rr_s, rr_u,
                extra_params=d_dim * k, fixed_lam=10.0,
            )
            rand_seen_oracle.append(rm["oracle_seen"]["mean_bit_bal_acc"])
            rand_unseen_oracle.append(rm["oracle_unseen"]["mean_bit_bal_acc"])
            rand_seen_brier.append(rm["behavioral_seen"]["brier"])
            rand_unseen_brier.append(rm["behavioral_unseen"]["brier"])
            rand_seen_r2.append(rr_s["r2"])
            rand_unseen_r2.append(rr_u["r2"])
            rand_seen_root_acc.append(rm["oracle_seen"]["per_root_oracle_acc"])
            rand_unseen_root_acc.append(rm["oracle_unseen"]["per_root_oracle_acc"])
            rand_seen_root_brier.append(rm["behavioral_seen"]["per_root_brier_loss"])
            rand_unseen_root_brier.append(rm["behavioral_unseen"]["per_root_brier_loss"])

        res_rand = {
            "mode": "random_subspace_shared",
            "n_draws": n_random_draws,
            "param_count": d_dim * k + k + 1,
            "reconstruction_seen": {"r2_mean": round(float(np.mean(rand_seen_r2)), 6), "r2_std": round(float(np.std(rand_seen_r2)), 6)},
            "reconstruction_unseen": {"r2_mean": round(float(np.mean(rand_unseen_r2)), 6), "r2_std": round(float(np.std(rand_unseen_r2)), 6)},
            "oracle_seen": {
                "mean_bit_bal_acc": round(float(np.mean(rand_seen_oracle)), 6),
                "std_bit_bal_acc": round(float(np.std(rand_seen_oracle)), 6),
                "max_bit_bal_acc": round(float(np.max(rand_seen_oracle)), 6),
                "per_root_oracle_acc_mean": np.mean(np.asarray(rand_seen_root_acc), axis=0).tolist(),
                "per_draw_per_root_oracle_acc": rand_seen_root_acc,
            },
            "oracle_unseen": {
                "mean_bit_bal_acc": round(float(np.mean(rand_unseen_oracle)), 6),
                "std_bit_bal_acc": round(float(np.std(rand_unseen_oracle)), 6),
                "max_bit_bal_acc": round(float(np.max(rand_unseen_oracle)), 6),
                "per_root_oracle_acc_mean": np.mean(np.asarray(rand_unseen_root_acc), axis=0).tolist(),
                "per_draw_per_root_oracle_acc": rand_unseen_root_acc,
            },
            "behavioral_seen": {
                "brier_mean": round(float(np.mean(rand_seen_brier)), 6),
                "brier_std": round(float(np.std(rand_seen_brier)), 6),
                "per_root_brier_loss_mean": np.mean(np.asarray(rand_seen_root_brier), axis=0).tolist(),
                "per_draw_per_root_brier_loss": rand_seen_root_brier,
            },
            "behavioral_unseen": {
                "brier_mean": round(float(np.mean(rand_unseen_brier)), 6),
                "brier_std": round(float(np.std(rand_unseen_brier)), 6),
                "per_root_brier_loss_mean": np.mean(np.asarray(rand_unseen_root_brier), axis=0).tolist(),
                "per_draw_per_root_brier_loss": rand_unseen_root_brier,
            },
        }

        rank_sweep[f"k{k}"] = {
            "pca_shared": res_pca_sh,
            "pca_visitwise": res_pca_vw,
            "bae_shared_lin": res_bae_sh,
            "bae_visitwise_lin": res_bae_vw,
            "bae_shared_1bit": res_bae_1b,
            "ctrl_random_subspace": res_rand,
        }

    # 3. Output-only confidence baseline & Combo (output_conf + bae_shared_lin at primary_rank)
    oc_cal = _extract_output_conf_features(cal_recs)
    oc_seen = _extract_output_conf_features(ev_seen_recs)
    oc_unseen = _extract_output_conf_features(ev_unseen_recs)
    clf_oc, mu_oc, sd_oc, bv_oc, lam_oc = _fit_logreg_cv(oc_cal, y_err_cal)
    p_oc_seen = _predict_proba_safe(clf_oc, mu_oc, sd_oc, bv_oc, oc_seen, 2, float(np.mean(y_err_cal)))[:, 1]
    p_oc_unseen = _predict_proba_safe(clf_oc, mu_oc, sd_oc, bv_oc, oc_unseen, 2, float(np.mean(y_err_cal)))[:, 1]
    methods["ctrl_output_confidence"] = {
        "mode": "output_only_zero_activations",
        "param_count": int(oc_cal.shape[1] + 1),
        "lambda": lam_oc,
        "behavioral_seen": behavioral_metrics(y_err_seen, p_oc_seen),
        "behavioral_unseen": behavioral_metrics(y_err_unseen, p_oc_unseen),
        "raw_1_minus_p1_seen": behavioral_metrics(y_err_seen, 1.0 - oc_seen[:, 0]),
        "raw_1_minus_p1_unseen": behavioral_metrics(y_err_unseen, 1.0 - oc_unseen[:, 0]),
    }

    # Combo: output confidence + primary-rank BAE shared bottleneck code (concatenated on cal only)
    bae_p = fit_bae_linear_encoder(x_cal_pool, y_cal_oracle_pool, primary_rank)
    z_cal_mean = np.mean([encode_and_reconstruct(bae_p, xv)[0] for xv in x_cal_4], axis=0)
    z_seen_mean = np.mean([encode_and_reconstruct(bae_p, xv)[0] for xv in x_ev_seen_4], axis=0)
    z_unseen_mean = np.mean([encode_and_reconstruct(bae_p, xv)[0] for xv in x_ev_unseen_4], axis=0)
    clf_cb, mu_cb, sd_cb, bv_cb, lam_cb = _fit_logreg_cv(np.concatenate([oc_cal, z_cal_mean], axis=1), y_err_cal)
    p_cb_seen = _predict_proba_safe(
        clf_cb, mu_cb, sd_cb, bv_cb, np.concatenate([oc_seen, z_seen_mean], axis=1), 2, float(np.mean(y_err_cal))
    )[:, 1]
    p_cb_unseen = _predict_proba_safe(
        clf_cb, mu_cb, sd_cb, bv_cb, np.concatenate([oc_unseen, z_unseen_mean], axis=1), 2, float(np.mean(y_err_cal))
    )[:, 1]
    methods["combo_output_plus_bae"] = {
        "mode": f"output_conf_plus_bae_k{primary_rank}",
        "param_count": int(oc_cal.shape[1] + primary_rank + 1 + 2 * d_dim * primary_rank),
        "lambda": lam_cb,
        "behavioral_seen": behavioral_metrics(y_err_seen, p_cb_seen),
        "behavioral_unseen": behavioral_metrics(y_err_unseen, p_cb_unseen),
    }

    # 4. Root-level label-shuffled shams (for EvalMath nonparametric 95/95 sham calibration)
    sham_oracle_seen = []
    sham_oracle_unseen = []
    sham_brier_seen = []
    sham_brier_unseen = []
    rng_sh = np.random.default_rng(2026122477)
    base_brier_seen = np.asarray(methods["ctrl_output_confidence"]["behavioral_seen"]["per_root_brier_loss"])
    base_brier_unseen = np.asarray(methods["ctrl_output_confidence"]["behavioral_unseen"]["per_root_brier_loss"])

    for s_i in range(n_label_shams):
        perm = rng_sh.permutation(len(cal_rows))
        s_accs = []
        u_accs = []
        for tname in ("z1_bit", "z2_bit", "z_xor_bit"):
            y_sh = cal_targets[tname][perm]
            rs, ru = _eval_binary_target_multi(
                x_cal_4, [(x_ev_seen_4, seen_targets[tname]), (x_ev_unseen_4, unseen_targets[tname])],
                y_sh, "shared", fixed_lam=10.0,
            )
            s_accs.append(rs["per_root_acc"])
            u_accs.append(ru["per_root_acc"])
        sham_oracle_seen.append(np.mean(s_accs, axis=0) - 0.5)
        sham_oracle_unseen.append(np.mean(u_accs, axis=0) - 0.5)

        z_cal_perm = z_cal_mean[perm]
        clf_s, mu_s, sd_s, bv_s, _ = _fit_logreg_cv(
            np.concatenate([oc_cal, z_cal_perm], axis=1), y_err_cal, fixed_lam=lam_cb
        )
        ps_s = _predict_proba_safe(
            clf_s, mu_s, sd_s, bv_s, np.concatenate([oc_seen, z_seen_mean], axis=1), 2, float(np.mean(y_err_cal))
        )[:, 1]
        ps_u = _predict_proba_safe(
            clf_s, mu_s, sd_s, bv_s, np.concatenate([oc_unseen, z_unseen_mean], axis=1), 2, float(np.mean(y_err_cal))
        )[:, 1]
        sham_brier_seen.append(base_brier_seen - (ps_s - y_err_seen) ** 2)
        sham_brier_unseen.append(base_brier_unseen - (ps_u - y_err_unseen) ** 2)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "phase_name": phase_name,
        "primary_rank": primary_rank,
        "analysis_wall_ms": round(elapsed_ms, 2),
        "methods": methods,
        "rank_sweep": rank_sweep,
        "label_shams": {
            "n_draws": n_label_shams,
            "oracle_seen_excess_over_chance_draws": [a.tolist() for a in sham_oracle_seen],
            "oracle_unseen_excess_over_chance_draws": [a.tolist() for a in sham_oracle_unseen],
            "brier_gain_vs_output_conf_seen_draws": [a.tolist() for a in sham_brier_seen],
            "brier_gain_vs_output_conf_unseen_draws": [a.tolist() for a in sham_brier_unseen],
        },
    }


def evaluate_leave_one_domain_out(
    x_cal_4: list[np.ndarray],
    x_ev_seen_4: list[np.ndarray],
    cal_rows: list[dict[str, Any]],
    ev_seen_rows: list[dict[str, Any]],
    rank: int = 16,
) -> dict[str, Any]:
    """Leave-one-domain-out cross-domain transfer across logic / arithmetic / storyworld."""
    domains = ("logic", "arithmetic", "storyworld")
    cal_dom = np.array([r["domain"] for r in cal_rows])
    ev_dom = np.array([r["domain"] for r in ev_seen_rows])
    y_cal_full = _build_oracle_matrix(cal_rows)
    out: dict[str, Any] = {}

    for hold_dom in domains:
        tr_mask = cal_dom != hold_dom
        te_mask = ev_dom == hold_dom
        xc_4 = [xv[tr_mask] for xv in x_cal_4]
        xe_4 = [xv[te_mask] for xv in x_ev_seen_4]
        y_tr_rows = [r for r, ok in zip(cal_rows, tr_mask) if ok]
        y_te_rows = [r for r, ok in zip(ev_seen_rows, te_mask) if ok]

        xc_pool = np.concatenate(xc_4, axis=0)
        y_pool = np.tile(y_cal_full[tr_mask], (4, 1))
        pca_sh = fit_pca_encoder(xc_pool, rank)
        bae_sh = fit_bae_linear_encoder(xc_pool, y_pool, rank)
        rand_enc = fit_random_subspace_encoder(xc_pool, rank, seed=20261224 + len(hold_dom) * 17)

        dom_res: dict[str, Any] = {"n_train_roots": int(np.sum(tr_mask)), "n_eval_roots": int(np.sum(te_mask))}
        for arm_name, enc, mode in (
            ("visit_wise", None, "visit_wise"),
            ("shared_readout", None, "shared"),
            ("pca_shared_k16", pca_sh, "shared"),
            ("bae_shared_lin_k16", bae_sh, "shared"),
            ("ctrl_random_subspace_k16", rand_enc, "shared"),
        ):
            zc = xc_4 if enc is None else [encode_and_reconstruct(enc, xv)[0] for xv in xc_4]
            ze = xe_4 if enc is None else [encode_and_reconstruct(enc, xv)[0] for xv in xe_4]
            accs = []
            for tname in ("z1_bit", "z2_bit", "z_xor_bit"):
                yt = np.array([r[tname] for r in y_tr_rows], dtype=np.int64)
                ye = np.array([r[tname] for r in y_te_rows], dtype=np.int64)
                res = _eval_binary_target_from_features(zc, ze, yt, ye, mode)
                accs.append(res["mean_visit_bal_acc"])
            dom_res[arm_name] = round(float(np.mean(accs)), 6)
        out[f"holdout_{hold_dom}"] = dom_res
    return out


# ---------- Official EvalMath Integration ----------

def _to_bounded_rat_str(val: float, denom: int = 10000) -> str:
    """Convert float in [-1, 1] to exact rational string within [-1, 1] for EvalMath."""
    clamped = max(-1.0, min(1.0, float(val)))
    num = int(round(clamped * denom))
    f = Fraction(num, denom)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def run_evalmath_preflight(
    *,
    evalmath_preflight_py: Path,
    experiment_id: str,
    unit_ids: list[str],
    paired_effects: list[float],
    sham_matrix_draws_by_root: list[list[float]],  # shape (n_draws, n_roots)
    scientific_min_effect: str,
    target_effect: str,
    measurement_resolution: str,
    planned_comparisons: int,
    confirm_units_planned: int,
    out_input_json: Path,
    out_report_json: Path,
) -> dict[str, Any]:
    """Run exact upstream EvalMath preflight.py --strict --report and return parsed report."""
    n_roots = len(unit_ids)
    pilot_rows = []
    for i in range(n_roots):
        shams_i = [_to_bounded_rat_str(draw[i]) for draw in sham_matrix_draws_by_root]
        pilot_rows.append({
            "unit_id": unit_ids[i],
            "paired_effect": _to_bounded_rat_str(paired_effects[i]),
            "sham_effects": shams_i,
        })

    spec = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": "procedural_task_root",
        "alpha": "0.05",
        "scientific_min_effect": scientific_min_effect,
        "target_effect": target_effect,
        "measurement_resolution": measurement_resolution,
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": int(planned_comparisons),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_rows,
    }
    out_input_json.parent.mkdir(parents=True, exist_ok=True)
    out_input_json.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(evalmath_preflight_py),
            "--pilot",
            str(out_input_json),
            "--out",
            str(out_report_json),
            "--strict",
            "--report",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 2):
        raise RuntimeError(f"EvalMath preflight failed rc={proc.returncode}: {proc.stderr}")
    report = json.loads(out_report_json.read_text(encoding="utf-8"))
    report["_strict_exit_code"] = proc.returncode
    return report
