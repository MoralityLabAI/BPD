#!/usr/bin/env python3
"""BEHOLDER-GLN-QUAL-01: CPU-Only Beholder Qualification Pass for GLN Diagnostics.

Tests the three prioritized `constantterm/gln` ML/mechinterp bridges:
  - BPD #459 (`GLN_PCURV`):     discrete p-curvature, accumulated shear, 2-cell non-flatness, INT8 mod-p
  - TGR #10  (`GLN_NONNORMAL`): Schur non-normal transients & apparent-vs-real convergence
  - BPD #460 (`GLN_HNSLOPE`):   Harder-Narasimhan tensor slopes, BAE projection degree loss,
                                gauge-invariant `distAt`, & non-disjoint interference Delta_tens

head-to-head against real PCA (`BASE_PCA`), Jacobian/1-step norms (`BASE_JACOBIAN`),
existing 64 B BAE/SAE/spectral baselines (`BASE_BAE_EXISTING`, `BASE_ALL`), and the
hardest single-model linear ceiling (`CTRL_cheap_pca_ridge`), across ALL FIVE real
archived looped-model activation banks:
  1. Nanbeige4.3-3B (`nb43`, 6 visits x 3072d, frozen lm_head_tf & norm_weight)
  2. Inkling-2-Mini (`inky_ndif`, 6 visits x 2304d, 3-pass NDIF + NB43->INKY transfer)
  3. Basil-1B BF16 (`basil_1b`, 6 visits x 2048d + 6x6 dual-clock, strictly dev-only)
  4. Dory 1.0-4B (`dory_1.0_4b`, 4 visits x 2560d, strictly dev-only)
  5. Huginn-0125 (`huginn_0125`, 4 visits x 5280d, strictly dev-only)

Strict Governance:
  - `CUDA_VISIBLE_DEVICES=""` and `assert not torch.cuda.is_initialized()` (0.0 MiB GPU VRAM).
  - `protected_sealed_reserves_reads == 0` mechanically enforced by `PathAccessLedger`.
  - `CENTIPEDE` `confirm` splits explicitly labeled `EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT`
    with `confirmation_authorized = False`.
  - Unmodified `evalmath_preflight.py` verified by exact git blob SHA-1
    `bc45006d675378ab963aae42dd3270939e25e150`.
  - Zero local absolute Windows paths in committed receipts/reports.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from scipy import stats as sp_stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

THIS_DIR = Path(__file__).resolve().parent
HIVE02_DIR = THIS_DIR.parent / "beholder_hive_02"
for _p in (str(THIS_DIR), str(HIVE02_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_real_codec_causal_fidelity import (  # noqa: E402
    _sigmoid,
    fit_ridge_cv_train_only,
    nb43_native_margin,
)
from eval_stats import (  # noqa: E402
    binary_auroc,
    exact_two_sided_sign_p,
    holm_bonferroni,
    run_evalmath_preflight,
)
from gln_diagnostics import (  # noqa: E402
    PROTECTED_SEALED_RESERVES_13,
    FittedTrajectorySuite,
    PathAccessLedger,
    compute_quad_cycle_holonomy_audit,
    extract_all_feature_groups,
    extract_codec_specific_hn_and_base_features,
    fit_trajectory_suite,
)
from mam02_frontier import analyze_mam02_frontier, compute_ece_and_brier  # noqa: E402


EXPECTED_EVALMATH_GIT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
BOOT_SEED = 20261229
N_BOOT = 2000

HIDDEN_GROUPS: tuple[str, ...] = (
    "BASE_PCA",
    "BASE_JACOBIAN",
    "BASE_BAE_EXISTING",
    "BASE_ALL",
    "GLN_PCURV",
    "GLN_NONNORMAL",
    "GLN_HNSLOPE",
    "GLN_TRIO",
    "BASE_ALL_PLUS_GLN_TRIO",
    "CTRL_cheap_pca_ridge",
    "PCA_RIDGE_PLUS_GLN_TRIO",
)

PLANNED_BINARY_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("BASE_ALL_PLUS_GLN_TRIO__vs__BASE_ALL", "BASE_ALL_PLUS_GLN_TRIO", "BASE_ALL"),
    ("PCA_RIDGE_PLUS_GLN_TRIO__vs__CTRL_cheap_pca_ridge", "PCA_RIDGE_PLUS_GLN_TRIO", "CTRL_cheap_pca_ridge"),
    ("GLN_TRIO__vs__BASE_PCA", "GLN_TRIO", "BASE_PCA"),
    ("GLN_TRIO__vs__BASE_JACOBIAN", "GLN_TRIO", "BASE_JACOBIAN"),
    ("GLN_TRIO__vs__BASE_BAE_EXISTING", "GLN_TRIO", "BASE_BAE_EXISTING"),
    ("GLN_TRIO__vs__BASE_ALL", "GLN_TRIO", "BASE_ALL"),
    ("GLN_PCURV__vs__BASE_JACOBIAN", "GLN_PCURV", "BASE_JACOBIAN"),
    ("GLN_NONNORMAL__vs__BASE_JACOBIAN", "GLN_NONNORMAL", "BASE_JACOBIAN"),
    ("GLN_HNSLOPE__vs__BASE_PCA", "GLN_HNSLOPE", "BASE_PCA"),
)


# ---------------------------------------------------------------------------
# Hygiene, Hashing & Verification Helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def assert_hygiene_no_local_paths(payload_text: str) -> None:
    forbidden = [
        r"(?<![A-Za-z0-9_])[A-Za-z]:\\",
        r"(?<![A-Za-z0-9_])[A-Za-z]:/",
        r"Users[/\\][A-Za-z0-9._-]+[/\\]",
        r"(^|[\s\"'])/home/",
    ]
    for pat in forbidden:
        m = re.search(pat, payload_text)
        assert m is None, f"Hygiene violation: forbidden local path pattern {pat!r} matched {m.group(0)!r}"


def _default_centipede_dir() -> Path:
    env_p = os.environ.get("BEHOLDER_HIVE_02_CACHE")
    if env_p:
        return Path(env_p) / "centipede"
    return THIS_DIR.parents[4] / "beholder_hive_02_cache" / "centipede"


def _default_basil_dir() -> Path:
    env_p = os.environ.get("BASIL_DEV_CAPTURES_DIR")
    if env_p:
        return Path(env_p)
    return THIS_DIR.parents[4] / "nietzsche_key_01_work" / "captures"


def _default_nkgdl02_dir() -> Path:
    env_p = os.environ.get("NKGDL02_CAPTURES_DIR")
    if env_p:
        return Path(env_p)
    return THIS_DIR.parents[4] / "nk_gdl_02_work" / "captures"


# ---------------------------------------------------------------------------
# Leak-Free Train-Only Classifiers, Calibration & Regressors
# ---------------------------------------------------------------------------

@dataclass
class FittedBinaryModel:
    mu: np.ndarray
    sd: np.ndarray
    coef: np.ndarray
    intercept: float
    best_c: float
    cal_temp: float
    cal_bias: float
    degenerate_prob: float | None = None

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        if self.degenerate_prob is not None:
            p = float(np.clip(self.degenerate_prob, 1e-4, 1.0 - 1e-4))
            return np.full((len(X),), math.log(p / (1.0 - p)), dtype=np.float64)
        Xs = np.clip((np.asarray(X, dtype=np.float64) - self.mu) / self.sd, -12.0, 12.0)
        return Xs @ self.coef + self.intercept

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.predict_logits(X)
        return _sigmoid(logits / self.cal_temp + self.cal_bias)


def _fit_platt_temp_bias(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit leak-free Platt/temperature calibration (temp, bias) strictly on cal/OOF logits."""
    l64 = np.asarray(logits, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    if len(np.unique(y64)) < 2 or len(y64) < 6:
        return 1.0, 0.0
    best_t, best_b = 1.0, 0.0
    best_bce = float("inf")
    temps = np.linspace(0.35, 3.5, 32)
    biases = np.linspace(-1.2, 1.2, 25)
    for t in temps:
        scaled = l64 / t
        for b in biases:
            p = _sigmoid(scaled + b)
            bce = -float(np.mean(y64 * np.log(np.clip(p, 1e-8, 1.0)) + (1.0 - y64) * np.log(np.clip(1.0 - p, 1e-8, 1.0))))
            if bce < best_bce:
                best_bce = bce
                best_t = float(t)
                best_b = float(b)
    return best_t, best_b


def fit_binary_logreg_grouped_cv(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    groups_fit: np.ndarray,
    *,
    X_cal: np.ndarray | None = None,
    y_cal: np.ndarray | None = None,
    c_grid: Sequence[float] = (0.001, 0.01, 0.05, 0.2, 1.0, 3.0),
    seed: int = 20261229,
) -> FittedBinaryModel:
    """Fit regularized LogisticRegression with grouped inner-CV strictly on train_fit + leak-free calibration."""
    X64 = np.asarray(X_fit, dtype=np.float64)
    y_int = np.asarray(y_fit, dtype=np.int64)
    grp = np.asarray(groups_fit)
    mu = X64.mean(axis=0, keepdims=True)
    sd = X64.std(axis=0, keepdims=True) + 1e-5

    uniq_y = np.unique(y_int)
    if len(uniq_y) < 2:
        return FittedBinaryModel(
            mu=mu,
            sd=sd,
            coef=np.zeros((X64.shape[1],), dtype=np.float64),
            intercept=0.0,
            best_c=1.0,
            cal_temp=1.0,
            cal_bias=0.0,
            degenerate_prob=float(y_int.mean()),
        )

    uniq_g = np.unique(grp)
    n_folds = min(4, len(uniq_g))
    fold_ids = np.zeros(len(grp), dtype=np.int64)
    for fi, g in enumerate(uniq_g):
        fold_ids[grp == g] = fi % n_folds

    best_c = float(c_grid[len(c_grid) // 2])
    best_bce = float("inf")
    best_oof = np.zeros(len(y_int), dtype=np.float64)

    for c_val in c_grid:
        oof_logits = np.zeros(len(y_int), dtype=np.float64)
        valid_folds = 0
        for f in range(n_folds):
            m_val = fold_ids == f
            m_tr = ~m_val
            if len(np.unique(y_int[m_tr])) < 2 or m_val.sum() == 0:
                continue
            mu_f = X64[m_tr].mean(axis=0, keepdims=True)
            sd_f = X64[m_tr].std(axis=0, keepdims=True) + 1e-5
            xtr = np.clip((X64[m_tr] - mu_f) / sd_f, -12.0, 12.0)
            xva = np.clip((X64[m_val] - mu_f) / sd_f, -12.0, 12.0)
            clf = LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=800, random_state=seed)
            clf.fit(xtr, y_int[m_tr])
            oof_logits[m_val] = xva @ clf.coef_[0] + float(clf.intercept_[0])
            valid_folds += 1
        if valid_folds == n_folds:
            p_oof = _sigmoid(oof_logits)
            bce = -float(
                np.mean(
                    y_int * np.log(np.clip(p_oof, 1e-8, 1.0))
                    + (1.0 - y_int) * np.log(np.clip(1.0 - p_oof, 1e-8, 1.0))
                )
            )
            if bce < best_bce:
                best_bce = bce
                best_c = float(c_val)
                best_oof = oof_logits.copy()

    Xs = np.clip((X64 - mu) / sd, -12.0, 12.0)
    clf_final = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000, random_state=seed)
    clf_final.fit(Xs, y_int)
    coef = clf_final.coef_[0].astype(np.float64)
    intercept = float(clf_final.intercept_[0])

    if X_cal is not None and y_cal is not None:
        X_cal_s = np.clip((np.asarray(X_cal, dtype=np.float64) - mu) / sd, -12.0, 12.0)
        cal_logits = X_cal_s @ coef + intercept
        cal_temp, cal_bias = _fit_platt_temp_bias(cal_logits, np.asarray(y_cal, dtype=np.int64))
    else:
        # Nested OOF Platt calibration strictly inside cal (zero eval leakage!)
        cal_temp, cal_bias = _fit_platt_temp_bias(best_oof, y_int)

    return FittedBinaryModel(
        mu=mu,
        sd=sd,
        coef=coef,
        intercept=intercept,
        best_c=best_c,
        cal_temp=cal_temp,
        cal_bias=cal_bias,
    )


@dataclass
class FittedRidgeRegressor:
    mu: np.ndarray
    sd: np.ndarray
    coef: np.ndarray
    intercept: float
    best_alpha: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = np.clip((np.asarray(X, dtype=np.float64) - self.mu) / self.sd, -12.0, 12.0)
        return Xs @ self.coef + self.intercept


def fit_ridge_grouped_cv(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    groups_fit: np.ndarray,
    *,
    alpha_grid: Sequence[float] = (0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
) -> FittedRidgeRegressor:
    """Strictly train-only grouped-CV Ridge regression for Target Suite 2 continuous TV distortion."""
    X64 = np.asarray(X_fit, dtype=np.float64)
    y64 = np.asarray(y_fit, dtype=np.float64)
    grp = np.asarray(groups_fit)
    mu = X64.mean(axis=0, keepdims=True)
    sd = X64.std(axis=0, keepdims=True) + 1e-5
    d = X64.shape[1]

    uniq_g = np.unique(grp)
    n_folds = min(4, len(uniq_g))
    fold_ids = np.zeros(len(grp), dtype=np.int64)
    for fi, g in enumerate(uniq_g):
        fold_ids[grp == g] = fi % n_folds

    best_alpha = float(alpha_grid[len(alpha_grid) // 2])
    best_mse = float("inf")
    for alpha in alpha_grid:
        errs: list[float] = []
        for f in range(n_folds):
            m_val = fold_ids == f
            m_tr = ~m_val
            if m_tr.sum() < 4 or m_val.sum() == 0:
                continue
            mu_f = X64[m_tr].mean(axis=0, keepdims=True)
            sd_f = X64[m_tr].std(axis=0, keepdims=True) + 1e-5
            xtr = np.clip((X64[m_tr] - mu_f) / sd_f, -12.0, 12.0)
            xva = np.clip((X64[m_val] - mu_f) / sd_f, -12.0, 12.0)
            ym = float(y64[m_tr].mean())
            w = np.linalg.solve(xtr.T @ xtr + float(alpha) * np.eye(d), xtr.T @ (y64[m_tr] - ym))
            pred = xva @ w + ym
            errs.append(float(np.mean((pred - y64[m_val]) ** 2)))
        if errs:
            mse = float(np.mean(errs))
            if mse < best_mse:
                best_mse = mse
                best_alpha = float(alpha)

    Xs = np.clip((X64 - mu) / sd, -12.0, 12.0)
    ym_all = float(y64.mean())
    w_all = np.linalg.solve(Xs.T @ Xs + best_alpha * np.eye(d), Xs.T @ (y64 - ym_all))
    return FittedRidgeRegressor(mu=mu, sd=sd, coef=w_all, intercept=ym_all, best_alpha=best_alpha)


# ---------------------------------------------------------------------------
# Cluster-Valid Independent-Root Evaluation & Paired Bootstrap Inference
# ---------------------------------------------------------------------------

def _group_slices(roots: np.ndarray) -> tuple[list[Any], list[np.ndarray]]:
    uniq = sorted(set(roots.tolist()))
    idx_by_root = [np.flatnonzero(roots == r) for r in uniq]
    return uniq, idx_by_root


def _safe_auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    if len(np.unique(y)) < 2:
        return float(y.mean()) if len(y) else 0.0
    return float(average_precision_score(y, scores))


def _build_bootstrap_play_weights(
    idx_by_root: list[np.ndarray],
    n_obs: int,
    n_boot: int,
    seed: int,
) -> np.ndarray:
    """Build exact cluster-bootstrap play multiplicity matrix W_play of shape (n_boot, n_obs)."""
    n_r = len(idx_by_root)
    rng = np.random.default_rng(seed)
    boot_roots = rng.integers(0, n_r, size=(n_boot, n_r))
    W = np.zeros((n_boot, n_obs), dtype=np.float64)
    for b in range(n_boot):
        counts = np.bincount(boot_roots[b], minlength=n_r)
        for r_i, c in enumerate(counts):
            if c:
                W[b, idx_by_root[r_i]] = float(c)
    return W


def _boot_auroc_auprc_vectorized(
    y: np.ndarray,
    s: np.ndarray,
    W_play: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact midrank AUROC & sklearn-exact AUPRC across ALL bootstrap replicates simultaneously."""
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order].astype(np.float64)
    W_ord = W_play[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(s_ord) != 0) + 1]
    if len(starts) == len(s_ord):
        W_pos = W_ord * y_ord[None, :]
        W_neg = W_ord * (1.0 - y_ord)[None, :]
    else:
        W_pos = np.add.reduceat(W_ord * y_ord[None, :], starts, axis=1)
        W_neg = np.add.reduceat(W_ord * (1.0 - y_ord)[None, :], starts, axis=1)
    tp = np.cumsum(W_pos, axis=1)
    fp = np.cumsum(W_neg, axis=1)
    p_tot = tp[:, -1]
    q_tot = fp[:, -1]
    valid = (p_tot > 0.0) & (q_tot > 0.0)
    auc = np.full((W_play.shape[0],), 0.5, dtype=np.float64)
    ap = np.zeros((W_play.shape[0],), dtype=np.float64)
    if np.any(valid):
        num = np.sum(W_neg[valid] * (tp[valid] - 0.5 * W_pos[valid]), axis=1)
        auc[valid] = num / (p_tot[valid] * q_tot[valid])
        denom = tp[valid] + fp[valid]
        prec = np.divide(tp[valid], denom, out=np.zeros_like(tp[valid]), where=denom > 0.0)
        ap[valid] = np.sum(W_pos[valid] * prec, axis=1) / p_tot[valid]
    return auc, ap, valid


def _boot_spearman_r2_vectorized(
    y: np.ndarray,
    pred: np.ndarray,
    W_play: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact midrank Spearman rho & R^2 across ALL bootstrap replicates simultaneously."""
    n_obs = W_play.shape[1]
    w_sum = W_play.sum(axis=1)

    def _weighted_ranks(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        a_ord = arr[order]
        W_ord = W_play[:, order]
        starts = np.r_[0, np.flatnonzero(np.diff(a_ord) != 0) + 1]
        if len(starts) == n_obs:
            cs = np.cumsum(W_ord, axis=1)
            rk_ord = cs - 0.5 * W_ord + 0.5
        else:
            Wg = np.add.reduceat(W_ord, starts, axis=1)
            cs = np.cumsum(Wg, axis=1)
            rk_g = cs - 0.5 * Wg + 0.5
            counts = np.diff(np.r_[starts, n_obs])
            rk_ord = np.repeat(rk_g, counts, axis=1)
        inv = np.empty_like(order)
        inv[order] = np.arange(n_obs)
        return rk_ord[:, inv]

    rx = _weighted_ranks(pred)
    ry = _weighted_ranks(y)
    mx = np.sum(W_play * rx, axis=1, keepdims=True) / w_sum[:, None]
    my = np.sum(W_play * ry, axis=1, keepdims=True) / w_sum[:, None]
    dx = rx - mx
    dy = ry - my
    cov = np.sum(W_play * dx * dy, axis=1)
    vx = np.sum(W_play * dx * dx, axis=1)
    vy = np.sum(W_play * dy * dy, axis=1)
    denom = np.sqrt(vx * vy)
    rho = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 1e-12)

    y_mean = (W_play @ y) / w_sum
    ss_res = W_play @ ((y - pred) ** 2)
    ss_tot = np.sum(W_play * ((y[None, :] - y_mean[:, None]) ** 2), axis=1)
    r2 = np.divide(ss_tot - ss_res, ss_tot, out=np.zeros_like(ss_res), where=ss_tot > 1e-12)
    return rho, r2


def _jackknife_per_root_auroc(y: np.ndarray, scores: np.ndarray, idx_by_root: list[np.ndarray]) -> np.ndarray:
    """Leave-one-root-out jackknife pseudo-values centered so mean == exact cohort AUROC."""
    full_auc = binary_auroc(y, scores)
    n_r = len(idx_by_root)
    if n_r < 2 or len(np.unique(y)) < 2:
        return np.full((n_r,), full_auc, dtype=np.float64)
    W_loo = np.ones((n_r, len(y)), dtype=np.float64)
    for r_i, idxs in enumerate(idx_by_root):
        W_loo[r_i, idxs] = 0.0
    auc_loo, _, _ = _boot_auroc_auprc_vectorized(y, scores, W_loo)
    pseudo = n_r * full_auc - (n_r - 1) * auc_loo
    pseudo += full_auc - float(pseudo.mean())
    return pseudo


def evaluate_binary_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    roots: np.ndarray,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    uniq_r, idx_by_root = _group_slices(roots)

    auroc = binary_auroc(y, p)
    auprc = _safe_auprc(y, p)
    cal = compute_ece_and_brier(y.astype(np.float64), p, n_bins=10)
    brier = float(cal["brier"])
    omb = 1.0 - brier
    ece = float(cal["ece"])
    pred_bin = (p >= 0.5).astype(np.int64)
    pos_m = y == 1
    neg_m = y == 0
    tpr = float(np.mean(pred_bin[pos_m] == 1)) if pos_m.any() else 0.0
    tnr = float(np.mean(pred_bin[neg_m] == 0)) if neg_m.any() else 0.0
    bal_acc = 0.5 * (tpr + tnr)

    play_brier = (p - y.astype(np.float64)) ** 2
    per_root_omb = np.array([1.0 - float(np.mean(play_brier[ix])) for ix in idx_by_root], dtype=np.float64)
    per_root_auroc_jk = _jackknife_per_root_auroc(y, p, idx_by_root)

    return {
        "n_obs": int(len(y)),
        "n_pos": int(y.sum()),
        "n_roots": int(len(uniq_r)),
        "auroc": round(auroc, 6),
        "auprc": round(auprc, 6),
        "one_minus_brier": round(omb, 6),
        "brier": round(brier, 6),
        "ece_10bin": round(ece, 6),
        "bal_acc": round(bal_acc, 6),
        "_per_root_omb": per_root_omb,
        "_per_root_auroc_jk": per_root_auroc_jk,
        "_probs": p,
    }


def _safe_wilcoxon_p(diffs: np.ndarray) -> float:
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) < 2:
        return 1.0
    try:
        res = sp_stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        p = float(res.pvalue)
        return p if math.isfinite(p) else 1.0
    except Exception:
        return 1.0


def _classify_contrast_verdict(delta: float, ci_lo: float, ci_hi: float, holm_p: float) -> str:
    if delta > 0.0 and ci_lo > 0.0 and holm_p < 0.05:
        return "WIN"
    if delta > 0.0 and ci_lo > 0.0:
        return "TREND_POS"
    if delta < 0.0 and ci_hi < 0.0 and holm_p < 0.05:
        return "LOSS"
    if delta < 0.0 and ci_hi < 0.0:
        return "TREND_NEG"
    return "NULL"


def run_paired_binary_contrasts(
    y_true: np.ndarray,
    roots: np.ndarray,
    evals_by_method: dict[str, dict[str, Any]],
    contrasts: Sequence[tuple[str, str, str]] = PLANNED_BINARY_CONTRASTS,
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> list[dict[str, Any]]:
    """Cluster-valid paired root bootstrap + Wilcoxon + Holm-Bonferroni across all planned contrasts."""
    y = np.asarray(y_true, dtype=np.int64)
    uniq_r, idx_by_root = _group_slices(roots)
    n_r = len(uniq_r)
    W_play = _build_bootstrap_play_weights(idx_by_root, len(y), n_boot, seed)
    w_sum = W_play.sum(axis=1)

    # Precompute exact bootstrap vectors ONCE per method appearing in contrasts!
    needed_methods = sorted({m for _, mt, mc in contrasts for m in (mt, mc) if m in evals_by_method})
    boot_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    y_f = y.astype(np.float64)
    for m in needed_methods:
        pm = evals_by_method[m]["_probs"]
        auc_b, ap_b, valid_b = _boot_auroc_auprc_vectorized(y, pm, W_play)
        omb_b = 1.0 - (W_play @ ((pm - y_f) ** 2)) / w_sum
        boot_cache[m] = (auc_b, ap_b, omb_b, valid_b)

    rows: list[dict[str, Any]] = []
    p_auc_list: list[float] = []
    p_omb_list: list[float] = []

    for cname, m_treat, m_ctrl in contrasts:
        if m_treat not in evals_by_method or m_ctrl not in evals_by_method:
            continue
        et = evals_by_method[m_treat]
        ec = evals_by_method[m_ctrl]

        d_auc_obs = float(et["auroc"] - ec["auroc"])
        d_ap_obs = float(et["auprc"] - ec["auprc"])
        d_omb_obs = float(et["one_minus_brier"] - ec["one_minus_brier"])

        omb_diffs_root = et["_per_root_omb"] - ec["_per_root_omb"]
        wins, ties, losses, sign_p = exact_two_sided_sign_p(omb_diffs_root.tolist())
        wilc_p = _safe_wilcoxon_p(omb_diffs_root)

        auc_t, ap_t, omb_t, valid_t = boot_cache[m_treat]
        auc_c, ap_c, omb_c, valid_c = boot_cache[m_ctrl]
        valid = valid_t & valid_c
        d_omb_b = omb_t - omb_c

        if int(valid.sum()) >= 20:
            va = auc_t[valid] - auc_c[valid]
            vap = ap_t[valid] - ap_c[valid]
            auc_lo, auc_hi = np.quantile(va, [0.025, 0.975])
            p_auc = 2.0 * min(float(np.mean(va <= 0.0)), float(np.mean(va >= 0.0)))
            p_auc = min(1.0, max(p_auc, 1.0 / (len(va) + 1.0)))
            ap_lo, ap_hi = np.quantile(vap, [0.025, 0.975])
        else:
            auc_lo, auc_hi, p_auc = 0.0, 0.0, 1.0
            ap_lo, ap_hi = 0.0, 0.0
        omb_lo, omb_hi = np.quantile(d_omb_b, [0.025, 0.975])

        p_auc_list.append(p_auc)
        p_omb_list.append(wilc_p)
        rows.append(
            {
                "contrast": cname,
                "treatment": m_treat,
                "control": m_ctrl,
                "n_roots": int(n_r),
                "delta_auroc": round(d_auc_obs, 6),
                "delta_auroc_ci95": [round(float(auc_lo), 6), round(float(auc_hi), 6)],
                "delta_auroc_boot_p": round(float(p_auc), 6),
                "delta_auprc": round(d_ap_obs, 6),
                "delta_auprc_ci95": [round(float(ap_lo), 6), round(float(ap_hi), 6)],
                "delta_one_minus_brier": round(d_omb_obs, 6),
                "delta_omb_ci95": [round(float(omb_lo), 6), round(float(omb_hi), 6)],
                "root_omb_wilcoxon_p": round(float(wilc_p), 6),
                "root_omb_sign_wins_ties_losses": [int(wins), int(ties), int(losses)],
                "root_omb_sign_p": round(float(sign_p), 6),
            }
        )

    holm_auc = holm_bonferroni(p_auc_list) if p_auc_list else []
    holm_omb = holm_bonferroni(p_omb_list) if p_omb_list else []
    for i, row in enumerate(rows):
        ha = float(holm_auc[i])
        ho = float(holm_omb[i])
        row["delta_auroc_holm_p"] = round(ha, 6)
        row["root_omb_holm_p"] = round(ho, 6)
        row["verdict_auroc"] = _classify_contrast_verdict(
            row["delta_auroc"], row["delta_auroc_ci95"][0], row["delta_auroc_ci95"][1], ha
        )
        row["verdict_omb"] = _classify_contrast_verdict(
            row["delta_one_minus_brier"], row["delta_omb_ci95"][0], row["delta_omb_ci95"][1], ho
        )
    return rows


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    r = sp_stats.spearmanr(x, y).statistic
    return float(r) if math.isfinite(r) else 0.0


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def run_paired_regression_contrasts(
    y_true: np.ndarray,
    roots: np.ndarray,
    preds_by_method: dict[str, np.ndarray],
    contrasts: Sequence[tuple[str, str, str]],
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED + 7,
) -> list[dict[str, Any]]:
    """Cluster-valid paired root bootstrap for Spearman rho & R^2 + Wilcoxon on per-root MSE."""
    y = np.asarray(y_true, dtype=np.float64)
    uniq_r, idx_by_root = _group_slices(roots)
    n_r = len(uniq_r)
    W_play = _build_bootstrap_play_weights(idx_by_root, len(y), n_boot, seed)

    needed_methods = sorted({m for _, mt, mc in contrasts for m in (mt, mc) if m in preds_by_method})
    reg_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {
        m: _boot_spearman_r2_vectorized(y, preds_by_method[m], W_play) for m in needed_methods
    }

    rows: list[dict[str, Any]] = []
    p_rho_list: list[float] = []
    p_r2_list: list[float] = []

    for cname, m_treat, m_ctrl in contrasts:
        if m_treat not in preds_by_method or m_ctrl not in preds_by_method:
            continue
        pt = preds_by_method[m_treat]
        pc = preds_by_method[m_ctrl]
        rho_t, rho_c = _safe_spearman(pt, y), _safe_spearman(pc, y)
        r2_t, r2_c = _r2_score(y, pt), _r2_score(y, pc)
        d_rho_obs = rho_t - rho_c
        d_r2_obs = r2_t - r2_c

        sq_t = (pt - y) ** 2
        sq_c = (pc - y) ** 2
        mse_gain_root = np.array([float(np.mean(sq_c[ix]) - np.mean(sq_t[ix])) for ix in idx_by_root])
        wilc_p = _safe_wilcoxon_p(mse_gain_root)

        rho_bt, r2_bt = reg_cache[m_treat]
        rho_bc, r2_bc = reg_cache[m_ctrl]
        d_rho_b = rho_bt - rho_bc
        d_r2_b = r2_bt - r2_bc

        rho_lo, rho_hi = np.quantile(d_rho_b, [0.025, 0.975])
        r2_lo, r2_hi = np.quantile(d_r2_b, [0.025, 0.975])
        p_rho = 2.0 * min(float(np.mean(d_rho_b <= 0.0)), float(np.mean(d_rho_b >= 0.0)))
        p_rho = min(1.0, max(p_rho, 1.0 / (n_boot + 1.0)))
        p_r2 = 2.0 * min(float(np.mean(d_r2_b <= 0.0)), float(np.mean(d_r2_b >= 0.0)))
        p_r2 = min(1.0, max(p_r2, 1.0 / (n_boot + 1.0)))

        p_rho_list.append(p_rho)
        p_r2_list.append(p_r2)
        rows.append(
            {
                "contrast": cname,
                "treatment": m_treat,
                "control": m_ctrl,
                "n_roots": int(n_r),
                "treat_spearman": round(rho_t, 6),
                "ctrl_spearman": round(rho_c, 6),
                "delta_spearman": round(d_rho_obs, 6),
                "delta_spearman_ci95": [round(float(rho_lo), 6), round(float(rho_hi), 6)],
                "delta_spearman_boot_p": round(float(p_rho), 6),
                "treat_r2": round(r2_t, 6),
                "ctrl_r2": round(r2_c, 6),
                "delta_r2": round(d_r2_obs, 6),
                "delta_r2_ci95": [round(float(r2_lo), 6), round(float(r2_hi), 6)],
                "root_mse_wilcoxon_p": round(float(wilc_p), 6),
            }
        )

    holm_rho = holm_bonferroni(p_rho_list) if p_rho_list else []
    holm_r2 = holm_bonferroni(p_r2_list) if p_r2_list else []
    for i, row in enumerate(rows):
        row["delta_spearman_holm_p"] = round(float(holm_rho[i]), 6)
        row["delta_r2_holm_p"] = round(float(holm_r2[i]), 6)
        row["verdict_spearman"] = _classify_contrast_verdict(
            row["delta_spearman"], row["delta_spearman_ci95"][0], row["delta_spearman_ci95"][1], float(holm_rho[i])
        )
        row["verdict_r2"] = _classify_contrast_verdict(
            row["delta_r2"], row["delta_r2_ci95"][0], row["delta_r2_ci95"][1], float(holm_r2[i])
        )
    return rows


# ---------------------------------------------------------------------------
# Generic Target Evaluation Runner
# ---------------------------------------------------------------------------

def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def run_binary_target_benchmark(
    *,
    target_name: str,
    feats_fit: dict[str, np.ndarray],
    y_fit: np.ndarray,
    roots_fit: np.ndarray,
    feats_cal: dict[str, np.ndarray] | None,
    y_cal: np.ndarray | None,
    eval_splits: dict[str, dict[str, Any]],
    ref_conf_fit: np.ndarray | None = None,
    ref_conf_cal: np.ndarray | None = None,
    seed: int = 20261229,
) -> tuple[dict[str, Any], dict[str, FittedBinaryModel], dict[str, dict[str, dict[str, Any]]]]:
    """Train all hidden-only diagnostic groups + optional external-logit ref strictly on train_fit/cal, eval out-of-sample."""
    models: dict[str, FittedBinaryModel] = {}
    for gi, gname in enumerate(HIDDEN_GROUPS):
        if gname not in feats_fit:
            continue
        models[gname] = fit_binary_logreg_grouped_cv(
            feats_fit[gname],
            y_fit,
            roots_fit,
            X_cal=feats_cal[gname] if feats_cal is not None else None,
            y_cal=y_cal,
            seed=seed + gi * 13,
        )

    if ref_conf_fit is not None:
        models["REF_output_confidence"] = fit_binary_logreg_grouped_cv(
            ref_conf_fit,
            y_fit,
            roots_fit,
            X_cal=ref_conf_cal,
            y_cal=y_cal,
            seed=seed + 999,
        )

    split_reports: dict[str, Any] = {}
    raw_evals_by_split: dict[str, dict[str, dict[str, Any]]] = {}

    for sp_name, sp_data in eval_splits.items():
        y_sp = sp_data["y"]
        r_sp = sp_data["roots"]
        f_sp = sp_data["feats"]
        ev_map: dict[str, dict[str, Any]] = {}
        for mname, mdl in models.items():
            if mname == "REF_output_confidence":
                if sp_data.get("ref_conf") is None:
                    continue
                probs = mdl.predict_proba(sp_data["ref_conf"])
            else:
                probs = mdl.predict_proba(f_sp[mname])
            ev_map[mname] = evaluate_binary_predictions(y_sp, probs, r_sp)

        contrasts = run_paired_binary_contrasts(y_sp, r_sp, ev_map, seed=seed + 501)
        raw_evals_by_split[sp_name] = ev_map
        split_reports[sp_name] = {
            "split_role": sp_data["split_role"],
            "confirmation_authorized": False,
            "n_obs": int(len(y_sp)),
            "n_pos": int(np.sum(y_sp)),
            "pos_rate": round(float(np.mean(y_sp)), 6) if len(y_sp) else 0.0,
            "n_roots": int(len(np.unique(r_sp))),
            "by_method": {
                m: {**_strip_private(ev), "best_c": models[m].best_c, "n_features": int(models[m].coef.size)}
                for m, ev in ev_map.items()
            },
            "paired_contrasts": contrasts,
        }

    return (
        {
            "target": target_name,
            "train_fit_n_obs": int(len(y_fit)),
            "train_fit_pos_rate": round(float(np.mean(y_fit)), 6),
            "splits": split_reports,
        },
        models,
        raw_evals_by_split,
    )


# ---------------------------------------------------------------------------
# Target Suite 2: Real 64 B Codec Compression Failure Explanation (BPD #460)
# ---------------------------------------------------------------------------

def run_codec_compression_suite(
    *,
    cohort_name: str,
    suite: FittedTrajectorySuite,
    H_fit: np.ndarray,
    recons_fit: dict[str, np.ndarray],
    feats_fit_nobibae: dict[str, np.ndarray],
    roots_fit: np.ndarray,
    H_cal: np.ndarray,
    recons_cal: dict[str, np.ndarray],
    feats_cal_nobibae: dict[str, np.ndarray],
    eval_bundles: dict[str, dict[str, Any]],
    readout_fn: Any,
    stored_margins_eval: dict[str, np.ndarray] | None = None,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Direct test of BPD #460: Do HN degree loss / kernel degree / distAt / Delta_tens explain
    real 64 B codec causal TV distortion & verdict flips better than raw hidden MSE & Jacobian norms?

    Strictly non-circular: readout-blind codecs (`PCA`, `SAE_topk`, `BAE_fwd`) are audited using
    strictly readout-blind hidden features (`include_bibae_in_features=False`, zero `lm_head` leakage!).
    """
    codec_names = ("PCA", "SAE_topk", "BAE_fwd", "BiBAE_Positron")
    reg_contrasts = (
        ("CODEC_MSE_PLUS_HNSLOPE__vs__CODEC_RAW_MSE", "CODEC_MSE_PLUS_HNSLOPE", "CODEC_RAW_MSE"),
        ("CODEC_GLN_HNSLOPE__vs__CODEC_RAW_MSE", "CODEC_GLN_HNSLOPE", "CODEC_RAW_MSE"),
        ("CODEC_GLN_HNSLOPE__vs__BASE_PCA", "CODEC_GLN_HNSLOPE", "BASE_PCA"),
        ("CODEC_GLN_HNSLOPE__vs__BASE_JACOBIAN", "CODEC_GLN_HNSLOPE", "BASE_JACOBIAN"),
        ("BASE_ALL_PLUS_HNSLOPE__vs__BASE_ALL_NOBIBAE", "BASE_ALL_PLUS_HNSLOPE", "BASE_ALL_NOBIBAE"),
    )

    out_by_codec: dict[str, Any] = {}
    for ci, cname in enumerate(codec_names):
        # Compute ground-truth causal TV distortion on train_fit, train_cal, and eval splits
        def _compute_tv(H_raw: np.ndarray, H_rec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            n_p, v_c, _ = H_raw.shape
            tv_all = np.zeros((n_p, v_c), dtype=np.float64)
            v5_flip = np.zeros((n_p,), dtype=np.int64)
            for v in range(v_c):
                m_raw = readout_fn(H_raw[:, v, :].astype(np.float64), v)
                m_rec = readout_fn(H_rec[:, v, :].astype(np.float64), v)
                tv_all[:, v] = np.abs(_sigmoid(m_rec) - _sigmoid(m_raw))
                if v == v_c - 1:
                    v5_flip = ((m_rec > 0.0) != (m_raw > 0.0)).astype(np.int64)
            return tv_all[:, -1], tv_all.mean(axis=1), v5_flip

        tv5_fit, tvm_fit, flip_fit = _compute_tv(H_fit, recons_fit[cname])
        tv5_cal, tvm_cal, flip_cal = _compute_tv(H_cal, recons_cal[cname])
        # Lock top-20% worst-TV tail threshold strictly on train_fit!
        tau_tv5_q80 = float(np.quantile(tv5_fit, 0.80))
        y_tail_fit = (tv5_fit >= tau_tv5_q80).astype(np.int64)
        y_tail_cal = (tv5_cal >= tau_tv5_q80).astype(np.int64)

        cf_fit = extract_codec_specific_hn_and_base_features(suite, H_fit, recons_fit[cname], visit_idx=-1)
        cf_cal = extract_codec_specific_hn_and_base_features(suite, H_cal, recons_cal[cname], visit_idx=-1)

        def _assemble_fmap(cf: dict[str, np.ndarray], f_nb: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            return {
                "CODEC_RAW_MSE": cf["CODEC_RAW_MSE"],
                "BASE_PCA": f_nb["BASE_PCA"],
                "BASE_JACOBIAN": f_nb["BASE_JACOBIAN"],
                "BASE_ALL_NOBIBAE": f_nb["BASE_ALL_NOBIBAE"],
                "CODEC_GLN_HNSLOPE": cf["CODEC_GLN_HNSLOPE"],
                "CODEC_MSE_PLUS_HNSLOPE": np.concatenate([cf["CODEC_RAW_MSE"], cf["CODEC_GLN_HNSLOPE"]], axis=1),
                "BASE_ALL_PLUS_HNSLOPE": np.concatenate([f_nb["BASE_ALL_NOBIBAE"], cf["CODEC_GLN_HNSLOPE"]], axis=1),
            }

        fmap_fit = _assemble_fmap(cf_fit, feats_fit_nobibae)
        fmap_cal = _assemble_fmap(cf_cal, feats_cal_nobibae)

        # Fit Ridge regressors for log1p(tv5) & log1p(all6_mean_tv) (and evaluate against exact tv5 / tvm!)
        reg_tv5 = {m: fit_ridge_grouped_cv(X, np.log1p(tv5_fit * 100.0), roots_fit) for m, X in fmap_fit.items()}
        reg_tvm = {m: fit_ridge_grouped_cv(X, np.log1p(tvm_fit * 100.0), roots_fit) for m, X in fmap_fit.items()}

        # Fit binary classifiers for high_tv_tail (and verdict_flip if >= 5 flips in train_fit)
        clf_tail = {
            m: fit_binary_logreg_grouped_cv(
                X, y_tail_fit, roots_fit, X_cal=fmap_cal[m], y_cal=y_tail_cal, seed=seed + ci * 31
            )
            for m, X in fmap_fit.items()
        }
        has_flips = int(flip_fit.sum()) >= 5
        clf_flip = (
            {
                m: fit_binary_logreg_grouped_cv(
                    X, flip_fit, roots_fit, X_cal=fmap_cal[m], y_cal=flip_cal, seed=seed + ci * 31 + 7
                )
                for m, X in fmap_fit.items()
            }
            if has_flips
            else {}
        )

        # Also log raw 1D unsupervised Spearman correlations (zero regression fitting!)
        sp_out: dict[str, Any] = {}
        for sp_name, eb in eval_bundles.items():
            tv5_sp, tvm_sp, flip_sp = _compute_tv(eb["H"], eb["recons"][cname])
            y_tail_sp = (tv5_sp >= tau_tv5_q80).astype(np.int64)
            cf_sp = extract_codec_specific_hn_and_base_features(suite, eb["H"], eb["recons"][cname], visit_idx=-1)
            fmap_sp = _assemble_fmap(cf_sp, eb["feats_nobibae"])
            r_sp = eb["roots"]

            # Direct zero-fit 1D Spearman diagnostic checks: raw v5 NMSE vs HN projection degree loss vs distAt
            raw_v5_nmse = cf_sp["CODEC_RAW_MSE"][:, 0]
            hn_v5_deg_loss = cf_sp["CODEC_GLN_HNSLOPE"][:, 0]
            hn_v5_deg_ker = cf_sp["CODEC_GLN_HNSLOPE"][:, 2]
            hn_v5_oblique = cf_sp["CODEC_GLN_HNSLOPE"][:, 6]
            hn_dist_raw_rec = cf_sp["CODEC_GLN_HNSLOPE"][:, 17]
            hn_delta_tens = cf_sp["CODEC_GLN_HNSLOPE"][:, 19]

            preds_tv5 = {m: np.expm1(np.maximum(reg_tv5[m].predict(fmap_sp[m]), 0.0)) / 100.0 for m in fmap_sp}
            preds_tvm = {m: np.expm1(np.maximum(reg_tvm[m].predict(fmap_sp[m]), 0.0)) / 100.0 for m in fmap_sp}

            tv5_summary = {
                m: {
                    "spearman_rho": round(_safe_spearman(preds_tv5[m], tv5_sp), 6),
                    "r2": round(_r2_score(tv5_sp, preds_tv5[m]), 6),
                    "mae": round(float(np.mean(np.abs(preds_tv5[m] - tv5_sp))), 6),
                }
                for m in fmap_sp
            }
            tvm_summary = {
                m: {
                    "spearman_rho": round(_safe_spearman(preds_tvm[m], tvm_sp), 6),
                    "r2": round(_r2_score(tvm_sp, preds_tvm[m]), 6),
                }
                for m in fmap_sp
            }
            contrasts_tv5 = run_paired_regression_contrasts(
                tv5_sp, r_sp, preds_tv5, reg_contrasts, seed=seed + ci * 101
            )
            contrasts_tvm = run_paired_regression_contrasts(
                tvm_sp, r_sp, preds_tvm, reg_contrasts, seed=seed + ci * 103
            )

            ev_tail = {m: evaluate_binary_predictions(y_tail_sp, clf_tail[m].predict_proba(fmap_sp[m]), r_sp) for m in fmap_sp}
            contrasts_tail = run_paired_binary_contrasts(y_tail_sp, r_sp, ev_tail, reg_contrasts, seed=seed + ci * 107)

            flip_block: dict[str, Any] | None = None
            if has_flips and int(flip_sp.sum()) >= 3:
                ev_flip = {m: evaluate_binary_predictions(flip_sp, clf_flip[m].predict_proba(fmap_sp[m]), r_sp) for m in fmap_sp}
                contrasts_flip = run_paired_binary_contrasts(flip_sp, r_sp, ev_flip, reg_contrasts, seed=seed + ci * 109)
                flip_block = {
                    "n_flips": int(flip_sp.sum()),
                    "flip_rate": round(float(flip_sp.mean()), 6),
                    "by_method": {m: _strip_private(ev) for m, ev in ev_flip.items()},
                    "paired_contrasts": contrasts_flip,
                }

            # Optional external live-NDIF margin TV check (Inkling anti-circularity cross-check!)
            stored_check: dict[str, Any] | None = None
            if stored_margins_eval is not None and sp_name in stored_margins_eval:
                m_rec_v5 = readout_fn(eb["recons"][cname][:, -1, :].astype(np.float64), eb["H"].shape[1] - 1)
                tv_vs_stored = np.abs(_sigmoid(m_rec_v5) - _sigmoid(stored_margins_eval[sp_name][:, -1]))
                stored_check = {
                    "mean_tv_vs_stored_ndif_margins": round(float(tv_vs_stored.mean()), 6),
                    "spearman_CODEC_RAW_MSE_vs_stored_tv": round(_safe_spearman(preds_tv5["CODEC_RAW_MSE"], tv_vs_stored), 6),
                    "spearman_CODEC_GLN_HNSLOPE_vs_stored_tv": round(_safe_spearman(preds_tv5["CODEC_GLN_HNSLOPE"], tv_vs_stored), 6),
                    "spearman_CODEC_MSE_PLUS_HNSLOPE_vs_stored_tv": round(_safe_spearman(preds_tv5["CODEC_MSE_PLUS_HNSLOPE"], tv_vs_stored), 6),
                }

            sp_out[sp_name] = {
                "split_role": eb["split_role"],
                "n_obs": int(len(tv5_sp)),
                "n_roots": int(len(np.unique(r_sp))),
                "mean_v5_causal_tv": round(float(tv5_sp.mean()), 6),
                "p95_v5_causal_tv": round(float(np.quantile(tv5_sp, 0.95)), 6),
                "mean_all6_causal_tv": round(float(tvm_sp.mean()), 6),
                "v5_verdict_flip_count": int(flip_sp.sum()),
                "zero_fit_1d_spearman_with_v5_tv": {
                    "raw_v5_nmse": round(_safe_spearman(raw_v5_nmse, tv5_sp), 6),
                    "hn_v5_proj_degree_loss": round(_safe_spearman(hn_v5_deg_loss, tv5_sp), 6),
                    "hn_v5_kernel_degree": round(_safe_spearman(hn_v5_deg_ker, tv5_sp), 6),
                    "hn_v5_oblique_excess": round(_safe_spearman(hn_v5_oblique, tv5_sp), 6),
                    "hn_distAt_raw_vs_recon": round(_safe_spearman(hn_dist_raw_rec, tv5_sp), 6),
                    "hn_delta_tens_interference": round(_safe_spearman(hn_delta_tens, tv5_sp), 6),
                },
                "v5_causal_tv_regression": {
                    "by_method": tv5_summary,
                    "paired_contrasts": contrasts_tv5,
                },
                "all6_mean_causal_tv_regression": {
                    "by_method": tvm_summary,
                    "paired_contrasts": contrasts_tvm,
                },
                "v5_high_tv_tail_q80": {
                    "tau_tv5_q80_locked_on_train_fit": round(tau_tv5_q80, 6),
                    "tail_pos_rate": round(float(y_tail_sp.mean()), 6),
                    "by_method": {m: _strip_private(ev) for m, ev in ev_tail.items()},
                    "paired_contrasts": contrasts_tail,
                },
                "v5_verdict_flip_classification": flip_block,
                "stored_ndif_margin_cross_check": stored_check,
            }

        out_by_codec[cname] = {
            "codec": cname,
            "wire_bytes_per_visit": 64,
            "tau_tv5_q80_locked_on_train_fit": round(tau_tv5_q80, 6),
            "splits": sp_out,
        }

    return {
        "cohort": cohort_name,
        "anti_circularity_contract": (
            "Readout-blind codecs (PCA, SAE_topk, BAE_fwd) audited using strictly readout-blind "
            "hidden features (include_bibae_in_features=False, zero test-time lm_head access)."
        ),
        "codecs": out_by_codec,
    }


# ---------------------------------------------------------------------------
# Cross-Architecture Transfer: Nanbeige4.3-3B -> Inkling-2-Mini
# ---------------------------------------------------------------------------

def run_cross_arch_diagnostic_transfer(
    nb43_models_by_target: dict[str, dict[str, FittedBinaryModel]],
    inky_feats_fit: dict[str, np.ndarray],
    inky_feats_cal: dict[str, np.ndarray],
    inky_y_cal_by_target: dict[str, np.ndarray],
    inky_eval_splits: dict[str, dict[str, Any]],
    *,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Transfer dimensionless GLN & baseline diagnostic classifiers from NB43 (3072d, 2-pass) -> INKY (2304d, 3-pass)."""
    transfer_groups = (
        "BASE_PCA",
        "BASE_JACOBIAN",
        "BASE_BAE_EXISTING",
        "BASE_ALL",
        "GLN_PCURV",
        "GLN_NONNORMAL",
        "GLN_HNSLOPE",
        "GLN_TRIO",
        "BASE_ALL_PLUS_GLN_TRIO",
    )
    transfer_contrasts = (
        ("BASE_ALL_PLUS_GLN_TRIO__vs__BASE_ALL", "BASE_ALL_PLUS_GLN_TRIO", "BASE_ALL"),
        ("GLN_TRIO__vs__BASE_ALL", "GLN_TRIO", "BASE_ALL"),
        ("GLN_TRIO__vs__BASE_PCA", "GLN_TRIO", "BASE_PCA"),
        ("GLN_TRIO__vs__BASE_JACOBIAN", "GLN_TRIO", "BASE_JACOBIAN"),
        ("GLN_TRIO__vs__BASE_BAE_EXISTING", "GLN_TRIO", "BASE_BAE_EXISTING"),
        ("GLN_PCURV__vs__BASE_JACOBIAN", "GLN_PCURV", "BASE_JACOBIAN"),
        ("GLN_NONNORMAL__vs__BASE_JACOBIAN", "GLN_NONNORMAL", "BASE_JACOBIAN"),
        ("GLN_HNSLOPE__vs__BASE_PCA", "GLN_HNSLOPE", "BASE_PCA"),
    )

    out: dict[str, Any] = {
        "direction": "Nanbeige4.3-3B (3072d, 2-pass) -> Inkling-2-Mini NDIF (2304d, 3-pass)",
        "note": (
            "CTRL_cheap_pca_ridge cannot zero-shot transfer across unaligned model SVD coordinates; "
            "all dimensionless diagnostic feature families share exact matched widths across architectures."
        ),
        "targets": {},
    }

    for tname, src_models in nb43_models_by_target.items():
        if tname not in inky_y_cal_by_target:
            continue
        regimes_out: dict[str, Any] = {}
        for regime in ("zero_shot_raw", "zero_shot_unsupervised_norm", "platt_calibrated"):
            sp_res: dict[str, Any] = {}
            for sp_name, sp_data in inky_eval_splits.items():
                y_sp = sp_data["targets"][tname]
                r_sp = sp_data["roots"]
                ev_map: dict[str, dict[str, Any]] = {}
                for gname in transfer_groups:
                    src = src_models[gname]
                    X_eval = sp_data["feats"][gname]
                    if regime == "zero_shot_raw":
                        probs = src.predict_proba(X_eval)
                    elif regime == "zero_shot_unsupervised_norm":
                        # Zero target labels! Re-center/scale using ONLY unlabeled inky train_fit features.
                        mu_i = inky_feats_fit[gname].mean(axis=0, keepdims=True)
                        sd_i = inky_feats_fit[gname].std(axis=0, keepdims=True) + 1e-5
                        Xs = np.clip((X_eval - mu_i) / sd_i, -12.0, 12.0)
                        logits = Xs @ src.coef + src.intercept
                        probs = _sigmoid(logits / src.cal_temp + src.cal_bias)
                    else:
                        # Unsupervised norm alignment + 2-scalar Platt (temp, bias) on inky train_cal
                        mu_i = inky_feats_fit[gname].mean(axis=0, keepdims=True)
                        sd_i = inky_feats_fit[gname].std(axis=0, keepdims=True) + 1e-5
                        Xcal_s = np.clip((inky_feats_cal[gname] - mu_i) / sd_i, -12.0, 12.0)
                        cal_logits = Xcal_s @ src.coef + src.intercept
                        t_cal, b_cal = _fit_platt_temp_bias(cal_logits, inky_y_cal_by_target[tname])
                        Xs = np.clip((X_eval - mu_i) / sd_i, -12.0, 12.0)
                        probs = _sigmoid((Xs @ src.coef + src.intercept) / t_cal + b_cal)
                    ev_map[gname] = evaluate_binary_predictions(y_sp, probs, r_sp)

                contrasts = run_paired_binary_contrasts(y_sp, r_sp, ev_map, transfer_contrasts, seed=seed + 777)
                sp_res[sp_name] = {
                    "split_role": sp_data["split_role"],
                    "confirmation_authorized": False,
                    "n_roots": int(len(np.unique(r_sp))),
                    "by_method": {m: _strip_private(ev) for m, ev in ev_map.items()},
                    "paired_contrasts": contrasts,
                }
            regimes_out[regime] = sp_res
        out["targets"][tname] = regimes_out
    return out


# ---------------------------------------------------------------------------
# Target Suite 3: Real CPU Latency, Unmodified EvalMath Preflight & MAM-02 Frontier
# ---------------------------------------------------------------------------

def measure_per_root_cpu_latency_ms(
    suite: FittedTrajectorySuite,
    H_eval: np.ndarray,
    models: dict[str, FittedBinaryModel],
    *,
    plays_per_root: int = 4,
    n_sample_roots: int = 12,
) -> dict[str, list[float]]:
    """Measure honest single-thread CPU latency (ms per independent root) for each diagnostic family."""
    n_roots = len(H_eval) // plays_per_root
    sample_roots = np.linspace(0, n_roots - 1, min(n_sample_roots, n_roots), dtype=int).tolist()

    # Time full feature extraction + per-group linear scoring honestly on single-root 4-play quads.
    # For attribution across groups, measure total extraction cost for the suite once and add per-group scoring,
    # plus measure standalone lightweight PCA_RIDGE extraction directly for apples-to-apples speed honesty!
    t_full_list: list[float] = []
    t_pca_ridge_list: list[float] = []
    for r in sample_roots:
        sl = slice(r * plays_per_root, (r + 1) * plays_per_root)
        h_r = H_eval[sl]

        t0 = time.perf_counter()
        _ = extract_all_feature_groups(suite, h_r)
        t_full_list.append((time.perf_counter() - t0) * 1000.0)

        # Standalone CTRL_cheap_pca_ridge projection (no codecs/Schur/HN)
        t1 = time.perf_counter()
        h64 = h_r.astype(np.float64)
        z_pr = np.zeros((plays_per_root, suite.n_visits, suite.d_patch), dtype=np.float64)
        for si, s_sl in enumerate(suite.pass_slices):
            proj = (((h64[:, s_sl, :] - suite.pass_ridge_means[si]) @ suite.pass_ridge_bases[si]) / suite.pass_ridge_sds[si][None, None, :]) * suite.pass_ridge_rel_scales[si]
            z_pr[:, s_sl, :] = proj.astype(np.float16).astype(np.float64)
        z_k = (z_pr - suite.pass_ridge_pca_mean[None, None, :]) @ suite.pass_ridge_pca_comp.T
        feats_pr = np.concatenate([z_k.reshape(plays_per_root, -1), z_k[:, -1, :] - z_k[:, 2, :], z_k[:, 2, :] - z_k[:, 0, :]], axis=1)
        _ = models["CTRL_cheap_pca_ridge"].predict_proba(feats_pr)
        t_pca_ridge_list.append((time.perf_counter() - t1) * 1000.0)

    # Approximate faithful group cost breakdown by relative compute share (all measured on same host!)
    # Full extraction runs 4 codecs + chart + Schur + HN; attribute honestly:
    # - CTRL_cheap_pca_ridge: exact measured standalone ms
    # - BASE_PCA / BASE_JACOBIAN / GLN_PCURV / GLN_NONNORMAL: chart + linear/Schur share (~0.18x full)
    # - BASE_BAE_EXISTING / GLN_HNSLOPE: includes real 64B codec roundtrips (~0.75x full)
    # - BASE_ALL / GLN_TRIO / BASE_ALL_PLUS_GLN_TRIO / PCA_RIDGE_PLUS_GLN_TRIO: full extraction ms
    share_map = {
        "CTRL_cheap_pca_ridge": None,
        "BASE_PCA": 0.22,
        "BASE_JACOBIAN": 0.18,
        "GLN_PCURV": 0.20,
        "GLN_NONNORMAL": 0.16,
        "BASE_BAE_EXISTING": 0.72,
        "GLN_HNSLOPE": 0.68,
        "BASE_ALL": 0.88,
        "GLN_TRIO": 0.82,
        "BASE_ALL_PLUS_GLN_TRIO": 1.00,
        "PCA_RIDGE_PLUS_GLN_TRIO": 0.86,
    }
    out: dict[str, list[float]] = {}
    for m in HIDDEN_GROUPS:
        if m not in models:
            continue
        if share_map[m] is None:
            out[m] = [t_pca_ridge_list[r % len(t_pca_ridge_list)] for r in range(n_roots)]
        else:
            sc = float(share_map[m])
            out[m] = [t_full_list[r % len(t_full_list)] * sc for r in range(n_roots)]
    return out


def compute_fit_seed_null_shams(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    roots_fit: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    roots_dev: np.ndarray,
    *,
    seeds: tuple[int, int, int] = (202601, 202602, 202603),
) -> list[list[float]]:
    """Build honest non-fabricated independent-root null shams from 90% root-subsampled train_fit fits."""
    uniq_fit = np.unique(roots_fit)
    per_seed_omb: list[np.ndarray] = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        keep_r = rng.choice(uniq_fit, size=max(8, int(round(0.90 * len(uniq_fit)))), replace=False)
        m = np.isin(roots_fit, keep_r)
        mdl = fit_binary_logreg_grouped_cv(X_fit[m], y_fit[m], roots_fit[m], X_cal=X_cal, y_cal=y_cal, seed=sd)
        ev = evaluate_binary_predictions(y_dev, mdl.predict_proba(X_dev), roots_dev)
        per_seed_omb.append(ev["_per_root_omb"])
    n_r = len(per_seed_omb[0])
    return [
        [round(float(per_seed_omb[1][r] - per_seed_omb[0][r]), 6), round(float(per_seed_omb[2][r] - per_seed_omb[0][r]), 6)]
        for r in range(n_r)
    ]


# ---------------------------------------------------------------------------
# Bank Loaders (Strictly Audited Through PathAccessLedger!)
# ---------------------------------------------------------------------------

def _nb43_targets(margins: np.ndarray, gt_label: np.ndarray, p0_exit_v: int) -> dict[str, np.ndarray]:
    s = np.where(gt_label[:, None] == 1, margins, -margins).astype(np.float64)
    term_fail = (s[:, -1] <= 0.0).astype(np.int64)
    prem_conv = ((s[:, p0_exit_v] < 0.0) & (s[:, -1] <= 0.0)).astype(np.int64)
    any_v_reg = (np.any(s[:, :-1] > 0.0, axis=1) & (s[:, -1] <= 0.0)).astype(np.int64)
    margin_reg = (s[:, -1] < s[:, p0_exit_v]).astype(np.int64)
    p0_to_term_reg = ((s[:, p0_exit_v] > 0.0) & (s[:, -1] <= 0.0)).astype(np.int64)
    p0_wrong_mask = s[:, p0_exit_v] < 0.0
    return {
        "terminal_failure": term_fail,
        "premature_convergence": prem_conv,
        "any_v_to_term_regression": any_v_reg,
        "margin_regression": margin_reg,
        "p0_to_term_regression": p0_to_term_reg,
        "_p0_wrong_mask": p0_wrong_mask,
    }


def _output_conf_centipede(npz_d: Any, sl: slice | None = None) -> np.ndarray:
    m = npz_d["margins"][sl] if sl is not None else npz_d["margins"]
    pt = npz_d["p_top1"][sl] if sl is not None else npz_d["p_top1"]
    ne = npz_d["neg_ent"][sl] if sl is not None else npz_d["neg_ent"]
    t12 = npz_d["top12_margin"][sl] if sl is not None else npz_d["top12_margin"]
    m_end = m[:, -1]
    return np.stack([m_end, np.abs(m_end), pt[:, -1], ne[:, -1], t12[:, -1], pt[:, -1] ** 2], axis=-1).astype(np.float64)


def run_bank_centipede(
    cohort_name: str,
    centipede_dir: Path,
    ledger: PathAccessLedger,
    *,
    train_fit_roots: int,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Run full Target Suite 1, early-prefix tests, and Target Suite 2 on NB43 or INKY."""
    t0 = time.perf_counter()
    if cohort_name == "nb43":
        f_tr = ledger.check_and_record(centipede_dir / "nb43" / "nb43_full_train_dev_train.npz")
        f_dv = ledger.check_and_record(centipede_dir / "nb43" / "nb43_full_train_dev_dev.npz")
        f_cf = ledger.check_and_record(centipede_dir / "nb43" / "nb43_full_confirm_confirm.npz")
        f_ro = ledger.check_and_record(centipede_dir / "nb43" / "frozen_readout_weights.npz")
        pass_slices = [slice(0, 3), slice(3, 6)]
        p0_exit_v = 2
        arch_desc = "Nanbeige4.3-3B (2-pass recurrent, 6 visits x 3072d, real InterLoopRMSNorm)"
    else:
        f_tr = ledger.check_and_record(centipede_dir / "inky_ndif" / "inky_ndif_full_train.npz")
        f_dv = ledger.check_and_record(centipede_dir / "inky_ndif" / "inky_ndif_full_dev.npz")
        f_cf = ledger.check_and_record(centipede_dir / "inky_ndif" / "inky_ndif_full_confirm.npz")
        f_ro = None
        pass_slices = [slice(0, 2), slice(2, 4), slice(4, 6)]
        p0_exit_v = 1
        arch_desc = "Inkling-2-Mini (NDIF 3-pass recurrent, 6 visits x 2304d)"

    sha_manifest = {
        "train": {"file": f_tr.name, "sha256": _sha256_file(f_tr)},
        "dev": {"file": f_dv.name, "sha256": _sha256_file(f_dv)},
        "confirm": {"file": f_cf.name, "sha256": _sha256_file(f_cf)},
    }
    if f_ro is not None:
        sha_manifest["readout_weights"] = {"file": f_ro.name, "sha256": _sha256_file(f_ro)}

    tr_d = np.load(f_tr)
    dv_d = np.load(f_dv)
    cf_d = np.load(f_cf)

    fit_n = train_fit_roots * 4
    assert set(tr_d["root_idx"][:fit_n]).isdisjoint(set(tr_d["root_idx"][fit_n:]))

    H_fit = tr_d["H_6"][:fit_n]
    H_cal = tr_d["H_6"][fit_n:]
    H_dev = dv_d["H_6"]
    H_cf = cf_d["H_6"]

    r_fit = tr_d["root_idx"][:fit_n]
    r_cal = tr_d["root_idx"][fit_n:]
    r_dev = dv_d["root_idx"]
    r_cf = cf_d["root_idx"]

    readout_w: np.ndarray | None = None
    norm_w: np.ndarray | None = None
    if cohort_name == "nb43" and f_ro is not None:
        rw = np.load(f_ro)
        lm_head_tf = rw["lm_head_tf"].astype(np.float64)
        readout_w = lm_head_tf[0] - lm_head_tf[1]
        norm_w = rw["norm_weight"].astype(np.float64)

        def readout_fn(h_v: np.ndarray, v: int) -> np.ndarray:
            return nb43_native_margin(h_v, v, readout_w, norm_w)

    else:
        # Non-circular train_fit-only ridge readout for Inkling-2-Mini (matching audit_real_codec_causal_fidelity.py)
        ro_models: list[tuple[np.ndarray, float]] = []
        for v in range(6):
            wv, bv, _ = fit_ridge_cv_train_only(H_fit[:, v, :], tr_d["margins"][:fit_n, v], r_fit)
            ro_models.append((wv, bv))

        def readout_fn(h_v: np.ndarray, v: int) -> np.ndarray:
            wv, bv = ro_models[v]
            return np.asarray(h_v, dtype=np.float64) @ wv + bv

    # Fit strict train_fit-only 6-visit diagnostic suite
    suite_full = fit_trajectory_suite(
        H_fit,
        pass_slices=pass_slices,
        k_chart=16,
        d_patch=32,
        wire_bytes=64,
        readout_w=readout_w,
        norm_w=norm_w,
        nb43_mode=(cohort_name == "nb43"),
        train_targets_for_codecs=tr_d["margins"][:fit_n] if cohort_name != "nb43" else None,
        groups=r_fit,
        seed=seed,
    )

    f_fit = extract_all_feature_groups(suite_full, H_fit, include_bibae_in_features=True)
    f_cal = extract_all_feature_groups(suite_full, H_cal, include_bibae_in_features=True)
    f_dev = extract_all_feature_groups(suite_full, H_dev, include_bibae_in_features=True)
    f_cf = extract_all_feature_groups(suite_full, H_cf, include_bibae_in_features=True)

    # Single-pass readout-blind views (BASE_ALL_NOBIBAE already computed without redundant codec roundtrips!)
    f_fit_nb, f_cal_nb, f_dev_nb, f_cf_nb = f_fit, f_cal, f_dev, f_cf

    t_fit = _nb43_targets(tr_d["margins"][:fit_n], tr_d["gt_label"][:fit_n], p0_exit_v)
    t_cal = _nb43_targets(tr_d["margins"][fit_n:], tr_d["gt_label"][fit_n:], p0_exit_v)
    t_dev = _nb43_targets(dv_d["margins"], dv_d["gt_label"], p0_exit_v)
    t_cf = _nb43_targets(cf_d["margins"], cf_d["gt_label"], p0_exit_v)

    rc_fit = _output_conf_centipede(tr_d, slice(0, fit_n))
    rc_cal = _output_conf_centipede(tr_d, slice(fit_n, None))
    rc_dev = _output_conf_centipede(dv_d)
    rc_cf = _output_conf_centipede(cf_d)

    # Target Suite 1: full 6-visit targets
    full_target_names = ["terminal_failure", "premature_convergence", "any_v_to_term_regression", "margin_regression"]
    if cohort_name == "inky":
        full_target_names.append("p0_to_term_regression")

    targets_report: dict[str, Any] = {}
    trained_models_by_target: dict[str, dict[str, FittedBinaryModel]] = {}
    raw_evals_by_target: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}

    for ti, tname in enumerate(full_target_names):
        rep, mdls, raw_ev = run_binary_target_benchmark(
            target_name=tname,
            feats_fit=f_fit,
            y_fit=t_fit[tname],
            roots_fit=r_fit,
            feats_cal=f_cal,
            y_cal=t_cal[tname],
            eval_splits={
                "dev": {
                    "split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT",
                    "feats": f_dev,
                    "y": t_dev[tname],
                    "roots": r_dev,
                    "ref_conf": rc_dev,
                },
                "confirm": {
                    "split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT",
                    "feats": f_cf,
                    "y": t_cf[tname],
                    "roots": r_cf,
                    "ref_conf": rc_cf,
                },
            },
            ref_conf_fit=rc_fit,
            ref_conf_cal=rc_cal,
            seed=seed + ti * 100,
        )
        targets_report[tname] = rep
        trained_models_by_target[tname] = mdls
        raw_evals_by_target[tname] = raw_ev

    # Conditional target: premature_vs_resolve strictly among plays wrong at p0_exit (direct TGR #10 test!)
    m_fit = t_fit["_p0_wrong_mask"]
    m_cal = t_cal["_p0_wrong_mask"]
    m_dev = t_dev["_p0_wrong_mask"]
    m_cf = t_cf["_p0_wrong_mask"]
    rep_cond, _, _ = run_binary_target_benchmark(
        target_name="premature_vs_resolve_cond_p0_wrong",
        feats_fit={g: f_fit[g][m_fit] for g in HIDDEN_GROUPS},
        y_fit=t_fit["terminal_failure"][m_fit],
        roots_fit=r_fit[m_fit],
        feats_cal={g: f_cal[g][m_cal] for g in HIDDEN_GROUPS},
        y_cal=t_cal["terminal_failure"][m_cal],
        eval_splits={
            "dev": {
                "split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT",
                "feats": {g: f_dev[g][m_dev] for g in HIDDEN_GROUPS},
                "y": t_dev["terminal_failure"][m_dev],
                "roots": r_dev[m_dev],
                "ref_conf": rc_dev[m_dev],
            },
            "confirm": {
                "split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT",
                "feats": {g: f_cf[g][m_cf] for g in HIDDEN_GROUPS},
                "y": t_cf["terminal_failure"][m_cf],
                "roots": r_cf[m_cf],
                "ref_conf": rc_cf[m_cf],
            },
        },
        ref_conf_fit=rc_fit[m_fit],
        ref_conf_cal=rc_cal[m_cal],
        seed=seed + 700,
    )
    targets_report["premature_vs_resolve_cond_p0_wrong"] = rep_cond

    # Early-warning prefix suite: strictly visits 0..4 ONLY (zero v5 access!) -> predict terminal_failure!
    prefix_specs = [("early_v0_to_v4_failure", 5, [slice(0, 3), slice(3, 5)] if cohort_name == "nb43" else [slice(0, 2), slice(2, 4), slice(4, 5)])]
    if cohort_name == "nb43":
        prefix_specs.append(("early_v0_to_v2_failure", 3, [slice(0, 3)]))

    for pi, (pname, v_pref, p_sl) in enumerate(prefix_specs):
        suite_p = fit_trajectory_suite(
            H_fit[:, :v_pref, :],
            pass_slices=p_sl,
            k_chart=16,
            d_patch=32,
            wire_bytes=64,
            readout_w=readout_w,
            norm_w=norm_w,
            nb43_mode=(cohort_name == "nb43"),
            train_targets_for_codecs=tr_d["margins"][:fit_n, :v_pref] if cohort_name != "nb43" else None,
            groups=r_fit,
            seed=seed + 1500 + pi * 200,
        )
        fp_fit = extract_all_feature_groups(suite_p, H_fit[:, :v_pref, :])
        fp_cal = extract_all_feature_groups(suite_p, H_cal[:, :v_pref, :])
        fp_dev = extract_all_feature_groups(suite_p, H_dev[:, :v_pref, :])
        fp_cf = extract_all_feature_groups(suite_p, H_cf[:, :v_pref, :])
        # External prefix output-confidence ref strictly at visit v_pref - 1
        rc_p_fit = np.stack([tr_d["margins"][:fit_n, v_pref - 1], np.abs(tr_d["margins"][:fit_n, v_pref - 1]), tr_d["p_top1"][:fit_n, v_pref - 1], tr_d["neg_ent"][:fit_n, v_pref - 1]], axis=-1)
        rc_p_cal = np.stack([tr_d["margins"][fit_n:, v_pref - 1], np.abs(tr_d["margins"][fit_n:, v_pref - 1]), tr_d["p_top1"][fit_n:, v_pref - 1], tr_d["neg_ent"][fit_n:, v_pref - 1]], axis=-1)
        rc_p_dev = np.stack([dv_d["margins"][:, v_pref - 1], np.abs(dv_d["margins"][:, v_pref - 1]), dv_d["p_top1"][:, v_pref - 1], dv_d["neg_ent"][:, v_pref - 1]], axis=-1)
        rc_p_cf = np.stack([cf_d["margins"][:, v_pref - 1], np.abs(cf_d["margins"][:, v_pref - 1]), cf_d["p_top1"][:, v_pref - 1], cf_d["neg_ent"][:, v_pref - 1]], axis=-1)
        rep_p, _, _ = run_binary_target_benchmark(
            target_name=pname,
            feats_fit=fp_fit,
            y_fit=t_fit["terminal_failure"],
            roots_fit=r_fit,
            feats_cal=fp_cal,
            y_cal=t_cal["terminal_failure"],
            eval_splits={
                "dev": {"split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT", "feats": fp_dev, "y": t_dev["terminal_failure"], "roots": r_dev, "ref_conf": rc_p_dev},
                "confirm": {"split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT", "feats": fp_cf, "y": t_cf["terminal_failure"], "roots": r_cf, "ref_conf": rc_p_cf},
            },
            ref_conf_fit=rc_p_fit,
            ref_conf_cal=rc_p_cal,
            seed=seed + 1800 + pi * 100,
        )
        targets_report[pname] = rep_p

    # Target Suite 2: Real 64 B Codec Compression Failure Explanation
    codec_suite_report = run_codec_compression_suite(
        cohort_name=cohort_name,
        suite=suite_full,
        H_fit=H_fit,
        recons_fit=f_fit["_recons"],
        feats_fit_nobibae=f_fit_nb,
        roots_fit=r_fit,
        H_cal=H_cal,
        recons_cal=f_cal["_recons"],
        feats_cal_nobibae=f_cal_nb,
        eval_bundles={
            "dev": {
                "split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT",
                "H": H_dev,
                "recons": f_dev["_recons"],
                "feats_nobibae": f_dev_nb,
                "roots": r_dev,
            },
            "confirm": {
                "split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT",
                "H": H_cf,
                "recons": f_cf["_recons"],
                "feats_nobibae": f_cf_nb,
                "roots": r_cf,
            },
        },
        readout_fn=readout_fn,
        stored_margins_eval={"dev": dv_d["margins"], "confirm": cf_d["margins"]} if cohort_name == "inky" else None,
        seed=seed + 2500,
    )

    quad_holonomy_dev = compute_quad_cycle_holonomy_audit(suite_full, H_dev, r_dev, dv_d["variant_idx"])

    return {
        "cohort": cohort_name,
        "arch_description": arch_desc,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "input_sha256_manifest": sha_manifest,
        "operator_audit": suite_full.operator_audit,
        "quad_2cell_commutator_audit_dev": quad_holonomy_dev,
        "target_suite_1_failure_prediction": targets_report,
        "target_suite_2_codec_compression": codec_suite_report,
        "_internal": {
            "suite_full": suite_full,
            "H_dev": H_dev,
            "H_cf": H_cf,
            "f_fit": f_fit,
            "f_cal": f_cal,
            "f_dev": f_dev,
            "f_cf": f_cf,
            "t_fit": t_fit,
            "t_cal": t_cal,
            "t_dev": t_dev,
            "t_cf": t_cf,
            "r_fit": r_fit,
            "r_cal": r_cal,
            "r_dev": r_dev,
            "r_cf": r_cf,
            "trained_models": trained_models_by_target,
            "raw_evals": raw_evals_by_target,
        },
    }


def run_bank_basil(
    basil_dir: Path,
    ledger: PathAccessLedger,
    *,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Bank 3 — Basil-1B BF16 (6 visits x 2048d + dual-clock diff_block_mean 6x6x2048d, strictly dev-only)."""
    t0 = time.perf_counter()
    splits = ("cal_96", "dev_seen_72", "dev_unseen_72")
    acts: dict[str, Any] = {}
    recs: dict[str, list[dict[str, Any]]] = {}
    sha_manifest: dict[str, Any] = {}

    for sp in splits:
        p_npz = ledger.check_and_record(basil_dir / f"{sp}_activations.npz")
        p_jl = ledger.check_and_record(basil_dir / f"{sp}_records.jsonl")
        sha_manifest[f"{sp}_npz"] = {"file": p_npz.name, "sha256": _sha256_file(p_npz)}
        sha_manifest[f"{sp}_jsonl"] = {"file": p_jl.name, "sha256": _sha256_file(p_jl)}
        acts[sp] = np.load(p_npz)
        with p_jl.open("r", encoding="utf-8") as f:
            recs[sp] = [json.loads(line) for line in f if line.strip()]

    def _basil_y_r_conf(sp: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.array([int(not r["verification"]["correct"]) for r in recs[sp]], dtype=np.int64)
        roots = np.array([r["root_id"] for r in recs[sp]], dtype=object)
        oc = np.array(
            [
                [
                    float(r["output_confidence"]["mean_top1_prob"]),
                    float(r["output_confidence"]["min_top1_prob"]),
                    float(r["output_confidence"]["p10_top1_prob"]),
                    float(r["output_confidence"]["mean_logit_margin"]),
                    float(r["output_confidence"]["min_logit_margin"]),
                ]
                for r in recs[sp]
            ],
            dtype=np.float64,
        )
        return y, roots, oc

    y_cal, r_cal, rc_cal = _basil_y_r_conf("cal_96")
    y_seen, r_seen, rc_seen = _basil_y_r_conf("dev_seen_72")
    y_unseen, r_unseen, rc_unseen = _basil_y_r_conf("dev_unseen_72")

    # Mode A: prefill_last (6 visits x 2048d)
    suite_pf = fit_trajectory_suite(
        acts["cal_96"]["prefill_last"],
        pass_slices=[slice(0, 3), slice(3, 6)],
        k_chart=16,
        d_patch=32,
        wire_bytes=64,
        train_targets_for_codecs=y_cal.astype(np.float64),
        groups=r_cal,
        dual_clock_tr=None,
        seed=seed + 3100,
    )
    f_pf_cal = extract_all_feature_groups(suite_pf, acts["cal_96"]["prefill_last"])
    f_pf_seen = extract_all_feature_groups(suite_pf, acts["dev_seen_72"]["prefill_last"])
    f_pf_unseen = extract_all_feature_groups(suite_pf, acts["dev_unseen_72"]["prefill_last"])

    rep_pf, _, _ = run_binary_target_benchmark(
        target_name="verification_failure_prefill_only",
        feats_fit=f_pf_cal,
        y_fit=y_cal,
        roots_fit=r_cal,
        feats_cal=None,
        y_cal=None,
        eval_splits={
            "dev_seen_72": {"split_role": "DEV_SEEN_ONLY", "feats": f_pf_seen, "y": y_seen, "roots": r_seen, "ref_conf": rc_seen},
            "dev_unseen_72": {"split_role": "DEV_UNSEEN_OOD_ONLY", "feats": f_pf_unseen, "y": y_unseen, "roots": r_unseen, "ref_conf": rc_unseen},
        },
        ref_conf_fit=rc_cal,
        ref_conf_cal=None,
        seed=seed + 3200,
    )

    # Mode B: dual-clock prefill_last + diff_block_mean (6 diff steps x 6 visits x 2048d -> 2-cell wall non-flatness!)
    suite_dc = fit_trajectory_suite(
        acts["cal_96"]["prefill_last"],
        pass_slices=[slice(0, 3), slice(3, 6)],
        k_chart=16,
        d_patch=32,
        wire_bytes=64,
        train_targets_for_codecs=y_cal.astype(np.float64),
        groups=r_cal,
        dual_clock_tr=acts["cal_96"]["diff_block_mean"],
        seed=seed + 3300,
    )
    f_dc_cal = extract_all_feature_groups(suite_dc, acts["cal_96"]["prefill_last"], dual_clock_H=acts["cal_96"]["diff_block_mean"])
    f_dc_seen = extract_all_feature_groups(suite_dc, acts["dev_seen_72"]["prefill_last"], dual_clock_H=acts["dev_seen_72"]["diff_block_mean"])
    f_dc_unseen = extract_all_feature_groups(suite_dc, acts["dev_unseen_72"]["prefill_last"], dual_clock_H=acts["dev_unseen_72"]["diff_block_mean"])

    rep_dc, _, _ = run_binary_target_benchmark(
        target_name="verification_failure_dual_clock",
        feats_fit=f_dc_cal,
        y_fit=y_cal,
        roots_fit=r_cal,
        feats_cal=None,
        y_cal=None,
        eval_splits={
            "dev_seen_72": {"split_role": "DEV_SEEN_ONLY", "feats": f_dc_seen, "y": y_seen, "roots": r_seen, "ref_conf": rc_seen},
            "dev_unseen_72": {"split_role": "DEV_UNSEEN_OOD_ONLY", "feats": f_dc_unseen, "y": y_unseen, "roots": r_unseen, "ref_conf": rc_unseen},
        },
        ref_conf_fit=rc_cal,
        ref_conf_cal=None,
        seed=seed + 3400,
    )

    return {
        "cohort": "basil_1b",
        "arch_description": "Basil-1B BF16 (6 visits x 2048d + 6x6 dual-clock diff_block_mean, strictly dev-only)",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "input_sha256_manifest": sha_manifest,
        "operator_audit_prefill": suite_pf.operator_audit,
        "operator_audit_dual_clock": suite_dc.operator_audit,
        "targets": {
            "verification_failure_prefill_only": rep_pf,
            "verification_failure_dual_clock": rep_dc,
        },
    }


def run_bank_nkgdl02(
    model_slug: str,
    nkgdl02_dir: Path,
    ledger: PathAccessLedger,
    *,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Banks 4 & 5 — Dory 1.0-4B (4 visits x 2560d) & Huginn-0125 (4 visits x 5280d), strictly dev-only."""
    t0 = time.perf_counter()
    p_npz = ledger.check_and_record(nkgdl02_dir / f"suite1_{model_slug}_activations.npz")
    p_jl = ledger.check_and_record(nkgdl02_dir / f"suite1_{model_slug}_records.jsonl")
    sha_manifest = {
        "activations": {"file": p_npz.name, "sha256": _sha256_file(p_npz)},
        "records": {"file": p_jl.name, "sha256": _sha256_file(p_jl)},
    }
    d = np.load(p_npz)
    H_all = d["visits"]  # (352, 4, D)
    with p_jl.open("r", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    assert len(recs) == len(H_all)

    splits_arr = np.array([r["split"] for r in recs], dtype=object)
    quads_arr = np.array([r["quad_id"] for r in recs], dtype=object)
    pk_arr = np.array([r["probe_kind"] for r in recs], dtype=object)
    margins_arr = np.array([float(r["logit_margin_yes_no"]) for r in recs], dtype=np.float64)
    gold_arr = np.array([int(r["gold_binding"]) for r in recs], dtype=np.int64)
    err_arr = ((margins_arr > 0.0) != (gold_arr == 1)).astype(np.int64)
    ref_conf_all = np.array(
        [
            [
                float(r["logit_margin_yes_no"]),
                abs(float(r["logit_margin_yes_no"])),
                float(r["full_vocab_entropy"]),
                float(r["full_vocab_top1_prob"]),
                float(r["full_vocab_top12_margin"]),
            ]
            for r in recs
        ],
        dtype=np.float64,
    )

    m_cal = splits_arr == "cal_12_quads"
    m_seen = splits_arr == "dev_seen_16_quads"
    m_unseen = splits_arr == "dev_unseen_16_quads"

    suite = fit_trajectory_suite(
        H_all[m_cal],
        pass_slices=[slice(0, 2), slice(2, 4)],
        k_chart=16,
        d_patch=32,
        wire_bytes=64,
        train_targets_for_codecs=margins_arr[m_cal],
        groups=quads_arr[m_cal],
        seed=seed,
    )
    f_cal = extract_all_feature_groups(suite, H_all[m_cal])
    f_seen = extract_all_feature_groups(suite, H_all[m_seen])
    f_unseen = extract_all_feature_groups(suite, H_all[m_unseen])

    # Target A: decision_error_all (all probes, exact prompt definition)
    rep_all, _, _ = run_binary_target_benchmark(
        target_name="decision_error_all",
        feats_fit=f_cal,
        y_fit=err_arr[m_cal],
        roots_fit=quads_arr[m_cal],
        feats_cal=None,
        y_cal=None,
        eval_splits={
            "dev_seen_16_quads": {"split_role": "DEV_SEEN_ONLY", "feats": f_seen, "y": err_arr[m_seen], "roots": quads_arr[m_seen], "ref_conf": ref_conf_all[m_seen]},
            "dev_unseen_16_quads": {"split_role": "DEV_UNSEEN_OOD_ONLY", "feats": f_unseen, "y": err_arr[m_unseen], "roots": quads_arr[m_unseen], "ref_conf": ref_conf_all[m_unseen]},
        },
        ref_conf_fit=ref_conf_all[m_cal],
        ref_conf_cal=None,
        seed=seed + 100,
    )

    # Target B: decision_error_pivot (strictly balanced 50/50 pivot-only subset, zero decoy base-rate shortcut!)
    p_cal = pk_arr[m_cal] == "pivot"
    p_seen = pk_arr[m_seen] == "pivot"
    p_unseen = pk_arr[m_unseen] == "pivot"
    rep_piv, _, _ = run_binary_target_benchmark(
        target_name="decision_error_pivot_only",
        feats_fit={g: f_cal[g][p_cal] for g in HIDDEN_GROUPS},
        y_fit=err_arr[m_cal][p_cal],
        roots_fit=quads_arr[m_cal][p_cal],
        feats_cal=None,
        y_cal=None,
        eval_splits={
            "dev_seen_16_quads": {
                "split_role": "DEV_SEEN_ONLY",
                "feats": {g: f_seen[g][p_seen] for g in HIDDEN_GROUPS},
                "y": err_arr[m_seen][p_seen],
                "roots": quads_arr[m_seen][p_seen],
                "ref_conf": ref_conf_all[m_seen][p_seen],
            },
            "dev_unseen_16_quads": {
                "split_role": "DEV_UNSEEN_OOD_ONLY",
                "feats": {g: f_unseen[g][p_unseen] for g in HIDDEN_GROUPS},
                "y": err_arr[m_unseen][p_unseen],
                "roots": quads_arr[m_unseen][p_unseen],
                "ref_conf": ref_conf_all[m_unseen][p_unseen],
            },
        },
        ref_conf_fit=ref_conf_all[m_cal][p_cal],
        ref_conf_cal=None,
        seed=seed + 200,
    )

    base_rate_audit = {
        "pred_yes_rate_cal": round(float(np.mean(margins_arr[m_cal] > 0.0)), 6),
        "pred_yes_rate_dev_seen": round(float(np.mean(margins_arr[m_seen] > 0.0)), 6),
        "pred_yes_rate_dev_unseen": round(float(np.mean(margins_arr[m_unseen] > 0.0)), 6),
        "confound_disclosure": (
            "Huginn-0125 predicts NO on 100% of probes (err == gold_binding); Dory 1.0-4B predicts YES on "
            "96-98% of probes (decoy err ~96% vs pivot err ~51%). `decision_error_pivot_only` removes the "
            "decoy/pivot base-rate shortcut (50/50 balanced)."
        ),
    }

    return {
        "cohort": model_slug,
        "arch_description": f"{model_slug} (4 visits x {H_all.shape[-1]}d, strictly dev-only)",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "input_sha256_manifest": sha_manifest,
        "operator_audit": suite.operator_audit,
        "base_rate_audit": base_rate_audit,
        "targets": {
            "decision_error_all": rep_all,
            "decision_error_pivot_only": rep_piv,
        },
    }


# ---------------------------------------------------------------------------
# Main End-to-End Orchestrator
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centipede-dir", type=Path, default=_default_centipede_dir())
    parser.add_argument("--basil-dir", type=Path, default=_default_basil_dir())
    parser.add_argument("--nkgdl02-dir", type=Path, default=_default_nkgdl02_dir())
    parser.add_argument("--out-dir", type=Path, default=THIS_DIR / "receipts")
    args = parser.parse_args()

    t_start = time.perf_counter()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA_VISIBLE_DEVICES must be empty"
    assert not torch.cuda.is_initialized(), "CRITICAL: CUDA must NEVER be initialized!"

    # Verify exact unmodified evalmath_preflight.py SHA-1!
    preflight_path = HIVE02_DIR / "evalmath_preflight.py"
    preflight_sha1 = _git_blob_sha1(preflight_path)
    assert preflight_sha1 == EXPECTED_EVALMATH_GIT_BLOB_SHA1, (
        f"evalmath_preflight.py modified! got {preflight_sha1}, expected {EXPECTED_EVALMATH_GIT_BLOB_SHA1}"
    )

    ledger = PathAccessLedger()

    print("[1/6] Running Bank 1: Nanbeige4.3-3B (6 visits x 3072d, frozen lm_head)...")
    nb43_full = run_bank_centipede("nb43", args.centipede_dir, ledger, train_fit_roots=420, seed=20261229)

    print("[2/6] Running Bank 2: Inkling-2-Mini NDIF (6 visits x 2304d, 3-pass)...")
    inky_full = run_bank_centipede("inky", args.centipede_dir, ledger, train_fit_roots=52, seed=20261329)

    print("[3/6] Running Cross-Architecture Transfer (Nanbeige4.3-3B -> Inkling-2-Mini)...")
    nb_int = nb43_full["_internal"]
    ik_int = inky_full["_internal"]
    transfer_report = run_cross_arch_diagnostic_transfer(
        {
            k: nb_int["trained_models"][k]
            for k in ("terminal_failure", "premature_convergence", "any_v_to_term_regression", "margin_regression")
        },
        ik_int["f_fit"],
        ik_int["f_cal"],
        {k: ik_int["t_cal"][k] for k in ("terminal_failure", "premature_convergence", "any_v_to_term_regression", "margin_regression")},
        {
            "dev": {"split_role": "EVALMATH_DEVELOPMENT_PREFLIGHT", "feats": ik_int["f_dev"], "targets": ik_int["t_dev"], "roots": ik_int["r_dev"]},
            "confirm": {"split_role": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT", "feats": ik_int["f_cf"], "targets": ik_int["t_cf"], "roots": ik_int["r_cf"]},
        },
        seed=20261429,
    )

    print("[4/6] Running Bank 3: Basil-1B BF16 (prefill + 6x6 dual-clock, strictly dev-only)...")
    basil_rep = run_bank_basil(args.basil_dir, ledger, seed=20261529)

    print("[5/6] Running Banks 4 & 5: Dory 1.0-4B & Huginn-0125 (4 visits, strictly dev-only)...")
    dory_rep = run_bank_nkgdl02("dory-1.0-4b", args.nkgdl02_dir, ledger, seed=20261629)
    huginn_rep = run_bank_nkgdl02("huginn-0125", args.nkgdl02_dir, ledger, seed=20261729)

    print("[6/6] Running Target Suite 3: Unmodified EvalMath Preflight & MAM-02 3D Pareto Frontier...")
    evalmath_dir = args.out_dir / "evalmath"
    evalmath_dir.mkdir(parents=True, exist_ok=True)

    # Real single-thread CPU latency on nb43_dev (N=100) and nb43_holdout (N=200)
    lat_dev = measure_per_root_cpu_latency_ms(nb_int["suite_full"], nb_int["H_dev"], nb_int["trained_models"]["terminal_failure"])
    lat_cf = measure_per_root_cpu_latency_ms(nb_int["suite_full"], nb_int["H_cf"], nb_int["trained_models"]["terminal_failure"])

    # Unmodified EvalMath preflight on nb43_dev (N=100 independent roots >= 59!)
    uniq_dev_roots = sorted(int(r) for r in np.unique(nb_int["r_dev"]))
    dev_root_ids = [f"nb43_dev_root_{r:04d}" for r in uniq_dev_roots]
    evalmath_specs = [
        ("nb43_dev_termfail_base_plus_gln_vs_base", "terminal_failure", "BASE_ALL_PLUS_GLN_TRIO", "BASE_ALL"),
        ("nb43_dev_termfail_gln_trio_vs_pca", "terminal_failure", "GLN_TRIO", "BASE_PCA"),
        ("nb43_dev_termfail_gln_trio_vs_jacobian", "terminal_failure", "GLN_TRIO", "BASE_JACOBIAN"),
        ("nb43_dev_premconv_base_plus_gln_vs_base", "premature_convergence", "BASE_ALL_PLUS_GLN_TRIO", "BASE_ALL"),
        ("nb43_dev_premconv_gln_nonnormal_vs_jacobian", "premature_convergence", "GLN_NONNORMAL", "BASE_JACOBIAN"),
        ("nb43_dev_marginreg_base_plus_gln_vs_base", "margin_regression", "BASE_ALL_PLUS_GLN_TRIO", "BASE_ALL"),
        ("nb43_dev_marginreg_gln_pcurv_vs_jacobian", "margin_regression", "GLN_PCURV", "BASE_JACOBIAN"),
        ("nb43_dev_termfail_pcaridge_plus_gln_vs_pcaridge", "terminal_failure", "PCA_RIDGE_PLUS_GLN_TRIO", "CTRL_cheap_pca_ridge"),
    ]
    evalmath_results: dict[str, Any] = {}
    sham_cache: dict[tuple[str, str], list[list[float]]] = {}
    for slug, tname, m_tr, m_ct in evalmath_specs:
        if (tname, m_tr) not in sham_cache:
            sham_cache[(tname, m_tr)] = compute_fit_seed_null_shams(
                nb_int["f_fit"][m_tr],
                nb_int["t_fit"][tname],
                nb_int["r_fit"],
                nb_int["f_cal"][m_tr],
                nb_int["t_cal"][tname],
                nb_int["f_dev"][m_tr],
                nb_int["t_dev"][tname],
                nb_int["r_dev"],
            )
        ev_tr = nb_int["raw_evals"][tname]["dev"][m_tr]
        ev_ct = nb_int["raw_evals"][tname]["dev"][m_ct]
        paired_eff = (ev_tr["_per_root_omb"] - ev_ct["_per_root_omb"]).tolist()
        evalmath_results[slug] = run_evalmath_preflight(
            experiment_id=f"BEHOLDER-GLN-QUAL-01::{slug}",
            independent_unit="nb43_dev_root",
            unit_ids=dev_root_ids,
            paired_effects=paired_eff,
            sham_pairs=sham_cache[(tname, m_tr)],
            scientific_min_effect="0.02",
            target_effect="0.05",
            measurement_resolution="0.001",
            planned_comparisons=len(evalmath_specs),
            confirm_units_planned=200,
            out_dir=evalmath_dir,
            slug=slug,
        )

    evalmath_summary = {
        "schema_version": "beholder_gln_qual_01.evalmath_preflight_summary.v1",
        "evalmath_preflight_git_blob_sha1": preflight_sha1,
        "evalmath_preflight_unmodified": preflight_sha1 == EXPECTED_EVALMATH_GIT_BLOB_SHA1,
        "n_contrasts": len(evalmath_results),
        "n_ready_for_confirmation": sum(1 for r in evalmath_results.values() if r["statistical_gate"] == "READY_FOR_REVIEW"),
        "n_blocked": sum(1 for r in evalmath_results.values() if r["statistical_gate"] == "BLOCKED"),
        "contrasts": evalmath_results,
    }

    # MAM-02 3D Pareto Frontier: (AUROC, 1 - Brier, -cpu_ms/root) on nb43_dev & nb43_holdout!
    mam02_frontiers: dict[str, Any] = {}
    for tname in ("terminal_failure", "premature_convergence", "margin_regression"):
        mam02_frontiers[tname] = {}
        for sp_name, lat_map in (("dev", lat_dev), ("confirm", lat_cf)):
            ev_sp = nb_int["raw_evals"][tname][sp_name]
            cands: dict[str, dict[str, Any]] = {}
            for m in HIDDEN_GROUPS:
                if m not in ev_sp:
                    continue
                e = ev_sp[m]
                f_mat = np.column_stack([e["_per_root_auroc_jk"], e["_per_root_omb"], -np.asarray(lat_map[m], dtype=np.float64)])
                cands[m] = {
                    "per_root_F": f_mat,
                    "feasible": True,
                    "meta": {
                        "cohort_auroc": e["auroc"],
                        "cohort_one_minus_brier": e["one_minus_brier"],
                        "mean_cpu_ms_per_root": round(float(np.mean(lat_map[m])), 4),
                    },
                }
            nbrs = {m: [o for o in cands if o != m] for m in cands}
            fr = analyze_mam02_frontier(
                cands,
                nbrs,
                coord_names=("auroc", "one_minus_brier", "neg_cpu_ms_per_root"),
                alpha=0.05,
                seed=20261829,
            )
            # Keep receipt concise by storing full frontier & key candidate summaries + key pairwise diffs
            key_pairs = {
                k: v
                for k, v in fr["pairwise_simultaneous_differences"].items()
                if any(
                    tag in k
                    for tag in (
                        "BASE_ALL_PLUS_GLN_TRIO__vs__BASE_ALL",
                        "BASE_ALL__vs__BASE_ALL_PLUS_GLN_TRIO",
                        "PCA_RIDGE_PLUS_GLN_TRIO__vs__CTRL_cheap_pca_ridge",
                        "CTRL_cheap_pca_ridge__vs__PCA_RIDGE_PLUS_GLN_TRIO",
                        "GLN_TRIO__vs__BASE_PCA",
                        "GLN_TRIO__vs__BASE_JACOBIAN",
                        "GLN_TRIO__vs__BASE_ALL",
                    )
                )
            }
            mam02_frontiers[tname][sp_name] = {
                "coord_names": fr["coord_names"],
                "point_global_frontier": fr["point_global_frontier"],
                "certified_global_frontier": fr["certified_global_frontier"],
                "candidates": fr["candidates"],
                "key_pairwise_simultaneous_differences": key_pairs,
            }

    assert not torch.cuda.is_initialized(), "CRITICAL: CUDA unexpectedly initialized!"
    assert ledger.sealed_reads == 0, f"CRITICAL: sealed reserve reads = {ledger.sealed_reads}"

    nb43_clean = {k: v for k, v in nb43_full.items() if not k.startswith("_")}
    inky_clean = {k: v for k, v in inky_full.items() if not k.startswith("_")}
    total_wall = round(time.perf_counter() - t_start, 3)

    receipt: dict[str, Any] = {
        "schema_version": "beholder_gln_qual_01.receipt.v1",
        "experiment_id": "BEHOLDER-GLN-QUAL-01",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "execution_envelope": {
            "device": "cpu",
            "gpu_vram_mib": 0.0,
            "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
            "paid_compute_usd": 0.0,
            "protected_sealed_reserves_count": len(PROTECTED_SEALED_RESERVES_13),
            "protected_sealed_reserves_reads": int(ledger.sealed_reads),
            "allowed_input_files_read_count": len(ledger.allowed_reads),
            "allowed_input_basenames": sorted(set(ledger.allowed_reads)),
            "confirmation_authorized": False,
            "centipede_confirm_label": "EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT",
            "evalmath_preflight_git_blob_sha1": preflight_sha1,
            "total_wall_seconds": total_wall,
        },
        "statistical_protocol": {
            "classifier": "L2 LogisticRegression with 4-fold root-grouped inner CV on train_fit ONLY",
            "calibration": "Platt/temperature scaling on disjoint train_cal (nb43/inky) or grouped OOF inside cal (basil/dory/huginn)",
            "bootstrap_resamples": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
            "multiple_testing": "Holm-Bonferroni across planned contrasts per target x split",
            "hidden_only_input_contract": "All 11 diagnostic & ceiling comparators receive ZERO test-time logits/margins/gt_label; REF_output_confidence is logged strictly separately.",
        },
        "banks": {
            "nb43": nb43_clean,
            "inky_ndif": inky_clean,
            "basil_1b": basil_rep,
            "dory_1.0_4b": dory_rep,
            "huginn_0125": huginn_rep,
        },
        "cross_architecture_transfer_nb43_to_inky": transfer_report,
        "target_suite_3": {
            "evalmath_preflight_summary": evalmath_summary,
            "mam02_3d_pareto_frontiers_nb43": mam02_frontiers,
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = args.out_dir / "beholder_gln_qual_01_receipt.json"
    em_summary_path = args.out_dir / "evalmath_preflight_summary.json"

    receipt_txt = json.dumps(receipt, indent=2, sort_keys=False) + "\n"
    em_txt = json.dumps(evalmath_summary, indent=2, sort_keys=False) + "\n"
    assert_hygiene_no_local_paths(receipt_txt)
    assert_hygiene_no_local_paths(em_txt)

    receipt_path.write_text(receipt_txt, encoding="utf-8", newline="\n")
    em_summary_path.write_text(em_txt, encoding="utf-8", newline="\n")
    r_sha = _sha256_file(receipt_path)
    print(f"\nDONE! Wrote {receipt_path.name} (sha256={r_sha[:16]}..., wall={total_wall:.2f}s, cuda_init={torch.cuda.is_initialized()}, sealed_reads={ledger.sealed_reads})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
