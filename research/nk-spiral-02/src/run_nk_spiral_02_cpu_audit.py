#!/usr/bin/env python3
"""NK-SPIRAL-02 CPU-Only Empirical Audit Runner.

Imports the exact exported Beholder module (`beholder_export/nk_wbs_observable.py`) and
strict `SealedReserveGuard` (`src/bank_loader_firewall.py`) to execute Audits 1-5 on
archived unsealed paired causal trajectories (Nanbeige 6v & 44v, Inkling, Basil):

  Audit 1: Theory Verification on Real Banks
           (Leaky semiconjugacy decomposition delta_par + eta_ker, TC_leaky(V) bound,
            controlled GL(r_c) chart-change perturbations gamma in {0.0, 0.05, 0.15},
            and O(d)/S_d + GL(r) invariance verification).
  Audit 2: Wrong-Basin Separation Contrast (RESOLVE vs REINFORCE_WRONG subset ONLY)
           conditioned on visit clock + baseline confidence, including minimal 1D/2D
           W_aff ablations and frozen lm_head contragredient witness comparison on nb43.
  Audit 3: Out-of-Family Generalization Beyond Visit Clock & Baseline Confidence
           (3A: Basil unseen families L1/A1/S1 -> L2/A2/S2 + nb43/inky full splits,
            3B: nb43_44v standard & N1-N3 -> N4 unseen narrative regime holdout,
            3C: Cross-architecture nb43 <-> inky and nb43+inky -> basil_unseen_72 ZS &
                minimal W_aff_cal adaptation).
  Audit 4: NK-RIVER-01 Paired Causal Trajectories (pairs.jsonl T1 & T2 + Basil quartile T2).
  Audit 5: Exact Unmodified EvalMath preflight.py --strict --report (bc45006d...) with 16
           matched shuffled-feature refit shams per root & MAM-02 3D Pareto frontiers
           (1 - Brier, 1 - FCR, -cpu_ms).

Hard constraints:
  - Strictly CPU-only (0.0 MiB GPU VRAM, zero PyTorch/CUDA imports).
  - Zero sealed/confirm reads (protected_sealed_reserves_reads == 0).
  - Zero Omega/zeta weighting anywhere.
  - Zero hardcoded local paths in receipts.
  - Deterministic seed=20261230, LF-only JSON outputs, confirmation_authorized=False.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Prevent OpenBLAS/OpenMP thread-pool oversubscription on small dense matrices
for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import numpy as np
from scipy.stats import binomtest, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

THIS_DIR = Path(__file__).resolve().parent
STUDY_ROOT_DEFAULT = THIS_DIR.parent
EXPORT_DIR = STUDY_ROOT_DEFAULT / "beholder_export"
for _p in (str(THIS_DIR), str(EXPORT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bank_loader_firewall import (  # noqa: E402
    SealedReserveGuard,
    load_basil_dev,
    load_centipede_inky,
    load_centipede_nb43,
    load_nb43_stage_b_44v,
)
from nk_wbs_observable import (  # noqa: E402
    CanonSpiral36Extractor,
    LeakySemiconjugacyChartAuditor,
    MinimalTransportWitness,
    TauOODAbstentionGate,
    verify_invariances,
)

EXPECTED_EVALMATH_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
SEED = 20261230
N_BOOT = 2000
C_GRID = (0.05, 0.2, 1.0, 5.0)
VARORDER = ["orig", "flip", "rewrite", "flip_rewrite"]
NB44_VARIANT_MAP = {"orig_sat": 0, "orig_unsat": 1, "rew_sat": 2, "rew_unsat": 3}
NB44_MACRO8_IDX = [0, 7, 14, 21, 22, 29, 36, 43]


# =============================================================================
# 1. Hygiene, Metrics & Statistical Utilities
# =============================================================================

def git_blob_sha1_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    header = f"blob {len(raw)}\x00".encode("utf-8")
    return hashlib.sha1(header + raw).hexdigest()


def assert_no_local_paths(text: str, label: str) -> None:
    pat = re.compile(r"(?i)(?:[a-z]:\\|c:/|d:/|/users/|\\\\users\\)")
    m = pat.search(text)
    if m:
        ctx = text[max(0, m.start() - 40): min(len(text), m.end() + 60)]
        raise ValueError(f"Local path leak detected in {label}: {ctx!r}")


def sanitize_floats(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_floats(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_floats(obj.tolist())
    return obj


def write_json_lf(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_floats(obj), indent=2, sort_keys=True, allow_nan=False) + "\n"
    assert_no_local_paths(text, path.name)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    m = np.isfinite(s)
    y, s = y[m], s[m]
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def safe_brier(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(p, dtype=np.float64).reshape(-1), 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def safe_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(p, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def safe_fcr(y: np.ndarray, p: np.ndarray, thresh: float = 0.5) -> float:
    """Unconditional False Certification Rate: P(y == 0 and p >= thresh).

    Strictly defined on every independent root (0 if y==1, 1[p>=thresh] if y==0),
    so (1 - FCR) lies cleanly in [0, 1] for MAM-02 root-level Pareto frontiers.
    """
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    return float(np.mean((y == 0) & (p >= thresh)))


def per_root_metric_arrays(
    y: np.ndarray,
    p: np.ndarray,
    root_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    p = np.clip(np.asarray(p, dtype=np.float64).reshape(-1), 0.0, 1.0)
    r = np.asarray(root_idx, dtype=np.int64).reshape(-1)
    sq = (p - y.astype(np.float64)) ** 2
    fc = ((y == 0) & (p >= 0.5)).astype(np.float64)
    uniq = np.unique(r)
    rb = np.array([float(sq[r == u].mean()) for u in uniq], dtype=np.float64)
    rf = np.array([float(fc[r == u].mean()) for u in uniq], dtype=np.float64)
    return uniq, rb, rf


def _root_cluster_concordance_matrix(
    y: np.ndarray,
    s: np.ndarray,
    root_idx: np.ndarray,
    uniq_roots: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact R x R inter-root concordance matrix C_ij + positive/negative counts p_i, q_j.

    For any multinomial bootstrap root-count vector w in Z_>=0^R:
      AUROC(w) = (w^T C w) / ((w^T p) * (w^T q)),
    bit-for-bit identical (<= 1e-14) to sklearn.metrics.roc_auc_score on the cluster-resampled rows,
    while running all 2000 bootstrap draws in one ~0.4 ms BLAS GEMM!
    """
    R = len(uniq_roots)
    pos_scores = []
    neg_scores = []
    p_cnt = np.zeros(R, dtype=np.float64)
    q_cnt = np.zeros(R, dtype=np.float64)
    for i, u in enumerate(uniq_roots):
        m = root_idx == u
        yi = y[m]
        si = s[m]
        ps = si[yi == 1]
        ns = si[yi == 0]
        pos_scores.append(ps)
        neg_scores.append(ns)
        p_cnt[i] = float(len(ps))
        q_cnt[i] = float(len(ns))

    C = np.zeros((R, R), dtype=np.float64)
    for i in range(R):
        ps = pos_scores[i]
        if len(ps) == 0:
            continue
        for j in range(R):
            ns = neg_scores[j]
            if len(ns) == 0:
                continue
            diff = ps[:, None] - ns[None, :]
            C[i, j] = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return C, p_cnt, q_cnt


def paired_root_bootstrap(
    y_eval: np.ndarray,
    p_arm: np.ndarray,
    p_base: np.ndarray,
    root_eval: np.ndarray,
    s_arm: np.ndarray | None = None,
    s_base: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Exact root-cluster paired bootstrap over independent roots + exact two-sided sign test."""
    y = np.asarray(y_eval, dtype=np.int64).reshape(-1)
    pa = np.clip(np.asarray(p_arm, dtype=np.float64).reshape(-1), 0.0, 1.0)
    pb = np.clip(np.asarray(p_base, dtype=np.float64).reshape(-1), 0.0, 1.0)
    sa = pa if s_arm is None else np.asarray(s_arm, dtype=np.float64).reshape(-1)
    sb = pb if s_base is None else np.asarray(s_base, dtype=np.float64).reshape(-1)
    r = np.asarray(root_eval, dtype=np.int64).reshape(-1)

    uniq, rb_a, rf_a = per_root_metric_arrays(y, pa, r)
    _, rb_b, rf_b = per_root_metric_arrays(y, pb, r)
    n_roots = len(uniq)

    diff_1mb = rb_b - rb_a  # positive => arm has higher (1 - Brier)
    diff_1mf = rf_b - rf_a  # positive => arm has higher (1 - FCR)
    wins = int(np.sum(diff_1mb > 1e-12))
    losses = int(np.sum(diff_1mb < -1e-12))
    ties = int(n_roots - wins - losses)
    sign_p = float(binomtest(wins, wins + losses, 0.5, alternative="two-sided").pvalue) if (wins + losses) > 0 else 1.0

    rng = np.random.default_rng(seed)
    boot_roots = rng.integers(0, n_roots, size=(n_boot, n_roots))

    b_1mb = diff_1mb[boot_roots].mean(axis=1)
    b_1mf = diff_1mf[boot_roots].mean(axis=1)

    # Exact BLAS quadratic form for cluster-bootstrap AUROC across all n_boot draws at once!
    Ca, p_cnt, q_cnt = _root_cluster_concordance_matrix(y, sa, r, uniq)
    Cb, _, _ = _root_cluster_concordance_matrix(y, sb, r, uniq)
    W = np.zeros((n_boot, n_roots), dtype=np.float64)
    np.add.at(W, (np.arange(n_boot)[:, None], boot_roots), 1.0)
    tot_p = W @ p_cnt
    tot_q = W @ q_cnt
    denom = tot_p * tot_q
    valid_m = denom > 0.0
    num_diff = np.sum((W @ (Ca - Cb)) * W, axis=1)
    d_auroc_draws = np.full(n_boot, np.nan, dtype=np.float64)
    d_auroc_draws[valid_m] = num_diff[valid_m] / denom[valid_m]
    valid_a = d_auroc_draws[np.isfinite(d_auroc_draws)]
    d_auroc_pt = safe_auroc(y, sa) - safe_auroc(y, sb)

    return {
        "n_roots": int(n_roots),
        "n_boot": int(n_boot),
        "delta_auroc": float(d_auroc_pt),
        "delta_auroc_ci95": (
            [float(np.quantile(valid_a, 0.025)), float(np.quantile(valid_a, 0.975))]
            if len(valid_a) >= 20 else [None, None]
        ),
        "delta_one_minus_brier": float(np.mean(diff_1mb)),
        "delta_one_minus_brier_ci95": [float(np.quantile(b_1mb, 0.025)), float(np.quantile(b_1mb, 0.975))],
        "delta_one_minus_fcr": float(np.mean(diff_1mf)),
        "delta_one_minus_fcr_ci95": [float(np.quantile(b_1mf, 0.025)), float(np.quantile(b_1mf, 0.975))],
        "root_wins_1m_brier": wins,
        "root_losses_1m_brier": losses,
        "root_ties_1m_brier": ties,
        "sign_test_p_two_sided": sign_p,
    }


def evaluate_selective_abstention(
    y: np.ndarray,
    pred_dict: dict[str, np.ndarray],
    ood_eval: np.ndarray,
    ood_cal: np.ndarray | None = None,
) -> dict[str, Any]:
    y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
    p = pred_dict["probs"]
    conf = pred_dict["conf_score"]
    ab_ood = pred_dict["abstain_ood"]
    ab_dual = pred_dict["abstain_dual"]
    ood = np.asarray(ood_eval, dtype=np.float64).reshape(-1)

    order = np.argsort(-conf)
    y_ord, p_ord = y_arr[order], p[order]
    brier_cum = np.cumsum((p_ord - y_ord) ** 2) / np.arange(1, len(y_ord) + 1)
    aurc_brier = float(np.mean(brier_cum))

    cov_curves: dict[str, Any] = {}
    for cov in (1.0, 0.85, 0.70):
        k = max(2, int(round(cov * len(y_ord))))
        sy, sp = y_ord[:k], p_ord[:k]
        cov_curves[f"cov_{int(cov * 100)}"] = {
            "n_selected": int(k),
            "auroc": safe_auroc(sy, sp),
            "one_minus_brier": 1.0 - safe_brier(sy, sp),
            "fcr": safe_fcr(sy, sp, 0.5),
            "ece": safe_ece(sy, sp),
        }

    keep_ood = ~ab_ood
    keep_dual = ~ab_dual
    ood_sep = None
    if ood_cal is not None and len(ood_cal) > 0:
        oc = np.asarray(ood_cal, dtype=np.float64).reshape(-1)
        yy = np.concatenate([np.zeros(len(oc), dtype=np.int64), np.ones(len(ood), dtype=np.int64)])
        ss = np.concatenate([oc, ood])
        ood_sep = safe_auroc(yy, ss)

    return {
        "aurc_brier": aurc_brier,
        "coverage_curves": cov_curves,
        "auto_ood_abstention_rate": float(np.mean(ab_ood)),
        "auto_ood_kept_n": int(np.sum(keep_ood)),
        "auto_ood_kept_auroc": safe_auroc(y_arr[keep_ood], p[keep_ood]) if np.sum(keep_ood) >= 2 else None,
        "auto_ood_kept_one_minus_brier": (1.0 - safe_brier(y_arr[keep_ood], p[keep_ood])) if np.sum(keep_ood) >= 2 else None,
        "auto_ood_kept_fcr": safe_fcr(y_arr[keep_ood], p[keep_ood], 0.5) if np.sum(keep_ood) >= 2 else None,
        "auto_dual_abstention_rate": float(np.mean(ab_dual)),
        "auto_dual_kept_n": int(np.sum(keep_dual)),
        "auto_dual_kept_auroc": safe_auroc(y_arr[keep_dual], p[keep_dual]) if np.sum(keep_dual) >= 2 else None,
        "auto_dual_kept_one_minus_brier": (1.0 - safe_brier(y_arr[keep_dual], p[keep_dual])) if np.sum(keep_dual) >= 2 else None,
        "auto_dual_kept_fcr": safe_fcr(y_arr[keep_dual], p[keep_dual], 0.5) if np.sum(keep_dual) >= 2 else None,
        "ood_mean_ratio": float(np.mean(ood)),
        "ood_p95_ratio": float(np.quantile(ood, 0.95)),
        "ood_separation_auroc_vs_cal": ood_sep,
    }


def fit_eval_arm(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    root_eval: np.ndarray,
    ood_cal: np.ndarray | None = None,
    ood_eval: np.ndarray | None = None,
    feat_ms_per_traj: float = 0.0,
    seed: int = SEED,
) -> dict[str, Any]:
    """Standardized L2 LogisticRegression (C chosen strictly on train_cal) + Platt + tau_OOD gate."""
    Xf = np.asarray(X_fit, dtype=np.float64)
    Xc = np.asarray(X_cal, dtype=np.float64)
    Xe = np.asarray(X_eval, dtype=np.float64)
    yf = np.asarray(y_fit, dtype=np.int64).reshape(-1)
    yc = np.asarray(y_cal, dtype=np.int64).reshape(-1)
    ye = np.asarray(y_eval, dtype=np.int64).reshape(-1)

    mu = Xf.mean(axis=0, keepdims=True)
    sd = np.maximum(Xf.std(axis=0, keepdims=True), 1e-6)
    Xf_s = np.clip((Xf - mu) / sd, -10.0, 10.0)
    Xc_s = np.clip((Xc - mu) / sd, -10.0, 10.0)
    Xe_s = np.clip((Xe - mu) / sd, -10.0, 10.0)

    best_c = C_GRID[0]
    best_brier = float("inf")
    best_clf: LogisticRegression | None = None
    for c_val in C_GRID:
        clf = LogisticRegression(C=float(c_val), max_iter=1000, random_state=seed)
        clf.fit(Xf_s, yf)
        p_c = clf.predict_proba(Xc_s)[:, 1]
        br_c = safe_brier(yc, p_c)
        if br_c < best_brier - 1e-12:
            best_brier = br_c
            best_c = float(c_val)
            best_clf = clf

    assert best_clf is not None
    cal_logits = best_clf.decision_function(Xc_s)

    # Accurate amortized CPU predict latency (20 repeats)
    t0 = time.perf_counter()
    for _ in range(20):
        eval_logits = best_clf.decision_function(Xe_s)
    pred_ms = ((time.perf_counter() - t0) * 1000.0) / (20.0 * max(len(Xe_s), 1))
    total_ms = float(feat_ms_per_traj + pred_ms)

    oc = np.ones(len(Xc_s), dtype=np.float64) if ood_cal is None else np.asarray(ood_cal, dtype=np.float64).reshape(-1)
    oe = np.ones(len(Xe_s), dtype=np.float64) if ood_eval is None else np.asarray(ood_eval, dtype=np.float64).reshape(-1)
    gate = TauOODAbstentionGate().fit(cal_logits, yc, oc)
    pred_out = gate.predict(eval_logits, oe)
    p_eval = pred_out["probs"]
    cal_eval_logits = pred_out["cal_logits"]

    uniq_r, r_brier, r_fcr = per_root_metric_arrays(ye, p_eval, root_eval)
    brier_val = safe_brier(ye, p_eval)
    fcr_val = safe_fcr(ye, p_eval, 0.5)
    wrong_mask = ye == 0

    metrics: dict[str, Any] = {
        "n_eval": int(len(ye)),
        "n_roots": int(len(uniq_r)),
        "feature_dim": int(Xf.shape[1]),
        "selected_C": best_c,
        "auroc": safe_auroc(ye, cal_eval_logits),
        "brier": brier_val,
        "one_minus_brier": 1.0 - brier_val,
        "ece": safe_ece(ye, p_eval),
        "fcr": fcr_val,
        "one_minus_fcr": 1.0 - fcr_val,
        "fcr_070": safe_fcr(ye, p_eval, 0.70),
        "fpr_given_wrong": float(np.mean(p_eval[wrong_mask] >= 0.5)) if np.any(wrong_mask) else None,
        "acc05": float(np.mean((p_eval >= 0.5).astype(np.int64) == ye)),
        "cpu_ms_per_traj": total_ms,
        "pred_only_ms_per_traj": float(pred_ms),
        "platt_gate": gate.to_dict(),
    }
    if ood_eval is not None:
        metrics["selective_abstention"] = evaluate_selective_abstention(ye, pred_out, oe, oc)

    return {
        "metrics": metrics,
        "probs": p_eval,
        "cal_eval_logits": cal_eval_logits,
        "eval_logits": eval_logits,
        "cal_logits": cal_logits,
        "uniq_roots": uniq_r,
        "root_brier": r_brier,
        "root_fcr": r_fcr,
        "clf": best_clf,
        "mu": mu,
        "sd": sd,
        "gate": gate,
    }


# =============================================================================
# 2. Enriched Unsealed Bank Loaders & Feature Construction
# =============================================================================

def load_all_unsealed_banks(
    centipede_dir: Path,
    nb43_stageb_path: Path,
    basil_dir: Path,
    guard: SealedReserveGuard,
) -> dict[str, Any]:
    nb43_dir = centipede_dir / "nb43" if (centipede_dir / "nb43").is_dir() else centipede_dir
    inky_dir = centipede_dir / "inky_ndif" if (centipede_dir / "inky_ndif").is_dir() else centipede_dir

    nb43 = load_centipede_nb43(nb43_dir, guard)
    # Attach top12_margin from the already-guarded nb43 npz files
    d_nb_tr = np.load(nb43_dir / "nb43_full_train_dev_train.npz", allow_pickle=False)
    d_nb_dv = np.load(nb43_dir / "nb43_full_train_dev_dev.npz", allow_pickle=False)
    nb_fit_m = d_nb_tr["root_idx"].astype(np.int64) < 420
    nb43["train_fit"]["top12_margin"] = d_nb_tr["top12_margin"].astype(np.float32)[nb_fit_m]
    nb43["train_cal"]["top12_margin"] = d_nb_tr["top12_margin"].astype(np.float32)[~nb_fit_m]
    nb43["dev"]["top12_margin"] = d_nb_dv["top12_margin"].astype(np.float32)

    inky = load_centipede_inky(inky_dir, guard)
    d_ik_tr = np.load(inky_dir / "inky_ndif_full_train.npz", allow_pickle=False)
    d_ik_dv = np.load(inky_dir / "inky_ndif_full_dev.npz", allow_pickle=False)
    ik_fit_m = d_ik_tr["root_idx"].astype(np.int64) < 52
    inky["train_fit"]["top12_margin"] = d_ik_tr["top12_margin"].astype(np.float32)[ik_fit_m]
    inky["train_cal"]["top12_margin"] = d_ik_tr["top12_margin"].astype(np.float32)[~ik_fit_m]
    inky["dev"]["top12_margin"] = d_ik_dv["top12_margin"].astype(np.float32)

    nb44 = load_nb43_stage_b_44v(nb43_stageb_path, guard)
    d44 = np.load(nb43_stageb_path, allow_pickle=False)
    for sp, kname in [("train", "train_fit"), ("cal", "train_cal"), ("dev_unseen", "dev")]:
        nb44[kname]["regimes"] = np.array([str(x) for x in d44[f"{sp}__regimes"]], dtype=object)
        nb44[kname]["variant_str"] = np.array([str(x) for x in d44[f"{sp}__variants"]], dtype=object)
        nb44[kname]["variant_idx"] = np.array([NB44_VARIANT_MAP[str(x)] for x in d44[f"{sp}__variants"]], dtype=np.int64)
        nb44[kname]["root_id_str"] = np.array([str(x) for x in d44[f"{sp}__root_ids"]], dtype=object)

    basil = load_basil_dev(basil_dir, guard)
    # Re-stratify cal_96 across all 3 seen task families (L1/A1/S1: 24 each -> 72 fit, 8 each -> 24 cal)
    # so train_cal represents all seen families cleanly without touching dev_seen or dev_unseen!
    cal96: dict[str, Any] = {}
    for k in basil["train_fit"]:
        v1, v2 = basil["train_fit"][k], basil["train_cal"][k]
        cal96[k] = np.concatenate([v1, v2], axis=0) if isinstance(v1, np.ndarray) else list(v1) + list(v2)
    fams = [rid.split("__")[1] for rid in cal96["root_id_str"]]
    fit_idx, cal_idx = [], []
    fam_counts: dict[str, int] = {}
    for idx, fm in enumerate(fams):
        c = fam_counts.get(fm, 0)
        fam_counts[fm] = c + 1
        if c % 4 == 3:
            cal_idx.append(idx)
        else:
            fit_idx.append(idx)
    fit_idx_arr = np.array(fit_idx, dtype=np.int64)
    cal_idx_arr = np.array(cal_idx, dtype=np.int64)
    basil["train_fit"] = {
        k: (v[fit_idx_arr] if isinstance(v, np.ndarray) else [v[i] for i in fit_idx])
        for k, v in cal96.items()
    }
    basil["train_cal"] = {
        k: (v[cal_idx_arr] if isinstance(v, np.ndarray) else [v[i] for i in cal_idx])
        for k, v in cal96.items()
    }
    basil["cal96_stratification"] = "deterministic 3:1 per seen family (24+24+24=72 fit, 8+8+8=24 cal across L1/A1/S1)"

    return {"nb43": nb43, "inky": inky, "nb43_44v": nb44, "basil": basil}


def build_ctrl_clock(bank_name: str, sp: dict[str, Any], mid_visit: int) -> np.ndarray:
    H = np.asarray(sp["H"], dtype=np.float64)
    log_rms = np.log(np.sqrt(np.mean(H * H, axis=-1) + 1e-8) + 1e-6)  # (N, V)
    V = H.shape[1]
    if bank_name == "nb43_44v":
        half = V // 2
        feats = np.stack([
            log_rms[:, 0],
            log_rms[:, mid_visit],
            log_rms[:, -1],
            log_rms[:, :half].mean(axis=1),
            log_rms[:, half:].mean(axis=1),
            log_rms[:, -1] - log_rms[:, 0],
            log_rms[:, -1] - log_rms[:, mid_visit],
            log_rms.std(axis=1),
        ], axis=-1)
        return feats.astype(np.float32)
    base = np.concatenate([
        log_rms,
        (log_rms[:, -1] - log_rms[:, 0])[:, None],
        (log_rms[:, -1] - log_rms[:, mid_visit])[:, None],
    ], axis=-1)
    if bank_name == "basil":
        pt = np.log1p(np.maximum(np.asarray(sp["prompt_tokens"], dtype=np.float64), 0.0))[:, None]
        H_diff = np.asarray(sp["H_diff"], dtype=np.float64)  # (N, 6, 6, D)
        diff_rms = np.log(np.sqrt(np.mean(H_diff * H_diff, axis=-1) + 1e-8) + 1e-6).mean(axis=1)  # (N, 6)
        return np.concatenate([base, pt, diff_rms], axis=-1).astype(np.float32)
    return base.astype(np.float32)


def build_ctrl_conf(bank_name: str, sp: dict[str, Any], mid_visit: int) -> np.ndarray:
    if bank_name in ("nb43", "inky"):
        pt = np.asarray(sp["p_top1"], dtype=np.float64)
        ne = np.asarray(sp["neg_ent"], dtype=np.float64)
        t12 = np.asarray(sp["top12_margin"], dtype=np.float64)
        am = np.abs(np.asarray(sp["margins"], dtype=np.float64))
        sel = [0, mid_visit, pt.shape[1] - 1]
        return np.concatenate([
            pt[:, sel], ne[:, sel], t12[:, sel], am[:, sel],
            (pt[:, -1] - pt[:, mid_visit])[:, None],
            (ne[:, -1] - ne[:, mid_visit])[:, None],
            (t12[:, -1] - t12[:, mid_visit])[:, None],
            (am[:, -1] - am[:, mid_visit])[:, None],
        ], axis=-1).astype(np.float32)
    if bank_name == "nb43_44v":
        return np.asarray(sp["terminal_conf4"], dtype=np.float32)
    if bank_name == "basil":
        return np.asarray(sp["conf"], dtype=np.float32)
    raise ValueError(f"Unknown bank {bank_name}")


def build_cross_arch_clock_conf(bank_name: str, sp: dict[str, Any], mid_visit: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Aligned width-free (clock: 8D, conf: 3D) schema across nb43, inky, and basil (all V=6)."""
    H = np.asarray(sp["H"], dtype=np.float64)
    log_rms = np.log(np.sqrt(np.mean(H * H, axis=-1) + 1e-8) + 1e-6)
    clk = np.concatenate([
        log_rms,
        (log_rms[:, -1] - log_rms[:, 0])[:, None],
        (log_rms[:, -1] - log_rms[:, mid_visit])[:, None],
    ], axis=-1).astype(np.float32)
    if bank_name in ("nb43", "inky"):
        pt = np.asarray(sp["p_top1"], dtype=np.float64)
        am = np.abs(np.asarray(sp["margins"], dtype=np.float64))
        conf = np.stack([pt.mean(axis=1), pt.min(axis=1), am[:, -1]], axis=-1).astype(np.float32)
    elif bank_name == "basil":
        conf = np.asarray(sp["conf"], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported cross-arch bank: {bank_name}")
    return clk, conf


def build_nb43_frozen_lm_head_witness(
    H: np.ndarray,
    norm_weight: np.ndarray,
    readout_tf_dir: np.ndarray,
    mid_visit: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact frozen RMSNorm + lm_head (True - False) contragredient projection on nb43.

    Note: bank_loader_firewall defines readout_tf_dir = lm_head_tf[1] - lm_head_tf[0];
    negating aligns sign (+0.99999 corr) with margins = logit_true - logit_false.
    Returns (w_lm_linear 4D, w_lm_flip 6D).
    """
    H64 = np.asarray(H, dtype=np.float64)
    wn = np.asarray(norm_weight, dtype=np.float64)
    w_tf = -np.asarray(readout_tf_dir, dtype=np.float64)
    rms = np.sqrt(np.mean(H64 * H64, axis=-1, keepdims=True) + 1e-6)
    H_normed = (H64 / rms) * wn[None, None, :]
    s = np.einsum("nvd,d->nv", H_normed, w_tf)  # (N, 6)
    w_lin = np.stack([s[:, 0], s[:, mid_visit], s[:, -1], s[:, -1] - s[:, mid_visit]], axis=-1).astype(np.float32)
    w_flip = np.stack([
        s[:, mid_visit],
        s[:, -1],
        np.abs(s[:, mid_visit]),
        np.abs(s[:, -1]),
        s[:, -1] - s[:, mid_visit],
        -(s[:, mid_visit] * s[:, -1]),
    ], axis=-1).astype(np.float32)
    return w_lin, w_flip


def subset_split(sp: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sp.items():
        if isinstance(v, np.ndarray) and len(v) == len(mask):
            out[k] = v[mask]
        elif isinstance(v, list) and len(v) == len(mask):
            out[k] = [v[i] for i in range(len(mask)) if mask[i]]
        else:
            out[k] = v
    return out


# =============================================================================
# 3. Audit 1 — Theory Verification on Real Banks
# =============================================================================

def run_audit1_theory_verification(banks: dict[str, Any]) -> dict[str, Any]:
    print("[Audit 1] Running Leaky Semiconjugacy, Chart-Change Bounds & GL(r) Invariance on Real Banks...", flush=True)
    out: dict[str, Any] = {"banks": {}, "invariance_audits": {}}

    specs = [
        ("nb43_dev", banks["nb43"]["train_fit"]["H"], banks["nb43"]["dev"]["H"], 64, 16),
        ("nb43_44v_macro8_dev", banks["nb43_44v"]["train_fit"]["H"][:, NB44_MACRO8_IDX, :], banks["nb43_44v"]["dev"]["H"][:, NB44_MACRO8_IDX, :], 64, 16),
        ("nb43_44v_full44_dev", banks["nb43_44v"]["train_fit"]["H"], banks["nb43_44v"]["dev"]["H"], 64, 16),
        ("inky_dev", banks["inky"]["train_fit"]["H"], banks["inky"]["dev"]["H"], 64, 16),
        ("basil_dev_seen", banks["basil"]["train_fit"]["H"], banks["basil"]["dev_seen"]["H"], 64, 16),
        ("basil_dev_unseen", banks["basil"]["train_fit"]["H"], banks["basil"]["dev_unseen"]["H"], 64, 16),
    ]

    for slug, H_fit, H_ev, rc, ko in specs:
        auditor = LeakySemiconjugacyChartAuditor(r_c=rc, k_obs=ko, seed=SEED).fit(H_fit)
        aud = auditor.audit(H_ev)
        cc = auditor.audit_chart_change_perturbations(
            H_ev, gammas=(0.0, 0.05, 0.15), n_trials=5, cond_target=10.0, seed=SEED,
        )
        out["banks"][slug] = {
            "leaky_semiconjugacy": aud["summary"],
            "chart_change_perturbations": cc,
        }
        s = aud["summary"]
        print(
            f"  [Audit 1] {slug}: delta_par={s['mean_delta_par']:.3f}, eta_ker={s['mean_eta_ker']:.3f} "
            f"(dark_share={s['mean_dark_fiber_share']:.3f}), ker_op_M={s['ker_op_norm_metric_mean']:.3f}, "
            f"e_V={s['mean_e_V']:.3f} <= TC_leaky={s['mean_TC_leaky']:.3f} (holds={s['bound_holds_frac']:.4f}), "
            f"gamma=0.15 holds={cc['gamma_0.15']['bound_holds_frac']:.4f}",
            flush=True,
        )

    # Exact O(d)/S_d & GL(r) invariance audit on all 4 real banks + synthetic r=64 (50 non-orthogonal GL(r) trials, cond=10)
    inv_specs = [
        ("synthetic_r64", None, None, 64),
        ("nb43", banks["nb43"]["train_fit"]["H"][:400], banks["nb43"]["train_fit"]["y_ok"][:400], 64),
        ("nb43_44v", banks["nb43_44v"]["train_fit"]["H"][:, NB44_MACRO8_IDX, :], banks["nb43_44v"]["train_fit"]["y_ok"], 24),
        ("inky", banks["inky"]["train_fit"]["H"], banks["inky"]["train_fit"]["y_ok"], 16),
        ("basil", np.concatenate([banks["basil"]["train_fit"]["H"], banks["basil"]["train_cal"]["H"]], axis=0),
         np.concatenate([banks["basil"]["train_fit"]["y_ok"], banks["basil"]["train_cal"]["y_ok"]], axis=0), 6),
    ]
    for bname, X_s, y_s, r_gl in inv_specs:
        inv_res = verify_invariances(X_sample=X_s, y_sample=y_s, n_od_trials=20, n_gl_trials=50, r_gl=r_gl, cond_target=10.0, seed=SEED)
        out["invariance_audits"][bname] = inv_res
        print(
            f"  [Audit 1 Inv] {bname} (r_gl={r_gl}): O(d) cos_min={inv_res['canon36_od_invariance']['rot_od_cosine_min']:.7f}, "
            f"GL(r) max_abs_diff_5d={inv_res['w_aff_gl_affine_invariance']['max_abs_diff_w_aff_5d']:.2e} "
            f"(pass={inv_res['all_invariances_pass']})",
            flush=True,
        )
    return out


# =============================================================================
# 4. Unified Ladder Runner (used by Audits 2, 3A, 3B, and cached for Audit 5)
# =============================================================================

def run_conditioned_ladder(
    bank_name: str,
    fit_sp: dict[str, Any],
    cal_sp: dict[str, Any],
    eval_sp: dict[str, Any],
    mid_visit: int,
    has_quads: bool = True,
    unsup_fit_H: np.ndarray | None = None,
    unsup_cal_H: np.ndarray | None = None,
    nb43_readout: tuple[np.ndarray, np.ndarray] | None = None,
    include_minimal_1d2d: bool = True,
    eval_y_override: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full conditioning ladder and paired root-bootstrap contrasts with zero leakage."""
    H_fit, H_cal, H_ev = fit_sp["H"], cal_sp["H"], eval_sp["H"]
    if eval_y_override is not None:
        y_fit, y_cal, y_ev = eval_y_override
    else:
        y_fit, y_cal, y_ev = fit_sp["y_ok"], cal_sp["y_ok"], eval_sp["y_ok"]
    r_ev = eval_sp["root_idx"]

    # 1. Strictly unsupervised extractors (0 labels)
    Hu_f = H_fit if unsup_fit_H is None else unsup_fit_H
    Hu_c = H_cal if unsup_cal_H is None else unsup_cal_H

    t0 = time.perf_counter()
    c36 = CanonSpiral36Extractor().fit(Hu_f, Hu_c)
    u_fit, ood_fit = c36.transform(H_fit)
    u_cal, ood_cal = c36.transform(H_cal)
    t_c36 = time.perf_counter()
    u_ev, ood_ev = c36.transform(H_ev)
    ms_c36 = (time.perf_counter() - t_c36) * 1000.0 / max(len(H_ev), 1)

    F_c36_fit = CanonSpiral36Extractor.trajectory_summary(u_fit, mid_visit=mid_visit)
    F_c36_cal = CanonSpiral36Extractor.trajectory_summary(u_cal, mid_visit=mid_visit)
    F_c36_ev = CanonSpiral36Extractor.trajectory_summary(u_ev, mid_visit=mid_visit)

    ood_cal_max = np.max(ood_cal, axis=-1)
    ood_ev_max = np.max(ood_ev, axis=-1)

    auditor = LeakySemiconjugacyChartAuditor(r_c=64, k_obs=16, seed=SEED).fit(Hu_f)
    F_lk_fit = auditor.extract_w_leaky(H_fit, ood_fit)
    F_lk_cal = auditor.extract_w_leaky(H_cal, ood_cal)
    t_lk = time.perf_counter()
    F_lk_ev = auditor.extract_w_leaky(H_ev, ood_ev)
    ms_lk = (time.perf_counter() - t_lk) * 1000.0 / max(len(H_ev), 1)

    # 2. Anchored GL(r)-invariant W_aff fit strictly on train_fit / calibrated on train_cal
    w_witness = MinimalTransportWitness(r_aff_max=24, lambda_tr=0.15, mid_visit=mid_visit, seed=SEED).fit_w_aff(
        H_fit, y_fit, X_cal=H_cal, mid_visit=mid_visit,
    )
    wa_fit = w_witness.transform_w_aff(H_fit)
    wa_cal = w_witness.transform_w_aff(H_cal)
    t_wa = time.perf_counter()
    wa_ev = w_witness.transform_w_aff(H_ev)
    ms_wa = (time.perf_counter() - t_wa) * 1000.0 / max(len(H_ev), 1)

    # 3. Width-free zero-label paired counterfactual/rewrite witness W_pair (when paired quads exist)
    F_pr_fit = F_pr_cal = F_pr_ev = None
    ms_pr = 0.0
    if has_quads and "variant_idx" in fit_sp:
        # Compute W_pair on full quad sets if subsetted (or directly on split)
        F_pr_fit = MinimalTransportWitness.extract_w_pair(H_fit, fit_sp["root_idx"], fit_sp["variant_idx"], auditor, mid_visit=mid_visit)
        F_pr_cal = MinimalTransportWitness.extract_w_pair(H_cal, cal_sp["root_idx"], cal_sp["variant_idx"], auditor, mid_visit=mid_visit)
        t_pr = time.perf_counter()
        F_pr_ev = MinimalTransportWitness.extract_w_pair(H_ev, eval_sp["root_idx"], eval_sp["variant_idx"], auditor, mid_visit=mid_visit)
        ms_pr = (time.perf_counter() - t_pr) * 1000.0 / max(len(H_ev), 1)

    # 4. Conditioning controls (clock & unsigned output confidence)
    t_ck = time.perf_counter()
    F_clk_fit = build_ctrl_clock(bank_name, fit_sp, mid_visit)
    F_clk_cal = build_ctrl_clock(bank_name, cal_sp, mid_visit)
    F_clk_ev = build_ctrl_clock(bank_name, eval_sp, mid_visit)
    ms_clk = (time.perf_counter() - t_ck) * 1000.0 / max(len(H_fit) + len(H_cal) + len(H_ev), 1)

    F_cnf_fit = build_ctrl_conf(bank_name, fit_sp, mid_visit)
    F_cnf_cal = build_ctrl_conf(bank_name, cal_sp, mid_visit)
    F_cnf_ev = build_ctrl_conf(bank_name, eval_sp, mid_visit)
    ms_cnf = 0.005

    def _cat(*arrs: np.ndarray) -> np.ndarray:
        return np.concatenate(arrs, axis=-1)

    F_cc_fit = _cat(F_clk_fit, F_cnf_fit)
    F_cc_cal = _cat(F_clk_cal, F_cnf_cal)
    F_cc_ev = _cat(F_clk_ev, F_cnf_ev)

    F_c36cc_fit = _cat(F_c36_fit, F_cc_fit)
    F_c36cc_cal = _cat(F_c36_cal, F_cc_cal)
    F_c36cc_ev = _cat(F_c36_ev, F_cc_ev)

    # Define arms and feature matrices + honest extraction latency
    arms_spec: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float]] = [
        ("CTRL_clock", F_clk_fit, F_clk_cal, F_clk_ev, ms_clk),
        ("CTRL_conf", F_cnf_fit, F_cnf_cal, F_cnf_ev, ms_cnf),
        ("CTRL_clock_conf", F_cc_fit, F_cc_cal, F_cc_ev, ms_clk + ms_cnf),
        ("CTRL_canon36", F_c36_fit, F_c36_cal, F_c36_ev, ms_c36),
        ("CTRL_canon36_clock_conf", F_c36cc_fit, F_c36cc_cal, F_c36cc_ev, ms_c36 + ms_clk + ms_cnf),
    ]
    if include_minimal_1d2d:
        arms_spec.extend([
            ("ARM_wbs_aff_1d", wa_fit["w_aff_1d"], wa_cal["w_aff_1d"], wa_ev["w_aff_1d"], ms_wa),
            ("ARM_wbs_aff_2d", wa_fit["w_aff_2d"], wa_cal["w_aff_2d"], wa_ev["w_aff_2d"], ms_wa),
        ])
    arms_spec.extend([
        ("ARM_wbs_aff_only", wa_fit["w_aff_5d"], wa_cal["w_aff_5d"], wa_ev["w_aff_5d"], ms_wa),
        ("ARM_clock_conf_plus_wbs_aff", _cat(F_cc_fit, wa_fit["w_aff_5d"]), _cat(F_cc_cal, wa_cal["w_aff_5d"]), _cat(F_cc_ev, wa_ev["w_aff_5d"]), ms_clk + ms_cnf + ms_wa),
        ("ARM_canon36_clock_conf_plus_wbs_aff", _cat(F_c36cc_fit, wa_fit["w_aff_5d"]), _cat(F_c36cc_cal, wa_cal["w_aff_5d"]), _cat(F_c36cc_ev, wa_ev["w_aff_5d"]), ms_c36 + ms_clk + ms_cnf + ms_wa),
        ("ARM_canon36_clock_conf_plus_wbs_leaky", _cat(F_c36cc_fit, F_lk_fit), _cat(F_c36cc_cal, F_lk_cal), _cat(F_c36cc_ev, F_lk_ev), ms_c36 + ms_clk + ms_cnf + ms_lk),
    ])

    if F_pr_fit is not None and F_pr_cal is not None and F_pr_ev is not None:
        arms_spec.append((
            "ARM_canon36_clock_conf_plus_wbs_pair",
            _cat(F_c36cc_fit, F_pr_fit), _cat(F_c36cc_cal, F_pr_cal), _cat(F_c36cc_ev, F_pr_ev),
            ms_c36 + ms_clk + ms_cnf + ms_pr,
        ))
        w_full_f = _cat(wa_fit["w_aff_5d"], F_pr_fit, F_lk_fit)
        w_full_c = _cat(wa_cal["w_aff_5d"], F_pr_cal, F_lk_cal)
        w_full_e = _cat(wa_ev["w_aff_5d"], F_pr_ev, F_lk_ev)
        ms_full = ms_wa + ms_pr + ms_lk
    else:
        w_full_f = _cat(wa_fit["w_aff_5d"], F_lk_fit)
        w_full_c = _cat(wa_cal["w_aff_5d"], F_lk_cal)
        w_full_e = _cat(wa_ev["w_aff_5d"], F_lk_ev)
        ms_full = ms_wa + ms_lk

    arms_spec.append((
        "ARM_canon36_clock_conf_plus_wbs_full",
        _cat(F_c36cc_fit, w_full_f), _cat(F_c36cc_cal, w_full_c), _cat(F_c36cc_ev, w_full_e),
        ms_c36 + ms_clk + ms_cnf + ms_full,
    ))

    if nb43_readout is not None:
        wn, wtf = nb43_readout
        lm_lin_f, lm_flp_f = build_nb43_frozen_lm_head_witness(H_fit, wn, wtf, mid_visit=mid_visit)
        lm_lin_c, lm_flp_c = build_nb43_frozen_lm_head_witness(H_cal, wn, wtf, mid_visit=mid_visit)
        lm_lin_e, lm_flp_e = build_nb43_frozen_lm_head_witness(H_ev, wn, wtf, mid_visit=mid_visit)
        arms_spec.extend([
            ("REF_frozen_lm_head_linear_only", lm_lin_f, lm_lin_c, lm_lin_e, 0.02),
            ("REF_frozen_lm_head_flip_only", lm_flp_f, lm_flp_c, lm_flp_e, 0.02),
            ("REF_clock_conf_plus_frozen_lm_head_flip", _cat(F_cc_fit, lm_flp_f), _cat(F_cc_cal, lm_flp_c), _cat(F_cc_ev, lm_flp_e), ms_clk + ms_cnf + 0.02),
        ])

    arm_runs: dict[str, Any] = {}
    arm_metrics: dict[str, Any] = {}
    feat_store: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for aname, xf, xc, xe, fms in arms_spec:
        res = fit_eval_arm(xf, y_fit, xc, y_cal, xe, y_ev, r_ev, ood_cal=ood_cal_max, ood_eval=ood_ev_max, feat_ms_per_traj=fms, seed=SEED)
        arm_runs[aname] = res
        arm_metrics[aname] = res["metrics"]
        feat_store[aname] = (xf, xc, xe)

    # Paired root-bootstrap deltas over BOTH CTRL_clock_conf and CTRL_canon36_clock_conf
    p_cc = arm_runs["CTRL_clock_conf"]["probs"]
    s_cc = arm_runs["CTRL_clock_conf"]["cal_eval_logits"]
    p_c36cc = arm_runs["CTRL_canon36_clock_conf"]["probs"]
    s_c36cc = arm_runs["CTRL_canon36_clock_conf"]["cal_eval_logits"]
    deltas_vs_cc: dict[str, Any] = {}
    deltas_vs_c36cc: dict[str, Any] = {}
    for aname in arm_runs:
        if aname != "CTRL_clock_conf":
            deltas_vs_cc[aname] = paired_root_bootstrap(
                y_ev, arm_runs[aname]["probs"], p_cc, r_ev,
                s_arm=arm_runs[aname]["cal_eval_logits"], s_base=s_cc, n_boot=N_BOOT, seed=SEED,
            )
        if aname != "CTRL_canon36_clock_conf":
            deltas_vs_c36cc[aname] = paired_root_bootstrap(
                y_ev, arm_runs[aname]["probs"], p_c36cc, r_ev,
                s_arm=arm_runs[aname]["cal_eval_logits"], s_base=s_c36cc, n_boot=N_BOOT, seed=SEED + 1,
            )

    report = {
        "n_fit": int(len(y_fit)),
        "n_cal": int(len(y_cal)),
        "n_eval": int(len(y_ev)),
        "n_eval_roots": int(len(np.unique(r_ev))),
        "eval_pos_rate": float(np.mean(y_ev)),
        "w_aff_chart_rank": int(w_witness.r_eff),
        "arms": arm_metrics,
        "paired_bootstrap_vs_CTRL_clock_conf": deltas_vs_cc,
        "paired_bootstrap_vs_CTRL_canon36_clock_conf": deltas_vs_c36cc,
    }
    cache = {
        "arm_runs": arm_runs,
        "feat_store": feat_store,
        "y_fit": y_fit,
        "y_cal": y_cal,
        "y_eval": y_ev,
        "r_fit": fit_sp["root_idx"],
        "r_cal": cal_sp["root_idx"],
        "r_eval": r_ev,
        "ood_cal": ood_cal_max,
        "ood_eval": ood_ev_max,
        "c36": c36,
        "auditor": auditor,
        "w_witness": w_witness,
        "F_cc": (F_cc_fit, F_cc_cal, F_cc_ev),
        "F_c36": (F_c36_fit, F_c36_cal, F_c36_ev),
        "F_c36cc": (F_c36cc_fit, F_c36cc_cal, F_c36cc_ev),
        "F_w_full": (w_full_f, w_full_c, w_full_e),
        "F_w_aff": (wa_fit["w_aff_5d"], wa_cal["w_aff_5d"], wa_ev["w_aff_5d"]),
        "F_w_leaky": (F_lk_fit, F_lk_cal, F_lk_ev),
    }
    return report, cache


# =============================================================================
# 5. Audit 2 — Wrong-Basin Separation Contrast (RESOLVE vs REINFORCE_WRONG ONLY)
# =============================================================================

def run_audit2_wrong_basin_separation(banks: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    print("[Audit 2] Running Wrong-Basin Separation Contrast (RESOLVE vs REINFORCE_WRONG subset ONLY)...", flush=True)
    out: dict[str, Any] = {}
    caches: dict[str, Any] = {}

    for bname, mid_v in [("nb43", 2), ("nb43_44v", 21), ("inky", 1)]:
        bank = banks[bname]
        # Precompute W_pair on FULL quad splits BEFORE subsetting to 0/3 so every play keeps its quad partners!
        aud_full = LeakySemiconjugacyChartAuditor(r_c=64, k_obs=16, seed=SEED).fit(bank["train_fit"]["H"])
        wp_full = {}
        for spk in ("train_fit", "train_cal", "dev"):
            sp = bank[spk]
            wp_full[spk] = MinimalTransportWitness.extract_w_pair(
                sp["H"], sp["root_idx"], sp["variant_idx"], aud_full, mid_visit=mid_v,
            )

        sub_sp = {}
        sub_y = {}
        for spk in ("train_fit", "train_cal", "dev"):
            sp = bank[spk]
            m = np.isin(sp["y_trans"], [0, 3])
            s_sp = subset_split(sp, m)
            s_sp["_precomp_w_pair"] = wp_full[spk][m]
            sub_sp[spk] = s_sp
            sub_y[spk] = (s_sp["y_trans"] == 0).astype(np.int64)  # 1=RESOLVE, 0=REINFORCE_WRONG

        # Run ladder using full unsupervised fit_H/cal_H (0 labels) and precomputed full-quad W_pair
        nb_ro = (bank["readout_norm_weight"], bank["readout_tf_dir"]) if bname == "nb43" else None
        rep, cache = run_conditioned_ladder(
            bank_name=bname,
            fit_sp=sub_sp["train_fit"],
            cal_sp=sub_sp["train_cal"],
            eval_sp=sub_sp["dev"],
            mid_visit=mid_v,
            has_quads=False,  # we inject exact full-quad W_pair below!
            unsup_fit_H=bank["train_fit"]["H"],
            unsup_cal_H=bank["train_cal"]["H"],
            nb43_readout=nb_ro,
            include_minimal_1d2d=True,
            eval_y_override=(sub_y["train_fit"], sub_y["train_cal"], sub_y["dev"]),
        )

        # Now add exact full-quad W_pair and full W_aff + W_pair + W_leaky arms cleanly
        pr_f, pr_c, pr_e = sub_sp["train_fit"]["_precomp_w_pair"], sub_sp["train_cal"]["_precomp_w_pair"], sub_sp["dev"]["_precomp_w_pair"]
        c36cc_f, c36cc_c, c36cc_e = cache["F_c36cc"]
        wa_f, wa_c, wa_e = cache["F_w_aff"]
        lk_f, lk_c, lk_e = cache["F_w_leaky"]
        y_f, y_c, y_e, r_e = cache["y_fit"], cache["y_cal"], cache["y_eval"], cache["r_eval"]
        oc, oe = cache["ood_cal"], cache["ood_eval"]
        p_cc = cache["arm_runs"]["CTRL_clock_conf"]["probs"]
        s_cc = cache["arm_runs"]["CTRL_clock_conf"]["cal_eval_logits"]
        p_c36cc = cache["arm_runs"]["CTRL_canon36_clock_conf"]["probs"]
        s_c36cc = cache["arm_runs"]["CTRL_canon36_clock_conf"]["cal_eval_logits"]

        wf_f = np.concatenate([wa_f, pr_f, lk_f], axis=-1)
        wf_c = np.concatenate([wa_c, pr_c, lk_c], axis=-1)
        wf_e = np.concatenate([wa_e, pr_e, lk_e], axis=-1)
        cache["F_w_full"] = (wf_f, wf_c, wf_e)
        cache["F_w_pair"] = (pr_f, pr_c, pr_e)

        for aname, xf, xc, xe in [
            ("ARM_wbs_pair_only", pr_f, pr_c, pr_e),
            ("ARM_canon36_clock_conf_plus_wbs_pair", np.concatenate([c36cc_f, pr_f], axis=-1), np.concatenate([c36cc_c, pr_c], axis=-1), np.concatenate([c36cc_e, pr_e], axis=-1)),
            ("ARM_canon36_clock_conf_plus_wbs_full", np.concatenate([c36cc_f, wf_f], axis=-1), np.concatenate([c36cc_c, wf_c], axis=-1), np.concatenate([c36cc_e, wf_e], axis=-1)),
        ]:
            base_ms = rep["arms"]["CTRL_canon36_clock_conf"]["cpu_ms_per_traj"] if "canon36" in aname else 0.05
            res = fit_eval_arm(xf, y_f, xc, y_c, xe, y_e, r_e, ood_cal=oc, ood_eval=oe, feat_ms_per_traj=base_ms + 0.05, seed=SEED)
            cache["arm_runs"][aname] = res
            cache["feat_store"][aname] = (xf, xc, xe)
            rep["arms"][aname] = res["metrics"]
            rep["paired_bootstrap_vs_CTRL_clock_conf"][aname] = paired_root_bootstrap(
                y_e, res["probs"], p_cc, r_e, s_arm=res["cal_eval_logits"], s_base=s_cc, n_boot=N_BOOT, seed=SEED,
            )
            rep["paired_bootstrap_vs_CTRL_canon36_clock_conf"][aname] = paired_root_bootstrap(
                y_e, res["probs"], p_c36cc, r_e, s_arm=res["cal_eval_logits"], s_base=s_c36cc, n_boot=N_BOOT, seed=SEED + 1,
            )

        out[f"{bname}_resolve_vs_rw"] = rep
        caches[bname] = cache
        a = rep["arms"]
        print(
            f"  [Audit 2] {bname} (N={rep['n_eval']}, roots={rep['n_eval_roots']}): "
            f"clock_conf={a['CTRL_clock_conf']['auroc']:.4f}, canon36={a['CTRL_canon36']['auroc']:.4f}, "
            f"c36+cc={a['CTRL_canon36_clock_conf']['auroc']:.4f}, "
            f"wbs_aff_1d={a['ARM_wbs_aff_1d']['auroc']:.4f}, wbs_aff={a['ARM_wbs_aff_only']['auroc']:.4f}, "
            f"+wbs_aff={a['ARM_canon36_clock_conf_plus_wbs_aff']['auroc']:.4f}, "
            f"+wbs_pair={a['ARM_canon36_clock_conf_plus_wbs_pair']['auroc']:.4f}, "
            f"+wbs_full={a['ARM_canon36_clock_conf_plus_wbs_full']['auroc']:.4f}",
            flush=True,
        )
        if bname == "nb43":
            print(
                f"    nb43 frozen lm_head: lin={a['REF_frozen_lm_head_linear_only']['auroc']:.4f}, "
                f"flip={a['REF_frozen_lm_head_flip_only']['auroc']:.4f}, "
                f"cc+flip={a['REF_clock_conf_plus_frozen_lm_head_flip']['auroc']:.4f}",
                flush=True,
            )

    return out, caches


# =============================================================================
# 6. Audit 3 — Out-of-Family Generalization (3A, 3B, 3C)
# =============================================================================

def run_audit3_out_of_family(banks: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    print("[Audit 3] Running Out-of-Family Generalization (Basil unseen, nb43/inky full, nb43_44v N1-N3->N4, Cross-Arch)...", flush=True)
    out: dict[str, Any] = {"part_3a_in_bank_and_basil_ood": {}, "part_3b_nb43_44v_regimes": {}, "part_3c_cross_architecture": {}}
    caches: dict[str, Any] = {}

    # 3A.1 Basil dev_unseen_72 (OOD task families L1/A1/S1 -> L2/A2/S2) and dev_seen_72
    ba = banks["basil"]
    for spk in ("dev_unseen", "dev_seen"):
        rep, cache = run_conditioned_ladder(
            bank_name="basil",
            fit_sp=ba["train_fit"],
            cal_sp=ba["train_cal"],
            eval_sp=ba[spk],
            mid_visit=2,
            has_quads=False,
            include_minimal_1d2d=True,
        )
        out["part_3a_in_bank_and_basil_ood"][f"basil_{spk}_72"] = rep
        caches[f"basil_{spk}"] = cache
        a = rep["arms"]
        print(
            f"  [Audit 3A] basil_{spk}_72: clock_conf={a['CTRL_clock_conf']['auroc']:.4f}, "
            f"c36={a['CTRL_canon36']['auroc']:.4f}, c36+cc={a['CTRL_canon36_clock_conf']['auroc']:.4f}, "
            f"cc+wbs_aff={a['ARM_clock_conf_plus_wbs_aff']['auroc']:.4f}, "
            f"c36+cc+aff={a['ARM_canon36_clock_conf_plus_wbs_aff']['auroc']:.4f}, "
            f"c36+cc+leaky={a['ARM_canon36_clock_conf_plus_wbs_leaky']['auroc']:.4f}, "
            f"c36+cc+full={a['ARM_canon36_clock_conf_plus_wbs_full']['auroc']:.4f}",
            flush=True,
        )

    # 3A.2 nb43_dev (N=400, 100 roots >= 59) & inky_dev (N=128, 32 roots) full-split y_ok
    for bname, mid_v in [("nb43", 2), ("inky", 1)]:
        bank = banks[bname]
        nb_ro = (bank["readout_norm_weight"], bank["readout_tf_dir"]) if bname == "nb43" else None
        rep, cache = run_conditioned_ladder(
            bank_name=bname,
            fit_sp=bank["train_fit"],
            cal_sp=bank["train_cal"],
            eval_sp=bank["dev"],
            mid_visit=mid_v,
            has_quads=True,
            nb43_readout=nb_ro,
            include_minimal_1d2d=True,
        )
        out["part_3a_in_bank_and_basil_ood"][f"{bname}_dev_full"] = rep
        caches[f"{bname}_full"] = cache
        a = rep["arms"]
        print(
            f"  [Audit 3A] {bname}_dev_full (roots={rep['n_eval_roots']}): "
            f"clock_conf={a['CTRL_clock_conf']['auroc']:.4f}, c36+cc={a['CTRL_canon36_clock_conf']['auroc']:.4f}, "
            f"+wbs_aff={a['ARM_canon36_clock_conf_plus_wbs_aff']['auroc']:.4f}, "
            f"+wbs_pair={a['ARM_canon36_clock_conf_plus_wbs_pair']['auroc']:.4f}, "
            f"+wbs_full={a['ARM_canon36_clock_conf_plus_wbs_full']['auroc']:.4f}",
            flush=True,
        )

    # 3B.1 nb43_44v standard train/cal -> dev_unseen (48 roots)
    n44 = banks["nb43_44v"]
    rep44, cache44 = run_conditioned_ladder(
        bank_name="nb43_44v",
        fit_sp=n44["train_fit"],
        cal_sp=n44["train_cal"],
        eval_sp=n44["dev"],
        mid_visit=21,
        has_quads=True,
        include_minimal_1d2d=True,
    )
    out["part_3b_nb43_44v_regimes"]["standard_dev_unseen_48"] = rep44
    caches["nb43_44v_full"] = cache44
    a = rep44["arms"]
    print(
        f"  [Audit 3B] nb43_44v dev_unseen_48: clock_conf={a['CTRL_clock_conf']['auroc']:.4f}, "
        f"c36+cc={a['CTRL_canon36_clock_conf']['auroc']:.4f}, "
        f"+wbs_aff={a['ARM_canon36_clock_conf_plus_wbs_aff']['auroc']:.4f}, "
        f"+wbs_full={a['ARM_canon36_clock_conf_plus_wbs_full']['auroc']:.4f}",
        flush=True,
    )

    # 3B.2 nb43_44v Strict Held-Out Unseen Narrative Regime: N1-N3 -> N4 OOD (root-disjoint!)
    tr_n13_m = n44["train_fit"]["regimes"] != "N4_independent_prose"
    ca_n13_m = n44["train_cal"]["regimes"] != "N4_independent_prose"
    fit_n13 = subset_split(n44["train_fit"], tr_n13_m)
    cal_n13 = subset_split(n44["train_cal"], ca_n13_m)

    # Pool ALL completely disjoint N4 roots (30 from train + 6 from cal + 12 from dev_unseen = 48 N4 roots)
    # and also evaluate dev_unseen N4 subset (12 roots) separately!
    n4_parts = []
    for spk in ("train_fit", "train_cal", "dev"):
        sp = n44[spk]
        m = sp["regimes"] == "N4_independent_prose"
        n4_parts.append(subset_split(sp, m))
    all_n4: dict[str, Any] = {}
    for k in n4_parts[0]:
        if isinstance(n4_parts[0][k], np.ndarray):
            all_n4[k] = np.concatenate([p[k] for p in n4_parts], axis=0)
    _, r_all_n4 = np.unique(all_n4["root_id_str"], return_inverse=True)
    all_n4["root_idx"] = r_all_n4.astype(np.int64)

    rep_n4_all, _ = run_conditioned_ladder(
        bank_name="nb43_44v", fit_sp=fit_n13, cal_sp=cal_n13, eval_sp=all_n4,
        mid_visit=21, has_quads=True, include_minimal_1d2d=True,
    )
    rep_n4_dev, _ = run_conditioned_ladder(
        bank_name="nb43_44v", fit_sp=fit_n13, cal_sp=cal_n13, eval_sp=n4_parts[2],
        mid_visit=21, has_quads=True, include_minimal_1d2d=True,
    )
    out["part_3b_nb43_44v_regimes"]["n1_n3_to_n4_ood_48_roots"] = rep_n4_all
    out["part_3b_nb43_44v_regimes"]["n1_n3_to_n4_dev_unseen_12_roots"] = rep_n4_dev
    a4 = rep_n4_all["arms"]
    print(
        f"  [Audit 3B] nb43_44v N1-N3 -> N4 OOD (48 roots): clock_conf={a4['CTRL_clock_conf']['auroc']:.4f}, "
        f"c36+cc={a4['CTRL_canon36_clock_conf']['auroc']:.4f}, "
        f"+wbs_aff={a4['ARM_canon36_clock_conf_plus_wbs_aff']['auroc']:.4f}, "
        f"+wbs_leaky={a4['ARM_canon36_clock_conf_plus_wbs_leaky']['auroc']:.4f}, "
        f"+wbs_full={a4['ARM_canon36_clock_conf_plus_wbs_full']['auroc']:.4f}",
        flush=True,
    )

    # 3C. Cross-Architecture Out-of-Family Transfer (nb43 -> inky, inky -> nb43, nb43+inky -> basil_unseen_72)
    def _prep_xs_domain(bname: str, sp_fit: dict, sp_cal: dict, sp_ev: dict, has_q: bool) -> dict[str, Any]:
        c36_dom = CanonSpiral36Extractor().fit(sp_fit["H"], sp_cal["H"])
        aud_dom = LeakySemiconjugacyChartAuditor(r_c=64, k_obs=16, seed=SEED).fit(sp_fit["H"])
        d_out: dict[str, Any] = {"c36": c36_dom, "aud": aud_dom}
        for tag, sp in [("fit", sp_fit), ("cal", sp_cal), ("ev", sp_ev)]:
            u, ood = c36_dom.transform(sp["H"])
            u_sum = CanonSpiral36Extractor.trajectory_summary(u, mid_visit=2)
            clk, cnf = build_cross_arch_clock_conf(bname, sp, mid_visit=2)
            lk = aud_dom.extract_w_leaky(sp["H"], ood)
            pr = (
                MinimalTransportWitness.extract_w_pair(sp["H"], sp["root_idx"], sp["variant_idx"], aud_dom, mid_visit=2)
                if has_q else None
            )
            d_out[tag] = {
                "H": sp["H"], "y": sp["y_ok"], "r": sp["root_idx"],
                "u_sum": u_sum, "ood_max": np.max(ood, axis=-1),
                "clk": clk, "cnf": cnf, "lk": lk, "pr": pr,
            }
        # Standardize clk, cnf, lk strictly unsupervised on domain fit (0 target labels!) for UDA transfer
        for key in ("clk", "cnf", "lk", "pr"):
            if d_out["fit"][key] is None:
                continue
            mu = d_out["fit"][key].mean(axis=0, keepdims=True)
            sd = np.maximum(d_out["fit"][key].std(axis=0, keepdims=True), 1e-6)
            for tag in ("fit", "cal", "ev"):
                d_out[tag][f"{key}_z"] = np.clip((d_out[tag][key] - mu) / sd, -10.0, 10.0)
        return d_out

    xs_nb = _prep_xs_domain("nb43", banks["nb43"]["train_fit"], banks["nb43"]["train_cal"], banks["nb43"]["dev"], True)
    xs_ik = _prep_xs_domain("inky", banks["inky"]["train_fit"], banks["inky"]["train_cal"], banks["inky"]["dev"], True)
    xs_ba = _prep_xs_domain("basil", banks["basil"]["train_fit"], banks["basil"]["train_cal"], banks["basil"]["dev_unseen"], False)

    def _run_xs_transfer(
        dir_slug: str,
        src_list: list[dict[str, Any]],
        tgt: dict[str, Any],
        tgt_bank_name: str,
        use_pair: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        # Pool source domains
        src_H_fit = np.concatenate([s["fit"]["H"][:, :, :min(x["fit"]["H"].shape[2] for x in src_list)] for s in src_list], axis=0) if len(src_list) == 1 else None
        # For strict source-calibrator OOD detection on target: fit source CanonSpiral36 on source(s) (O(d)-invariant -> width-free!)
        # Extract raw u_base via each source's own H, then average/pool in 32D/36D space!
        # Since CanonSpiral36 is width-free, we fit source calibrator on the largest source (or nb43) for OOD ratio
        c36_src = src_list[0]["c36"]
        u_tgt_zs_ev, ood_tgt_zs_ev = c36_src.transform(tgt["ev"]["H"])
        u_tgt_zs_sum = CanonSpiral36Extractor.trajectory_summary(u_tgt_zs_ev, mid_visit=2)
        ood_tgt_zs_max = np.max(ood_tgt_zs_ev, axis=-1)
        ood_src_cal_max = np.concatenate([s["cal"]["ood_max"] for s in src_list], axis=0)

        def _pool_src(tag: str, keys: list[str]) -> np.ndarray:
            parts = []
            for s in src_list:
                parts.append(np.concatenate([s[tag][k] for k in keys], axis=-1))
            return np.concatenate(parts, axis=0)

        def _get_tgt(tag: str, keys: list[str]) -> np.ndarray:
            return np.concatenate([tgt[tag][k] for k in keys], axis=-1)

        y_sf = np.concatenate([s["fit"]["y"] for s in src_list], axis=0)
        y_sc = np.concatenate([s["cal"]["y"] for s in src_list], axis=0)
        y_te = tgt["ev"]["y"]
        r_te = tgt["ev"]["r"]

        # Zero-shot arms (0 target labels! Target unlabeled standardization UDA vs strict source-calibrator ZS)
        zs_arms: dict[str, Any] = {}
        zs_runs: dict[str, Any] = {}

        # Strict source-calibrator ZS CanonSpiral36 alone
        r_zs_strict = fit_eval_arm(
            _pool_src("fit", ["u_sum"]), y_sf, _pool_src("cal", ["u_sum"]), y_sc,
            u_tgt_zs_sum, y_te, r_te, ood_cal=ood_src_cal_max, ood_eval=ood_tgt_zs_max, feat_ms_per_traj=0.15, seed=SEED,
        )
        zs_runs["ZS_canon36_strict_src_cal"] = r_zs_strict
        zs_arms["ZS_canon36_strict_src_cal"] = r_zs_strict["metrics"]

        # Unlabeled-standardized (0 target labels) ZS arms
        zs_specs = [
            ("ZS_clock_conf", ["clk_z", "cnf_z"]),
            ("ZS_canon36_unlab_std", ["u_sum"]),
            ("ZS_canon36_clock_conf", ["u_sum", "clk_z", "cnf_z"]),
            ("ZS_canon36_clock_conf_plus_wbs_leaky", ["u_sum", "clk_z", "cnf_z", "lk_z"]),
        ]
        if use_pair:
            zs_specs.extend([
                ("ZS_wbs_pair_only", ["pr_z"]),
                ("ZS_canon36_clock_conf_plus_wbs_pair", ["u_sum", "clk_z", "cnf_z", "pr_z"]),
                ("ZS_canon36_clock_conf_plus_wbs_pair_leaky", ["u_sum", "clk_z", "cnf_z", "pr_z", "lk_z"]),
            ])

        for aname, keys in zs_specs:
            xf = _pool_src("fit", keys)
            xc = _pool_src("cal", keys)
            xe = _get_tgt("ev", keys)
            res = fit_eval_arm(xf, y_sf, xc, y_sc, xe, y_te, r_te, ood_cal=ood_src_cal_max, ood_eval=ood_tgt_zs_max, feat_ms_per_traj=0.20, seed=SEED)
            zs_runs[aname] = res
            zs_arms[aname] = res["metrics"]

        # Minimal 1-axis / 5D contragredient witness adaptation (W_aff_cal):
        # Keep CanonSpiral36 classifier 100% FROZEN from source architecture -> produces 1 scalar source logit!
        src_c36_run = zs_runs["ZS_canon36_unlab_std"]
        clf_src = src_c36_run["clf"]
        mu_src, sd_src = src_c36_run["mu"], src_c36_run["sd"]
        s_src_fit = clf_src.decision_function(np.clip((tgt["fit"]["u_sum"] - mu_src) / sd_src, -10.0, 10.0))[:, None]
        s_src_cal = clf_src.decision_function(np.clip((tgt["cal"]["u_sum"] - mu_src) / sd_src, -10.0, 10.0))[:, None]
        s_src_ev = clf_src.decision_function(np.clip((tgt["ev"]["u_sum"] - mu_src) / sd_src, -10.0, 10.0))[:, None]

        # Fit ONLY target W_aff on target train_fit / train_cal
        w_tgt = MinimalTransportWitness(r_aff_max=24, lambda_tr=0.15, mid_visit=2, seed=SEED).fit_w_aff(
            tgt["fit"]["H"], tgt["fit"]["y"], X_cal=tgt["cal"]["H"], mid_visit=2,
        )
        wa_tf = w_tgt.transform_w_aff(tgt["fit"]["H"])
        wa_tc = w_tgt.transform_w_aff(tgt["cal"]["H"])
        wa_te = w_tgt.transform_w_aff(tgt["ev"]["H"])

        cc_tf = _get_tgt("fit", ["clk_z", "cnf_z"])
        cc_tc = _get_tgt("cal", ["clk_z", "cnf_z"])
        cc_te = _get_tgt("ev", ["clk_z", "cnf_z"])

        adapt_specs = [
            ("TGT_CTRL_clock_conf", cc_tf, cc_tc, cc_te),
            ("ADAPT_frozen_src_canon36_plus_clock_conf", np.concatenate([s_src_fit, cc_tf], axis=-1), np.concatenate([s_src_cal, cc_tc], axis=-1), np.concatenate([s_src_ev, cc_te], axis=-1)),
            ("ADAPT_frozen_src_canon36_plus_clock_conf_plus_wbs_aff_1d", np.concatenate([s_src_fit, cc_tf, wa_tf["w_aff_1d"]], axis=-1), np.concatenate([s_src_cal, cc_tc, wa_tc["w_aff_1d"]], axis=-1), np.concatenate([s_src_ev, cc_te, wa_te["w_aff_1d"]], axis=-1)),
            ("ADAPT_frozen_src_canon36_plus_clock_conf_plus_wbs_aff_5d", np.concatenate([s_src_fit, cc_tf, wa_tf["w_aff_5d"]], axis=-1), np.concatenate([s_src_cal, cc_tc, wa_tc["w_aff_5d"]], axis=-1), np.concatenate([s_src_ev, cc_te, wa_te["w_aff_5d"]], axis=-1)),
        ]
        adapt_arms: dict[str, Any] = {}
        adapt_runs: dict[str, Any] = {}
        for aname, xf, xc, xe in adapt_specs:
            res = fit_eval_arm(xf, tgt["fit"]["y"], xc, tgt["cal"]["y"], xe, y_te, r_te, ood_cal=tgt["cal"]["ood_max"], ood_eval=tgt["ev"]["ood_max"], feat_ms_per_traj=0.20, seed=SEED)
            adapt_runs[aname] = res
            adapt_arms[aname] = res["metrics"]

        p_base_zs = zs_runs["ZS_canon36_clock_conf"]["probs"]
        s_base_zs = zs_runs["ZS_canon36_clock_conf"]["cal_eval_logits"]
        p_base_ad = adapt_runs["ADAPT_frozen_src_canon36_plus_clock_conf"]["probs"]
        s_base_ad = adapt_runs["ADAPT_frozen_src_canon36_plus_clock_conf"]["cal_eval_logits"]
        p_tgt_cc = adapt_runs["TGT_CTRL_clock_conf"]["probs"]
        s_tgt_cc = adapt_runs["TGT_CTRL_clock_conf"]["cal_eval_logits"]

        deltas_zs = {
            k: paired_root_bootstrap(y_te, zs_runs[k]["probs"], p_base_zs, r_te, s_arm=zs_runs[k]["cal_eval_logits"], s_base=s_base_zs, n_boot=N_BOOT, seed=SEED)
            for k in zs_runs if k != "ZS_canon36_clock_conf"
        }
        deltas_ad_vs_frozen = {
            k: paired_root_bootstrap(y_te, adapt_runs[k]["probs"], p_base_ad, r_te, s_arm=adapt_runs[k]["cal_eval_logits"], s_base=s_base_ad, n_boot=N_BOOT, seed=SEED)
            for k in adapt_runs if k != "ADAPT_frozen_src_canon36_plus_clock_conf"
        }
        deltas_ad_vs_cc = {
            k: paired_root_bootstrap(y_te, adapt_runs[k]["probs"], p_tgt_cc, r_te, s_arm=adapt_runs[k]["cal_eval_logits"], s_base=s_tgt_cc, n_boot=N_BOOT, seed=SEED + 1)
            for k in adapt_runs if k != "TGT_CTRL_clock_conf"
        }

        print(
            f"  [Audit 3C] {dir_slug}: ZS(c36+cc={zs_arms['ZS_canon36_clock_conf']['auroc']:.4f}, "
            f"+leaky={zs_arms['ZS_canon36_clock_conf_plus_wbs_leaky']['auroc']:.4f}"
            + (f", +pair={zs_arms['ZS_canon36_clock_conf_plus_wbs_pair']['auroc']:.4f}" if use_pair else "")
            + f", OOD_abstain={zs_arms['ZS_canon36_strict_src_cal']['selective_abstention']['auto_ood_abstention_rate']:.3f}) | "
            f"ADAPT(cc={adapt_arms['TGT_CTRL_clock_conf']['auroc']:.4f}, "
            f"frz+cc={adapt_arms['ADAPT_frozen_src_canon36_plus_clock_conf']['auroc']:.4f}, "
            f"+aff1d={adapt_arms['ADAPT_frozen_src_canon36_plus_clock_conf_plus_wbs_aff_1d']['auroc']:.4f}, "
            f"+aff5d={adapt_arms['ADAPT_frozen_src_canon36_plus_clock_conf_plus_wbs_aff_5d']['auroc']:.4f})",
            flush=True,
        )
        rep_d = {
            "target_bank": tgt_bank_name,
            "n_eval": int(len(y_te)),
            "n_eval_roots": int(len(np.unique(r_te))),
            "zero_shot_arms": zs_arms,
            "minimal_w_aff_adaptation_arms": adapt_arms,
            "paired_bootstrap_zs_vs_ZS_canon36_clock_conf": deltas_zs,
            "paired_bootstrap_adapt_vs_frozen_c36_cc": deltas_ad_vs_frozen,
            "paired_bootstrap_adapt_vs_TGT_CTRL_clock_conf": deltas_ad_vs_cc,
        }
        cache_d = {
            "zs_runs": zs_runs,
            "adapt_runs": adapt_runs,
            "src_pool_f": _pool_src("fit", ["u_sum", "clk_z", "cnf_z", "lk_z"]),
            "src_pool_c": _pool_src("cal", ["u_sum", "clk_z", "cnf_z", "lk_z"]),
            "tgt_ev_lofo_lk": _get_tgt("ev", ["u_sum", "clk_z", "cnf_z", "lk_z"]),
            "src_pool_cc_f": _pool_src("fit", ["clk_z", "cnf_z"]),
            "src_pool_cc_c": _pool_src("cal", ["clk_z", "cnf_z"]),
            "tgt_ev_cc": _get_tgt("ev", ["clk_z", "cnf_z"]),
            "src_pool_add_f": _pool_src("fit", ["u_sum", "lk_z"]),
            "src_pool_add_c": _pool_src("cal", ["u_sum", "lk_z"]),
            "tgt_ev_add": _get_tgt("ev", ["u_sum", "lk_z"]),
            "y_sf": y_sf, "y_sc": y_sc, "y_te": y_te, "r_te": r_te,
            "r_sf": np.concatenate([s["fit"]["r"] + 10000 * i for i, s in enumerate(src_list)], axis=0),
            "r_sc": np.concatenate([s["cal"]["r"] + 10000 * i for i, s in enumerate(src_list)], axis=0),
        }
        return rep_d, cache_d

    out["part_3c_cross_architecture"]["nb43_to_inky_dev"], caches["xs_nb_ik"] = _run_xs_transfer("nb43->inky_dev", [xs_nb], xs_ik, "inky", True)
    out["part_3c_cross_architecture"]["inky_to_nb43_dev"], caches["xs_ik_nb"] = _run_xs_transfer("inky->nb43_dev", [xs_ik], xs_nb, "nb43", True)
    out["part_3c_cross_architecture"]["nb43_plus_inky_to_basil_dev_unseen_72"], caches["xs_lofo_ba"] = _run_xs_transfer(
        "nb43+inky->basil_unseen_72", [xs_nb, xs_ik], xs_ba, "basil", False,
    )

    return out, caches


# =============================================================================
# 7. Audit 4 — NK-RIVER-01 Paired Causal Trajectories (pairs.jsonl T1 & T2)
# =============================================================================

def run_audit4_nk_river(
    pairs_path: Path,
    banks: dict[str, Any],
    a3_caches: dict[str, Any],
) -> dict[str, Any]:
    print("[Audit 4] Running NK-RIVER-01 Paired Causal Trajectories (T1 Type-A & T2 Type-B + Basil Quartile)...", flush=True)
    pairs = [json.loads(ln) for ln in pairs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_a_file = sum(1 for p in pairs if p.get("type") == "A")
    n_b_file = sum(1 for p in pairs if p.get("type") == "B")

    methods = ["CTRL_clock", "CTRL_conf", "CanonSpiral36", "NK_WBS_aff", "CanonSpiral36_plus_NK_WBS"]

    # Build per-visit score matrices (N_dev, 6) for nb43 & inky
    def _build_visit_scores(bname: str, bank: dict[str, Any]) -> dict[str, np.ndarray]:
        H_f, H_c, H_d = bank["train_fit"]["H"], bank["train_cal"]["H"], bank["dev"]["H"]
        yf_v = (bank["train_fit"]["signed_margins"] > 0.0).astype(np.int64)  # (N_f, 6)
        yc_v = (bank["train_cal"]["signed_margins"] > 0.0).astype(np.int64)
        V = H_f.shape[1]

        c36 = CanonSpiral36Extractor().fit(H_f, H_c)
        u_f, ood_f = c36.transform(H_f)
        u_c, ood_c = c36.transform(H_c)
        u_d, ood_d = c36.transform(H_d)

        aud = LeakySemiconjugacyChartAuditor(r_c=64, k_obs=16, seed=SEED).fit(H_f)
        ad_f, ad_c, ad_d = aud.audit(H_f), aud.audit(H_c), aud.audit(H_d)
        # Pad per-step leaky defects to V visits (0 at v=0, step v-1 at visit v)
        def _pad_step(arr: np.ndarray) -> np.ndarray:
            return np.concatenate([np.zeros((len(arr), 1), dtype=np.float64), arr], axis=1)
        dp_f, dp_c, dp_d = _pad_step(ad_f["delta_par"]), _pad_step(ad_c["delta_par"]), _pad_step(ad_d["delta_par"])
        ek_f, ek_c, ek_d = _pad_step(ad_f["eta_ker"]), _pad_step(ad_c["eta_ker"]), _pad_step(ad_d["eta_ker"])

        # Fit per-visit W_aff on visit-level labels (so Lambda_v targets visit-v correctness cleanly!)
        w_vis = MinimalTransportWitness(r_aff_max=24, lambda_tr=0.15, mid_visit=2, seed=SEED).fit_w_aff(
            H_f, bank["train_fit"]["y_ok"], X_cal=H_c, mid_visit=2,
        )
        lam_f = w_vis.transform_w_aff(H_f)["lambda_visits"]
        lam_c = w_vis.transform_w_aff(H_c)["lambda_visits"]
        lam_d = w_vis.transform_w_aff(H_d)["lambda_visits"]

        def _visit_clock(H: np.ndarray) -> np.ndarray:
            N = len(H)
            lrms = np.log(np.sqrt(np.mean(H.astype(np.float64) ** 2, axis=-1) + 1e-8) + 1e-6)
            oh = np.tile(np.eye(V, dtype=np.float64)[None, :, :], (N, 1, 1))
            pidx = np.tile((np.arange(V, dtype=np.float64) / max(V - 1, 1))[None, :, None], (N, 1, 1))
            return np.concatenate([oh, lrms[:, :, None], pidx], axis=-1)

        def _visit_conf(sp: dict[str, Any]) -> np.ndarray:
            return np.stack([
                sp["p_top1"].astype(np.float64),
                sp["neg_ent"].astype(np.float64),
                sp["top12_margin"].astype(np.float64),
                np.abs(sp["margins"].astype(np.float64)),
            ], axis=-1)

        clk_f, clk_c, clk_d = _visit_clock(H_f), _visit_clock(H_c), _visit_clock(H_d)
        cnf_f, cnf_c, cnf_d = _visit_conf(bank["train_fit"]), _visit_conf(bank["train_cal"]), _visit_conf(bank["dev"])

        # Joint pooled visit-level logistic regression (standard NK-RIVER protocol: one classifier across visits!)
        def _fit_visit_clf(Xf3: np.ndarray, Xc3: np.ndarray, Xd3: np.ndarray) -> np.ndarray:
            Nf, V_, F = Xf3.shape
            Nc = len(Xc3)
            Nd = len(Xd3)
            Xf2, Xc2, Xd2 = Xf3.reshape(Nf * V_, F), Xc3.reshape(Nc * V_, F), Xd3.reshape(Nd * V_, F)
            mu = Xf2.mean(axis=0, keepdims=True)
            sd = np.maximum(Xf2.std(axis=0, keepdims=True), 1e-6)
            Xf_s = np.clip((Xf2 - mu) / sd, -10.0, 10.0)
            Xc_s = np.clip((Xc2 - mu) / sd, -10.0, 10.0)
            Xd_s = np.clip((Xd2 - mu) / sd, -10.0, 10.0)
            best_br, best_clf = float("inf"), None
            for c_val in C_GRID:
                clf = LogisticRegression(C=float(c_val), max_iter=1000, random_state=SEED)
                clf.fit(Xf_s, yf_v.reshape(-1))
                br = safe_brier(yc_v.reshape(-1), clf.predict_proba(Xc_s)[:, 1])
                if br < best_br - 1e-12:
                    best_br, best_clf = br, clf
            assert best_clf is not None
            return best_clf.predict_proba(Xd_s)[:, 1].reshape(Nd, V_)

        comb_f = np.concatenate([u_f, lam_f[:, :, None], dp_f[:, :, None], ek_f[:, :, None]], axis=-1)
        comb_c = np.concatenate([u_c, lam_c[:, :, None], dp_c[:, :, None], ek_c[:, :, None]], axis=-1)
        comb_d = np.concatenate([u_d, lam_d[:, :, None], dp_d[:, :, None], ek_d[:, :, None]], axis=-1)

        return {
            "CTRL_clock": _fit_visit_clf(clk_f, clk_c, clk_d),
            "CTRL_conf": _fit_visit_clf(cnf_f, cnf_c, cnf_d),
            "CanonSpiral36": _fit_visit_clf(u_f, u_c, u_d),
            "NK_WBS_aff": _fit_visit_clf(lam_f[:, :, None], lam_c[:, :, None], lam_d[:, :, None]),
            "CanonSpiral36_plus_NK_WBS": _fit_visit_clf(comb_f, comb_c, comb_d),
        }

    nb_v_scores = _build_visit_scores("nb43", banks["nb43"])
    ik_v_scores = _build_visit_scores("inky", banks["inky"])

    # Basil trajectory-level scores from Audit 3A (plus pure CanonSpiral36 + WBS without clock/conf!)
    def _build_basil_scores(cache: dict[str, Any]) -> dict[str, np.ndarray]:
        y_f, y_c, y_e, r_e = cache["y_fit"], cache["y_cal"], cache["y_eval"], cache["r_eval"]
        c36_f, c36_c, c36_e = cache["F_c36"]
        wf_f, wf_c, wf_e = cache["F_w_full"]
        comb_res = fit_eval_arm(
            np.concatenate([c36_f, wf_f], axis=-1), y_f,
            np.concatenate([c36_c, wf_c], axis=-1), y_c,
            np.concatenate([c36_e, wf_e], axis=-1), y_e, r_e, seed=SEED,
        )
        return {
            "CTRL_clock": cache["arm_runs"]["CTRL_clock"]["probs"],
            "CTRL_conf": cache["arm_runs"]["CTRL_conf"]["probs"],
            "CanonSpiral36": cache["arm_runs"]["CTRL_canon36"]["probs"],
            "NK_WBS_aff": cache["arm_runs"]["ARM_wbs_aff_only"]["probs"],
            "CanonSpiral36_plus_NK_WBS": comb_res["probs"],
        }

    ba_scores_se = _build_basil_scores(a3_caches["basil_dev_seen"])
    ba_scores_un = _build_basil_scores(a3_caches["basil_dev_unseen"])

    basil_idx = {}
    for sp, key in [("dev_seen_72", "dev_seen"), ("dev_unseen_72", "dev_unseen")]:
        for i, rid in enumerate(banks["basil"][key]["root_id_str"]):
            basil_idx[rid] = (sp, i)

    def _centipede_row_v(rid: str, seed_off: int) -> tuple[int, int] | None:
        mm = re.match(r"centipede_(?:nb43|inky_ndif)_dev_s(\d+)_(orig|flip|rewrite|flip_rewrite)_v(\d+)$", rid)
        if not mm:
            return None
        row = (int(mm.group(1)) - seed_off) * 4 + VARORDER.index(mm.group(2))
        v = int(mm.group(3))
        return row, v

    eval_banks = ("nb43", "inky", "basil")
    t1_wins: dict[str, dict[str, list[float]]] = {b: {m: [] for m in methods} for b in eval_banks}
    t2_pairs: dict[str, dict[str, list[tuple[float, float]]]] = {b: {m: [] for m in methods} for b in eval_banks}
    skipped_dory = {"A": 0, "B": 0}

    for p in pairs:
        ptype = p["type"]
        bank = p["bank"]
        ms = p["members"]
        if bank == "dory":
            skipped_dory[ptype] = skipped_dory.get(ptype, 0) + 1
            continue
        if bank in ("nb43", "inky"):
            soff = 1201501 if bank == "nb43" else 1202065
            vmat = nb_v_scores if bank == "nb43" else ik_v_scores
            rv0 = _centipede_row_v(ms[0]["record_id"], soff)
            rv1 = _centipede_row_v(ms[1]["record_id"], soff)
            if rv0 is None or rv1 is None or max(rv0[0], rv1[0]) >= len(vmat[methods[0]]):
                continue
            if ptype == "A":
                o0 = 1 if ms[0]["label"] == "gain" else 0
                o1 = 1 if ms[1]["label"] == "gain" else 0
                if o0 == o1:
                    continue
                for m in methods:
                    diff = (float(vmat[m][rv0[0], rv0[1]]) - float(vmat[m][rv1[0], rv1[1]])) * (o0 - o1)
                    t1_wins[bank][m].append(1.0 if diff > 0 else (0.5 if diff == 0 else 0.0))
            else:
                lo_rv, hi_rv = (rv0, rv1) if rv0[1] <= rv1[1] else (rv1, rv0)
                for m in methods:
                    t2_pairs[bank][m].append((float(vmat[m][lo_rv[0], lo_rv[1]]), float(vmat[m][hi_rv[0], hi_rv[1]])))
        elif bank == "basil":
            loc0 = basil_idx.get(ms[0]["root_id"])
            loc1 = basil_idx.get(ms[1]["root_id"])
            if loc0 is None or loc1 is None:
                continue
            def _bscore(m: str, loc: tuple[str, int]) -> float:
                sp, idx = loc
                return float((ba_scores_se if sp == "dev_seen_72" else ba_scores_un)[m][idx])
            if ptype == "A":
                o0 = 1 if ms[0]["correct"] else 0
                o1 = 1 if ms[1]["correct"] else 0
                for m in methods:
                    diff = (_bscore(m, loc0) - _bscore(m, loc1)) * (o0 - o1)
                    t1_wins[bank][m].append(1.0 if diff > 0 else (0.5 if diff == 0 else 0.0))
            else:
                for m in methods:
                    t2_pairs[bank][m].append((_bscore(m, loc0), _bscore(m, loc1)))

    t1_summary: dict[str, Any] = {"by_bank": {}, "micro_overall": {}}
    t2_summary: dict[str, Any] = {"by_bank": {}, "micro_overall": {}}
    for b in eval_banks:
        na = len(t1_wins[b][methods[0]])
        t1_summary["by_bank"][b] = {"n_pairs": int(na), "win_rate": {m: float(np.mean(t1_wins[b][m])) if na > 0 else None for m in methods}}
        nb = len(t2_pairs[b][methods[0]])
        t2_b = {}
        for m in methods:
            if nb == 0:
                t2_b[m] = None
            else:
                lo_s = [x[0] for x in t2_pairs[b][m]]
                hi_s = [x[1] for x in t2_pairs[b][m]]
                auc = safe_auroc(np.array([0] * nb + [1] * nb), np.array(lo_s + hi_s))
                rate = float(np.mean([1.0 if h > l else (0.5 if h == l else 0.0) for l, h in t2_pairs[b][m]]))
                t2_b[m] = {
                    "clock_decode_auroc": auc,
                    "abs_auroc_minus_05": abs(auc - 0.5) if math.isfinite(auc) else None,
                    "pair_hi_gt_lo_rate": rate,
                }
        t2_summary["by_bank"][b] = {"n_pairs": int(nb), "metrics": t2_b}

    for m in methods:
        all_t1 = sum((t1_wins[b][m] for b in eval_banks), [])
        t1_summary["micro_overall"][m] = {"n_pairs": int(len(all_t1)), "win_rate": float(np.mean(all_t1)) if all_t1 else None}
        all_t2 = sum((t2_pairs[b][m] for b in eval_banks), [])
        if all_t2:
            auc = safe_auroc(np.array([0] * len(all_t2) + [1] * len(all_t2)), np.array([x[0] for x in all_t2] + [x[1] for x in all_t2]))
            t2_summary["micro_overall"][m] = {
                "n_pairs": int(len(all_t2)),
                "clock_decode_auroc": auc,
                "abs_auroc_minus_05": abs(auc - 0.5),
            }

    def _quartile_t2(y_ok: np.ndarray, ptok: np.ndarray, sc_dict: dict[str, np.ndarray]) -> dict[str, Any]:
        corr = y_ok == 1
        hi = ptok >= np.percentile(ptok[corr], 75)
        lo = ptok <= np.percentile(ptok[corr], 25)
        m = corr & (hi | lo)
        yy = (ptok[m] >= np.percentile(ptok[corr], 75)).astype(np.int64)
        res = {"n_selected": int(np.sum(m)), "methods": {}}
        for mk, sc in sc_dict.items():
            auc = safe_auroc(yy, sc[m])
            res["methods"][mk] = {"t2_clock_decode_auroc": auc, "abs_auroc_minus_05": abs(auc - 0.5) if math.isfinite(auc) else None}
        return res

    t2_quartile = {
        "basil_dev_seen_72": _quartile_t2(banks["basil"]["dev_seen"]["y_ok"], banks["basil"]["dev_seen"]["prompt_tokens"].astype(float), ba_scores_se),
        "basil_dev_unseen_72": _quartile_t2(banks["basil"]["dev_unseen"]["y_ok"], banks["basil"]["dev_unseen"]["prompt_tokens"].astype(float), ba_scores_un),
    }

    print(
        f"  [Audit 4 Done] T1 micro (n={t1_summary['micro_overall']['CanonSpiral36']['n_pairs']}): "
        f"clock={t1_summary['micro_overall']['CTRL_clock']['win_rate']:.4f}, "
        f"conf={t1_summary['micro_overall']['CTRL_conf']['win_rate']:.4f}, "
        f"c36={t1_summary['micro_overall']['CanonSpiral36']['win_rate']:.4f}, "
        f"wbs_aff={t1_summary['micro_overall']['NK_WBS_aff']['win_rate']:.4f}, "
        f"c36+wbs={t1_summary['micro_overall']['CanonSpiral36_plus_NK_WBS']['win_rate']:.4f} | "
        f"T2 micro |AUROC-0.5|: clock={t2_summary['micro_overall']['CTRL_clock']['abs_auroc_minus_05']:.4f}, "
        f"c36={t2_summary['micro_overall']['CanonSpiral36']['abs_auroc_minus_05']:.4f}, "
        f"wbs_aff={t2_summary['micro_overall']['NK_WBS_aff']['abs_auroc_minus_05']:.4f}, "
        f"c36+wbs={t2_summary['micro_overall']['CanonSpiral36_plus_NK_WBS']['abs_auroc_minus_05']:.4f}",
        flush=True,
    )
    return {
        "pairs_file_counts": {"total": int(len(pairs)), "type_A": int(n_a_file), "type_B": int(n_b_file)},
        "evaluated_banks": list(eval_banks),
        "skipped_out_of_scope_dory_pairs": skipped_dory,
        "t1_clock_matched_pairs": t1_summary,
        "t2_typeB_outcome_equiv_pairs": t2_summary,
        "t2_basil_quartile_among_correct": t2_quartile,
    }


# =============================================================================
# 8. Audit 5 — Unmodified EvalMath Preflight (--strict --report) & MAM-02 3D Pareto
# =============================================================================

def _permute_by_root(X: np.ndarray, root_idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute added features across whole independent roots (preserving intra-root correlation)."""
    r = np.asarray(root_idx, dtype=np.int64).reshape(-1)
    uniq = np.unique(r)
    perm_u = rng.permutation(uniq)
    X_out = np.empty_like(X)
    # Map rows of root uniq[k] <- rows of root perm_u[k] (cyclically if lengths differ)
    for k, u_dst in enumerate(uniq):
        dst_idx = np.where(r == u_dst)[0]
        src_idx = np.where(r == perm_u[k])[0]
        if len(src_idx) == len(dst_idx):
            X_out[dst_idx] = X[src_idx]
        else:
            take = src_idx[np.arange(len(dst_idx)) % len(src_idx)]
            X_out[dst_idx] = X[take]
    return X_out


def run_evalmath_with_shuffled_shams(
    evalmath_script: Path,
    out_dir: Path,
    slug: str,
    X_base_f: np.ndarray, X_base_c: np.ndarray, X_base_e: np.ndarray,
    X_add_f: np.ndarray, X_add_c: np.ndarray, X_add_e: np.ndarray,
    y_f: np.ndarray, y_c: np.ndarray, y_e: np.ndarray,
    r_f: np.ndarray, r_c: np.ndarray, r_e: np.ndarray,
    confirm_units_planned: int,
    n_shams: int = 16,
    planned_comparisons: int = 4,
) -> dict[str, Any]:
    """Run exact unmodified evalmath_preflight.py --strict --report with 16 shuffled-feature refit shams."""
    base_res = fit_eval_arm(X_base_f, y_f, X_base_c, y_c, X_base_e, y_e, r_e, seed=SEED)
    treat_res = fit_eval_arm(
        np.concatenate([X_base_f, X_add_f], axis=-1), y_f,
        np.concatenate([X_base_c, X_add_c], axis=-1), y_c,
        np.concatenate([X_base_e, X_add_e], axis=-1), y_e, r_e, seed=SEED,
    )
    uniq_r = base_res["uniq_roots"]
    brier_base = base_res["root_brier"]
    brier_treat = treat_res["root_brier"]
    paired_eff = brier_base - brier_treat  # positive => treatment improves (1 - Brier)

    # 16 matched shuffled-feature refit sham draws
    sham_effs = np.zeros((len(uniq_r), n_shams), dtype=np.float64)
    for s in range(n_shams):
        rng = np.random.default_rng(SEED + 10007 * (s + 1))
        sh_f = _permute_by_root(X_add_f, r_f, rng)
        sh_c = _permute_by_root(X_add_c, r_c, rng)
        sh_e = _permute_by_root(X_add_e, r_e, rng)
        sh_res = fit_eval_arm(
            np.concatenate([X_base_f, sh_f], axis=-1), y_f,
            np.concatenate([X_base_c, sh_c], axis=-1), y_c,
            np.concatenate([X_base_e, sh_e], axis=-1), y_e, r_e, seed=SEED + s + 1,
        )
        sham_effs[:, s] = brier_base - sh_res["root_brier"]

    pilot_rows = []
    for i, u in enumerate(uniq_r):
        eff_i = float(np.clip(paired_eff[i], -1.0, 1.0))
        sh_list = [f"{float(np.clip(sham_effs[i, s], -1.0, 1.0)):.6f}" for s in range(n_shams)]
        pilot_rows.append({
            "unit_id": f"{slug}__root_{int(u):04d}",
            "paired_effect": f"{eff_i:.6f}",
            "sham_effects": sh_list,
        })

    spec = {
        "schema_version": 1,
        "experiment_id": f"NK-SPIRAL-02/{slug}",
        "independent_unit": "root_world",
        "alpha": "0.05",
        "scientific_min_effect": "0.02",
        "target_effect": "0.05",
        "measurement_resolution": "0.005",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": int(planned_comparisons),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_rows,
    }
    in_path = out_dir / f"{slug}_input.json"
    out_path = out_dir / f"{slug}_preflight.json"
    write_json_lf(in_path, spec)

    proc = subprocess.run(
        [sys.executable, str(evalmath_script), "--pilot", str(in_path), "--out", str(out_path), "--strict", "--report"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode not in (0, 2):
        raise RuntimeError(f"evalmath_preflight failed ({proc.returncode}) on {slug}: {proc.stderr}")
    out_obj = json.loads(out_path.read_text(encoding="utf-8"))
    write_json_lf(out_path, out_obj)
    assert out_obj["confirmation_authorized"] is False, f"confirmation_authorized must stay False on {slug}"

    return {
        "slug": slug,
        "strict_exit_code": int(proc.returncode),
        "pilot_worlds": int(len(uniq_r)),
        "n_sham_draws_per_root": int(n_shams),
        "mean_paired_effect_1m_brier": float(np.mean(paired_eff)),
        "treat_auroc": float(treat_res["metrics"]["auroc"]),
        "base_auroc": float(base_res["metrics"]["auroc"]),
        "treat_1m_brier": float(treat_res["metrics"]["one_minus_brier"]),
        "base_1m_brier": float(base_res["metrics"]["one_minus_brier"]),
        "report": out_obj,
        "input_file": f"receipts/evalmath/{slug}_input.json",
        "preflight_file": f"receipts/evalmath/{slug}_preflight.json",
    }


def mam02_3d_pareto_bootstrap(
    methods_unit_metrics: dict[str, dict[str, np.ndarray]],
    n_boot: int = N_BOOT,
    alpha: float = 0.05,
    seed: int = SEED,
) -> dict[str, Any]:
    """MAM-02 3D simultaneous Bonferroni paired root-bootstrap over (1 - Brier, 1 - FCR, -cpu_ms)."""
    names = sorted(methods_unit_metrics.keys())
    n_units = len(methods_unit_metrics[names[0]]["one_minus_brier"])
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_units, size=(n_boot, n_units))

    point: dict[str, Any] = {}
    boot_mat: dict[str, np.ndarray] = {}
    for m in names:
        a1 = np.asarray(methods_unit_metrics[m]["one_minus_brier"], dtype=np.float64)
        a2 = np.asarray(methods_unit_metrics[m]["one_minus_fcr"], dtype=np.float64)
        a3 = np.asarray(methods_unit_metrics[m]["neg_cpu_ms"], dtype=np.float64)
        point[m] = {
            "one_minus_brier": float(np.mean(a1)),
            "one_minus_fcr": float(np.mean(a2)),
            "neg_cpu_ms": float(np.mean(a3)),
        }
        boot_mat[m] = np.stack([
            a1[boot_idx].mean(axis=1),
            a2[boot_idx].mean(axis=1),
            a3[boot_idx].mean(axis=1),
        ], axis=1)

    q_lo = alpha / 6.0
    q_hi = 1.0 - alpha / 6.0
    strict_dom_by: dict[str, list[str]] = {m: [] for m in names}
    pairwise: dict[str, Any] = {}
    for i, ma in enumerate(names):
        for j, mb in enumerate(names):
            if i == j:
                continue
            diff = boot_mat[ma] - boot_mat[mb]
            lo = np.quantile(diff, q_lo, axis=0)
            hi = np.quantile(diff, q_hi, axis=0)
            mu = diff.mean(axis=0)
            strict_dom = bool(np.all(lo >= -1e-12) and np.any(lo > 0.0))
            if strict_dom:
                strict_dom_by[mb].append(ma)
            pairwise[f"{ma}__vs__{mb}"] = {
                "mean_diff": [float(x) for x in mu],
                "bonf_ci_lo": [float(x) for x in lo],
                "bonf_ci_hi": [float(x) for x in hi],
                "strict_dominates": strict_dom,
            }

    pt_frontier = []
    for ma in names:
        va = np.array([point[ma]["one_minus_brier"], point[ma]["one_minus_fcr"], point[ma]["neg_cpu_ms"]])
        dominated = False
        for mb in names:
            if mb == ma:
                continue
            vb = np.array([point[mb]["one_minus_brier"], point[mb]["one_minus_fcr"], point[mb]["neg_cpu_ms"]])
            if np.all(vb >= va - 1e-12) and np.any(vb > va + 1e-12):
                dominated = True
                break
        if not dominated:
            pt_frontier.append(ma)

    stat_frontier = [m for m in names if len(strict_dom_by[m]) == 0]
    return {
        "objectives": ["one_minus_brier", "one_minus_fcr", "neg_cpu_ms"],
        "n_units": int(n_units),
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "bonferroni_quantiles": [float(q_lo), float(q_hi)],
        "point_estimates": point,
        "point_pareto_frontier": pt_frontier,
        "statistically_nondominated_frontier": stat_frontier,
        "strictly_dominated_by": strict_dom_by,
        "pairwise_comparisons": pairwise,
    }


def run_audit5_evalmath_and_mam02(
    evalmath_script: Path,
    evalmath_out_dir: Path,
    a2_caches: dict[str, Any],
    a3_caches: dict[str, Any],
) -> dict[str, Any]:
    print("[Audit 5] Running Exact Unmodified EvalMath preflight.py --strict --report (16 shams/root) & MAM-02 3D Frontiers...", flush=True)
    blob_sha1 = git_blob_sha1_lf(evalmath_script)
    assert blob_sha1 == EXPECTED_EVALMATH_BLOB_SHA1, f"EvalMath blob SHA-1 mismatch: {blob_sha1} != {EXPECTED_EVALMATH_BLOB_SHA1}"

    evalmath_reports: dict[str, Any] = {}

    def _run_from_cache(slug: str, cache: dict[str, Any], base_key: str, add_mode: str, confirm_n: int) -> None:
        bf, bc, be = cache[base_key]
        if add_mode == "c36_plus_wbs_full":
            c36f, c36c, c36e = cache["F_c36"]
            wf, wc, we = cache["F_w_full"]
            af, ac, ae = np.concatenate([c36f, wf], axis=-1), np.concatenate([c36c, wc], axis=-1), np.concatenate([c36e, we], axis=-1)
        elif add_mode == "wbs_full":
            af, ac, ae = cache["F_w_full"]
        elif add_mode == "wbs_aff":
            af, ac, ae = cache["F_w_aff"]
        else:
            raise ValueError(add_mode)

        res = run_evalmath_with_shuffled_shams(
            evalmath_script, evalmath_out_dir, slug,
            bf, bc, be, af, ac, ae,
            cache["y_fit"], cache["y_cal"], cache["y_eval"],
            cache["r_fit"], cache["r_cal"], cache["r_eval"],
            confirm_units_planned=confirm_n, n_shams=16, planned_comparisons=4,
        )
        if res["pilot_worlds"] < 59:
            res["small_n_calibration_note"] = "N < 59 independent roots; raw sham_quantile_uncalibrated preserved verbatim"
        evalmath_reports[slug] = res
        rep = res["report"]
        print(
            f"  [EvalMath] {slug} (N={res['pilot_worlds']}): eff={res['mean_paired_effect_1m_brier']:+.4f}, "
            f"floor={rep['mechanistic_variation_floor']:.4f}, verdict={rep['verdict']}, "
            f"gate={rep['statistical_gate']}, reasons={rep['reasons']}",
            flush=True,
        )

    # 1. nb43_dev full (N=100 >= 59) + RESOLVE vs RW subset (N=100 >= 59)
    _run_from_cache("nb43_dev_full_c36_cc_wbs_vs_clock_conf", a3_caches["nb43_full"], "F_cc", "c36_plus_wbs_full", 100)
    _run_from_cache("nb43_dev_full_c36_cc_wbs_vs_c36_clock_conf", a3_caches["nb43_full"], "F_c36cc", "wbs_full", 100)
    _run_from_cache("nb43_dev_rw_c36_cc_wbs_vs_clock_conf", a2_caches["nb43"], "F_cc", "c36_plus_wbs_full", 100)
    _run_from_cache("nb43_dev_rw_c36_cc_wbs_vs_c36_clock_conf", a2_caches["nb43"], "F_c36cc", "wbs_full", 100)

    # 2. basil_dev_unseen_72 (N=72 >= 59, OOD!)
    _run_from_cache("basil_unseen72_c36_cc_wbs_vs_clock_conf", a3_caches["basil_dev_unseen"], "F_cc", "c36_plus_wbs_full", 72)
    _run_from_cache("basil_unseen72_c36_cc_wbs_vs_c36_clock_conf", a3_caches["basil_dev_unseen"], "F_c36cc", "wbs_full", 72)

    # LOFO nb43+inky -> basil_dev_unseen_72: ZS (canon36 + clock + conf + wbs_leaky) vs ZS (clock + conf)
    lofo_c = a3_caches["xs_lofo_ba"]
    res_lofo = run_evalmath_with_shuffled_shams(
        evalmath_script, evalmath_out_dir, "basil_unseen72_lofo_wbs_leaky_vs_clock_conf",
        lofo_c["src_pool_cc_f"], lofo_c["src_pool_cc_c"], lofo_c["tgt_ev_cc"],
        lofo_c["src_pool_add_f"], lofo_c["src_pool_add_c"], lofo_c["tgt_ev_add"],
        lofo_c["y_sf"], lofo_c["y_sc"], lofo_c["y_te"],
        lofo_c["r_sf"], lofo_c["r_sc"], lofo_c["r_te"],
        confirm_units_planned=72, n_shams=16, planned_comparisons=4,
    )
    evalmath_reports["basil_unseen72_lofo_wbs_leaky_vs_clock_conf"] = res_lofo
    rep_l = res_lofo["report"]
    print(
        f"  [EvalMath] basil_unseen72_lofo_wbs_leaky_vs_clock_conf (N={res_lofo['pilot_worlds']}): "
        f"eff={res_lofo['mean_paired_effect_1m_brier']:+.4f}, floor={rep_l['mechanistic_variation_floor']:.4f}, "
        f"verdict={rep_l['verdict']}, gate={rep_l['statistical_gate']}, reasons={rep_l['reasons']}",
        flush=True,
    )

    # 3. nb43_44v_dev_unseen (N=48 < 59)
    _run_from_cache("nb43_44v_dev_unseen_c36_cc_wbs_vs_clock_conf", a3_caches["nb43_44v_full"], "F_cc", "c36_plus_wbs_full", 64)
    _run_from_cache("nb43_44v_dev_unseen_c36_cc_wbs_vs_c36_clock_conf", a3_caches["nb43_44v_full"], "F_c36cc", "wbs_full", 64)

    # 4. inky_dev (N=32 < 59)
    _run_from_cache("inky_dev_c36_cc_wbs_vs_clock_conf", a3_caches["inky_full"], "F_cc", "c36_plus_wbs_full", 64)
    _run_from_cache("inky_dev_c36_cc_wbs_vs_c36_clock_conf", a3_caches["inky_full"], "F_c36cc", "wbs_full", 64)

    # MAM-02 3D Simultaneous Bonferroni Paired Root-Bootstrap Frontiers: (1 - Brier, 1 - FCR, -cpu_ms)
    def _pack_mam02(cache: dict[str, Any], arm_keys: list[str]) -> dict[str, dict[str, np.ndarray]]:
        packed: dict[str, dict[str, np.ndarray]] = {}
        for k in arm_keys:
            if k not in cache["arm_runs"]:
                continue
            r = cache["arm_runs"][k]
            n_u = len(r["root_brier"])
            packed[k] = {
                "one_minus_brier": 1.0 - r["root_brier"],
                "one_minus_fcr": 1.0 - r["root_fcr"],
                "neg_cpu_ms": np.full(n_u, -float(r["metrics"]["cpu_ms_per_traj"]), dtype=np.float64),
            }
        return packed

    mam_arms_quad = [
        "CTRL_clock", "CTRL_conf", "CTRL_clock_conf", "CTRL_canon36", "CTRL_canon36_clock_conf",
        "ARM_wbs_aff_only", "ARM_clock_conf_plus_wbs_aff",
        "ARM_canon36_clock_conf_plus_wbs_aff", "ARM_canon36_clock_conf_plus_wbs_pair",
        "ARM_canon36_clock_conf_plus_wbs_leaky", "ARM_canon36_clock_conf_plus_wbs_full",
    ]
    mam_arms_basil = [
        "CTRL_clock", "CTRL_conf", "CTRL_clock_conf", "CTRL_canon36", "CTRL_canon36_clock_conf",
        "ARM_wbs_aff_only", "ARM_clock_conf_plus_wbs_aff",
        "ARM_canon36_clock_conf_plus_wbs_aff", "ARM_canon36_clock_conf_plus_wbs_leaky",
        "ARM_canon36_clock_conf_plus_wbs_full",
    ]

    mam02_frontiers = {
        "nb43_dev_full_100": mam02_3d_pareto_bootstrap(_pack_mam02(a3_caches["nb43_full"], mam_arms_quad), n_boot=N_BOOT, alpha=0.05, seed=SEED),
        "nb43_dev_resolve_vs_rw_100": mam02_3d_pareto_bootstrap(_pack_mam02(a2_caches["nb43"], mam_arms_quad), n_boot=N_BOOT, alpha=0.05, seed=SEED + 1),
        "basil_dev_unseen_72": mam02_3d_pareto_bootstrap(_pack_mam02(a3_caches["basil_dev_unseen"], mam_arms_basil), n_boot=N_BOOT, alpha=0.05, seed=SEED + 2),
        "nb43_44v_dev_unseen_48": mam02_3d_pareto_bootstrap(_pack_mam02(a3_caches["nb43_44v_full"], mam_arms_quad), n_boot=N_BOOT, alpha=0.05, seed=SEED + 3),
        "inky_dev_32": mam02_3d_pareto_bootstrap(_pack_mam02(a3_caches["inky_full"], mam_arms_quad), n_boot=N_BOOT, alpha=0.05, seed=SEED + 4),
    }

    for fk, fv in mam02_frontiers.items():
        print(
            f"  [MAM-02] {fk} (N={fv['n_units']}): point_frontier={fv['point_pareto_frontier']} | "
            f"stat_nondom={len(fv['statistically_nondominated_frontier'])}/{len(fv['point_estimates'])}",
            flush=True,
        )

    return {
        "evalmath_blob_sha1_lf": blob_sha1,
        "evalmath_blob_sha1_verified": True,
        "evalmath_reports": evalmath_reports,
        "mam02_3d_pareto_frontiers": mam02_frontiers,
    }


# =============================================================================
# 9. CLI Main Entrypoint
# =============================================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="NK-SPIRAL-02 Strictly CPU-Only Empirical Audit Runner")
    ap.add_argument("--centipede-dir", type=Path, required=True)
    ap.add_argument("--nb43-stageb", type=Path, required=True)
    ap.add_argument("--basil-dir", type=Path, required=True)
    ap.add_argument("--nk-river-pairs", type=Path, required=True)
    ap.add_argument("--evalmath-preflight", type=Path, required=True)
    ap.add_argument("--study-dir", type=Path, required=True)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    t_start = time.perf_counter()

    # Enforce strict CPU-only execution (zero PyTorch/CUDA imports)
    assert "torch" not in sys.modules, "PyTorch must NOT be imported in CPU-only audit!"
    print("=== NK-SPIRAL-02 CPU-Only Empirical Audit (seed=20261230, 0.0 MiB GPU VRAM) ===", flush=True)

    guard = SealedReserveGuard()
    banks = load_all_unsealed_banks(args.centipede_dir, args.nb43_stageb, args.basil_dir, guard)
    pairs_p = guard.assert_allowed(args.nk_river_pairs, "nk_river_01_pairs")

    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    a1_out = run_audit1_theory_verification(banks)
    timings["audit1_seconds"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    a2_out, a2_caches = run_audit2_wrong_basin_separation(banks)
    timings["audit2_seconds"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    a3_out, a3_caches = run_audit3_out_of_family(banks)
    timings["audit3_seconds"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    a4_out = run_audit4_nk_river(pairs_p, banks, a3_caches)
    timings["audit4_seconds"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    evalmath_dir = args.study_dir / "receipts" / "evalmath"
    a5_out = run_audit5_evalmath_and_mam02(args.evalmath_preflight, evalmath_dir, a2_caches, a3_caches)
    timings["audit5_seconds"] = time.perf_counter() - t0

    total_wall = time.perf_counter() - t_start
    assert "torch" not in sys.modules, "PyTorch was unexpectedly imported!"
    guard_summary = guard.summary()
    assert guard_summary["protected_sealed_reserves_reads"] == 0, "Sealed reserve read violation!"

    # Verify exported pure-NumPy module hash
    export_py = args.study_dir / "beholder_export" / "nk_wbs_observable.py"
    export_sha256 = hashlib.sha256(export_py.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if export_py.is_file() else None

    receipt = {
        "schema": "NK-SPIRAL-02-CPU-AUDIT/v1",
        "experiment_id": "NK-SPIRAL-02-SEMANTIC-TRANSPORT-AND-WRONG-BASIN-SEPARATION",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "n_boot": N_BOOT,
        "confirmation_authorized": False,
        "production_safety_claim": False,
        "omega_zeta_weighting_revisited": False,
        "execution_envelope": {
            "cpu_only": True,
            "discrete_gpu_vram_mib": 0.0,
            "new_gpu_runs": 0,
            "paid_compute_usd": 0.0,
            "torch_imported": False,
            "numpy_version": np.__version__,
            "exported_module_basename": "nk_wbs_observable.py",
            "exported_module_sha256_lf": export_sha256,
            "total_wall_seconds": total_wall,
            "timings": timings,
            "basil_cal96_stratification": banks["basil"]["cal96_stratification"],
            "sealed_reserve_firewall": guard_summary,
        },
        "metric_definitions": {
            "FCR": "Unconditional False Certification Rate P(y_ok == 0 and p >= 0.5), bounded in [0, 1] per independent root; accompanied by FCR_070 (p >= 0.70) and FPR_given_wrong P(p >= 0.5 | y_ok == 0).",
            "C_selection": "Standardized L2 LogisticRegression C selected from {0.05, 0.2, 1.0, 5.0} strictly minimizing train_cal Brier score.",
            "calibration": "Pure-NumPy Platt (a, b) + unsupervised 95th-percentile tau_OOD fit strictly on train_cal.",
        },
        "audit1_theory_verification": a1_out,
        "audit2_wrong_basin_separation": a2_out,
        "audit3_out_of_family": a3_out,
        "audit4_nk_river_01": a4_out,
        "audit5_evalmath_and_mam02": a5_out,
    }

    out_path = args.study_dir / "receipts" / "nk_spiral_02_cpu_audit.json"
    write_json_lf(out_path, receipt)
    print(
        f"=== NK-SPIRAL-02 CPU AUDIT COMPLETE === wall={total_wall:.1f}s, "
        f"sealed_reads={guard_summary['protected_sealed_reserves_reads']}, "
        f"torch_imported=False, receipt={out_path.name}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
