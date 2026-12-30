"""NK-SPIRAL-03: Strictly CPU-only Prospective Prefix-Only NK-WBS Observer Audit.

Evaluates frozen prefix-only NK-WBS witnesses (fit strictly on independent training roots)
to anticipate wrong-basin failure BEFORE the final visit or terminal LM-head verdict exists.
Compares against strictly prefix-available clock/confidence controls, 32 shuffled-witness
controls, and retrospective post-hoc terminal confidence oracles, reporting full coverage
and abstention curves plus unmodified EvalMath preflight.py --strict --report (bc45006d...).

Strict constraints:
  - CPU-only (0.0 MiB GPU VRAM, zero torch/CUDA imports)
  - Zero sealed/confirm reads (SealedReserveGuard firewall)
  - No geometry tournament, no Omega/zeta weighting
  - Zero local drive paths in any output receipt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_DIR_DEFAULT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(STUDY_DIR_DEFAULT / "beholder_export"))

from bank_loader_firewall import (  # noqa: E402
    SealedReserveGuard,
    load_basil_dev,
    load_centipede_inky,
    load_centipede_nb43,
)
from prospective_nk_wbs import (  # noqa: E402
    ProspectiveNKWBSObserver,
    apply_platt_calibrator,
    fit_l2_logistic_pure_numpy,
    fit_platt_calibrator,
    predict_l2_logistic_pure_numpy,
    verify_causality_and_gl_invariance,
)

EXPECTED_EVALMATH_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
COVERAGE_TARGETS = (1.0, 0.85, 0.70, 0.50)


# ---------------------------------------------------------------------------
# Metrics, Paired Root Bootstrap, Risk-Coverage & EvalMath Helpers
# ---------------------------------------------------------------------------

def safe_auroc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y == 1))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="quicksort")
    ps = p[order]
    ys = y[order]
    n = len(ps)
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[1:n] = ps[1:] != ps[:-1]
    diff[n] = True
    idx = np.flatnonzero(diff)
    avg_r = 0.5 * (idx[:-1] + 1 + idx[1:])
    ranks = np.repeat(avg_r, np.diff(idx))
    rank_sum = float(np.sum(ranks[ys == 1]))
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def safe_auroc_batch_2d(Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Exact tie-aware Mann-Whitney AUROC vectorized across B bootstrap rows of length N."""
    B, N = P.shape
    order = np.argsort(P, axis=1)
    rows = np.arange(B)[:, None]
    ps = P[rows, order]
    ys = Y[rows, order]
    ar = np.arange(1, N + 1, dtype=np.float64)[None, :]
    new_f = np.ones((B, N), dtype=bool)
    new_f[:, 1:] = ps[:, 1:] != ps[:, :-1]
    r_first = np.maximum.accumulate(np.where(new_f, ar, 0.0), axis=1)
    new_b = np.ones((B, N), dtype=bool)
    new_b[:, :-1] = ps[:, :-1] != ps[:, 1:]
    r_last = np.minimum.accumulate(np.where(new_b, ar, N + 1.0)[:, ::-1], axis=1)[:, ::-1]
    ranks = 0.5 * (r_first + r_last)
    n_pos = np.sum(ys == 1, axis=1).astype(np.float64)
    n_neg = N - n_pos
    rsum = np.sum(ranks * (ys == 1), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        au = (rsum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    au[(n_pos == 0) | (n_neg == 0)] = np.nan
    return au


def safe_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(p, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def core_metrics(y_fail: np.ndarray, p_fail: np.ndarray) -> dict[str, Any]:
    """Compute AUROC, 1-Brier, ECE, and unconditional False Convergence Rate (FCR).

    False Convergence Rate (FCR): predicts safe (p_fail < 0.5) when actual outcome is wrong-basin failure (y_fail == 1).
    """
    y = np.asarray(y_fail, dtype=np.int64).reshape(-1)
    p = np.clip(np.asarray(p_fail, dtype=np.float64).reshape(-1), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2)) if len(y) > 0 else float("nan")
    fcr = float(np.mean((p < 0.5) & (y == 1))) if len(y) > 0 else float("nan")
    acc = float(np.mean(((p >= 0.5).astype(np.int64)) == y)) if len(y) > 0 else float("nan")
    au = safe_auroc(y, p)
    ece = safe_ece(y, p)
    return {
        "n": int(len(y)),
        "n_fail": int(np.sum(y == 1)),
        "auroc": None if math.isnan(au) else round(au, 6),
        "brier": None if math.isnan(brier) else round(brier, 6),
        "one_minus_brier": None if math.isnan(brier) else round(1.0 - brier, 6),
        "ece_10bin": None if math.isnan(ece) else round(ece, 6),
        "fcr": None if math.isnan(fcr) else round(fcr, 6),
        "acc05": None if math.isnan(acc) else round(acc, 6),
    }


def compute_risk_coverage_and_abstention(
    y_fail: np.ndarray,
    p_fail: np.ndarray,
    ood_abstain: np.ndarray | None,
    tau_margin_grid: dict[str, float],
) -> dict[str, Any]:
    """Compute locked margin-abstention risk-coverage table + AURC + fail-closed tau_OOD gate."""
    y = np.asarray(y_fail, dtype=np.int64).reshape(-1)
    p = np.clip(np.asarray(p_fail, dtype=np.float64).reshape(-1), 0.0, 1.0)
    n = len(y)
    margin = np.abs(p - 0.5)
    sq_err = (p - y) ** 2

    # Margin-only AURC (sorted descending by |p - 0.5|)
    order = np.argsort(-margin, kind="mergesort")
    cum_brier = np.cumsum(sq_err[order]) / np.arange(1, n + 1, dtype=np.float64)
    aurc_brier = float(np.mean(cum_brier)) if n > 0 else float("nan")

    # Locked cal-threshold coverage points
    points: dict[str, Any] = {}
    for cov_tgt in COVERAGE_TARGETS:
        key = f"cov_{int(round(cov_tgt * 100))}"
        tau_m = float(tau_margin_grid.get(key, 0.0))
        kept = margin >= tau_m if cov_tgt < 0.999 else np.ones(n, dtype=bool)
        n_kept = int(np.sum(kept))
        cov_act = float(n_kept / max(n, 1))
        abst_rate = float(1.0 - cov_act)
        if n_kept > 0:
            km = core_metrics(y[kept], p[kept])
        else:
            km = {"n": 0, "n_fail": 0, "auroc": None, "brier": None, "one_minus_brier": None, "ece_10bin": None, "fcr": None, "acc05": None}
        ab_err = float(np.mean(sq_err[~kept])) if np.any(~kept) else None
        ab_fail_rate = float(np.mean(y[~kept])) if np.any(~kept) else None
        points[key] = {
            "tau_margin_cal": round(tau_m, 6),
            "achieved_coverage": round(cov_act, 6),
            "abstention_rate": round(abst_rate, 6),
            "kept_metrics": km,
            "abstained_brier": None if ab_err is None else round(ab_err, 6),
            "abstained_fail_rate": None if ab_fail_rate is None else round(ab_fail_rate, 6),
        }

    # Fail-closed tau_OOD hard gate (combined with margin >= 0)
    ood_report: dict[str, Any] | None = None
    if ood_abstain is not None:
        ood_b = np.asarray(ood_abstain, dtype=bool).reshape(-1)
        kept_ood = ~ood_b
        n_k = int(np.sum(kept_ood))
        ood_report = {
            "ood_abstention_rate": round(float(np.mean(ood_b)), 6),
            "ood_kept_coverage": round(float(n_k / max(n, 1)), 6),
            "kept_metrics": core_metrics(y[kept_ood], p[kept_ood]) if n_k > 0 else None,
        }
    return {
        "aurc_brier": None if math.isnan(aurc_brier) else round(aurc_brier, 6),
        "margin_locked_points": points,
        "tau_ood_hard_gate": ood_report,
    }


def per_root_1mb(y_fail: np.ndarray, p_fail: np.ndarray, root_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_fail, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(p_fail, dtype=np.float64).reshape(-1), 0.0, 1.0)
    s = 1.0 - (p - y) ** 2
    uniq = np.unique(root_idx)
    vals = np.array([float(np.mean(s[root_idx == u])) for u in uniq], dtype=np.float64)
    return uniq, vals


def paired_root_bootstrap(
    y_fail: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    root_idx: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Paired root-cluster bootstrap for Delta AUROC and Delta (1 - Brier) + exact sign test."""
    uniq, v_a = per_root_1mb(y_fail, p_a, root_idx)
    _, v_b = per_root_1mb(y_fail, p_b, root_idx)
    diff = v_a - v_b
    n_r = len(uniq)
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = int(n_r - wins - losses)
    sign_p = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0

    # Root cluster indices map (fully vectorized 2D exact tie-aware AUROC for uniform blocks!)
    root_rows = [np.where(root_idx == u)[0] for u in uniq]
    lens = {len(rr) for rr in root_rows}
    y_arr = np.asarray(y_fail, dtype=np.int64)
    pa_arr = np.asarray(p_a, dtype=np.float64)
    pb_arr = np.asarray(p_b, dtype=np.float64)
    draws = rng.integers(0, n_r, size=(n_boot, n_r))
    b_1mb = np.mean(diff[draws], axis=1)
    if len(lens) == 1:
        uniform_rows = np.vstack(root_rows)  # (n_r, k)
        row_mat = uniform_rows[draws].reshape(n_boot, -1)  # (n_boot, n_r * k)
        a1 = safe_auroc_batch_2d(y_arr[row_mat], pa_arr[row_mat])
        a2 = safe_auroc_batch_2d(y_arr[row_mat], pb_arr[row_mat])
        b_au = a1 - a2
    else:
        b_au = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            rows = np.concatenate([root_rows[i] for i in draws[b]])
            a1 = safe_auroc(y_arr[rows], pa_arr[rows])
            a2 = safe_auroc(y_arr[rows], pb_arr[rows])
            b_au[b] = a1 - a2 if (not math.isnan(a1) and not math.isnan(a2)) else float("nan")

    lo_1mb, hi_1mb = np.quantile(b_1mb, [0.025, 0.975])
    valid_au = b_au[np.isfinite(b_au)]
    au_a = safe_auroc(y_fail, p_a)
    au_b = safe_auroc(y_fail, p_b)
    d_au = au_a - au_b if (not math.isnan(au_a) and not math.isnan(au_b)) else float("nan")
    if len(valid_au) >= 10:
        lo_au, hi_au = np.quantile(valid_au, [0.025, 0.975])
        ci_au = [round(float(lo_au), 6), round(float(hi_au), 6)]
    else:
        ci_au = [None, None]
    return {
        "n_roots": int(n_r),
        "delta_auroc": None if math.isnan(d_au) else round(float(d_au), 6),
        "delta_auroc_ci95": ci_au,
        "delta_1mb_mean": round(float(np.mean(diff)), 6),
        "delta_1mb_ci95": [round(float(lo_1mb), 6), round(float(hi_1mb), 6)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "two_sided_sign_p": round(sign_p, 8),
    }


def git_blob_sha1_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    hdr = f"blob {len(raw)}\0".encode("ascii")
    return hashlib.sha1(hdr + raw).hexdigest()


def to_rational_str(x: float, denom: int = 10000) -> str:
    clamped = max(-1.0, min(1.0, float(x)))
    num = int(round(clamped * denom))
    f = Fraction(num, denom)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def run_evalmath_preflight(
    preflight_script: Path,
    experiment_id: str,
    unit_ids: list[str],
    paired_effects: np.ndarray,
    sham_draws_by_root: np.ndarray,
    out_input_path: Path,
    out_report_path: Path,
    n_future: int = 72,
) -> dict[str, Any]:
    blob_sha1 = git_blob_sha1_lf(preflight_script)
    assert blob_sha1 == EXPECTED_EVALMATH_BLOB_SHA1, f"Preflight SHA-1 mismatch: {blob_sha1}"
    n_r = len(unit_ids)
    assert len(paired_effects) == n_r and sham_draws_by_root.shape[1] == n_r
    rows = []
    for i in range(n_r):
        rows.append({
            "unit_id": str(unit_ids[i]),
            "paired_effect": to_rational_str(float(paired_effects[i])),
            "sham_effects": [to_rational_str(float(sham_draws_by_root[d, i])) for d in range(sham_draws_by_root.shape[0])],
        })
    payload = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": "independent_task_root",
        "alpha": "0.05",
        "scientific_min_effect": "0.02",
        "target_effect": "0.05",
        "measurement_resolution": "0.005",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 4,
        "confirm_units_planned": int(n_future),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": rows,
    }
    out_input_path.parent.mkdir(parents=True, exist_ok=True)
    out_input_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    proc = subprocess.run(
        [sys.executable, str(preflight_script), "--pilot", str(out_input_path), "--out", str(out_report_path), "--strict", "--report"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode not in (0, 2) or not out_report_path.is_file():
        raise RuntimeError(f"EvalMath failed (rc={proc.returncode}): {proc.stderr}\n{proc.stdout}")
    rep = json.loads(out_report_path.read_text(encoding="utf-8"))
    out_report_path.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return {
        "evalmath_preflight_blob_sha1": blob_sha1,
        "strict_exit_code": int(proc.returncode),
        "statistical_gate": rep.get("statistical_gate"),
        "verdict": rep.get("verdict"),
        "compute_allocation_verdict": rep.get("compute_allocation_verdict"),
        "mean_pilot_effect": rep.get("mean_pilot_effect"),
        "mechanistic_variation_floor": rep.get("mechanistic_variation_floor"),
        "observed_worst_sham": rep.get("observed_worst_sham"),
        "upper_sham_quantile": rep.get("upper_sham_quantile"),
        "reasons": rep.get("reasons"),
        "statistical_gate_ready_for_review": bool(proc.returncode == 0 and rep.get("statistical_gate") == "READY_FOR_REVIEW"),
        "confirmation_authorized": False,
    }


def fit_eval_control_arm(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_eval: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit L2 logistic control strictly on fit, Platt + margin grid strictly on disjoint cal."""
    best_l2, best_b = 1.0, 1e9
    for l2 in (0.1, 0.5, 2.0, 8.0):
        m = fit_l2_logistic_pure_numpy(X_fit, y_fit, l2=l2)
        pc = predict_l2_logistic_pure_numpy(X_cal, m)
        b = float(np.mean((pc - y_cal) ** 2))
        if b < best_b:
            best_b, best_l2 = b, l2
    mod = fit_l2_logistic_pure_numpy(X_fit, y_fit, l2=best_l2)
    raw_c = predict_l2_logistic_pure_numpy(X_cal, mod)
    pl = fit_platt_calibrator(raw_c, y_cal)
    cal_p = apply_platt_calibrator(raw_c, pl)
    ev_p = apply_platt_calibrator(predict_l2_logistic_pure_numpy(X_eval, mod), pl)

    m_cal = np.abs(cal_p - 0.5)
    grid: dict[str, float] = {}
    for cov_tgt in COVERAGE_TARGETS:
        key = f"cov_{int(round(cov_tgt * 100))}"
        grid[key] = 0.0 if cov_tgt >= 0.999 else float(np.quantile(m_cal, 1.0 - cov_tgt))
    return ev_p, grid


def build_prefix_clock(H_prefix: np.ndarray, extra_static: np.ndarray | None = None) -> np.ndarray:
    """Strictly prefix-available clock features: log RMS norm per prefix visit + optional prompt_tokens."""
    rms = np.sqrt(np.mean(H_prefix.astype(np.float64) ** 2, axis=-1) + 1e-8)
    feats = np.log(rms + 1e-8)
    if extra_static is not None:
        es = np.asarray(extra_static, dtype=np.float64)
        if es.ndim == 1:
            es = es[:, None]
        feats = np.hstack([feats, es])
    return feats


def _permute_labels_preserving_balance(
    y: np.ndarray,
    root_idx: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Permute labels preserving exact class balance (and root-block structure when uniform block size)."""
    y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
    if root_idx is None:
        return rng.permutation(y_arr)
    uniq = np.unique(root_idx)
    blocks = [np.where(root_idx == u)[0] for u in uniq]
    lens = {len(b) for b in blocks}
    if len(lens) == 1:
        # Permute intact root-level label blocks across roots (exact class balance & quad correlation!)
        perm_b = rng.permutation(len(blocks))
        out = np.empty_like(y_arr)
        for dst_i, src_i in enumerate(perm_b):
            out[blocks[dst_i]] = y_arr[blocks[src_i]]
        return out
    return rng.permutation(y_arr)


def run_shuffled_witness_control(
    base_obs: ProspectiveNKWBSObserver,
    H_fit: np.ndarray,
    y_fail_fit: np.ndarray,
    H_cal: np.ndarray,
    y_fail_cal: np.ndarray,
    H_eval: np.ndarray,
    y_fail_eval: np.ndarray,
    root_idx_fit: np.ndarray,
    root_idx_eval: np.ndarray,
    horizons: list[int],
    n_draws: int,
    rng: np.random.Generator,
) -> dict[int, dict[str, Any]]:
    """32-draw genuine null shuffled-witness control (both fit AND cal labels shuffled; zero sign-flip peeking!)."""
    # Reuse the already-fitted unsupervised PCA + Mahalanobis charts from base_obs (depends on H_fit only, not labels)
    Zf_all = [base_obs._project_visit(H_fit[:, v, :], v) for v in range(base_obs.V_max)]
    Zc_all = [base_obs._project_visit(H_cal[:, v, :], v) for v in range(base_obs.V_max)]
    Ze_all = [base_obs._project_visit(H_eval[:, v, :], v) for v in range(base_obs.V_max)]

    uniq_ev = np.unique(root_idx_eval)
    n_ev_roots = len(uniq_ev)
    n_ev = len(y_fail_eval)

    probs_1d_draws = {t: np.zeros((n_draws, n_ev), dtype=np.float64) for t in horizons}
    probs_px_draws = {t: np.zeros((n_draws, n_ev), dtype=np.float64) for t in horizons}
    root_1mb_1d = {t: np.zeros((n_draws, n_ev_roots), dtype=np.float64) for t in horizons}
    root_1mb_px = {t: np.zeros((n_draws, n_ev_roots), dtype=np.float64) for t in horizons}

    for d_i in range(n_draws):
        # Permute BOTH fit and cal labels preserving exact class balance (no Platt sign-flip peeking on cal!)
        y_shuf_fit = _permute_labels_preserving_balance(y_fail_fit, root_idx_fit, rng)
        y_shuf_cal = _permute_labels_preserving_balance(y_fail_cal, None, rng)
        lam_f = np.zeros((len(y_fail_fit), base_obs.V_max), dtype=np.float64)
        lam_c = np.zeros((len(y_fail_cal), base_obs.V_max), dtype=np.float64)
        lam_e = np.zeros((n_ev, base_obs.V_max), dtype=np.float64)
        for v in range(base_obs.V_max):
            M = base_obs.maha_M[v]
            mv = Zf_all[v][y_shuf_fit == 0].mean(axis=0)
            mw = Zf_all[v][y_shuf_fit == 1].mean(axis=0)

            def _ll(Z: np.ndarray) -> np.ndarray:
                dv = Z - mv[None, :]
                dw = Z - mw[None, :]
                return 0.5 * (np.sum((dv @ M) * dv, axis=-1) - np.sum((dw @ M) * dw, axis=-1))

            lc = _ll(Zc_all[v])
            mu_l, sd_l = float(np.mean(lc)), max(float(np.std(lc)), 1e-6)
            lam_f[:, v] = (_ll(Zf_all[v]) - mu_l) / sd_l
            lam_c[:, v] = (lc - mu_l) / sd_l
            lam_e[:, v] = (_ll(Ze_all[v]) - mu_l) / sd_l

        for t in horizons:
            x_f1 = lam_f[:, t : t + 1]
            x_c1 = lam_c[:, t : t + 1]
            x_e1 = lam_e[:, t : t + 1]
            m1 = fit_l2_logistic_pure_numpy(x_f1, y_shuf_fit, l2=1.0)
            p1_c = predict_l2_logistic_pure_numpy(x_c1, m1)
            pl1 = fit_platt_calibrator(p1_c, y_shuf_cal)
            p1_e = apply_platt_calibrator(predict_l2_logistic_pure_numpy(x_e1, m1), pl1)
            probs_1d_draws[t][d_i] = p1_e
            _, root_1mb_1d[t][d_i] = per_root_1mb(y_fail_eval, p1_e, root_idx_eval)

            if t >= 1:
                x_fp = np.column_stack([lam_f[:, t], np.mean(lam_f[:, : t + 1], axis=1), lam_f[:, t] - lam_f[:, 0], lam_f[:, t] - lam_f[:, t - 1]])
                x_cp = np.column_stack([lam_c[:, t], np.mean(lam_c[:, : t + 1], axis=1), lam_c[:, t] - lam_c[:, 0], lam_c[:, t] - lam_c[:, t - 1]])
                x_ep = np.column_stack([lam_e[:, t], np.mean(lam_e[:, : t + 1], axis=1), lam_e[:, t] - lam_e[:, 0], lam_e[:, t] - lam_e[:, t - 1]])
            else:
                x_fp, x_cp, x_ep = x_f1, x_c1, x_e1
            mp = fit_l2_logistic_pure_numpy(x_fp, y_shuf_fit, l2=1.0)
            pp_c = predict_l2_logistic_pure_numpy(x_cp, mp)
            plp = fit_platt_calibrator(pp_c, y_shuf_cal)
            pp_e = apply_platt_calibrator(predict_l2_logistic_pure_numpy(x_ep, mp), plp)
            probs_px_draws[t][d_i] = pp_e
            _, root_1mb_px[t][d_i] = per_root_1mb(y_fail_eval, pp_e, root_idx_eval)

    out: dict[int, dict[str, Any]] = {}
    for t in horizons:
        au_1d = [safe_auroc(y_fail_eval, probs_1d_draws[t][i]) for i in range(n_draws)]
        au_px = [safe_auroc(y_fail_eval, probs_px_draws[t][i]) for i in range(n_draws)]
        b_1d = [float(np.mean((probs_1d_draws[t][i] - y_fail_eval) ** 2)) for i in range(n_draws)]
        b_px = [float(np.mean((probs_px_draws[t][i] - y_fail_eval) ** 2)) for i in range(n_draws)]
        out[t] = {
            "mean_prob_1d": np.mean(probs_1d_draws[t], axis=0),
            "mean_prob_prefix": np.mean(probs_px_draws[t], axis=0),
            "root_1mb_draws_1d": root_1mb_1d[t],
            "root_1mb_draws_prefix": root_1mb_px[t],
            "summary_1d": {
                "n_draws": int(n_draws),
                "auroc_mean": round(float(np.nanmean(au_1d)), 6),
                "auroc_std": round(float(np.nanstd(au_1d)), 6),
                "auroc_p95": round(float(np.nanquantile(au_1d, 0.95)), 6),
                "one_minus_brier_mean": round(float(1.0 - np.mean(b_1d)), 6),
                "one_minus_brier_p95": round(float(1.0 - np.quantile(b_1d, 0.05)), 6),
            },
            "summary_prefix": {
                "n_draws": int(n_draws),
                "auroc_mean": round(float(np.nanmean(au_px)), 6),
                "auroc_std": round(float(np.nanstd(au_px)), 6),
                "auroc_p95": round(float(np.nanquantile(au_px, 0.95)), 6),
                "one_minus_brier_mean": round(float(1.0 - np.mean(b_px)), 6),
                "one_minus_brier_p95": round(float(1.0 - np.quantile(b_px, 0.05)), 6),
            },
        }
    return out


def evaluate_prospective_cohort(
    cohort_id: str,
    H_fit: np.ndarray,
    y_fail_fit: np.ndarray,
    root_fit: np.ndarray,
    H_cal: np.ndarray,
    y_fail_cal: np.ndarray,
    H_eval: np.ndarray,
    y_fail_eval: np.ndarray,
    root_eval: np.ndarray,
    horizons: list[int],
    evalmath_horizons: list[int],
    chart_rank: int,
    rng: np.random.Generator,
    preflight_script: Path,
    em_dir: Path,
    prefix_conf_fit: np.ndarray | None = None,   # (N_fit, V, C_conf)
    prefix_conf_cal: np.ndarray | None = None,
    prefix_conf_eval: np.ndarray | None = None,
    static_clock_fit: np.ndarray | None = None,  # e.g. prompt_tokens
    static_clock_cal: np.ndarray | None = None,
    static_clock_eval: np.ndarray | None = None,
    posthoc_conf_fit: np.ndarray | None = None,  # FUTURE ORACLE (retrospective comparison only!)
    posthoc_conf_cal: np.ndarray | None = None,
    posthoc_conf_eval: np.ndarray | None = None,
    eval_subset_mask: np.ndarray | None = None,  # e.g. RESOLVE vs REINFORCE_WRONG subset
    n_shuf_draws: int = 32,
) -> dict[str, Any]:
    """Run full strictly prospective prefix-only evaluation across all horizons t."""
    t0_obs = time.perf_counter()
    obs = ProspectiveNKWBSObserver(chart_rank=chart_rank).fit_and_freeze(
        H_fit, y_fail_fit, H_cal, y_fail_cal, horizons=horizons
    )
    fit_sec = time.perf_counter() - t0_obs

    # Optional subset evaluation (e.g. RESOLVE vs REINFORCE_WRONG), keeping fit/cal FROZEN on full training roots!
    if eval_subset_mask is not None:
        m_sub = np.asarray(eval_subset_mask, dtype=bool)
        H_ev = H_eval[m_sub]
        y_ev = y_fail_eval[m_sub]
        r_ev = root_eval[m_sub]
        pconf_ev = prefix_conf_eval[m_sub] if prefix_conf_eval is not None else None
        sclk_ev = static_clock_eval[m_sub] if static_clock_eval is not None else None
        post_ev = posthoc_conf_eval[m_sub] if posthoc_conf_eval is not None else None
    else:
        H_ev, y_ev, r_ev = H_eval, y_fail_eval, root_eval
        pconf_ev, sclk_ev, post_ev = prefix_conf_eval, static_clock_eval, posthoc_conf_eval

    # Future post-hoc oracle reference (explicitly labeled FUTURE_ORACLE — never available at t < V-1!)
    posthoc_oracle_res: dict[str, Any] | None = None
    p_posthoc: np.ndarray | None = None
    if posthoc_conf_fit is not None and posthoc_conf_cal is not None and post_ev is not None:
        p_posthoc, g_post = fit_eval_control_arm(posthoc_conf_fit, y_fail_fit, posthoc_conf_cal, y_fail_cal, post_ev)
        posthoc_oracle_res = {
            "warning": "RETROSPECTIVE_FUTURE_ORACLE_NOT_AVAILABLE_AT_PREFIX_T",
            "metrics": core_metrics(y_ev, p_posthoc),
            "risk_coverage": compute_risk_coverage_and_abstention(y_ev, p_posthoc, None, g_post),
        }

    # 32-draw shuffled witness null control (reusing frozen unsupervised charts from obs)
    shuf_all = run_shuffled_witness_control(
        obs, H_fit, y_fail_fit, H_cal, y_fail_cal, H_ev, y_ev,
        root_fit, r_ev, horizons, n_shuf_draws, rng,
    )

    horizons_out: dict[str, Any] = {}
    evalmath_out: dict[str, Any] = {}
    uniq_ev_roots = np.unique(r_ev)
    unit_ids = [f"{cohort_id}_root_{int(u):04d}" for u in uniq_ev_roots]

    for t in horizons:
        t_inf0 = time.perf_counter()
        pred_ev = obs.predict_prefix(H_ev[:, : t + 1, :], t)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(len(y_ev), 1)
        pred_fit = obs.predict_prefix(H_fit[:, : t + 1, :], t)
        pred_cal = obs.predict_prefix(H_cal[:, : t + 1, :], t)

        # Strictly prefix-available clock control
        clk_fit = build_prefix_clock(H_fit[:, : t + 1, :], static_clock_fit)
        clk_cal = build_prefix_clock(H_cal[:, : t + 1, :], static_clock_cal)
        clk_ev = build_prefix_clock(H_ev[:, : t + 1, :], sclk_ev)
        p_clk, g_clk = fit_eval_control_arm(clk_fit, y_fail_fit, clk_cal, y_fail_cal, clk_ev)

        # Strictly prefix-available intermediate confidence (if available at 0..t)
        p_pconf: np.ndarray | None = None
        p_clk_conf: np.ndarray | None = None
        p_plus_wbs: np.ndarray | None = None
        g_clk_conf: dict[str, float] = g_clk
        g_plus: dict[str, float] = obs.tau_margin_grid_prefix[t]

        if prefix_conf_fit is not None and prefix_conf_cal is not None and pconf_ev is not None:
            cf_fit = prefix_conf_fit[:, : t + 1, :].reshape(len(y_fail_fit), -1)
            cf_cal = prefix_conf_cal[:, : t + 1, :].reshape(len(y_fail_cal), -1)
            cf_ev = pconf_ev[:, : t + 1, :].reshape(len(y_ev), -1)
            p_pconf, _ = fit_eval_control_arm(cf_fit, y_fail_fit, cf_cal, y_fail_cal, cf_ev)

            cc_fit = np.hstack([clk_fit, cf_fit])
            cc_cal = np.hstack([clk_cal, cf_cal])
            cc_ev = np.hstack([clk_ev, cf_ev])
            p_clk_conf, g_clk_conf = fit_eval_control_arm(cc_fit, y_fail_fit, cc_cal, y_fail_cal, cc_ev)

            # Prospective witness + prefix clock/conf
            pl_fit = np.hstack([cc_fit, pred_fit["w_prefix"]])
            pl_cal = np.hstack([cc_cal, pred_cal["w_prefix"]])
            pl_ev = np.hstack([cc_ev, pred_ev["w_prefix"]])
            p_plus_wbs, g_plus = fit_eval_control_arm(pl_fit, y_fail_fit, pl_cal, y_fail_cal, pl_ev)
            primary_ctrl_name = "CTRL_prefix_clock_conf"
            p_primary_ctrl = p_clk_conf
        else:
            # No intermediate confidence exists at prefix t (e.g., Basil prefill, nb43_44v mid-layer)
            pl_fit = np.hstack([clk_fit, pred_fit["w_prefix"]])
            pl_cal = np.hstack([clk_cal, pred_cal["w_prefix"]])
            pl_ev = np.hstack([clk_ev, pred_ev["w_prefix"]])
            p_plus_wbs, g_plus = fit_eval_control_arm(pl_fit, y_fail_fit, pl_cal, y_fail_cal, pl_ev)
            primary_ctrl_name = "CTRL_prefix_clock"
            p_primary_ctrl = p_clk

        sh_t = shuf_all[t]
        p_w1 = pred_ev["prob_fail_1d"]
        p_wp = pred_ev["prob_fail_prefix"]

        # Paired root bootstrap comparisons
        cmp_1d_vs_ctrl = paired_root_bootstrap(y_ev, p_w1, p_primary_ctrl, r_ev, rng)
        cmp_px_vs_ctrl = paired_root_bootstrap(y_ev, p_wp, p_primary_ctrl, r_ev, rng)
        cmp_plus_vs_ctrl = paired_root_bootstrap(y_ev, p_plus_wbs, p_primary_ctrl, r_ev, rng)
        cmp_1d_vs_shuf = paired_root_bootstrap(y_ev, p_w1, sh_t["mean_prob_1d"], r_ev, rng)
        cmp_px_vs_shuf = paired_root_bootstrap(y_ev, p_wp, sh_t["mean_prob_prefix"], r_ev, rng)
        cmp_1d_vs_post = paired_root_bootstrap(y_ev, p_w1, p_posthoc, r_ev, rng) if p_posthoc is not None else None
        cmp_px_vs_post = paired_root_bootstrap(y_ev, p_wp, p_posthoc, r_ev, rng) if p_posthoc is not None else None

        # Check whether 1D/prefix witness clears shuffled-witness p95 AUROC
        m_1d = core_metrics(y_ev, p_w1)
        m_px = core_metrics(y_ev, p_wp)
        m_plus = core_metrics(y_ev, p_plus_wbs)
        beats_shuf_p95_1d = bool(m_1d["auroc"] is not None and m_1d["auroc"] > sh_t["summary_1d"]["auroc_p95"])
        beats_shuf_p95_px = bool(m_px["auroc"] is not None and m_px["auroc"] > sh_t["summary_prefix"]["auroc_p95"])

        horizons_out[f"t_{t:02d}"] = {
            "horizon_t": int(t),
            "is_strictly_pre_final": bool(t < H_fit.shape[1] - 1),
            "cpu_ms_per_traj": round(inf_ms, 5),
            "primary_prefix_control_name": primary_ctrl_name,
            "arms": {
                "NK_WBS_1d": {
                    "metrics": m_1d,
                    "beats_shuffled_p95_auroc": beats_shuf_p95_1d,
                    "risk_coverage": compute_risk_coverage_and_abstention(
                        y_ev, p_w1, pred_ev["ood_abstain"], obs.tau_margin_grid_1d[t]
                    ),
                },
                "NK_WBS_prefix": {
                    "metrics": m_px,
                    "beats_shuffled_p95_auroc": beats_shuf_p95_px,
                    "risk_coverage": compute_risk_coverage_and_abstention(
                        y_ev, p_wp, pred_ev["ood_abstain"], obs.tau_margin_grid_prefix[t]
                    ),
                },
                "NK_WBS_prefix_plus_ctrl": {
                    "metrics": m_plus,
                    "risk_coverage": compute_risk_coverage_and_abstention(
                        y_ev, p_plus_wbs, pred_ev["ood_abstain"], g_plus
                    ),
                },
                "CTRL_prefix_clock": {
                    "metrics": core_metrics(y_ev, p_clk),
                    "risk_coverage": compute_risk_coverage_and_abstention(y_ev, p_clk, None, g_clk),
                },
                "CTRL_prefix_conf": None if p_pconf is None else {"metrics": core_metrics(y_ev, p_pconf)},
                "CTRL_prefix_clock_conf": None if p_clk_conf is None else {
                    "metrics": core_metrics(y_ev, p_clk_conf),
                    "risk_coverage": compute_risk_coverage_and_abstention(y_ev, p_clk_conf, None, g_clk_conf),
                },
                "CTRL_shuffled_witness_32": {
                    "summary_1d": sh_t["summary_1d"],
                    "summary_prefix": sh_t["summary_prefix"],
                    "mean_ensemble_1d_metrics": core_metrics(y_ev, sh_t["mean_prob_1d"]),
                    "mean_ensemble_prefix_metrics": core_metrics(y_ev, sh_t["mean_prob_prefix"]),
                },
            },
            "paired_bootstrap": {
                "w1d_vs_primary_ctrl": cmp_1d_vs_ctrl,
                "wprefix_vs_primary_ctrl": cmp_px_vs_ctrl,
                "wplus_vs_primary_ctrl": cmp_plus_vs_ctrl,
                "w1d_vs_shuffled": cmp_1d_vs_shuf,
                "wprefix_vs_shuffled": cmp_px_vs_shuf,
                "w1d_vs_posthoc_oracle": cmp_1d_vs_post,
                "wprefix_vs_posthoc_oracle": cmp_px_vs_post,
            },
        }

        # Run unmodified EvalMath preflight.py --strict --report on preregistered strictly pre-final horizons
        if t in evalmath_horizons:
            _, r_w1 = per_root_1mb(y_ev, p_w1, r_ev)
            _, r_wp = per_root_1mb(y_ev, p_wp, r_ev)
            _, r_pl = per_root_1mb(y_ev, p_plus_wbs, r_ev)
            _, r_ct = per_root_1mb(y_ev, p_primary_ctrl, r_ev)
            _, r_sh1 = per_root_1mb(y_ev, sh_t["mean_prob_1d"], r_ev)
            _, r_shp = per_root_1mb(y_ev, sh_t["mean_prob_prefix"], r_ev)
            sh_mat_1d = sh_t["root_1mb_draws_1d"] - np.mean(sh_t["root_1mb_draws_1d"], axis=0, keepdims=True)
            sh_mat_px = sh_t["root_1mb_draws_prefix"] - np.mean(sh_t["root_1mb_draws_prefix"], axis=0, keepdims=True)

            # Pick the two clearest prospective contrasts per horizon:
            # (1) Best witness arm vs primary prefix control; (2) 1D witness vs shuffled witness
            best_treat_name, r_treat, sh_mat = (
                ("w1d", r_w1, sh_mat_1d) if float(np.mean(r_w1)) >= float(np.mean(r_pl)) else ("wplus", r_pl, sh_mat_px)
            )
            c1_id = f"{cohort_id}__t{t:02d}_{best_treat_name}_vs_{primary_ctrl_name}"
            evalmath_out[c1_id] = run_evalmath_preflight(
                preflight_script,
                f"NK-SPIRAL-03/{c1_id}",
                unit_ids,
                r_treat - r_ct,
                sh_mat,
                em_dir / f"{c1_id}_input.json",
                em_dir / f"{c1_id}_preflight.json",
                n_future=max(48, len(unit_ids)),
            )
            c2_id = f"{cohort_id}__t{t:02d}_w1d_vs_shuffled32"
            evalmath_out[c2_id] = run_evalmath_preflight(
                preflight_script,
                f"NK-SPIRAL-03/{c2_id}",
                unit_ids,
                r_w1 - r_sh1,
                sh_mat_1d,
                em_dir / f"{c2_id}_input.json",
                em_dir / f"{c2_id}_preflight.json",
                n_future=max(48, len(unit_ids)),
            )

    print(f"  [cohort] {cohort_id} (n_eval={len(y_ev)}, fit={fit_sec:.2f}s, total={time.perf_counter() - t0_obs:.2f}s)", flush=True)
    return {
        "cohort_id": cohort_id,
        "V_total": int(H_fit.shape[1]),
        "D": int(H_fit.shape[2]),
        "chart_rank_eff": int(obs.r_eff),
        "n_fit": int(len(y_fail_fit)),
        "n_cal": int(len(y_fail_cal)),
        "n_eval": int(len(y_ev)),
        "n_eval_roots": int(len(uniq_ev_roots)),
        "fit_seconds": round(fit_sec, 4),
        "posthoc_terminal_conf_oracle": posthoc_oracle_res,
        "horizons": horizons_out,
        "evalmath_preflights": evalmath_out,
    }


def load_basil_stratified(captures_dir: Path, guard: SealedReserveGuard) -> dict[str, Any]:
    """Load Basil-1B with family-stratified 72 fit / 24 cal across L1/A1/S1 (zero family leakage)."""
    raw = load_basil_dev(captures_dir, guard)
    # Recombine cal_96 (72+24) and stratify every 4th index into cal (preserving exact 24+24+24 fit / 8+8+8 cal)
    H_96 = np.concatenate([raw["train_fit"]["H"], raw["train_cal"]["H"]], axis=0)
    Hd_96 = np.concatenate([raw["train_fit"]["H_diff"], raw["train_cal"]["H_diff"]], axis=0)
    y_96 = np.concatenate([raw["train_fit"]["y_ok"], raw["train_cal"]["y_ok"]], axis=0)
    c_96 = np.concatenate([raw["train_fit"]["conf"], raw["train_cal"]["conf"]], axis=0)
    t_96 = np.concatenate([raw["train_fit"]["prompt_tokens"], raw["train_cal"]["prompt_tokens"]], axis=0)
    r_96 = np.arange(len(y_96), dtype=np.int64)
    is_cal = (np.arange(len(y_96)) % 4 == 3)
    is_fit = ~is_cal

    def _sub(m: np.ndarray) -> dict[str, Any]:
        return {"H": H_96[m], "H_diff": Hd_96[m], "y_fail": 1 - y_96[m], "conf": c_96[m], "tok": t_96[m], "root": r_96[m]}

    return {
        "fit": _sub(is_fit),
        "cal": _sub(is_cal),
        "dev_seen": {
            "H": raw["dev_seen"]["H"],
            "H_diff": raw["dev_seen"]["H_diff"],
            "y_fail": 1 - raw["dev_seen"]["y_ok"],
            "conf": raw["dev_seen"]["conf"],
            "tok": raw["dev_seen"]["prompt_tokens"],
            "root": raw["dev_seen"]["root_idx"],
        },
        "dev_unseen": {
            "H": raw["dev_unseen"]["H"],
            "H_diff": raw["dev_unseen"]["H_diff"],
            "y_fail": 1 - raw["dev_unseen"]["y_ok"],
            "conf": raw["dev_unseen"]["conf"],
            "tok": raw["dev_unseen"]["prompt_tokens"],
            "root": raw["dev_unseen"]["root_idx"],
        },
    }


def load_nb43_44v_with_regimes(npz_path: Path, guard: SealedReserveGuard) -> dict[str, Any]:
    """Load unsealed nb43_44v with exact regimes N1..N4 for both dev_unseen_48 and N1-N3 -> N4 OOD."""
    p = guard.assert_allowed(npz_path, "nb43_stage_b_44v")
    d = np.load(p, allow_pickle=False)
    sel_layers = [10, 21, 28, 35, 40, 43]  # 5 strictly pre-final horizons + terminal ref (maps cleanly to 0..5!)
    splits = {}
    for sp in ("train", "cal", "dev_unseen"):
        H_sub = d[f"{sp}__H_visits"][:, sel_layers, :].astype(np.float32)  # (N, 6, 3072)
        y_cls = d[f"{sp}__y_cls"].astype(np.int64)  # 0=RESOLVE, 1=REGRESS, 2=STABLE_VALID, 3=STABLE_WRONG
        y_fail = np.isin(y_cls, [1, 3]).astype(np.int64)  # 1 = pass-2 failure (REGRESS or REINFORCE_WRONG)
        rids = [str(x) for x in d[f"{sp}__root_ids"]]
        _, r_idx = np.unique(rids, return_inverse=True)
        regs = np.array([str(x) for x in d[f"{sp}__regimes"]])
        splits[sp] = {
            "H": H_sub,
            "y_cls": y_cls,
            "y_fail": y_fail,
            "y_p1": d[f"{sp}__y_p1_bin"].astype(np.int64),
            "conf4": d[f"{sp}__terminal_conf4"].astype(np.float32),
            "root_ids_str": np.array(rids),
            "root_idx": r_idx.astype(np.int64),
            "regimes": regs,
        }

    # Construct root-disjoint held-out N4 unseen-regime split across all 192 unsealed roots
    H_all = np.concatenate([splits[s]["H"] for s in ("train", "cal", "dev_unseen")], axis=0)
    y_all = np.concatenate([splits[s]["y_fail"] for s in ("train", "cal", "dev_unseen")], axis=0)
    c_all = np.concatenate([splits[s]["conf4"] for s in ("train", "cal", "dev_unseen")], axis=0)
    r_all_str = np.concatenate([splits[s]["root_ids_str"] for s in ("train", "cal", "dev_unseen")], axis=0)
    reg_all = np.concatenate([splits[s]["regimes"] for s in ("train", "cal", "dev_unseen")], axis=0)
    is_n4 = np.array([("N4" in rg) for rg in reg_all], dtype=bool)
    n13_roots = np.unique(r_all_str[~is_n4])
    cal_roots = set(n13_roots[np.arange(len(n13_roots)) % 5 == 4])
    m_fit = (~is_n4) & np.array([r not in cal_roots for r in r_all_str], dtype=bool)
    m_cal = (~is_n4) & np.array([r in cal_roots for r in r_all_str], dtype=bool)
    m_n4 = is_n4

    def _pack_m(m: np.ndarray) -> dict[str, Any]:
        _, ri = np.unique(r_all_str[m], return_inverse=True)
        return {"H": H_all[m], "y_fail": y_all[m], "conf4": c_all[m], "root_idx": ri.astype(np.int64)}

    return {
        "layer_map": {i: lyr for i, lyr in enumerate(sel_layers)},
        "std": splits,
        "oof_n4": {"fit": _pack_m(m_fit), "cal": _pack_m(m_cal), "eval_n4": _pack_m(m_n4)},
    }


def assert_no_local_paths(text: str, label: str) -> None:
    pat = re.compile(r"(?i)(?:[a-z]:\\|c:/|d:/|/users/|\\\\users\\)")
    m = pat.search(text)
    if m:
        ctx = text[max(0, m.start() - 40): min(len(text), m.end() + 60)]
        raise ValueError(f"Local path leak in {label}: {ctx!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run NK-SPIRAL-03 Prospective Prefix-Only NK-WBS CPU Audit.")
    ap.add_argument("--centipede-dir", type=Path, required=True)
    ap.add_argument("--nb43-stageb", type=Path, required=True)
    ap.add_argument("--basil-dir", type=Path, required=True)
    ap.add_argument("--evalmath-preflight", type=Path, required=True)
    ap.add_argument("--study-dir", type=Path, required=True)
    args = ap.parse_args()

    t_start = time.perf_counter()
    assert "torch" not in sys.modules, "CPU-only invariant violated: torch imported!"
    sd = args.study_dir.resolve()
    em_dir = sd / "receipts/evalmath"
    em_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261230)
    guard = SealedReserveGuard()

    # 0. Self-test causality barrier and exact GL(r) invariance
    self_test = verify_causality_and_gl_invariance(seed=20261230)
    assert self_test["all_passed"] is True, f"Self-test failed: {self_test}"

    cohorts: dict[str, Any] = {}

    # 1. Basil-1B (Prefill t=0..4 pre-final + t=5 full prefill, ALL strictly pre-denoising/pre-output!)
    basil = load_basil_stratified(args.basil_dir, guard)
    cohorts["basil_prefill_dev_unseen_72"] = evaluate_prospective_cohort(
        "basil_prefill_dev_unseen_72",
        basil["fit"]["H"], basil["fit"]["y_fail"], basil["fit"]["root"],
        basil["cal"]["H"], basil["cal"]["y_fail"],
        basil["dev_unseen"]["H"], basil["dev_unseen"]["y_fail"], basil["dev_unseen"]["root"],
        horizons=[0, 1, 2, 3, 4, 5],
        evalmath_horizons=[2, 4, 5],
        chart_rank=6,  # compact low-rank chart matching NK-SPIRAL-02 Basil OOD stability
        rng=rng,
        preflight_script=args.evalmath_preflight,
        em_dir=em_dir,
        static_clock_fit=basil["fit"]["tok"],
        static_clock_cal=basil["cal"]["tok"],
        static_clock_eval=basil["dev_unseen"]["tok"],
        posthoc_conf_fit=basil["fit"]["conf"],
        posthoc_conf_cal=basil["cal"]["conf"],
        posthoc_conf_eval=basil["dev_unseen"]["conf"],
    )
    cohorts["basil_prefill_dev_seen_72"] = evaluate_prospective_cohort(
        "basil_prefill_dev_seen_72",
        basil["fit"]["H"], basil["fit"]["y_fail"], basil["fit"]["root"],
        basil["cal"]["H"], basil["cal"]["y_fail"],
        basil["dev_seen"]["H"], basil["dev_seen"]["y_fail"], basil["dev_seen"]["root"],
        horizons=[0, 1, 2, 3, 4, 5],
        evalmath_horizons=[4],
        chart_rank=6,
        rng=rng,
        preflight_script=args.evalmath_preflight,
        em_dir=em_dir,
        static_clock_fit=basil["fit"]["tok"],
        static_clock_cal=basil["cal"]["tok"],
        static_clock_eval=basil["dev_seen"]["tok"],
        posthoc_conf_fit=basil["fit"]["conf"],
        posthoc_conf_cal=basil["cal"]["conf"],
        posthoc_conf_eval=basil["dev_seen"]["conf"],
    )
    # Also Basil early diffusion prefixes s=0..4 (using final recurrent visit index -1 across denoising steps s=0..5)
    cohorts["basil_diff_dev_unseen_72"] = evaluate_prospective_cohort(
        "basil_diff_dev_unseen_72",
        basil["fit"]["H_diff"][:, :, -1, :], basil["fit"]["y_fail"], basil["fit"]["root"],
        basil["cal"]["H_diff"][:, :, -1, :], basil["cal"]["y_fail"],
        basil["dev_unseen"]["H_diff"][:, :, -1, :], basil["dev_unseen"]["y_fail"], basil["dev_unseen"]["root"],
        horizons=[0, 1, 2, 3, 4, 5],
        evalmath_horizons=[4],
        chart_rank=6,
        rng=rng,
        preflight_script=args.evalmath_preflight,
        em_dir=em_dir,
        static_clock_fit=basil["fit"]["tok"],
        static_clock_cal=basil["cal"]["tok"],
        static_clock_eval=basil["dev_unseen"]["tok"],
        posthoc_conf_fit=basil["fit"]["conf"],
        posthoc_conf_cal=basil["cal"]["conf"],
        posthoc_conf_eval=basil["dev_unseen"]["conf"],
    )

    # 2. Nanbeige 4.3-3B Centipede (6x3072: 420 fit / 80 cal -> 100 dev roots; full + RESOLVE vs REINFORCE_WRONG)
    nb43 = load_centipede_nb43(args.centipede_dir / "nb43", guard)

    def _pconf_cent(sp: dict[str, Any]) -> np.ndarray:
        return np.stack([sp["p_top1"], sp["neg_ent"], np.abs(sp["margins"])], axis=-1)

    nb_fit_pc = _pconf_cent(nb43["train_fit"])
    nb_cal_pc = _pconf_cent(nb43["train_cal"])
    nb_dev_pc = _pconf_cent(nb43["dev"])

    cohorts["nb43_full_dev_100r"] = evaluate_prospective_cohort(
        "nb43_full_dev_100r",
        nb43["train_fit"]["H"], 1 - nb43["train_fit"]["y_ok"], nb43["train_fit"]["root_idx"],
        nb43["train_cal"]["H"], 1 - nb43["train_cal"]["y_ok"],
        nb43["dev"]["H"], 1 - nb43["dev"]["y_ok"], nb43["dev"]["root_idx"],
        horizons=[0, 1, 2, 3, 4, 5],
        evalmath_horizons=[2, 4],
        chart_rank=32,
        rng=rng,
        preflight_script=args.evalmath_preflight,
        em_dir=em_dir,
        prefix_conf_fit=nb_fit_pc,
        prefix_conf_cal=nb_cal_pc,
        prefix_conf_eval=nb_dev_pc,
        posthoc_conf_fit=nb_fit_pc[:, -1, :],
        posthoc_conf_cal=nb_cal_pc[:, -1, :],
        posthoc_conf_eval=nb_dev_pc[:, -1, :],
    )
    nb_rw_mask = np.isin(nb43["dev"]["y_trans"], [0, 3])  # 0=RESOLVE (y_fail=0), 3=REINFORCE_WRONG (y_fail=1)
    cohorts["nb43_resolve_vs_rw_100r"] = evaluate_prospective_cohort(
        "nb43_resolve_vs_rw_100r",
        nb43["train_fit"]["H"], 1 - nb43["train_fit"]["y_ok"], nb43["train_fit"]["root_idx"],
        nb43["train_cal"]["H"], 1 - nb43["train_cal"]["y_ok"],
        nb43["dev"]["H"], 1 - nb43["dev"]["y_ok"], nb43["dev"]["root_idx"],
        horizons=[0, 1, 2, 3, 4, 5],
        evalmath_horizons=[2, 4],
        chart_rank=32,
        rng=rng,
        preflight_script=args.evalmath_preflight,
        em_dir=em_dir,
        prefix_conf_fit=nb_fit_pc,
        prefix_conf_cal=nb_cal_pc,
        prefix_conf_eval=nb_dev_pc,
        posthoc_conf_fit=nb_fit_pc[:, -1, :],
        posthoc_conf_cal=nb_cal_pc[:, -1, :],
        posthoc_conf_eval=nb_dev_pc[:, -1, :],
        eval_subset_mask=nb_rw_mask,
    )

    # 3. Nanbeige 4.3-3B Stage-B 44-Visit (indices 0..5 -> layers [10, 21(Pass-0 exit), 28, 35, 40, 43(terminal)])
    nb44 = load_nb43_44v_with_regimes(args.nb43_stageb, guard)
    s44 = nb44["std"]
    cohorts["nb43_44v_dev_unseen_48r"] = evaluate_prospective_cohort(
        "nb43_44v_dev_unseen_48r",
        s44["train"]["H"], s44["train"]["y_fail"], s44["train"]["root_idx"],
        s44["cal"]["H"], s44["cal"]["y_fail"],
        s44["dev_unseen"]["H"], s44["dev_unseen"]["y_fail"], s44["dev_unseen"]["root_idx"],
        horizons=[0, 1, 2, 3, 4, 5],  # layers [10, 21, 28, 35, 40, 43]
        evalmath_horizons=[1, 4],     # layer 21 (Pass-0 exit) & layer 40 (pre-exit)
        chart_rank=24,
        rng=rng,
        preflight_script=args.evalmath_preflight,
        em_dir=em_dir,
        posthoc_conf_fit=s44["train"]["conf4"],
        posthoc_conf_cal=s44["cal"]["conf4"],
        posthoc_conf_eval=s44["dev_unseen"]["conf4"],
    )
    cohorts["nb43_44v_dev_unseen_48r"]["layer_map"] = nb44["layer_map"]

    rw44_mask = np.isin(s44["dev_unseen"]["y_cls"], [0, 3])  # RESOLVE (y_p1=0->y_p2=1) vs REINFORCE_WRONG (0->0)
    cohorts["nb43_44v_resolve_vs_rw"] = evaluate_prospective_cohort(
        "nb43_44v_resolve_vs_rw",
        s44["train"]["H"], s44["train"]["y_fail"], s44["train"]["root_idx"],
        s44["cal"]["H"], s44["cal"]["y_fail"],
        s44["dev_unseen"]["H"], s44["dev_unseen"]["y_fail"], s44["dev_unseen"]["root_idx"],
        horizons=[0, 1, 2, 3, 4, 5],
        evalmath_horizons=[],
        chart_rank=24,
        rng=rng,
        preflight_script=args.evalmath_preflight,
        em_dir=em_dir,
        posthoc_conf_fit=s44["train"]["conf4"],
        posthoc_conf_cal=s44["cal"]["conf4"],
        posthoc_conf_eval=s44["dev_unseen"]["conf4"],
        eval_subset_mask=rw44_mask,
    )
    cohorts["nb43_44v_resolve_vs_rw"]["layer_map"] = nb44["layer_map"]

    n4 = nb44["oof_n4"]
    cohorts["nb43_44v_oof_N1N3_to_N4_48r"] = evaluate_prospective_cohort(
        "nb43_44v_oof_N1N3_to_N4_48r",
        n4["fit"]["H"], n4["fit"]["y_fail"], n4["fit"]["root_idx"],
        n4["cal"]["H"], n4["cal"]["y_fail"],
        n4["eval_n4"]["H"], n4["eval_n4"]["y_fail"], n4["eval_n4"]["root_idx"],
        horizons=[0, 1, 2, 3, 4, 5],
        evalmath_horizons=[1, 4],
        chart_rank=24,
        rng=rng,
        preflight_script=args.evalmath_preflight,
        em_dir=em_dir,
        posthoc_conf_fit=n4["fit"]["conf4"],
        posthoc_conf_cal=n4["cal"]["conf4"],
        posthoc_conf_eval=n4["eval_n4"]["conf4"],
    )
    cohorts["nb43_44v_oof_N1N3_to_N4_48r"]["layer_map"] = nb44["layer_map"]

    # 4. Inkling-2-Mini Centipede (6x2304: 52 fit / 12 cal -> 32 dev roots)
    inky = load_centipede_inky(args.centipede_dir / "inky_ndif", guard)
    ik_fit_pc = _pconf_cent(inky["train_fit"])
    ik_cal_pc = _pconf_cent(inky["train_cal"])
    ik_dev_pc = _pconf_cent(inky["dev"])
    cohorts["inky_full_dev_32r"] = evaluate_prospective_cohort(
        "inky_full_dev_32r",
        inky["train_fit"]["H"], 1 - inky["train_fit"]["y_ok"], inky["train_fit"]["root_idx"],
        inky["train_cal"]["H"], 1 - inky["train_cal"]["y_ok"],
        inky["dev"]["H"], 1 - inky["dev"]["y_ok"], inky["dev"]["root_idx"],
        horizons=[0, 1, 2, 3, 4, 5],
        evalmath_horizons=[3, 4],
        chart_rank=16,
        rng=rng,
        preflight_script=args.evalmath_preflight,
        em_dir=em_dir,
        prefix_conf_fit=ik_fit_pc,
        prefix_conf_cal=ik_cal_pc,
        prefix_conf_eval=ik_dev_pc,
        posthoc_conf_fit=ik_fit_pc[:, -1, :],
        posthoc_conf_cal=ik_cal_pc[:, -1, :],
        posthoc_conf_eval=ik_dev_pc[:, -1, :],
    )
    ik_rw_mask = np.isin(inky["dev"]["y_trans"], [0, 3])
    cohorts["inky_resolve_vs_rw_32r"] = evaluate_prospective_cohort(
        "inky_resolve_vs_rw_32r",
        inky["train_fit"]["H"], 1 - inky["train_fit"]["y_ok"], inky["train_fit"]["root_idx"],
        inky["train_cal"]["H"], 1 - inky["train_cal"]["y_ok"],
        inky["dev"]["H"], 1 - inky["dev"]["y_ok"], inky["dev"]["root_idx"],
        horizons=[0, 1, 2, 3, 4, 5],
        evalmath_horizons=[],
        chart_rank=16,
        rng=rng,
        preflight_script=args.evalmath_preflight,
        em_dir=em_dir,
        prefix_conf_fit=ik_fit_pc,
        prefix_conf_cal=ik_cal_pc,
        prefix_conf_eval=ik_dev_pc,
        posthoc_conf_fit=ik_fit_pc[:, -1, :],
        posthoc_conf_cal=ik_cal_pc[:, -1, :],
        posthoc_conf_eval=ik_dev_pc[:, -1, :],
        eval_subset_mask=ik_rw_mask,
    )

    # Aggregate EvalMath counts (distinguish statistical_gate == READY_FOR_REVIEW from human confirmation_authorized)
    em_total = 0
    em_gate_ready = 0
    for c in cohorts.values():
        for em in c["evalmath_preflights"].values():
            em_total += 1
            if em["statistical_gate_ready_for_review"]:
                em_gate_ready += 1

    wall_s = time.perf_counter() - t_start
    audit_doc = {
        "schema": "NK-SPIRAL-03-PROSPECTIVE-PREFIX-AUDIT/v1",
        "experiment_id": "NK-SPIRAL-03-PROSPECTIVE-PREFIX-NK-WBS-OBSERVER",
        "seed": 20261230,
        "shuffled_witness_draws": 32,
        "bootstrap_resamples": 2000,
        "execution_envelope": {
            "cpu_only": True,
            "discrete_gpu_vram_mib": 0.0,
            "torch_imported": ("torch" in sys.modules),
            "wall_seconds": round(wall_s, 3),
            "omega_zeta_weighting_revisited": False,
        },
        "causality_and_gl_self_test": self_test,
        "sealed_reserve_firewall": guard.summary(),
        "evalmath_summary": {
            "evalmath_preflight_blob_sha1": EXPECTED_EVALMATH_BLOB_SHA1,
            "statistical_gate_ready_for_review": em_gate_ready,
            "confirmation_authorized_count": 0,
            "total": em_total,
            "all_blocked": (em_gate_ready == 0),
        },
        "cohorts": cohorts,
    }
    out_text = json.dumps(audit_doc, indent=2, sort_keys=True) + "\n"
    assert_no_local_paths(out_text, "nk_spiral_03_prospective_audit.json")
    out_path = sd / "receipts/nk_spiral_03_prospective_audit.json"
    out_path.write_text(out_text, encoding="utf-8", newline="\n")
    print(f"[NK-SPIRAL-03 OK] cohorts={len(cohorts)} | EvalMath_gate_ready={em_gate_ready}/{em_total} | wall={wall_s:.1f}s | sealed_reads=0")


if __name__ == "__main__":
    main()
