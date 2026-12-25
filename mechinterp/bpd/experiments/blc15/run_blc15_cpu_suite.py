#!/usr/bin/env python3
"""BLC-15 Main CPU Suite: Discovery Fitting, Out-of-Sample Competence-Deficit Prediction,
Held-Out Task-Family Generalization, and Frozen EvalMath Gate.

Runs 384 strictly independent CPU roots (6 families x 64 roots >= 59 for calibrated 95/95 EvalMath):
  Discovery (fit gold-free invocation predictor strictly here, then freeze):
    1. `sudoku9_disc` (`N = 64` roots, 4 frozen maturity tiers)
    2. `logic_csp_disc` (`N = 64` roots, 4 frozen maturity tiers)
  Unseen Same-Family Evaluation (strictly out-of-sample, globally hash-disjoint from discovery):
    3. `sudoku9_unseen` (`N = 64` roots)
    4. `logic_csp_unseen` (`N = 64` roots)
  Held-Out Task Families (completely unseen structures never used to fit predictor):
    5. `heldout_latin6_csp` (`N = 64` roots, 6x6 2x3-block Latin Square CSP)
    6. `heldout_graph_3color` (`N = 64` roots, 10-node anchored Graph 3-Coloring CSP)

Saves frozen predictor parameters to `receipts/cpu_suite/frozen_invocation_predictor.json`
for zero-shot transfer to the real pretrained frozen 7M Attention-TRMs (`run_blc15_trm_heldout.py`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

torch.set_num_threads(1)

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc15 import cpu_suites as CS  # noqa: E402
from mechinterp.bpd.experiments.blc15.eval_stats import (  # noqa: E402
    holm_bonferroni,
    run_evalmath_preflight,
    summarize_paired_contrast,
)


FEAT_NAMES = ("v_c", "mu_viol", "delta_nll_theory", "u_c", "h_in", "margin_in")
TAU_FWD = 0.01   # Preregistered (THEORY_NOTE.md §3): invoke joint only if pred d_fwd > 1.0 pp
TAU_BWD = 0.005  # Preregistered: AND pred d_bwd > 0.5 pp
TAU_BANK_BWD = -0.02  # Preregistered: bank backward_only if pred d_bwd < -2.0 pp


def extract_gold_free_vector(root_rec: dict[str, Any]) -> np.ndarray:
    """Strictly gold-free observable feature vector z(r) in R^6."""
    g = root_rec["gold_free_observables"]
    return np.array([float(g[k]) for k in FEAT_NAMES], dtype=np.float64)


def fit_ridge_predictor(X: np.ndarray, y: np.ndarray, l2_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 50.0)) -> dict[str, Any]:
    """Fit standardized L2 ridge regressor via 4-fold CV strictly on discovery roots."""
    n, d = X.shape
    best_lam, best_mse = l2_grid[0], float("inf")
    for lam in l2_grid:
        errs = []
        for fold in range(4):
            val_m = (np.arange(n) % 4) == fold
            tr_m = ~val_m
            mu = X[tr_m].mean(axis=0)
            sd = np.maximum(X[tr_m].std(axis=0), 1e-6)
            xtr = (X[tr_m] - mu) / sd
            xva = (X[val_m] - mu) / sd
            x_aug = np.hstack([xtr, np.ones((xtr.shape[0], 1))])
            reg = np.eye(d + 1) * lam
            reg[d, d] = 1e-8
            w = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y[tr_m])
            pred = xva @ w[:-1] + w[-1]
            errs.append(float(np.mean((pred - y[val_m]) ** 2)))
        mse = float(np.mean(errs))
        if mse < best_mse:
            best_mse = mse
            best_lam = lam

    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-6)
    xs = (X - mu) / sd
    x_aug = np.hstack([xs, np.ones((n, 1))])
    reg = np.eye(d + 1) * best_lam
    reg[d, d] = 1e-8
    w = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)
    return {
        "feature_names": list(FEAT_NAMES),
        "selected_l2": float(best_lam),
        "cv_mse": float(best_mse),
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "weights": w[:-1].tolist(),
        "intercept": float(w[-1]),
    }


def predict_ridge(model: dict[str, Any], z: np.ndarray) -> float:
    mu = np.asarray(model["mean"], dtype=np.float64)
    sd = np.asarray(model["std"], dtype=np.float64)
    w = np.asarray(model["weights"], dtype=np.float64)
    b = float(model["intercept"])
    return float(((z - mu) / sd) @ w + b)


def rank_array(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    ranks = np.empty_like(sa, dtype=np.float64)
    i = 0
    n = len(sa)
    while i < n:
        j = i + 1
        while j < n and sa[j] == sa[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    out = np.empty_like(ranks)
    out[order] = ranks
    return out


def pearson_and_spearman(x: np.ndarray, y: np.ndarray, n_perm: int = 20000, seed: int = 20261229) -> dict[str, float]:
    """Compute Pearson r, Spearman rho, exact permutation p-value, R^2, and MAE."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def _corr(u: np.ndarray, v: np.ndarray) -> float:
        uc, vc = u - u.mean(), v - v.mean()
        den = float(np.sqrt(np.sum(uc * uc) * np.sum(vc * vc)))
        return float(np.sum(uc * vc) / den) if den > 1e-15 else 0.0

    r = _corr(x, y)
    rx, ry = rank_array(x), rank_array(y)
    rho = _corr(rx, ry)

    # Permutation p-value for Spearman rho (two-sided)
    rng = np.random.default_rng(seed)
    rc = rx - rx.mean()
    yc = ry - ry.mean()
    den = float(np.sqrt(np.sum(rc * rc) * np.sum(yc * yc)))
    if den > 1e-15:
        ge = 0
        # Vectorized chunked permutation test
        for _ in range(20):
            idx = np.argsort(rng.random((n_perm // 20, len(y))), axis=1)
            perm_rho = (yc[idx] @ rc) / den
            ge += int(np.sum(np.abs(perm_rho) >= abs(rho) - 1e-12))
        p_rho = float((ge + 1) / (n_perm + 1))
    else:
        p_rho = 1.0

    ss_res = float(np.sum((y - x) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 0.0
    mae = float(np.mean(np.abs(y - x)))
    return {
        "pearson_r": r,
        "spearman_rho": rho,
        "spearman_perm_p": p_rho,
        "oos_r2": r2,
        "mae": mae,
    }


def apply_frozen_conditional_policy(
    predictor: dict[str, Any],
    root_rec: dict[str, Any],
) -> dict[str, Any]:
    """Apply frozen gold-free BLC-15 invocation criterion to a single unseen root."""
    z = extract_gold_free_vector(root_rec)
    p_same = predict_ridge(predictor["g_same"], z)
    p_fwd = predict_ridge(predictor["g_fwd"], z)
    p_bwd = predict_ridge(predictor["g_bwd"], z)

    # Pure neural-vs-BLC routing (without exact solver shortcut)
    if p_fwd > TAU_FWD and p_bwd > TAU_BWD:
        choice = "joint"
    elif p_bwd < TAU_BANK_BWD and p_fwd > TAU_FWD:
        # Deficit is large, yet model is too weak to beat backward_only -> bank backward_only!
        choice = "backward_only"
    else:
        choice = "forward_only"

    arms = root_rec["arms"]
    # Also evaluate exact-verifier-aware routing (if exact_sym_matched certifies 100% solution, bank it!)
    # Note: exact_sym_matched is gold-free certified when solved_exact == True; at root level we track
    # neural-routing accuracy directly (no oracle peeking!)
    return {
        "pred_delta_same": p_same,
        "pred_delta_joint_minus_fwd": p_fwd,
        "pred_delta_joint_minus_bwd": p_bwd,
        "routed_arm": choice,
        "routed_acc": float(arms[choice]),
    }


def summarize_family_oos(
    family_name: str,
    roots: list[dict[str, Any]],
    predictor: dict[str, Any],
    evalmath_dir: Path,
    *,
    seed: int,
) -> dict[str, Any]:
    """Summarize 5-arm performance, tier stratification, OOS prediction, routing, and EvalMath gate."""
    n = len(roots)
    unit_ids = [r["root_id"] for r in roots]

    fwd = [r["arms"]["forward_only"] for r in roots]
    fsame = [r["arms"]["forward_same"] for r in roots]
    bwd = [r["arms"]["backward_only"] for r in roots]
    jnt = [r["arms"]["joint"] for r in roots]
    sh1 = [r["arms"]["shuffled_1"] for r in roots]
    sh2 = [r["arms"]["shuffled_2"] for r in roots]
    shm = [r["arms"]["shuffled_mean"] for r in roots]
    ex_m = [r["arms"]["exact_sym_matched"] for r in roots]
    ex_u = [r["arms"]["exact_sym_unbounded"] for r in roots]

    vc_arr = np.array([r["gold_free_observables"]["v_c"] for r in roots], dtype=np.float64)
    mu_arr = np.array([r["gold_free_observables"]["mu_viol"] for r in roots], dtype=np.float64)
    uc_arr = np.array([r["gold_free_observables"]["u_c"] for r in roots], dtype=np.float64)
    fc_arr = np.array([r["diagnostics"]["false_consistency_gap"] for r in roots], dtype=np.float64)
    d_same_arr = np.array([r["diagnostics"]["delta_same"] for r in roots], dtype=np.float64)
    d_fwd_arr = np.array([r["diagnostics"]["delta_joint_minus_fwd"] for r in roots], dtype=np.float64)
    d_bwd_arr = np.array([r["diagnostics"]["delta_joint_minus_bwd"] for r in roots], dtype=np.float64)
    nll_err_max = float(max(r["diagnostics"]["delta_nll_abs_err"] for r in roots))
    zero_harm_all = bool(all(r["diagnostics"]["zero_harm_monotonicity_verified"] for r in roots))

    # Apply frozen gold-free predictor to every unseen root
    routes = [apply_frozen_conditional_policy(predictor, r) for r in roots]
    pred_same = np.array([rt["pred_delta_same"] for rt in routes], dtype=np.float64)
    pred_fwd = np.array([rt["pred_delta_joint_minus_fwd"] for rt in routes], dtype=np.float64)
    pred_bwd = np.array([rt["pred_delta_joint_minus_bwd"] for rt in routes], dtype=np.float64)
    routed_acc = [rt["routed_acc"] for rt in routes]
    route_counts = {
        k: int(sum(1 for rt in routes if rt["routed_arm"] == k))
        for k in ("joint", "forward_only", "backward_only")
    }

    # Out-of-sample predictive validity (unseen roots)
    oos_pred = {
        "vc_vs_delta_same": pearson_and_spearman(vc_arr, d_same_arr, seed=seed + 1),
        "vc_times_uc_vs_delta_same": pearson_and_spearman(vc_arr * uc_arr, d_same_arr, seed=seed + 2),
        "vc_vs_delta_joint_minus_fwd": pearson_and_spearman(vc_arr, d_fwd_arr, seed=seed + 3),
        "mu_viol_vs_delta_joint_minus_fwd": pearson_and_spearman(mu_arr, d_fwd_arr, seed=seed + 4),
        "frozen_g_same_vs_actual": pearson_and_spearman(pred_same, d_same_arr, seed=seed + 5),
        "frozen_g_fwd_vs_actual": pearson_and_spearman(pred_fwd, d_fwd_arr, seed=seed + 6),
        "frozen_g_bwd_vs_actual": pearson_and_spearman(pred_bwd, d_bwd_arr, seed=seed + 7),
        "theorem1_delta_nll_max_abs_err": nll_err_max,
        "theorem1_zero_harm_all_roots": zero_harm_all,
    }

    # Stratification by maturity tier (0..3)
    by_tier: dict[str, Any] = {}
    for t in (0, 1, 2, 3):
        idxs = [i for i, r in enumerate(roots) if r["tier"] == t]
        by_tier[f"tier_{t}"] = {
            "n_roots": len(idxs),
            "v_c_mean": float(np.mean([vc_arr[i] for i in idxs])),
            "mu_viol_mean": float(np.mean([mu_arr[i] for i in idxs])),
            "false_consistency_gap_mean": float(np.mean([fc_arr[i] for i in idxs])),
            "forward_same": float(np.mean([fsame[i] for i in idxs])),
            "forward_only": float(np.mean([fwd[i] for i in idxs])),
            "backward_only": float(np.mean([bwd[i] for i in idxs])),
            "joint": float(np.mean([jnt[i] for i in idxs])),
            "shuffled_mean": float(np.mean([shm[i] for i in idxs])),
            "exact_sym_matched": float(np.mean([ex_m[i] for i in idxs])),
            "exact_sym_unbounded": float(np.mean([ex_u[i] for i in idxs])),
            "conditional_blc_policy": float(np.mean([routed_acc[i] for i in idxs])),
            "mean_joint_minus_fwd": float(np.mean([d_fwd_arr[i] for i in idxs])),
            "mean_joint_minus_bwd": float(np.mean([d_bwd_arr[i] for i in idxs])),
            "route_counts": {
                k: int(sum(1 for i in idxs if routes[i]["routed_arm"] == k))
                for k in ("joint", "forward_only", "backward_only")
            },
        }

    # Unseen-root gold-free stratification: top-half vs bottom-half predicted deficit (median V_C)
    med_vc = float(np.median(vc_arr))
    hi_idx = [i for i in range(n) if vc_arr[i] > med_vc]
    lo_idx = [i for i in range(n) if vc_arr[i] <= med_vc]
    # Ensure non-empty split even if median ties
    if not hi_idx:
        order = np.argsort(vc_arr)
        lo_idx = order[: n // 2].tolist()
        hi_idx = order[n // 2 :].tolist()
    gold_free_deficit_split = {
        "median_vc_threshold": med_vc,
        "high_deficit_n": len(hi_idx),
        "low_deficit_n": len(lo_idx),
        "high_deficit_mean_vc": float(np.mean([vc_arr[i] for i in hi_idx])),
        "low_deficit_mean_vc": float(np.mean([vc_arr[i] for i in lo_idx])),
        "high_deficit_mean_joint_minus_fwd": float(np.mean([d_fwd_arr[i] for i in hi_idx])),
        "low_deficit_mean_joint_minus_fwd": float(np.mean([d_fwd_arr[i] for i in lo_idx])),
        "high_deficit_mean_delta_same": float(np.mean([d_same_arr[i] for i in hi_idx])),
        "low_deficit_mean_delta_same": float(np.mean([d_same_arr[i] for i in lo_idx])),
        "low_deficit_policy_minus_fwd": float(np.mean([routed_acc[i] - fwd[i] for i in lo_idx])),
        "low_deficit_policy_minus_always_joint": float(np.mean([routed_acc[i] - jnt[i] for i in lo_idx])),
    }

    # Overall paired contrasts & Holm p-values
    c_jf = summarize_paired_contrast("always_joint_minus_always_fwd", jnt, fwd, seed=seed + 10)
    c_pf = summarize_paired_contrast("conditional_policy_minus_always_fwd", routed_acc, fwd, seed=seed + 11)
    c_pj = summarize_paired_contrast("conditional_policy_minus_always_joint", routed_acc, jnt, seed=seed + 12)
    c_pb = summarize_paired_contrast("conditional_policy_minus_always_bwd", routed_acc, bwd, seed=seed + 13)
    c_pe = summarize_paired_contrast("conditional_policy_minus_exact_matched", routed_acc, ex_m, seed=seed + 14)
    hps = holm_bonferroni([c_jf["two_sided_sign_p"], c_pf["two_sided_sign_p"], c_pj["two_sided_sign_p"], c_pb["two_sided_sign_p"]])
    c_jf["holm_p"], c_pf["holm_p"], c_pj["holm_p"], c_pb["holm_p"] = hps

    # Frozen EvalMath Gate (N = 64 >= 59, calibrated sham-to-sham variation sh1 - sh2)
    shams_cal = [[a - b] for a, b in zip(sh1, sh2)]
    indep_unit = f"independent frozen model + disjoint puzzle/graph root ({family_name})"

    em_always_joint_vs_fwd = run_evalmath_preflight(
        experiment_id=f"BLC15-{family_name}-always-joint-vs-fwd",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(jnt, fwd)],
        sham_pairs=shams_cal,
        scientific_min_effect="0.03",
        target_effect="0.06",
        confirm_units_planned=n,
        out_dir=evalmath_dir,
        slug=f"{family_name}_always_joint_vs_fwd",
    )
    em_policy_vs_fwd = run_evalmath_preflight(
        experiment_id=f"BLC15-{family_name}-cond-policy-vs-fwd",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(routed_acc, fwd)],
        sham_pairs=shams_cal,
        scientific_min_effect="0.03",
        target_effect="0.06",
        confirm_units_planned=n,
        out_dir=evalmath_dir,
        slug=f"{family_name}_cond_policy_vs_fwd",
    )
    em_policy_vs_joint = run_evalmath_preflight(
        experiment_id=f"BLC15-{family_name}-cond-policy-vs-joint",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(routed_acc, jnt)],
        sham_pairs=shams_cal,
        scientific_min_effect="0.01",
        target_effect="0.03",
        confirm_units_planned=n,
        out_dir=evalmath_dir,
        slug=f"{family_name}_cond_policy_vs_joint",
    )

    # Average wall-clock timings per instance
    timing_keys = list(roots[0]["timing_ms_per_instance"].keys())
    mean_timing = {
        k: round(float(np.mean([r["timing_ms_per_instance"][k] for r in roots])), 4) for k in timing_keys
    }

    return {
        "family": family_name,
        "n_roots": n,
        "overall_arm_means": {
            "forward_same": float(np.mean(fsame)),
            "forward_only": float(np.mean(fwd)),
            "backward_only": float(np.mean(bwd)),
            "joint": float(np.mean(jnt)),
            "shuffled_mean": float(np.mean(shm)),
            "exact_sym_matched": float(np.mean(ex_m)),
            "exact_sym_unbounded": float(np.mean(ex_u)),
            "conditional_blc_policy": float(np.mean(routed_acc)),
        },
        "mean_timing_ms_per_instance": mean_timing,
        "route_counts": route_counts,
        "oos_competence_deficit_prediction": oos_pred,
        "gold_free_deficit_split": gold_free_deficit_split,
        "by_maturity_tier": by_tier,
        "contrasts": {
            "always_joint_minus_always_fwd": c_jf,
            "conditional_policy_minus_always_fwd": c_pf,
            "conditional_policy_minus_always_joint": c_pj,
            "conditional_policy_minus_always_bwd": c_pb,
            "conditional_policy_minus_exact_matched": c_pe,
        },
        "evalmath": {
            "always_joint_vs_fwd": em_always_joint_vs_fwd,
            "conditional_policy_vs_fwd": em_policy_vs_fwd,
            "conditional_policy_vs_joint": em_policy_vs_joint,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="BLC-15 CPU Discovery, Unseen-Root, and Held-Out Family Suite")
    ap.add_argument("--n-roots", type=int, default=64)
    args = ap.parse_args()
    n_roots = args.n_roots
    assert n_roots % 4 == 0

    t0 = time.perf_counter()
    out_dir = THIS_DIR / "receipts" / "cpu_suite"
    evalmath_dir = out_dir / "evalmath"
    out_dir.mkdir(parents=True, exist_ok=True)
    evalmath_dir.mkdir(parents=True, exist_ok=True)

    # Strictly global hash sets shared between discovery & unseen same-family splits
    seen_sudoku: set[str] = set()
    seen_logic: set[str] = set()
    seen_latin6: set[str] = set()
    seen_graph3c: set[str] = set()

    def _run_family(label: str, fn, seen: set[str], seed_base: int) -> list[dict[str, Any]]:
        tf = time.perf_counter()
        rows = []
        for r in range(n_roots):
            tier = r % 4
            rows.append(fn(r, tier, seen, seed_base=seed_base))
        dt = time.perf_counter() - tf
        print(f"  Completed `{label}` ({n_roots} independent roots) in {dt:.1f}s", flush=True)
        return rows

    print(f"[BLC-15 CPU Suite] Running 6 families x {n_roots} independent roots ({6 * n_roots} total)...", flush=True)
    disc_sudoku = _run_family("sudoku9_disc", CS.run_sudoku9_root, seen_sudoku, seed_base=10000)
    disc_logic = _run_family("logic_csp_disc", CS.run_logic_csp_root, seen_logic, seed_base=20000)

    # Fit and FREEZE the gold-free invocation predictor STRICTLY on the 128 discovery roots
    disc_all = disc_sudoku + disc_logic
    X_disc = np.vstack([extract_gold_free_vector(r) for r in disc_all])
    y_same = np.array([r["diagnostics"]["delta_same"] for r in disc_all], dtype=np.float64)
    y_fwd = np.array([r["diagnostics"]["delta_joint_minus_fwd"] for r in disc_all], dtype=np.float64)
    y_bwd = np.array([r["diagnostics"]["delta_joint_minus_bwd"] for r in disc_all], dtype=np.float64)

    frozen_predictor = {
        "schema": "blc15.frozen_invocation_predictor.v1",
        "fit_families": ["sudoku9_disc", "logic_csp_disc"],
        "n_fit_roots": len(disc_all),
        "gold_free_feature_names": list(FEAT_NAMES),
        "preregistered_thresholds": {
            "tau_fwd": TAU_FWD,
            "tau_bwd": TAU_BWD,
            "tau_bank_bwd": TAU_BANK_BWD,
        },
        "g_same": fit_ridge_predictor(X_disc, y_same),
        "g_fwd": fit_ridge_predictor(X_disc, y_fwd),
        "g_bwd": fit_ridge_predictor(X_disc, y_bwd),
    }
    (out_dir / "frozen_invocation_predictor.json").write_text(
        json.dumps(frozen_predictor, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print("  Fitted & FROZE gold-free invocation predictor on 128 discovery roots.", flush=True)

    # Evaluate STRICTLY OUT-OF-SAMPLE on unseen same-family roots + held-out task families
    unseen_sudoku = _run_family("sudoku9_unseen", CS.run_sudoku9_root, seen_sudoku, seed_base=15000)
    unseen_logic = _run_family("logic_csp_unseen", CS.run_logic_csp_root, seen_logic, seed_base=25000)
    heldout_latin6 = _run_family("heldout_latin6_csp", CS.run_latin6_root, seen_latin6, seed_base=30000)
    heldout_graph3c = _run_family("heldout_graph_3color", CS.run_graph_3color_root, seen_graph3c, seed_base=40000)

    all_splits = {
        "sudoku9_disc": disc_sudoku,
        "logic_csp_disc": disc_logic,
        "sudoku9_unseen": unseen_sudoku,
        "logic_csp_unseen": unseen_logic,
        "heldout_latin6_csp": heldout_latin6,
        "heldout_graph_3color": heldout_graph3c,
    }

    summaries: dict[str, Any] = {}
    for idx, (fname, rows) in enumerate(all_splits.items()):
        summaries[fname] = summarize_family_oos(fname, rows, frozen_predictor, evalmath_dir, seed=20261229 + idx * 100)

    # Holm-Bonferroni correction across the 4 strictly out-of-sample / held-out Spearman rho tests
    oos_names = ("sudoku9_unseen", "logic_csp_unseen", "heldout_latin6_csp", "heldout_graph_3color")
    raw_p_vc_same = [summaries[k]["oos_competence_deficit_prediction"]["vc_vs_delta_same"]["spearman_perm_p"] for k in oos_names]
    raw_p_vc_fwd = [summaries[k]["oos_competence_deficit_prediction"]["vc_vs_delta_joint_minus_fwd"]["spearman_perm_p"] for k in oos_names]
    raw_p_gf_fwd = [summaries[k]["oos_competence_deficit_prediction"]["frozen_g_fwd_vs_actual"]["spearman_perm_p"] for k in oos_names]
    h_vc_same = holm_bonferroni(raw_p_vc_same)
    h_vc_fwd = holm_bonferroni(raw_p_vc_fwd)
    h_gf_fwd = holm_bonferroni(raw_p_gf_fwd)
    for k, p1, p2, p3 in zip(oos_names, h_vc_same, h_vc_fwd, h_gf_fwd):
        op = summaries[k]["oos_competence_deficit_prediction"]
        op["vc_vs_delta_same"]["holm_p"] = p1
        op["vc_vs_delta_joint_minus_fwd"]["holm_p"] = p2
        op["frozen_g_fwd_vs_actual"]["holm_p"] = p3

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "schema": "blc15.cpu_suite_summary.v1",
        "elapsed_seconds": elapsed,
        "n_roots_per_family": n_roots,
        "total_independent_roots": 6 * n_roots,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "gpu_vram_mib": 0,
        },
        "disjoint_instance_counts": {
            "sudoku9_disc_plus_unseen_unique_puzzles": len(seen_sudoku),
            "logic_csp_disc_plus_unseen_unique_instances": len(seen_logic),
            "heldout_latin6_unique_puzzles": len(seen_latin6),
            "heldout_graph3c_unique_graphs": len(seen_graph3c),
        },
        "frozen_predictor_summary": {
            "fit_families": frozen_predictor["fit_families"],
            "n_fit_roots": frozen_predictor["n_fit_roots"],
            "g_fwd_cv_mse": frozen_predictor["g_fwd"]["cv_mse"],
            "g_same_cv_mse": frozen_predictor["g_same"]["cv_mse"],
            "g_bwd_cv_mse": frozen_predictor["g_bwd"]["cv_mse"],
        },
        "families": summaries,
    }
    (out_dir / "cpu_suite_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / "cpu_suite_per_root.json").write_text(
        json.dumps(
            {"schema": "blc15.cpu_suite_per_root.v1", "families": all_splits},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"[BLC-15 CPU Suite] Done in {elapsed:.1f}s -> {out_dir / 'cpu_suite_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
