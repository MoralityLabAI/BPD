#!/usr/bin/env python3
"""BD-EXIT-01: Leakage-Free Train-Only Adaptive Exit Policies, Equal-Compute Comparisons & False-Convergence Audit.

Design invariants:
  - Feature scalers, logistic regression weights, and stationary-geometry quantiles are fit STRICTLY on `train`.
  - Budget-matching thresholds are calibrated strictly on `train` or `cal` (NEVER peeking at `test`).
  - Anti-triviality gate explicitly rejects policies exiting >= 98% at `t_min` or >= 98% at `t_max`.
  - Computes exact MAC-adjusted probe overheads (`cand_lens`, `vocab_lens`, `sparse_jvp`, and naive `full_seq_jvp`).
  - Reports paired root-cluster bootstrap 95% CIs (2,000 reps), exact McNemar p-values, worst-family regression,
    AURC risk-coverage curves, and explicit Astra 04-07 false-convergence diagnostics.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binomtest

EXIT_VISITS: tuple[int, ...] = (7, 11, 15, 19, 23, 27, 31, 35)
TOTAL_VISITS_BY_K: tuple[int, ...] = tuple(16 + 4 * k for k in range(8))  # 16,20,24,28,32,36,40,44
MAX_VISITS: int = 44
NUM_EXITS: int = 8

SIGNAL_GROUPS: dict[str, tuple[str, ...]] = {
    "margin": (
        "lens_cand_margin",
        "lens_cand_prob_max",
        "lens_cand_entropy",
        "lens_vocab_margin",
        "lens_pred_stable_1",
        "lens_pred_run_len",
        "lens_margin_delta",
    ),
    "displacement": (
        "disp_rel",
        "disp_cos_step",
        "disp_ratio",
        "disp_dir_cos",
        "same_phys_cos",
        "has_prev_phys",
    ),
    "jvp": (
        "jvp_avail",
        "jvp_transport_resid",
        "jvp_gain",
        "jvp_log_gain",
        "jvp_cos",
        "jvp_unit_resid",
        "jvp_readout_gain",
        "jvp_readout_resid",
    ),
    "energy": (
        "energy_state",
        "energy_kinetic",
        "energy_path_cum",
        "energy_efficiency",
        "energy_norm_ratio",
        "energy_flux_curl",
    ),
}

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "margin_only": SIGNAL_GROUPS["margin"],
    "displacement_only": SIGNAL_GROUPS["displacement"],
    "jvp_only": SIGNAL_GROUPS["jvp"],
    "energy_only": SIGNAL_GROUPS["energy"],
    "geom_no_margin": SIGNAL_GROUPS["displacement"] + SIGNAL_GROUPS["jvp"] + SIGNAL_GROUPS["energy"],
    "full_no_jvp": SIGNAL_GROUPS["margin"] + SIGNAL_GROUPS["displacement"] + SIGNAL_GROUPS["energy"] + ("exit_depth_frac",),
    "full_no_disp": SIGNAL_GROUPS["margin"] + SIGNAL_GROUPS["jvp"] + SIGNAL_GROUPS["energy"] + ("exit_depth_frac",),
    "full_no_energy": SIGNAL_GROUPS["margin"] + SIGNAL_GROUPS["displacement"] + SIGNAL_GROUPS["jvp"] + ("exit_depth_frac",),
    "full_no_depth": SIGNAL_GROUPS["margin"] + SIGNAL_GROUPS["displacement"] + SIGNAL_GROUPS["jvp"] + SIGNAL_GROUPS["energy"],
    "full_all": SIGNAL_GROUPS["margin"] + SIGNAL_GROUPS["displacement"] + SIGNAL_GROUPS["jvp"] + SIGNAL_GROUPS["energy"] + ("exit_depth_frac",),
}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def auroc_exact(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    auc = (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(auc)


def fit_l2_logistic(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: Sequence[str],
    reg_lambda: float = 1.0,
) -> dict[str, Any]:
    """Deterministic L2-regularized logistic regression with train-only standardization."""
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Xs = np.clip((X - mean) / std, -8.0, 8.0)
    n, d = Xs.shape

    y_mean = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
    if y_mean <= 1e-3 or y_mean >= 1.0 - 1e-3:
        return {
            "feature_names": list(feature_names),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "weights": [0.0] * d,
            "bias": float(math.log(y_mean / (1.0 - y_mean))),
            "reg_lambda": float(reg_lambda),
            "n_train_rows": int(n),
            "train_pos_rate": float(y.mean()),
            "degenerate_target": True,
        }

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        z = Xs @ w + b
        # Numerically stable BCE
        loss_vec = np.logaddexp(0.0, z) - y * z
        reg = 0.5 * reg_lambda * float(np.dot(w, w)) / max(1, n)
        loss = float(loss_vec.mean()) + reg
        p = _sigmoid(z)
        diff = (p - y) / max(1, n)
        gw = Xs.T @ diff + (reg_lambda / max(1, n)) * w
        gb = float(diff.sum())
        return loss, np.concatenate([gw, [gb]])

    theta0 = np.zeros(d + 1, dtype=np.float64)
    theta0[d] = math.log(y_mean / (1.0 - y_mean))
    res = minimize(obj_and_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-11})
    w_hat = res.x[:d]
    b_hat = float(res.x[d])
    return {
        "feature_names": list(feature_names),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": w_hat.tolist(),
        "bias": b_hat,
        "reg_lambda": float(reg_lambda),
        "n_train_rows": int(n),
        "train_pos_rate": float(y.mean()),
        "converged": bool(res.success),
        "degenerate_target": False,
    }


def predict_l2_logistic(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    X_arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mean = np.asarray(model["mean"], dtype=np.float64)
    std = np.asarray(model["std"], dtype=np.float64)
    w = np.asarray(model["weights"], dtype=np.float64)
    b = float(model["bias"])
    Xs = np.clip((X_arr - mean) / std, -8.0, 8.0)
    return _sigmoid(Xs @ w + b)


def build_feature_matrix(
    plays: Sequence[dict[str, Any]],
    feature_names: Sequence[str],
    *,
    exit_indices: Sequence[int] = range(NUM_EXITS - 1),
    target_mode: str = "correct_match",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build flat (n_plays * len(exit_indices), d) matrix for k in 0..6 (strictly causal features!)."""
    rows_x = []
    rows_y = []
    row_roots = []
    for p in plays:
        exits = p["exits"]
        y_full = int(exits[NUM_EXITS - 1]["pred_c8_idx"])
        for k in exit_indices:
            ex = exits[k]
            feats = ex["features"]
            rows_x.append([float(feats.get(fn, 0.0)) for fn in feature_names])
            match_full = int(ex["pred_c8_idx"]) == y_full
            corr = int(ex["pred_c8_correct"]) == 1
            if target_mode == "correct_match":
                y = int(corr and match_full)
            elif target_mode == "match_full":
                y = int(match_full)
            elif target_mode == "correct":
                y = int(corr)
            else:
                raise ValueError(f"Unknown target_mode: {target_mode}")
            rows_y.append(y)
            row_roots.append(p["root_id"])
    return np.asarray(rows_x, dtype=np.float64), np.asarray(rows_y, dtype=np.int64), row_roots


def select_reg_lambda_group_cv(
    train_plays: Sequence[dict[str, Any]],
    feature_names: Sequence[str],
    target_mode: str = "correct_match",
    candidates: Sequence[float] = (0.1, 1.0, 5.0, 20.0),
    n_folds: int = 4,
) -> float:
    """Deterministic root-grouped CV on `train` ONLY (zero cal/test leakage)."""
    roots = sorted({p["root_id"] for p in train_plays})
    root_fold = {r: i % n_folds for i, r in enumerate(roots)}
    best_lam = float(candidates[1])
    best_loss = float("inf")
    for lam in candidates:
        losses = []
        for f in range(n_folds):
            tr = [p for p in train_plays if root_fold[p["root_id"]] != f]
            va = [p for p in train_plays if root_fold[p["root_id"]] == f]
            if not tr or not va:
                continue
            X_tr, y_tr, _ = build_feature_matrix(tr, feature_names, target_mode=target_mode)
            X_va, y_va, _ = build_feature_matrix(va, feature_names, target_mode=target_mode)
            mdl = fit_l2_logistic(X_tr, y_tr, feature_names, reg_lambda=lam)
            p_va = np.clip(predict_l2_logistic(mdl, X_va), 1e-6, 1.0 - 1e-6)
            bce = float(-np.mean(y_va * np.log(p_va) + (1.0 - y_va) * np.log(1.0 - p_va)))
            losses.append(bce)
        mean_bce = float(np.mean(losses)) if losses else float("inf")
        if mean_bce < best_loss:
            best_loss = mean_bce
            best_lam = float(lam)
    return best_lam


def check_nontrivial_policy(exit_ks: Sequence[int]) -> dict[str, Any]:
    arr = np.asarray(exit_ks, dtype=np.int64)
    n = max(1, len(arr))
    frac_min = float(np.mean(arr == 0))
    frac_max = float(np.mean(arr == (NUM_EXITS - 1)))
    mean_v = float(np.mean([TOTAL_VISITS_BY_K[int(k)] for k in arr]))
    saved_frac = (MAX_VISITS - mean_v) / float(MAX_VISITS)
    # Prohibit trivial all-exit (>=98% at t_min) or all-continue (>=98% at t_max)!
    is_nontrivial = (frac_min < 0.98) and (frac_max < 0.98) and (saved_frac >= 0.05)
    return {
        "frac_at_tmin": round(frac_min, 5),
        "frac_at_tmax": round(frac_max, 5),
        "mean_visits": round(mean_v, 4),
        "saved_visits_frac": round(saved_frac, 5),
        "is_nontrivial": bool(is_nontrivial),
        "exit_histogram": {str(TOTAL_VISITS_BY_K[k]): int(np.sum(arr == k)) for k in range(NUM_EXITS)},
    }


def score_play_exit_vector(
    play: dict[str, Any],
    score_fn: Callable[[dict[str, Any], int], float],
) -> list[float]:
    return [float(score_fn(play, k)) for k in range(NUM_EXITS - 1)]


def simulate_threshold_policy(
    plays: Sequence[dict[str, Any]],
    scores_matrix: np.ndarray,
    threshold: float,
    *,
    direction: str = "ge",
    min_exit_k: int = 0,
    probe_cost_per_exit_sparse: float = 0.0,
    probe_cost_per_exit_naive: float = 0.0,
    lens_cost_per_exit_vocab: float = 0.0,
) -> dict[str, Any]:
    """Execute threshold early-exit policy across plays (exits at first k>=min_exit_k passing threshold, else k=7)."""
    exit_ks: list[int] = []
    corrects: list[int] = []
    full_corrects: list[int] = []
    matches_full: list[int] = []
    eff_visits_sparse: list[float] = []
    eff_visits_naive: list[float] = []
    per_play: list[dict[str, Any]] = []

    for i, p in enumerate(plays):
        k_chosen = NUM_EXITS - 1
        for k in range(min_exit_k, NUM_EXITS - 1):
            s = float(scores_matrix[i, k])
            hit = (s >= threshold) if direction == "ge" else (s <= threshold)
            if hit:
                k_chosen = k
                break
        ex = p["exits"][k_chosen]
        ex_full = p["exits"][NUM_EXITS - 1]
        c = int(ex["pred_c8_correct"])
        cf = int(ex_full["pred_c8_correct"])
        mf = int(int(ex["pred_c8_idx"]) == int(ex_full["pred_c8_idx"]))

        # Exact number of stage probes executed before exiting (at k_chosen we probe k_chosen; if k_chosen=7 we still probed 0..6)
        n_checked = min(NUM_EXITS - 1, max(0, k_chosen - min_exit_k + 1))
        n_jvp_checked = max(0, min(k_chosen, NUM_EXITS - 2) - max(1, min_exit_k) + 1) if k_chosen >= 1 else 0
        raw_v = float(TOTAL_VISITS_BY_K[k_chosen])
        ev_sparse = raw_v + n_jvp_checked * probe_cost_per_exit_sparse + n_checked * lens_cost_per_exit_vocab
        ev_naive = raw_v + n_jvp_checked * probe_cost_per_exit_naive + n_checked * lens_cost_per_exit_vocab

        exit_ks.append(k_chosen)
        corrects.append(c)
        full_corrects.append(cf)
        matches_full.append(mf)
        eff_visits_sparse.append(ev_sparse)
        eff_visits_naive.append(ev_naive)
        per_play.append({
            "play_id": p["play_id"],
            "root_id": p["root_id"],
            "task_family": p["task_family"],
            "exit_k": int(k_chosen),
            "visits": int(raw_v),
            "eff_visits_sparse": round(ev_sparse, 5),
            "correct": c,
            "full_correct": cf,
            "match_full": mf,
        })

    nontriv = check_nontrivial_policy(exit_ks)
    mean_eff_sp = float(np.mean(eff_visits_sparse))
    mean_eff_nv = float(np.mean(eff_visits_naive))
    fams = sorted({p["task_family"] for p in plays})
    by_fam = {}
    worst_reg = 0.0
    for fam in fams:
        idx = [i for i, p in enumerate(plays) if p["task_family"] == fam]
        acc_f = float(np.mean([corrects[i] for i in idx]))
        acc_full_f = float(np.mean([full_corrects[i] for i in idx]))
        delta_f = acc_f - acc_full_f
        worst_reg = min(worst_reg, delta_f)
        by_fam[fam] = {
            "n_plays": len(idx),
            "acc": round(acc_f, 5),
            "full_acc": round(acc_full_f, 5),
            "delta_vs_full": round(delta_f, 5),
            "mean_visits": round(float(np.mean([TOTAL_VISITS_BY_K[exit_ks[i]] for i in idx])), 4),
            "match_full_rate": round(float(np.mean([matches_full[i] for i in idx])), 5),
        }

    # Counterfactual root-flip accuracy (both orig_A and flip_B correct)
    by_root: dict[str, dict[str, int]] = {}
    for i, p in enumerate(plays):
        by_root.setdefault(p["root_id"], {})[p["variant"]] = corrects[i]
    cf_roots = [v for v in by_root.values() if "orig_A" in v and "flip_B" in v]
    both_cf_rate = float(np.mean([int(v["orig_A"] == 1 and v["flip_B"] == 1) for v in cf_roots])) if cf_roots else 0.0
    all4_rate = float(np.mean([int(sum(v.values()) == len(v)) for v in by_root.values()])) if by_root else 0.0

    # False-exit failure count: exited before t_max AND wrong (especially where full depth was right!)
    early_wrong = sum(1 for i, k in enumerate(exit_ks) if k < NUM_EXITS - 1 and corrects[i] == 0)
    early_wrong_full_right = sum(
        1 for i, k in enumerate(exit_ks) if k < NUM_EXITS - 1 and corrects[i] == 0 and full_corrects[i] == 1
    )
    early_right_full_wrong = sum(
        1 for i, k in enumerate(exit_ks) if k < NUM_EXITS - 1 and corrects[i] == 1 and full_corrects[i] == 0
    )

    return {
        "threshold": float(threshold),
        "n_plays": len(plays),
        "acc": round(float(np.mean(corrects)), 5),
        "full_acc": round(float(np.mean(full_corrects)), 5),
        "delta_vs_full": round(float(np.mean(corrects) - np.mean(full_corrects)), 5),
        "match_full_rate": round(float(np.mean(matches_full)), 5),
        "both_cf_rate": round(both_cf_rate, 5),
        "all4_root_rate": round(all4_rate, 5),
        "worst_family_regression": round(worst_reg, 5),
        "mean_eff_visits_sparse": round(mean_eff_sp, 4),
        "saved_eff_visits_sparse_frac": round((MAX_VISITS - mean_eff_sp) / float(MAX_VISITS), 5),
        "mean_eff_visits_naive": round(mean_eff_nv, 4),
        "early_wrong_count": int(early_wrong),
        "early_wrong_full_right_count": int(early_wrong_full_right),
        "early_right_full_wrong_count": int(early_right_full_wrong),
        "nontriviality": nontriv,
        "by_family": by_fam,
        "per_play": per_play,
    }


def calibrate_threshold_for_budget(
    cal_plays: Sequence[dict[str, Any]],
    cal_scores: np.ndarray,
    target_mean_visits: float,
    *,
    direction: str = "ge",
    min_exit_k: int = 0,
    probe_cost_per_exit_sparse: float = 0.0,
    lens_cost_per_exit_vocab: float = 0.0,
) -> float:
    """Choose threshold strictly on `cal_plays` whose sparse-effective mean visits comes closest to target."""
    vals = np.unique(np.round(cal_scores[:, min_exit_k:].ravel(), 6))
    if len(vals) > 250:
        qs = np.linspace(0.0, 1.0, 250)
        vals = np.unique(np.quantile(cal_scores[:, min_exit_k:].ravel(), qs))
    # Include both extremes cleanly
    lo, hi = float(np.min(vals)) - 1e-4, float(np.max(vals)) + 1e-4
    grid = np.concatenate([[lo], vals, [hi]])

    best_thr = float(grid[0])
    best_gap = float("inf")
    best_acc = -1.0
    for thr in grid:
        res = simulate_threshold_policy(
            cal_plays,
            cal_scores,
            float(thr),
            direction=direction,
            min_exit_k=min_exit_k,
            probe_cost_per_exit_sparse=probe_cost_per_exit_sparse,
            lens_cost_per_exit_vocab=lens_cost_per_exit_vocab,
        )
        gap = abs(res["mean_eff_visits_sparse"] - target_mean_visits)
        if gap < best_gap - 1e-6 or (abs(gap - best_gap) <= 1e-6 and res["acc"] > best_acc):
            best_gap = gap
            best_thr = float(thr)
            best_acc = res["acc"]
    return best_thr


def compute_aurc_from_curve(curve_points: Sequence[dict[str, Any]]) -> float:
    """Area Under Risk-Coverage curve where coverage = saved_visits/max_possible or (1 - mean_visits/MAX_VISITS)
    and risk = 1 - acc, integrated by trapezoidal rule over normalized visit fraction c in [min_c, 1].
    Wait: standard adaptive-exit convention plots Risk = (1 - acc) vs Compute = mean_eff_visits / 44 (lower = better!).
    We compute BOTH `aurc_vs_compute` (mean risk over compute fraction in [0.40, 1.00]) AND
    `exact_preservation_auc` (mean accuracy over compute fraction in [0.40, 1.00]).
    """
    pts = sorted(curve_points, key=lambda r: r["mean_eff_visits_sparse"])
    xs = np.array([r["mean_eff_visits_sparse"] / float(MAX_VISITS) for r in pts], dtype=np.float64)
    ys_acc = np.array([r["acc"] for r in pts], dtype=np.float64)
    ys_risk = 1.0 - ys_acc
    # Deduplicate identical x by taking best accuracy (lowest risk)
    ux = []
    ur = []
    ua = []
    for x, r, a in zip(xs, ys_risk, ys_acc):
        if ux and abs(x - ux[-1]) < 1e-6:
            ur[-1] = min(ur[-1], r)
            ua[-1] = max(ua[-1], a)
        else:
            ux.append(float(x))
            ur.append(float(r))
            ua.append(float(a))
    if len(ux) < 2:
        return float(ur[0]) if ur else 1.0
    x_grid = np.linspace(max(0.45, ux[0]), min(1.0, ux[-1]), 120)
    if x_grid[-1] <= x_grid[0]:
        return float(ur[0])
    r_interp = np.interp(x_grid, ux, ur)
    return float(np.trapezoid(r_interp, x_grid) / (x_grid[-1] - x_grid[0]))


def paired_root_bootstrap_and_mcnemar(
    per_play_a: Sequence[dict[str, Any]],
    per_play_b: Sequence[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Paired delta (A - B) with root-cluster bootstrap 95% CI and exact two-sided McNemar test."""
    map_a = {r["play_id"]: r for r in per_play_a}
    map_b = {r["play_id"]: r for r in per_play_b}
    pids = sorted(set(map_a) & set(map_b))
    assert len(pids) == len(per_play_a) == len(per_play_b)

    diffs = np.array([int(map_a[p]["correct"]) - int(map_b[p]["correct"]) for p in pids], dtype=np.float64)
    wins = int(np.sum(diffs > 0))
    losses = int(np.sum(diffs < 0))
    ties = int(np.sum(diffs == 0))
    mcnemar_p = float(binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0

    # Root-cluster bootstrap
    by_root: dict[str, list[float]] = {}
    for p, d in zip(pids, diffs):
        by_root.setdefault(map_a[p]["root_id"], []).append(float(d))
    roots = sorted(by_root.keys())
    root_means = np.array([np.mean(by_root[r]) for r in roots], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(roots), size=(n_boot, len(roots)))
    boot_means = root_means[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))

    return {
        "n_plays": len(pids),
        "n_roots": len(roots),
        "delta_acc_a_minus_b": round(float(diffs.mean()), 5),
        "root_boot_95_ci": [round(ci_lo, 5), round(ci_hi, 5)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mcnemar_exact_p": round(mcnemar_p, 6),
    }


def evaluate_fixed_depth_mixture(
    plays: Sequence[dict[str, Any]],
    target_mean_visits: float,
) -> dict[str, Any]:
    """Exact compute-matched mixture of adjacent fixed depths (expected accuracy & risk)."""
    v_arr = np.array(TOTAL_VISITS_BY_K, dtype=np.float64)
    accs = np.array([float(np.mean([p["exits"][k]["pred_c8_correct"] for p in plays])) for k in range(NUM_EXITS)])
    if target_mean_visits <= v_arr[0]:
        return {"mean_eff_visits_sparse": float(v_arr[0]), "acc": float(accs[0]), "k_lo": 0, "k_hi": 0, "w_hi": 0.0}
    if target_mean_visits >= v_arr[-1]:
        return {"mean_eff_visits_sparse": float(v_arr[-1]), "acc": float(accs[-1]), "k_lo": 7, "k_hi": 7, "w_hi": 1.0}
    k_lo = int(np.searchsorted(v_arr, target_mean_visits, side="right") - 1)
    k_hi = k_lo + 1
    w_hi = float((target_mean_visits - v_arr[k_lo]) / (v_arr[k_hi] - v_arr[k_lo]))
    return {
        "mean_eff_visits_sparse": round(float(target_mean_visits), 4),
        "acc": round(float((1.0 - w_hi) * accs[k_lo] + w_hi * accs[k_hi]), 5),
        "k_lo": k_lo,
        "k_hi": k_hi,
        "w_hi": round(w_hi, 5),
        "visits_lo": int(v_arr[k_lo]),
        "visits_hi": int(v_arr[k_hi]),
    }


def evaluate_random_exit_baseline(
    plays: Sequence[dict[str, Any]],
    target_mean_visits: float,
    *,
    n_seeds: int = 100,
    base_seed: int = 20270501,
) -> dict[str, Any]:
    """Compute-matched stochastic exit baseline over 100 seeds (uniform hazard over k=0..6)."""
    # Find p_exit in [0, 1] such that expected visits E[16 + 4*K] = target_mean_visits, K ~ trunc_geom(p, max=7)
    def exp_visits(p: float) -> float:
        ev = 0.0
        surv = 1.0
        for k in range(NUM_EXITS - 1):
            ev += surv * p * TOTAL_VISITS_BY_K[k]
            surv *= (1.0 - p)
        ev += surv * TOTAL_VISITS_BY_K[-1]
        return ev

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if exp_visits(mid) > target_mean_visits:
            lo = mid
        else:
            hi = mid
    p_exit = 0.5 * (lo + hi)

    seed_accs = []
    seed_visits = []
    for s in range(n_seeds):
        rng = np.random.default_rng(base_seed + s)
        u = rng.random((len(plays), NUM_EXITS - 1))
        cs = []
        vs = []
        for i, pl in enumerate(plays):
            k_ch = NUM_EXITS - 1
            for k in range(NUM_EXITS - 1):
                if u[i, k] < p_exit:
                    k_ch = k
                    break
            cs.append(int(pl["exits"][k_ch]["pred_c8_correct"]))
            vs.append(TOTAL_VISITS_BY_K[k_ch])
        seed_accs.append(float(np.mean(cs)))
        seed_visits.append(float(np.mean(vs)))

    return {
        "p_exit": round(p_exit, 5),
        "n_seeds": n_seeds,
        "mean_eff_visits_sparse": round(float(np.mean(seed_visits)), 4),
        "acc_mean": round(float(np.mean(seed_accs)), 5),
        "acc_std": round(float(np.std(seed_accs)), 5),
    }


def audit_false_convergence(
    train_plays: Sequence[dict[str, Any]],
    test_plays: Sequence[dict[str, Any]],
    policy_scores_test: np.ndarray,
) -> dict[str, Any]:
    """Astra 04-07 explicit false-convergence audit.

    Freezes stationary-geometry thresholds (bottom quartile of `disp_rel` and `energy_kinetic`)
    strictly on `train`, then evaluates on `test` exits `k in 1..6` (where JVP is also defined!):
      - How often do 'stationary-looking' states predict the WRONG answer or FLIP at `t_max`?
      - Which signals separate FALSE convergence (wrong or flips later) from TRUE convergence
        INSIDE the already-stationary `disp_rel <= q25` subset?
    """
    tr_disp = [float(p["exits"][k]["features"]["disp_rel"]) for p in train_plays for k in range(1, NUM_EXITS - 1)]
    tr_ekin = [float(p["exits"][k]["features"]["energy_kinetic"]) for p in train_plays for k in range(1, NUM_EXITS - 1)]
    tr_eff = [float(p["exits"][k]["features"]["energy_efficiency"]) for p in train_plays for k in range(1, NUM_EXITS - 1)]
    q25_disp = float(np.quantile(tr_disp, 0.25))
    q25_ekin = float(np.quantile(tr_ekin, 0.25))
    q25_eff = float(np.quantile(tr_eff, 0.25))

    rows = []
    for i, p in enumerate(test_plays):
        y_full = int(p["exits"][NUM_EXITS - 1]["pred_c8_idx"])
        full_corr = int(p["exits"][NUM_EXITS - 1]["pred_c8_correct"])
        for k in range(1, NUM_EXITS - 1):
            ex = p["exits"][k]
            f = ex["features"]
            corr = int(ex["pred_c8_correct"])
            flip_later = int(int(ex["pred_c8_idx"]) != y_full)
            rows.append({
                "family": p["task_family"],
                "is_stress": bool(p.get("is_false_conv_stress", False)),
                "k": k,
                "disp_rel": float(f["disp_rel"]),
                "energy_kinetic": float(f["energy_kinetic"]),
                "energy_efficiency": float(f["energy_efficiency"]),
                "energy_flux_curl": float(f["energy_flux_curl"]),
                "jvp_transport_resid": float(f["jvp_transport_resid"]),
                "jvp_gain": float(f["jvp_gain"]),
                "jvp_readout_gain": float(f["jvp_readout_gain"]),
                "lens_cand_margin": float(f["lens_cand_margin"]),
                "policy_conf": float(policy_scores_test[i, k]),
                "wrong": int(corr == 0),
                "flip_later": flip_later,
                "false_conv_any": int(corr == 0 or flip_later == 1),
                "lost_full_right": int(corr == 0 and full_corr == 1),
            })

    def _summarize(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "wrong_rate": round(float(np.mean([r["wrong"] for r in sub])), 5),
            "flip_later_rate": round(float(np.mean([r["flip_later"] for r in sub])), 5),
            "false_conv_any_rate": round(float(np.mean([r["false_conv_any"] for r in sub])), 5),
            "lost_full_right_rate": round(float(np.mean([r["lost_full_right"] for r in sub])), 5),
        }

    low_disp = [r for r in rows if r["disp_rel"] <= q25_disp]
    low_ekin = [r for r in rows if r["energy_kinetic"] <= q25_ekin]
    low_eff = [r for r in rows if r["energy_efficiency"] <= q25_eff]
    low_disp_high_margin = [
        r for r in low_disp if r["lens_cand_margin"] >= float(np.median([x["lens_cand_margin"] for x in low_disp]))
    ] if low_disp else []

    # AUROC predicting `false_conv_any` INSIDE `low_disp` (higher score -> more likely false convergence)
    sep_auroc = {}
    if low_disp:
        y_fc = np.array([r["false_conv_any"] for r in low_disp], dtype=np.int64)
        for name, sign in (
            ("disp_rel", 1.0),
            ("jvp_transport_resid", 1.0),
            ("jvp_gain", 1.0),
            ("jvp_readout_gain", 1.0),
            ("energy_efficiency", -1.0),
            ("energy_flux_curl", 1.0),
            ("lens_cand_margin", -1.0),
            ("policy_conf", -1.0),
        ):
            sc = np.array([sign * r[name] for r in low_disp], dtype=np.float64)
            auc = auroc_exact(y_fc, sc)
            sep_auroc[name] = round(auc, 5) if auc is not None else None

    by_family = {}
    for fam in sorted({r["family"] for r in rows}):
        sub_all = [r for r in rows if r["family"] == fam]
        sub_ld = [r for r in low_disp if r["family"] == fam]
        by_family[fam] = {"all_exits_1_to_6": _summarize(sub_all), "low_disp_stationary": _summarize(sub_ld)}

    return {
        "train_frozen_thresholds": {
            "disp_rel_q25": round(q25_disp, 6),
            "energy_kinetic_q25": round(q25_ekin, 6),
            "energy_efficiency_q25": round(q25_eff, 6),
        },
        "all_exits_1_to_6": _summarize(rows),
        "low_disp_stationary": _summarize(low_disp),
        "low_ekin_stationary": _summarize(low_ekin),
        "low_efficiency_winding": _summarize(low_eff),
        "low_disp_and_high_margin": _summarize(low_disp_high_margin),
        "false_conv_detection_auroc_within_low_disp": sep_auroc,
        "by_family": by_family,
    }


def policy_digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
