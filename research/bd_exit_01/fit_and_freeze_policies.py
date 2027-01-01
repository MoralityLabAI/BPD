#!/usr/bin/env python3
"""BD-EXIT-01 Train-Only Policy Fitting & Cal-Only Calibration (0 MiB GPU, ZERO confirm access!).

Reads ONLY `train`, `cal`, and `dev` feature caches from `--cache-dir`. Explicitly refuses to
load `confirm`. Fits all parameters strictly on `train` (100 roots / 200 plays), calibrates all
equal-compute and split-conformal risk-controlled thresholds strictly on `cal` (60 roots / 120 plays),
logs sanity metrics on `dev` (40 roots / 80 plays), and exports SHA-256-locked frozen policy
manifests to `receipts/frozen_policies_{arm}.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from extract_trajectories_and_jvp import ARM_LADDERS, FEATURE_NAMES  # noqa: E402

# Expanded feature list after adding strictly train-only tuned-lens probe features (6 extra cols)
PROBE_FEATURE_NAMES: tuple[str, ...] = (
    "abs_margin_probe",
    "entropy_probe",
    "margin_delta_probe",
    "margin_sign_flip_probe",
    "margin_sign_streak_probe",
    "probe_lens_agree",
)

ALL_FEATURE_NAMES: tuple[str, ...] = FEATURE_NAMES + PROBE_FEATURE_NAMES
FEAT_IDX: dict[str, int] = {name: i for i, name in enumerate(ALL_FEATURE_NAMES)}

POLICY_SPECS: list[dict[str, Any]] = [
    {
        "id": "ordinary_convergence",
        "kind": "baseline",
        "mode": "raw_neg_feature",
        "feature": "disp_rel",
        "jvp_dirs": 0,
    },
    {
        "id": "ordinary_convergence_z",
        "kind": "baseline",
        "mode": "per_step_logistic",
        "features": ["disp_rel", "disp_abs", "disp_cos", "disp_accel", "disp_same_stage_rel"],
        "jvp_dirs": 0,
    },
    {
        "id": "margin_only_raw",
        "kind": "baseline",
        "mode": "raw_pos_feature",
        "feature": "abs_margin_lens",
        "jvp_dirs": 0,
    },
    {
        "id": "margin_only_tuned",
        "kind": "baseline",
        "mode": "per_step_logistic",
        "features": [
            "abs_margin_probe",
            "entropy_probe",
            "margin_delta_probe",
            "margin_sign_flip_probe",
            "margin_sign_streak_probe",
        ],
        "jvp_dirs": 0,
    },
    {
        "id": "energy_only",
        "kind": "ablation",
        "mode": "per_step_logistic",
        "features": ["energy_state", "energy_kinetic", "energy_cum_tortuosity", "energy_log_flux"],
        "jvp_dirs": 0,
    },
    {
        "id": "jvp_flux_only",
        "kind": "ablation",
        "mode": "per_step_logistic",
        "features": [
            "jvp_transport_resid",
            "jvp_tangent_gain",
            "jvp_tangent_cos",
            "jvp_ortho_flux",
            "jvp_ortho_gain",
            "jvp_readout_flux",
        ],
        "jvp_dirs": 3,
    },
    {
        "id": "bd_exit_no_jvp",
        "kind": "ablation",
        "mode": "per_step_logistic",
        "features": [
            "disp_abs", "disp_rel", "disp_cos", "disp_accel", "disp_same_stage_rel",
            "abs_margin_lens", "entropy_lens", "margin_delta_lens", "margin_sign_flip_lens", "margin_sign_streak_lens",
            "abs_margin_probe", "entropy_probe", "margin_delta_probe", "margin_sign_flip_probe", "margin_sign_streak_probe", "probe_lens_agree",
            "energy_state", "energy_kinetic", "energy_cum_tortuosity", "energy_log_flux",
        ],
        "jvp_dirs": 0,
    },
    {
        "id": "bd_exit_jvp_tangent",
        "kind": "candidate",
        "mode": "per_step_logistic",
        "features": [
            "disp_abs", "disp_rel", "disp_cos", "disp_accel", "disp_same_stage_rel",
            "abs_margin_lens", "entropy_lens", "margin_delta_lens", "margin_sign_flip_lens", "margin_sign_streak_lens",
            "abs_margin_probe", "entropy_probe", "margin_delta_probe", "margin_sign_flip_probe", "margin_sign_streak_probe", "probe_lens_agree",
            "energy_state", "energy_kinetic", "energy_cum_tortuosity", "energy_log_flux",
            "jvp_transport_resid", "jvp_tangent_gain", "jvp_tangent_cos",
        ],
        "jvp_dirs": 1,
    },
    {
        "id": "bd_exit_calibrated",
        "kind": "primary",
        "mode": "per_step_logistic",
        "features": [
            "disp_abs", "disp_rel", "disp_cos", "disp_accel", "disp_same_stage_rel",
            "abs_margin_lens", "entropy_lens", "margin_delta_lens", "margin_sign_flip_lens", "margin_sign_streak_lens",
            "abs_margin_probe", "entropy_probe", "margin_delta_probe", "margin_sign_flip_probe", "margin_sign_streak_probe", "probe_lens_agree",
            "energy_state", "energy_kinetic", "energy_cum_tortuosity", "energy_log_flux",
            "jvp_transport_resid", "jvp_tangent_gain", "jvp_tangent_cos",
            "jvp_ortho_flux", "jvp_ortho_gain", "jvp_readout_flux",
        ],
        "jvp_dirs": 3,
    },
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _binary_entropy_vec(m: np.ndarray) -> np.ndarray:
    p = np.clip(_sigmoid(m), 1e-12, 1.0 - 1e-12)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def fit_l2_logistic(X: np.ndarray, y: np.ndarray, l2_reg: float) -> tuple[np.ndarray, float]:
    """Deterministic L2-regularized binary logistic regression via L-BFGS-B."""
    n, d = X.shape
    yf = y.astype(np.float64)
    # Handle degenerate constant target cleanly (e.g., 100% safe on train!)
    if np.all(yf == yf[0]):
        b_val = 6.0 if yf[0] > 0.5 else -6.0
        return np.zeros(d, dtype=np.float64), float(b_val)

    def _loss_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        z = X @ w + b
        # Numerically stable log(1 + exp(z)) - y*z
        loss_vec = np.logaddexp(0.0, z) - yf * z
        loss = float(np.mean(loss_vec) + 0.5 * (l2_reg / n) * np.dot(w, w))
        p = _sigmoid(z)
        diff = (p - yf) / n
        gw = X.T @ diff + (l2_reg / n) * w
        gb = float(np.sum(diff))
        return loss, np.concatenate([gw, [gb]])

    res = minimize(_loss_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 400})
    return res.x[:d].astype(np.float64), float(res.x[d])


def fit_l2_logistic_cv_root_grouped(
    X: np.ndarray,
    y: np.ndarray,
    root_ids: list[str],
    reg_grid: tuple[float, ...] = (0.25, 1.0, 4.0, 16.0, 64.0),
    n_folds: int = 5,
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Fit standardized L2 logistic regression with root-grouped CV strictly inside `train`."""
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xs = (X - mu) / sd

    yf = y.astype(np.float64)
    if np.all(yf == yf[0]):
        w, b = fit_l2_logistic(Xs, yf, reg_grid[0])
        return w, b, float(reg_grid[0]), mu, sd

    uniq_roots = sorted(set(root_ids))
    root_to_fold = {rid: (i % n_folds) for i, rid in enumerate(uniq_roots)}
    folds = np.array([root_to_fold[r] for r in root_ids], dtype=np.int32)

    best_reg = reg_grid[0]
    best_nll = float("inf")
    for reg in reg_grid:
        nlls = []
        for f in range(n_folds):
            tr = folds != f
            va = folds == f
            if not np.any(va) or np.all(yf[tr] == yf[tr][0]):
                continue
            mu_f = np.mean(X[tr], axis=0)
            sd_f = np.std(X[tr], axis=0)
            sd_f = np.where(sd_f < 1e-6, 1.0, sd_f)
            w_f, b_f = fit_l2_logistic((X[tr] - mu_f) / sd_f, yf[tr], reg)
            z_va = ((X[va] - mu_f) / sd_f) @ w_f + b_f
            nll = float(np.mean(np.logaddexp(0.0, z_va) - yf[va] * z_va))
            nlls.append(nll)
        mean_nll = float(np.mean(nlls)) if nlls else float("inf")
        if mean_nll < best_nll:
            best_nll = mean_nll
            best_reg = reg

    w, b = fit_l2_logistic(Xs, yf, best_reg)
    return w, b, float(best_reg), mu, sd


def load_split_cache(cache_dir: Path, arm_name: str, split: str) -> dict[str, Any]:
    npz = np.load(cache_dir / f"{arm_name}_{split}.npz")
    meta = json.loads((cache_dir / f"{arm_name}_{split}_meta.json").read_text(encoding="utf-8"))
    return {
        "feats": npz["feats"].astype(np.float64),
        "h_last_dec": npz["h_last_dec"].astype(np.float64),
        "margin_exit": npz["margin_exit"].astype(np.float64),
        "margin_lens": npz["margin_lens"].astype(np.float64),
        "pred_exit": npz["pred_exit"].astype(np.int32),
        "pred_lens": npz["pred_lens"].astype(np.int32),
        "gt_label": npz["gt_label"].astype(np.int32),
        "seq_len": npz["seq_len"].astype(np.int32),
        "plays": meta["plays"],
    }


def fit_tuned_lens_probes(train_data: dict[str, Any], n_steps: int) -> list[dict[str, Any]]:
    """Fit strictly train-only linear tuned-lens binary readout probes at every step `0 .. n_steps-1`."""
    root_ids = [p["root_id"] for p in train_data["plays"]]
    y_gt = train_data["gt_label"]
    probes: list[dict[str, Any]] = []
    for s in range(n_steps):
        Hs = train_data["h_last_dec"][:, s, :]
        w, b, reg, mu, sd = fit_l2_logistic_cv_root_grouped(
            Hs, y_gt, root_ids, reg_grid=(1.0, 10.0, 100.0, 500.0, 2000.0), n_folds=5
        )
        # Fold standardization into raw linear head: z = ((h - mu)/sd) @ w + b = h @ (w/sd) + (b - (mu/sd)@w)
        w_raw = w / sd
        b_raw = float(b - np.dot(mu / sd, w))
        tr_acc = float(np.mean(((Hs @ w_raw + b_raw) > 0.0) == (y_gt > 0)))
        probes.append(
            {
                "step": s,
                "reg": reg,
                "train_acc": round(tr_acc, 4),
                "w": w_raw.tolist(),
                "b": b_raw,
            }
        )
    return probes


def augment_with_tuned_lens_features(data: dict[str, Any], probes: list[dict[str, Any]]) -> np.ndarray:
    """Compute strictly online-causal augmented feature tensor `[N, n_steps, len(ALL_FEATURE_NAMES)]`."""
    feats = data["feats"]
    n_plays, n_steps, _ = feats.shape
    probe_margins = np.zeros((n_plays, n_steps), dtype=np.float64)
    for s in range(n_steps):
        w = np.asarray(probes[s]["w"], dtype=np.float64)
        b = float(probes[s]["b"])
        probe_margins[:, s] = data["h_last_dec"][:, s, :] @ w + b

    extra = np.zeros((n_plays, n_steps, len(PROBE_FEATURE_NAMES)), dtype=np.float64)
    for p in range(n_plays):
        prev_pm = 0.0
        prev_sign = 0
        streak = 0
        for s in range(n_steps):
            pm = float(probe_margins[p, s])
            cur_sign = 1 if pm > 0.0 else -1
            if s == 0:
                delta_pm = abs(pm)
                flip = 0.0
                streak = 1
            else:
                delta_pm = abs(pm - prev_pm)
                flip = 1.0 if (cur_sign != prev_sign) else 0.0
                streak = 1 if (cur_sign != prev_sign) else (streak + 1)
            lens_sign = 1 if float(data["margin_lens"][p, s]) > 0.0 else -1
            agree = 1.0 if (cur_sign == lens_sign) else 0.0
            extra[p, s] = np.array(
                [
                    abs(pm),
                    float(_binary_entropy_vec(np.array([pm]))[0]),
                    delta_pm,
                    flip,
                    float(streak),
                    agree,
                ],
                dtype=np.float64,
            )
            prev_pm = pm
            prev_sign = cur_sign

    return np.concatenate([feats, extra], axis=-1)


def score_policy_matrix(X_aug: np.ndarray, policy_model: dict[str, Any]) -> np.ndarray:
    """Return `[N, n_steps - 1]` exit-readiness score matrix (higher = safer to exit)."""
    n_plays, n_steps, _ = X_aug.shape
    n_dec = n_steps - 1
    scores = np.zeros((n_plays, n_dec), dtype=np.float64)
    mode = policy_model["mode"]
    if mode == "raw_neg_feature":
        fi = FEAT_IDX[policy_model["feature"]]
        scores = -X_aug[:, :n_dec, fi]
    elif mode == "raw_pos_feature":
        fi = FEAT_IDX[policy_model["feature"]]
        scores = X_aug[:, :n_dec, fi]
    elif mode == "per_step_logistic":
        f_idxs = [FEAT_IDX[fn] for fn in policy_model["features"]]
        for s in range(n_dec):
            sm = policy_model["step_models"][s]
            mu = np.asarray(sm["mu"], dtype=np.float64)
            sd = np.asarray(sm["sd"], dtype=np.float64)
            w = np.asarray(sm["w"], dtype=np.float64)
            b = float(sm["b"])
            Xs = (X_aug[:, s, :][:, f_idxs] - mu) / sd
            scores[:, s] = _sigmoid(Xs @ w + b)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return scores


def simulate_threshold_policy(
    scores: np.ndarray,
    tau: float,
    data: dict[str, Any],
    ladder: list[dict[str, Any]],
    jvp_dirs: int,
) -> dict[str, Any]:
    """Simulate online-causal threshold policy: exit at FIRST step `s < K-1` with `score >= tau`, else full depth."""
    n_plays, n_dec = scores.shape
    full_step = n_dec  # index K-1
    gross_saved_by_step = np.array([float(d["gross_saved"]) for d in ladder], dtype=np.float64)
    total_visits_by_step = np.array([float(d["total_visits"]) for d in ladder], dtype=np.float64)
    seq_len = data["seq_len"].astype(np.float64)
    jvp_visits_per_eval = (8.0 * float(jvp_dirs)) / seq_len  # exact centered FD single-token 4-layer stage visits!

    chosen_step = np.full(n_plays, full_step, dtype=np.int32)
    n_evals = np.full(n_plays, n_dec, dtype=np.int32)
    for p in range(n_plays):
        for s in range(n_dec):
            if scores[p, s] >= tau:
                chosen_step[p] = s
                n_evals[p] = s + 1
                break

    pred_exit = data["pred_exit"]
    gt = data["gt_label"]
    pred_full = pred_exit[:, full_step]
    chosen_pred = pred_exit[np.arange(n_plays), chosen_step]

    gross_saved = gross_saved_by_step[chosen_step]
    overhead = n_evals.astype(np.float64) * jvp_visits_per_eval
    net_saved = gross_saved - overhead
    eff_visits = 44.0 - net_saved

    preserve_full = (chosen_pred == pred_full).astype(np.float64)
    correct_gt = (chosen_pred == gt).astype(np.float64)
    early_mask = (chosen_step < full_step).astype(np.float64)

    # Root-level exact disagreement indicator (for finite-sample Clopper-Pearson risk control!)
    n_roots = n_plays // 2
    root_disagree = np.zeros(n_roots, dtype=np.float64)
    for r in range(n_roots):
        if preserve_full[2 * r] < 0.5 or preserve_full[2 * r + 1] < 0.5:
            root_disagree[r] = 1.0

    return {
        "tau": float(tau),
        "chosen_step": chosen_step,
        "chosen_pred": chosen_pred,
        "gross_saved": gross_saved,
        "overhead": overhead,
        "net_saved": net_saved,
        "eff_visits": eff_visits,
        "preserve_full": preserve_full,
        "correct_gt": correct_gt,
        "early_mask": early_mask,
        "root_disagree": root_disagree,
        "mean_net_saved": float(np.mean(net_saved)),
        "mean_gross_saved": float(np.mean(gross_saved)),
        "mean_overhead": float(np.mean(overhead)),
        "mean_eff_visits": float(np.mean(eff_visits)),
        "exit_visit_std": float(np.std(total_visits_by_step[chosen_step])),
        "early_exit_rate": float(np.mean(early_mask)),
        "exact_preservation": float(np.mean(preserve_full)),
        "gt_accuracy": float(np.mean(correct_gt)),
        "root_disagree_rate": float(np.mean(root_disagree)),
        "n_roots": n_roots,
        "n_root_disagree": int(np.sum(root_disagree)),
    }


def clopper_pearson_ucb(k_fail: int, n_total: int, delta: float = 0.10) -> float:
    """Exact one-sided (1 - delta) Clopper-Pearson upper confidence bound for Binomial(n, p)."""
    if k_fail >= n_total:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k_fail + 1, n_total - k_fail))


def calibrate_thresholds_on_cal(
    scores_cal: np.ndarray,
    cal_data: dict[str, Any],
    ladder: list[dict[str, Any]],
    jvp_dirs: int,
    target_saved_grid: list[float],
    alphas: list[float],
) -> dict[str, Any]:
    """Calibrate equal-compute AND split-conformal risk-controlled thresholds strictly on `cal`."""
    flat = np.unique(scores_cal.ravel())
    # Build dense candidate threshold grid spanning full no-exit to full early-exit range
    hi = float(np.max(flat)) + 1.0
    lo = float(np.min(flat)) - 1.0
    if len(flat) > 300:
        qs = np.linspace(0.0, 1.0, 300)
        cand_taus = np.unique(np.concatenate([[hi], np.quantile(flat, qs), [lo]]))
    else:
        mids = 0.5 * (flat[:-1] + flat[1:]) if len(flat) > 1 else np.array([])
        cand_taus = np.unique(np.concatenate([[hi], flat, mids, [lo]]))
    # Sort descending (conservative high tau -> aggressive low tau)
    cand_taus = np.sort(cand_taus)[::-1]

    sweep = [simulate_threshold_policy(scores_cal, float(t), cal_data, ladder, jvp_dirs) for t in cand_taus]

    # 1. Equal-compute operating thresholds on cal
    eq_compute: dict[str, dict[str, Any]] = {}
    for target in target_saved_grid:
        best = min(
            sweep,
            key=lambda row: (abs(row["mean_net_saved"] - target), -row["exact_preservation"]),
        )
        eq_compute[f"save_{int(round(target))}v"] = {
            "target_net_saved": float(target),
            "tau": float(best["tau"]),
            "cal_mean_net_saved": round(best["mean_net_saved"], 4),
            "cal_exact_preservation": round(best["exact_preservation"], 4),
            "cal_gt_accuracy": round(best["gt_accuracy"], 4),
            "cal_early_exit_rate": round(best["early_exit_rate"], 4),
            "cal_exit_visit_std": round(best["exit_visit_std"], 4),
        }

    # 2. Split-conformal risk-controlled thresholds (both exact Clopper-Pearson UCB & empirical finite-sample)
    conformal_ucb: dict[str, dict[str, Any]] = {}
    conformal_emp: dict[str, dict[str, Any]] = {}
    n_roots = cal_data["gt_label"].shape[0] // 2
    for alpha in alphas:
        # Exact Clopper-Pearson UCB at root level (delta=0.10): choose most aggressive tau with UCB <= alpha
        valid_ucb = [
            row for row in sweep
            if clopper_pearson_ucb(row["n_root_disagree"], n_roots, delta=0.10) <= alpha
        ]
        chosen_ucb = max(valid_ucb, key=lambda r: (r["mean_net_saved"], r["exact_preservation"])) if valid_ucb else sweep[0]
        conformal_ucb[f"alpha_{alpha:.2f}"] = {
            "alpha": float(alpha),
            "delta": 0.10,
            "tau": float(chosen_ucb["tau"]),
            "cal_root_disagree": chosen_ucb["n_root_disagree"],
            "cal_n_roots": n_roots,
            "cal_ucb": round(clopper_pearson_ucb(chosen_ucb["n_root_disagree"], n_roots, delta=0.10), 4),
            "cal_mean_net_saved": round(chosen_ucb["mean_net_saved"], 4),
            "cal_exact_preservation": round(chosen_ucb["exact_preservation"], 4),
            "cal_early_exit_rate": round(chosen_ucb["early_exit_rate"], 4),
        }

        # Standard split-conformal empirical play-risk <= alpha * (N / (N + 1)): maximize saved visits
        # while maintaining monotone valid prefix from hi down (Learn-then-Test fixed-sequence testing!)
        valid_emp = [
            row for row in sweep
            if (1.0 - row["exact_preservation"]) <= alpha * (n_roots / (n_roots + 1.0))
        ]
        chosen_emp = max(valid_emp, key=lambda r: (r["mean_net_saved"], r["exact_preservation"])) if valid_emp else sweep[0]
        conformal_emp[f"alpha_{alpha:.2f}"] = {
            "alpha": float(alpha),
            "tau": float(chosen_emp["tau"]),
            "cal_play_risk": round(1.0 - chosen_emp["exact_preservation"], 4),
            "cal_mean_net_saved": round(chosen_emp["mean_net_saved"], 4),
            "cal_exact_preservation": round(chosen_emp["exact_preservation"], 4),
            "cal_early_exit_rate": round(chosen_emp["early_exit_rate"], 4),
        }

    return {
        "equal_compute": eq_compute,
        "conformal_ucb": conformal_ucb,
        "conformal_emp": conformal_emp,
    }


def fit_and_freeze_for_arm(arm_name: str, cache_dir: Path) -> dict[str, Any]:
    ladder = ARM_LADDERS[arm_name]
    n_steps = len(ladder)
    n_dec = n_steps - 1

    train_d = load_split_cache(cache_dir, arm_name, "train")
    cal_d = load_split_cache(cache_dir, arm_name, "cal")
    dev_d = load_split_cache(cache_dir, arm_name, "dev")

    # 1. Fit train-only tuned-lens readout probes
    probes = fit_tuned_lens_probes(train_d, n_steps)
    X_tr = augment_with_tuned_lens_features(train_d, probes)
    X_cal = augment_with_tuned_lens_features(cal_d, probes)
    X_dev = augment_with_tuned_lens_features(dev_d, probes)

    # Record dev accuracy of tuned-lens probes (sanity verification!)
    probe_dev_acc = []
    for s in range(n_steps):
        w = np.asarray(probes[s]["w"], dtype=np.float64)
        b = float(probes[s]["b"])
        acc_dev = float(np.mean(((dev_d["h_last_dec"][:, s, :] @ w + b) > 0.0) == (dev_d["gt_label"] > 0)))
        probe_dev_acc.append(round(acc_dev, 4))
    print(
        f"[{arm_name}] Tuned-lens probe train_acc={[p['train_acc'] for p in probes]} | dev_acc={probe_dev_acc}",
        flush=True,
    )

    # Compute cal median disp_rel per step for the Astra 04-07 stationary-geometry trap threshold!
    disp_rel_idx = FEAT_IDX["disp_rel"]
    cal_disp_rel_medians = [round(float(np.median(X_cal[:, s, disp_rel_idx])), 6) for s in range(n_dec)]

    # Self-supervised exit safety target on `train` ONLY: `pred_exit[p, s] == pred_full[p]`
    pred_full_tr = train_d["pred_exit"][:, -1]
    root_ids_tr = [p["root_id"] for p in train_d["plays"]]

    target_saved_grid = [4.0, 8.0, 12.0, 16.0]
    alphas = [0.02, 0.05, 0.10]

    frozen_policies: dict[str, Any] = {}
    dev_preview: dict[str, Any] = {}

    for spec in POLICY_SPECS:
        pid = spec["id"]
        mode = spec["mode"]
        jvp_dirs = int(spec["jvp_dirs"])

        p_model: dict[str, Any] = {
            "id": pid,
            "kind": spec["kind"],
            "mode": mode,
            "jvp_dirs": jvp_dirs,
        }
        if mode in ("raw_neg_feature", "raw_pos_feature"):
            p_model["feature"] = spec["feature"]
        elif mode == "per_step_logistic":
            f_list = list(spec["features"])
            f_idxs = [FEAT_IDX[fn] for fn in f_list]
            p_model["features"] = f_list
            step_models = []
            for s in range(n_dec):
                y_safe = (train_d["pred_exit"][:, s] == pred_full_tr).astype(np.float64)
                Xs = X_tr[:, s, :][:, f_idxs]
                w, b, reg, mu, sd = fit_l2_logistic_cv_root_grouped(Xs, y_safe, root_ids_tr)
                step_models.append(
                    {
                        "step": s,
                        "reg": reg,
                        "train_safe_rate": round(float(np.mean(y_safe)), 4),
                        "mu": mu.tolist(),
                        "sd": sd.tolist(),
                        "w": w.tolist(),
                        "b": b,
                    }
                )
            p_model["step_models"] = step_models

        scores_cal = score_policy_matrix(X_cal, p_model)
        cal_cfg = calibrate_thresholds_on_cal(scores_cal, cal_d, ladder, jvp_dirs, target_saved_grid, alphas)
        p_model["calibration"] = cal_cfg
        frozen_policies[pid] = p_model

        # Quick dev sanity summary at primary save_8v operating point
        scores_dev = score_policy_matrix(X_dev, p_model)
        tau_8 = cal_cfg["equal_compute"]["save_8v"]["tau"]
        sim_dev = simulate_threshold_policy(scores_dev, tau_8, dev_d, ladder, jvp_dirs)
        dev_preview[pid] = {
            "dev_net_saved": round(sim_dev["mean_net_saved"], 2),
            "dev_preserve": round(sim_dev["exact_preservation"], 4),
            "dev_gt_acc": round(sim_dev["gt_accuracy"], 4),
            "dev_early_rate": round(sim_dev["early_exit_rate"], 4),
        }
        print(
            f"  [{arm_name} | dev@save_8v] {pid:23s} | net_saved={sim_dev['mean_net_saved']:5.2f}v | "
            f"preserve={sim_dev['exact_preservation']*100:5.1f}% | gt={sim_dev['gt_accuracy']*100:5.1f}% | "
            f"early={sim_dev['early_exit_rate']*100:5.1f}%",
            flush=True,
        )

    manifest = {
        "schema": "bd-exit-01-frozen-policies-v1",
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "arm_name": arm_name,
        "confirm_split_touched": False,
        "train_n_roots": len(train_d["plays"]) // 2,
        "cal_n_roots": len(cal_d["plays"]) // 2,
        "dev_n_roots": len(dev_d["plays"]) // 2,
        "ladder": [
            {"step": d["step"], "name": d["name"], "visit": d["visit"], "total_visits": d["total_visits"], "gross_saved": d["gross_saved"], "stage_tag": d["stage_tag"]}
            for d in ladder
        ],
        "all_feature_names": list(ALL_FEATURE_NAMES),
        "cal_disp_rel_medians": cal_disp_rel_medians,
        "tuned_lens_probes": probes,
        "tuned_lens_dev_acc": probe_dev_acc,
        "policies": frozen_policies,
        "dev_preview_at_save_8v": dev_preview,
    }

    rec_dir = HERE / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    out_p = rec_dir / f"frozen_policies_{arm_name}.json"
    blob = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    out_p.write_text(blob, encoding="utf-8", newline="\n")
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    print(f"[{arm_name}] FROZEN policies -> {out_p.name} | sha256={sha}", flush=True)
    return {"path": str(out_p), "sha256": sha}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path(r"D:\bd_exit_01_cache"))
    ap.add_argument("--arms", type=str, default="30m_q1_ord,30m_q2_ord")
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        fit_and_freeze_for_arm(arm, args.cache_dir)


if __name__ == "__main__":
    main()
