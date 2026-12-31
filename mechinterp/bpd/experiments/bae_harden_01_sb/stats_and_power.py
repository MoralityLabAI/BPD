#!/usr/bin/env python3
"""Root-clustered statistical evaluation, McNemar discordance, and power analysis.

All inference respects independent roots as the sole sampling unit (never pooling
the 6 paired transitions within a root as independent samples).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import binomtest, norm, wilcoxon

MDE_PRIMARY = 0.08  # Preregistered minimum meaningful advantage (+8 pp)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> float:
    f1s = []
    for c in range(n_classes):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def root_bootstrap_mean_ci(
    per_root_vals: np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 20261231,
) -> dict[str, float]:
    vals = np.asarray(per_root_vals, dtype=np.float64)
    n = len(vals)
    pt = float(np.mean(vals))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean": round(pt, 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "sd_across_roots": round(float(np.std(vals, ddof=1)) if n > 1 else 0.0, 5),
        "n_roots": int(n),
    }


def evaluate_predictions_by_root(
    y_true: np.ndarray,        # [N_roots * 6]
    y_pred: np.ndarray,        # [N_roots * 6]
    subtypes: list[str],       # [N_roots * 6]
    root_ids: list[str],       # [N_roots * 6]
    *,
    n_boot: int = 5000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Compute primary operation attribution accuracy + exact decoy/rewrite separation."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    sub_arr = np.asarray(subtypes, dtype=object)
    rid_arr = np.asarray(root_ids, dtype=object)

    uniq_roots = list(dict.fromkeys(root_ids))
    n_r = len(uniq_roots)

    root_overall = np.zeros(n_r, dtype=np.float64)
    root_true_flip = np.zeros(n_r, dtype=np.float64)
    root_decoy_rej = np.zeros(n_r, dtype=np.float64)
    root_rewrite_rej = np.zeros(n_r, dtype=np.float64)
    root_noop_rej = np.zeros(n_r, dtype=np.float64)

    per_root_records: list[dict[str, Any]] = []
    for ri, rid in enumerate(uniq_roots):
        m = rid_arr == rid
        yt = y_t[m]
        yp = y_p[m]
        sb = sub_arr[m]
        corr = (yt == yp).astype(np.float64)

        m_flip = yt > 0
        m_dec = np.array([str(s).startswith("decoy_") for s in sb], dtype=bool)
        m_rw = sb == "rewrite"
        m_noop = yt == 0

        root_overall[ri] = float(corr.mean())
        root_true_flip[ri] = float(corr[m_flip].mean())
        root_decoy_rej[ri] = float(corr[m_dec].mean())
        root_rewrite_rej[ri] = float(corr[m_rw].mean())
        root_noop_rej[ri] = float(corr[m_noop].mean())
        per_root_records.append({
            "root_id": rid,
            "op_attr_acc": round(root_overall[ri], 5),
            "true_flip_attr_acc": round(root_true_flip[ri], 5),
            "decoy_reject_rate": round(root_decoy_rej[ri], 5),
            "rewrite_reject_rate": round(root_rewrite_rej[ri], 5),
            "y_true": [int(x) for x in yt],
            "y_pred": [int(x) for x in yp],
            "subtypes": [str(x) for x in sb],
        })

    # Exact vectorized root-cluster bootstrap for Macro F1 via per-root 4x4 confusion matrices.
    rng = np.random.default_rng(seed + 17)
    n_cls = 4
    c_root = np.zeros((n_r, n_cls, n_cls), dtype=np.float64)
    for ri, rid in enumerate(uniq_roots):
        m = rid_arr == rid
        np.add.at(c_root[ri], (y_t[m], y_p[m]), 1.0)
    f1_pt = _macro_f1(y_t, y_p)
    draw = rng.integers(0, n_r, size=(n_boot, n_r))
    # Sum confusion matrices across resampled roots: [n_boot, 4, 4]
    c_boot = c_root[draw].sum(axis=1)
    tp = np.diagonal(c_boot, axis1=1, axis2=2)          # [n_boot, 4]
    fp = c_boot.sum(axis=1) - tp                        # [n_boot, 4]
    fn = c_boot.sum(axis=2) - tp                        # [n_boot, 4]
    denom = 2.0 * tp + fp + fn
    f1_per_cls = np.where(denom > 0.0, 2.0 * tp / np.where(denom > 0.0, denom, 1.0), 0.0)
    f1_boot = f1_per_cls.mean(axis=1)
    f1_lo, f1_hi = np.quantile(f1_boot, [0.025, 0.975])

    # Detailed subtype accuracies & false-attribution rates.
    by_subtype: dict[str, dict[str, Any]] = {}
    for st in sorted(set(subtypes)):
        ms = sub_arr == st
        acc = float(np.mean(y_t[ms] == y_p[ms]))
        rec: dict[str, Any] = {"n": int(ms.sum()), "acc": round(acc, 5)}
        if st.startswith("decoy_") or st == "rewrite":
            rec["false_attr_rate"] = round(1.0 - acc, 5)
            # Fraction falsely attributed to the matching op class (for decoys).
            if st == "decoy_value":
                rec["false_attr_to_matching_op"] = round(float(np.mean(y_p[ms] == 1)), 5)
            elif st == "decoy_alias":
                rec["false_attr_to_matching_op"] = round(float(np.mean(y_p[ms] == 2)), 5)
            elif st == "decoy_polarity":
                rec["false_attr_to_matching_op"] = round(float(np.mean(y_p[ms] == 3)), 5)
        by_subtype[st] = rec

    # Semantic Binding Index (SBI): mean paired discrimination on matched target vs decoy edits.
    sbi_parts = []
    for k_name in ("value", "alias", "polarity"):
        tk = by_subtype.get(f"target_{k_name}", {}).get("acc")
        dk = by_subtype.get(f"decoy_{k_name}", {}).get("acc")
        if tk is not None and dk is not None:
            sbi_parts.append(0.5 * (tk + dk))
    sbi = round(float(np.mean(sbi_parts)), 5) if sbi_parts else None

    dec_stats = root_bootstrap_mean_ci(root_decoy_rej, n_boot=n_boot, seed=seed + 2)
    rw_stats = root_bootstrap_mean_ci(root_rewrite_rej, n_boot=n_boot, seed=seed + 3)

    return {
        "n_roots": n_r,
        "n_transitions": int(len(y_t)),
        "op_attr_acc": root_bootstrap_mean_ci(root_overall, n_boot=n_boot, seed=seed),
        "true_flip_attr_acc": root_bootstrap_mean_ci(root_true_flip, n_boot=n_boot, seed=seed + 1),
        "decoy_reject_rate": dec_stats,
        "decoy_false_attr_rate": round(1.0 - dec_stats["mean"], 5),
        "rewrite_reject_rate": rw_stats,
        "rewrite_false_attr_rate": round(1.0 - rw_stats["mean"], 5),
        "noop_reject_rate": root_bootstrap_mean_ci(root_noop_rej, n_boot=n_boot, seed=seed + 4),
        "op_macro_f1": {
            "mean": round(f1_pt, 5),
            "ci95_lo": round(float(f1_lo), 5),
            "ci95_hi": round(float(f1_hi), 5),
        },
        "semantic_binding_index": sbi,
        "by_subtype": by_subtype,
        "per_root_overall": [round(float(x), 5) for x in root_overall],
        "per_root_records": per_root_records,
    }


def paired_root_comparison(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    root_ids: list[str],
    *,
    name_a: str,
    name_b: str,
    mde: float = MDE_PRIMARY,
    n_boot: int = 5000,
    n_perm: int = 10000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Exact paired root-level contrast (A - B) + McNemar transition discordance."""
    y_t = np.asarray(y_true, dtype=np.int64)
    c_a = (y_pred_a == y_t).astype(np.float64)
    c_b = (y_pred_b == y_t).astype(np.float64)
    rid_arr = np.asarray(root_ids, dtype=object)
    uniq_roots = list(dict.fromkeys(root_ids))
    n_r = len(uniq_roots)

    s_a = np.array([c_a[rid_arr == r].mean() for r in uniq_roots], dtype=np.float64)
    s_b = np.array([c_b[rid_arr == r].mean() for r in uniq_roots], dtype=np.float64)
    diff = s_a - s_b

    boot = root_bootstrap_mean_ci(diff, n_boot=n_boot, seed=seed)
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = int(n_r - wins - losses)
    n_disc_roots = wins + losses
    sign_p = float(binomtest(wins, n_disc_roots, 0.5, alternative="two-sided").pvalue) if n_disc_roots > 0 else 1.0

    if n_disc_roots > 0:
        try:
            wilcox_p = float(wilcoxon(diff[np.abs(diff) > 1e-12], alternative="two-sided").pvalue)
        except Exception:
            wilcox_p = 1.0
    else:
        wilcox_p = 1.0

    # Exact paired sign-flip permutation p-value over independent roots.
    rng = np.random.default_rng(seed + 99)
    obs_abs = abs(float(diff.mean()))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n_r))
    perm_abs = np.abs((signs * diff[None, :]).mean(axis=1))
    perm_p = float((np.sum(perm_abs >= obs_abs - 1e-12) + 1) / (n_perm + 1))

    # Transition-level 2x2 McNemar contingency (for discordance diagnostics; inference stays root-clustered!).
    n11 = int(np.sum((c_a == 1) & (c_b == 1)))
    n10 = int(np.sum((c_a == 1) & (c_b == 0)))
    n01 = int(np.sum((c_a == 0) & (c_b == 1)))
    n00 = int(np.sum((c_a == 0) & (c_b == 0)))
    n_tot = len(y_t)
    trans_disc_rate = float((n10 + n01) / max(n_tot, 1))
    root_disc_rate = float(n_disc_roots / max(n_r, 1))

    sd_d = float(np.std(diff, ddof=1)) if n_r > 1 else 0.0
    ci_lo = boot["ci95_lo"]
    pt = boot["mean"]
    if ci_lo > 0.0 and pt >= mde:
        gate_status = "PASS_PROMOTED_GE_MDE"
    elif ci_lo > 0.0:
        gate_status = "POSITIVE_CI_BELOW_MDE"
    else:
        gate_status = "FAIL_CI_INCLUDES_ZERO_OR_NEG"

    return {
        "contrast": f"{name_a} - {name_b}",
        "name_a": name_a,
        "name_b": name_b,
        "mean_a": round(float(s_a.mean()), 5),
        "mean_b": round(float(s_b.mean()), 5),
        "delta_mean": boot["mean"],
        "ci95_lo": boot["ci95_lo"],
        "ci95_hi": boot["ci95_hi"],
        "sd_diff_across_roots": round(sd_d, 5),
        "root_wins": wins,
        "root_ties": ties,
        "root_losses": losses,
        "root_discordant_rate": round(root_disc_rate, 5),
        "sign_test_p_two_sided": round(sign_p, 6),
        "wilcoxon_p_two_sided": round(wilcox_p, 6),
        "perm_p_two_sided": round(perm_p, 6),
        "transition_mcnemar_2x2": {
            "n11_both_correct": n11,
            "n10_a_only": n10,
            "n01_b_only": n01,
            "n00_both_wrong": n00,
            "discordant_rate": round(trans_disc_rate, 5),
        },
        "mde_target": mde,
        "ci95_strictly_positive": bool(ci_lo > 0.0),
        "meets_mde_point": bool(pt >= mde),
        "gate_status": gate_status,
        "per_root_diff": [round(float(x), 5) for x in diff],
    }


def compute_power_sample_size(
    pilot_sd_diff: float,
    *,
    mde: float = MDE_PRIMARY,
    alpha: float = 0.05,
    target_power: float = 0.90,
    safety_factor: float = 1.15,
    round_multiple: int = 48,
    min_n: int = 96,
    max_n: int = 288,
) -> dict[str, Any]:
    """Compute exact root sample size N_confirm for >= target_power at MDE with CI95_lo > 0."""
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_beta_80 = float(norm.ppf(0.80))
    z_beta_90 = float(norm.ppf(0.90))
    z_beta = float(norm.ppf(target_power))

    # Guard against degenerate near-zero pilot SD by setting conservative floor 0.12.
    eff_sd = max(float(pilot_sd_diff), 0.12)
    n_80_raw = int(math.ceil(((z_alpha + z_beta_80) * eff_sd / mde) ** 2))
    n_90_raw = int(math.ceil(((z_alpha + z_beta_90) * eff_sd / mde) ** 2))
    n_tgt_raw = int(math.ceil(((z_alpha + z_beta) * eff_sd / mde) ** 2))
    n_buffered = int(math.ceil(n_tgt_raw * safety_factor))
    n_rounded = int(math.ceil(n_buffered / round_multiple) * round_multiple)
    n_final = max(min_n, min(max_n, n_rounded))

    achieved_power = float(norm.cdf(mde * math.sqrt(n_final) / eff_sd - z_alpha))
    return {
        "pilot_sd_diff": round(float(pilot_sd_diff), 5),
        "effective_sd_used": round(eff_sd, 5),
        "mde": mde,
        "alpha_two_sided": alpha,
        "target_power": target_power,
        "n_raw_80pct_power": n_80_raw,
        "n_raw_90pct_power": n_90_raw,
        "n_raw_target_power": n_tgt_raw,
        "safety_factor": safety_factor,
        "round_multiple_orthogonal": round_multiple,
        "n_confirm_recommended": n_final,
        "achieved_analytical_power_at_mde": round(achieved_power, 4),
    }


def nested_loop_interaction_contrast(
    diff_arm_a: np.ndarray,
    diff_arm_b: np.ndarray,
    *,
    label_a: str,
    label_b: str,
    n_boot: int = 5000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Paired root-level interaction: (BAE - b*)_armA - (BAE - b*)_armB on identical roots."""
    da = np.asarray(diff_arm_a, dtype=np.float64)
    db = np.asarray(diff_arm_b, dtype=np.float64)
    assert len(da) == len(db)
    inter = da - db
    boot = root_bootstrap_mean_ci(inter, n_boot=n_boot, seed=seed)
    return {
        "interaction": f"({label_a}) - ({label_b})",
        "mean_arm_a_adv": round(float(da.mean()), 5),
        "mean_arm_b_adv": round(float(db.mean()), 5),
        "interaction_delta": boot["mean"],
        "ci95_lo": boot["ci95_lo"],
        "ci95_hi": boot["ci95_hi"],
        "n_roots": int(len(inter)),
        "strictly_positive": bool(boot["ci95_lo"] > 0.0),
    }
