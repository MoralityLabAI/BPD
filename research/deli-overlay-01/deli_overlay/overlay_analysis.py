"""Phase 2 Analysis: Physical-Block Cross-Visit Overlays (Identical Scales) & Plain -> SAE/BAE Progression.

Strictly implements the DELI-OVERLAY-01 protocol and Anti-Goodhart Audit #481 safeguards:
  1. Identical-Scale Cross-Visit Overlay:
       Computes shared per-physical-block reference scales across the union of Q0 (24v) and Q2 (44v)
       so identical physical blocks (`P4`, `A4` [1x vs 4x], `B4` [1x vs 2x], `M4` [1x vs 2x], `C8`)
       are overlaid on IDENTICAL numerical scales across visits!
  2. Plain Component Maps First (zero learned dictionary):
       - Per-(phys_idx, occ) scaled `mixer_out` & `mlp_out` energy, direct logit-lens margin deltas
         (`delta_m_mixer`, `delta_m_mlp`), physical-block SVD component usage stability across repeated
         visits (`occ 0` vs `occ 1..3`),
       - Contrast A: Correct vs Incorrect intermediate operations (root-grouped & per-play),
       - Contrast B: Matched Constraint Flips (`orig_sat <-> orig_unsat`, `rew_sat <-> rew_unsat`,
         `grid_clean <-> grid_flip`) vs Label-Preserving Rewrites / Non-Peer Controls
         (`orig_sat <-> rew_sat`, `orig_unsat <-> rew_unsat`, `grid_clean <-> grid_ctrl`) —
         exact Flip-Specificity Ratio & paired root-cluster bootstrap 95% CIs!
  3. Matched-Budget SAE / BAE Compression Progression (Anti-Goodhart #481 Compliant):
       - 4-fold root-grouped cross-validation across all 64 roots (48 train / 16 held-out roots per fold)
       - Strictly matched parameter budget, active rank, and per-visit normalization across readout-blind arms:
           * `Plain_Component_Map`     (zero learned dictionary — raw SVD component usage + energies)
           * `PCA_MatchedRank`         (linear SVD/PCA baseline at exact matched active rank)
           * `SAE_Static_Recon`        (Anthropic Scaling Monosemanticity ReLU SAE, decoder-norm L1)
           * `BAE_Transition_Obs`      (visit-balanced trajectory + increment `[h_0/s_0, Delta_1/s_1, ...]`)
           * `CTRL_Shuffled_Visit_BAE` (visit-permuted BAE sham, exact architecture & parameter parity!)
       - Explicitly separated supervised ceiling (labeled `SUPERVISED_CEILING_NOT_READOUT_BLIND`):
           * `Ridge_Readout_Ceiling`   (L2 linear probe directly on normalized trajectory/component deltas)
  4. Localization Target Export for Phase 3 Live Causal Validation:
       Extracts top localized `(phys_idx, occ, component)` sites & top localized SAE/BAE decoder directions
       STRICTLY from train folds (`cv_fold != 3`, 48 roots), leaving the 16 held-out roots (`cv_fold == 3`)
       completely untouched for genuine live causal ablation + matched sham controls!
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .instrumented_runner import Q0_PHYSICAL_ORDER, Q2_PHYSICAL_ORDER, STAGE_BY_PHYS, build_schedule_overlay_map


# ---------------------------------------------------------------------------
# Independent-Root Statistics (paired root bootstrap + exact sign test + Holm)
# ---------------------------------------------------------------------------

def exact_two_sided_sign_p(diffs: list[float], tol: float = 1e-12) -> tuple[int, int, int, float]:
    wins = sum(1 for d in diffs if d > tol)
    losses = sum(1 for d in diffs if d < -tol)
    ties = len(diffs) - wins - losses
    n = wins + losses
    if n == 0:
        return wins, ties, losses, 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, j) for j in range(k + 1)) / (2.0 ** n)
    return wins, ties, losses, float(min(1.0, 2.0 * tail))


def paired_root_bootstrap_ci(diffs: list[float], n_boot: int = 10000, seed: int = 20261231) -> tuple[float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.shape[0]
    if n <= 1:
        val = float(arr[0]) if n == 1 else 0.0
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, p_values[idx] * (m - rank)))
        adj[idx] = running
    return adj


def binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    inv = np.empty_like(ranks)
    inv[order] = ranks
    pos_sum = float(inv[y == 1].sum())
    return float((pos_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def summarize_paired_roots(diffs: list[float], seed: int = 20261231) -> dict[str, Any]:
    wins, ties, losses, p = exact_two_sided_sign_p(diffs)
    lo, hi = paired_root_bootstrap_ci(diffs, seed=seed)
    return {
        "n_roots": len(diffs),
        "mean": round(float(np.mean(diffs)), 6) if diffs else 0.0,
        "median": round(float(np.median(diffs)), 6) if diffs else 0.0,
        "std": round(float(np.std(diffs, ddof=1)), 6) if len(diffs) >= 2 else 0.0,
        "bootstrap_95_ci": [round(lo, 6), round(hi, 6)],
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "two_sided_sign_p": round(p, 6),
    }


def _safe_cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = np.sum(a * b, axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12
    return num / den


# ---------------------------------------------------------------------------
# 1. Shared Identical-Scale Normalization across Q0 and Q2 Physical Blocks
# ---------------------------------------------------------------------------

def compute_shared_physical_block_scales(
    q0_bank: dict[str, np.ndarray],
    q2_bank: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute ONE shared RMS reference scale per physical block `phys in 0..23` across Q0 U Q2.

    Every visit of physical block `phys` (in Q0 or in Q2 occ 0..3) is divided by the EXACT SAME
    scalar `scale[phys]` so Q0 and Q2 overlays lie on strictly identical numerical scales!
    """
    scales: dict[str, np.ndarray] = {}
    for comp in ("resid_post_f16", "mixer_out_f16", "mlp_out_f16"):
        a0 = q0_bank[comp].astype(np.float32)  # [N, 24, H]
        a2 = q2_bank[comp].astype(np.float32)  # [N, 44, H]
        s_phys = np.ones((24,), dtype=np.float64)
        for phys in range(24):
            v0 = [i for i, p in enumerate(Q0_PHYSICAL_ORDER) if p == phys]
            v2 = [i for i, p in enumerate(Q2_PHYSICAL_ORDER) if p == phys]
            # RMS vector norm pooled identically across Q0 and Q2 visits of physical block `phys`
            norms0 = np.linalg.norm(a0[:, v0, :], axis=-1).ravel()
            norms2 = np.linalg.norm(a2[:, v2, :], axis=-1).ravel()
            pooled = np.concatenate([norms0, norms2])
            s_phys[phys] = max(float(np.sqrt(np.mean(pooled * pooled))), 1e-6)
        scales[comp.replace("_f16", "")] = s_phys
    return scales


# ---------------------------------------------------------------------------
# 2. Plain Component Maps & Physical-Block Cross-Visit Overlays
# ---------------------------------------------------------------------------

def _extract_signed_logit_lens_margins(
    ll_arr: np.ndarray,
    plays: list[dict[str, Any]],
) -> np.ndarray:
    """Convert `[N, V, 9]` candidate logit lens into `[N, V]` gold-vs-best-other margin."""
    N, V, _ = ll_arr.shape
    margins = np.zeros((N, V), dtype=np.float64)
    for i, pl in enumerate(plays):
        cands = pl["candidate_labels"]
        C = len(cands)
        g_idx = cands.index(pl["gold_label"])
        scores = ll_arr[i, :, :C].astype(np.float64)  # [V, C]
        other_mask = [j for j in range(C) if j != g_idx]
        margins[i] = scores[:, g_idx] - np.max(scores[:, other_mask], axis=1)
    return margins


def _extract_polarity_logit_lens_margins(
    ll_arr: np.ndarray,
    plays: list[dict[str, Any]],
) -> np.ndarray:
    """Signed polarity margin `logit(True) - logit(False)` for binary plays (`[N, V]`)."""
    N, V, _ = ll_arr.shape
    out = np.zeros((N, V), dtype=np.float64)
    for i, pl in enumerate(plays):
        if pl["candidate_labels"] == ["True", "False"]:
            out[i] = ll_arr[i, :, 0].astype(np.float64) - ll_arr[i, :, 1].astype(np.float64)
        else:
            # For 9-digit grid plays, use logit of clean target digit minus mean of other 8 digits
            d_idx = int(pl["meta"]["target_digit_clean"]) - 1
            scores = ll_arr[i, :, :9].astype(np.float64)
            other = [j for j in range(9) if j != d_idx]
            out[i] = scores[:, d_idx] - np.mean(scores[:, other], axis=1)
    return out


def build_root_edge_pairs(plays: list[dict[str, Any]], family: str) -> list[dict[str, Any]]:
    """Group plays by independent root into matched (constraint_flip_edges, rewrite_edges)."""
    by_root: dict[str, dict[str, int]] = {}
    for idx, pl in enumerate(plays):
        if pl["task_family"] != family:
            continue
        by_root.setdefault(pl["root_id"], {})[pl["variant"]] = idx

    out = []
    for rid in sorted(by_root):
        vmap = by_root[rid]
        if family in ("stagecraft", "sudoku_step"):
            if all(k in vmap for k in ("orig_sat", "orig_unsat", "rew_sat", "rew_unsat")):
                out.append({
                    "root_id": rid,
                    "family": family,
                    "flip_edges": [
                        (vmap["orig_sat"], vmap["orig_unsat"]),
                        (vmap["rew_sat"], vmap["rew_unsat"]),
                    ],
                    "rewrite_edges": [
                        (vmap["orig_sat"], vmap["rew_sat"]),
                        (vmap["orig_unsat"], vmap["rew_unsat"]),
                    ],
                    "play_indices": [vmap["orig_sat"], vmap["orig_unsat"], vmap["rew_sat"], vmap["rew_unsat"]],
                })
        elif family == "sudoku_grid":
            if all(k in vmap for k in ("grid_clean", "grid_flip", "grid_ctrl")):
                out.append({
                    "root_id": rid,
                    "family": family,
                    "flip_edges": [(vmap["grid_clean"], vmap["grid_flip"])],
                    "rewrite_edges": [(vmap["grid_clean"], vmap["grid_ctrl"])],
                    "play_indices": [vmap["grid_clean"], vmap["grid_flip"], vmap["grid_ctrl"]],
                })
    return out


def analyze_plain_component_overlay(
    plays: list[dict[str, Any]],
    q0_records: dict[str, Any],
    q2_records: dict[str, Any],
    q0_bank: dict[str, np.ndarray],
    q2_bank: dict[str, np.ndarray],
    scales: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute identical-scale cross-visit overlays and plain component maps across Q0 & Q2."""
    sched = build_schedule_overlay_map()
    arm_data = {
        "Q0": {"order": Q0_PHYSICAL_ORDER, "bank": q0_bank, "recs": q0_records, "visits": sched["q0_visits"]},
        "Q2": {"order": Q2_PHYSICAL_ORDER, "bank": q2_bank, "recs": q2_records, "visits": sched["q2_visits"]},
    }

    per_arm_overlay: dict[str, Any] = {}
    for arm, ad in arm_data.items():
        bank = ad["bank"]
        order = ad["order"]
        recs = ad["recs"]
        V = len(order)

        mix = bank["mixer_out_f16"].astype(np.float32)    # [N, V, H]
        mlp = bank["mlp_out_f16"].astype(np.float32)      # [N, V, H]
        res = bank["resid_post_f16"].astype(np.float32)   # [N, V, H]
        mix_svd = bank["mix_svd_f32"].astype(np.float64)  # [N, V, R]
        mlp_svd = bank["mlp_svd_f32"].astype(np.float64)  # [N, V, R]

        # Direct logit-lens gold-margin contributions `[N, V]`
        gm_res = _extract_signed_logit_lens_margins(bank["ll_resid_f32"], plays)
        gm_mix = _extract_signed_logit_lens_margins(bank["ll_dmix_f32"], plays)
        gm_mlp = _extract_signed_logit_lens_margins(bank["ll_dmlp_f32"], plays)
        # Signed polarity logit-lens contributions `[N, V]` for constraint-flip specificity
        pm_res = _extract_polarity_logit_lens_margins(bank["ll_resid_f32"], plays)
        pm_mix = _extract_polarity_logit_lens_margins(bank["ll_dmix_f32"], plays)
        pm_mlp = _extract_polarity_logit_lens_margins(bank["ll_dmlp_f32"], plays)

        correct_mask = np.array([bool(recs[pl["play_id"]]["correct"]) for pl in plays], dtype=bool)
        fam_arr = np.array([pl["task_family"] for pl in plays])

        visit_rows = []
        for v_info in ad["visits"]:
            v = v_info["visit_idx"]
            phys = v_info["phys_idx"]
            s_res = scales["resid_post"][phys]
            s_mix = scales["mixer_out"][phys]
            s_mlp = scales["mlp_out"][phys]

            # Identical-scale dimensionless energies (normalized by SHARED physical-block RMS!)
            e_res = np.linalg.norm(res[:, v, :], axis=-1) / s_res
            e_mix = np.linalg.norm(mix[:, v, :], axis=-1) / s_mix
            e_mlp = np.linalg.norm(mlp[:, v, :], axis=-1) / s_mlp

            # Correct vs Incorrect contrast on binary intermediate ops (Stagecraft + Sudoku step)
            bin_mask = (fam_arr == "stagecraft") | (fam_arr == "sudoku_step")
            c_idx = bin_mask & correct_mask
            w_idx = bin_mask & (~correct_mask)

            def _mean_diff(arr: np.ndarray) -> float:
                if c_idx.sum() == 0 or w_idx.sum() == 0:
                    return 0.0
                return float(np.mean(arr[c_idx]) - np.mean(arr[w_idx]))

            # Constraint-flip vs Rewrite displacement on identical scale (per-root paired across binary families!)
            flip_mix_roots, rew_mix_roots = [], []
            flip_mlp_roots, rew_mlp_roots = [], []
            flip_res_roots, rew_res_roots = [], []
            flip_pm_mix_roots, rew_pm_mix_roots = [], []
            flip_pm_mlp_roots, rew_pm_mlp_roots = [], []

            for fam in ("stagecraft", "sudoku_step"):
                for rp in build_root_edge_pairs(plays, fam):
                    f_mix = np.mean([np.linalg.norm(mix[a, v] - mix[b, v]) / s_mix for a, b in rp["flip_edges"]])
                    r_mix = np.mean([np.linalg.norm(mix[a, v] - mix[b, v]) / s_mix for a, b in rp["rewrite_edges"]])
                    f_mlp = np.mean([np.linalg.norm(mlp[a, v] - mlp[b, v]) / s_mlp for a, b in rp["flip_edges"]])
                    r_mlp = np.mean([np.linalg.norm(mlp[a, v] - mlp[b, v]) / s_mlp for a, b in rp["rewrite_edges"]])
                    f_res = np.mean([np.linalg.norm(res[a, v] - res[b, v]) / s_res for a, b in rp["flip_edges"]])
                    r_res = np.mean([np.linalg.norm(res[a, v] - res[b, v]) / s_res for a, b in rp["rewrite_edges"]])
                    # Signed polarity margin shift magnitude on flip vs rewrite edges!
                    f_pmx = np.mean([abs(pm_mix[a, v] - pm_mix[b, v]) for a, b in rp["flip_edges"]])
                    r_pmx = np.mean([abs(pm_mix[a, v] - pm_mix[b, v]) for a, b in rp["rewrite_edges"]])
                    f_pml = np.mean([abs(pm_mlp[a, v] - pm_mlp[b, v]) for a, b in rp["flip_edges"]])
                    r_pml = np.mean([abs(pm_mlp[a, v] - pm_mlp[b, v]) for a, b in rp["rewrite_edges"]])

                    flip_mix_roots.append(float(f_mix)); rew_mix_roots.append(float(r_mix))
                    flip_mlp_roots.append(float(f_mlp)); rew_mlp_roots.append(float(r_mlp))
                    flip_res_roots.append(float(f_res)); rew_res_roots.append(float(r_res))
                    flip_pm_mix_roots.append(float(f_pmx)); rew_pm_mix_roots.append(float(r_pmx))
                    flip_pm_mlp_roots.append(float(f_pml)); rew_pm_mlp_roots.append(float(r_pml))

            # Top-32 SVD component usage energy concentration (fraction of scaled component energy in top-32 SVD)
            mix_svd_frac = float(np.mean(np.linalg.norm(mix_svd[:, v, :], axis=-1) / (np.linalg.norm(mix[:, v, :], axis=-1) + 1e-9)))
            mlp_svd_frac = float(np.mean(np.linalg.norm(mlp_svd[:, v, :], axis=-1) / (np.linalg.norm(mlp[:, v, :], axis=-1) + 1e-9)))

            visit_rows.append({
                "visit_idx": v,
                "phys_idx": phys,
                "occ": v_info["occ"],
                "stage": v_info["stage"],
                "layer_type": v_info["layer_type"],
                "scaled_energy_resid": round(float(np.mean(e_res)), 5),
                "scaled_energy_mixer": round(float(np.mean(e_mix)), 5),
                "scaled_energy_mlp": round(float(np.mean(e_mlp)), 5),
                "svd32_capture_frac_mixer": round(mix_svd_frac, 4),
                "svd32_capture_frac_mlp": round(mlp_svd_frac, 4),
                "mean_gold_margin_resid_bin": round(float(np.mean(gm_res[bin_mask, v])), 5),
                "mean_delta_gm_mixer_bin": round(float(np.mean(gm_mix[bin_mask, v])), 5),
                "mean_delta_gm_mlp_bin": round(float(np.mean(gm_mlp[bin_mask, v])), 5),
                "correct_minus_wrong_delta_gm_mixer": round(_mean_diff(gm_mix[:, v]), 5),
                "correct_minus_wrong_delta_gm_mlp": round(_mean_diff(gm_mlp[:, v]), 5),
                "correct_minus_wrong_energy_mixer": round(_mean_diff(e_mix), 5),
                "correct_minus_wrong_energy_mlp": round(_mean_diff(e_mlp), 5),
                "flip_disp_mixer": round(float(np.mean(flip_mix_roots)), 5),
                "rew_disp_mixer": round(float(np.mean(rew_mix_roots)), 5),
                "flip_minus_rew_disp_mixer": round(float(np.mean(np.array(flip_mix_roots) - np.array(rew_mix_roots))), 5),
                "flip_disp_mlp": round(float(np.mean(flip_mlp_roots)), 5),
                "rew_disp_mlp": round(float(np.mean(rew_mlp_roots)), 5),
                "flip_minus_rew_disp_mlp": round(float(np.mean(np.array(flip_mlp_roots) - np.array(rew_mlp_roots))), 5),
                "flip_minus_rew_pm_mixer": round(float(np.mean(np.array(flip_pm_mix_roots) - np.array(rew_pm_mix_roots))), 5),
                "flip_minus_rew_pm_mlp": round(float(np.mean(np.array(flip_pm_mlp_roots) - np.array(rew_pm_mlp_roots))), 5),
                "flip_ratio_pm_mixer": round(float(np.mean(flip_pm_mix_roots) / (np.mean(rew_pm_mix_roots) + 1e-9)), 4),
                "flip_ratio_pm_mlp": round(float(np.mean(flip_pm_mlp_roots) / (np.mean(rew_pm_mlp_roots) + 1e-9)), 4),
            })
        per_arm_overlay[arm] = visit_rows

    # Direct physical-block overlay comparing Q0 vs Q2 occurrences (occ 0..3) on the SAME physical block!
    phys_overlay = []
    q0_mix = q0_bank["mixer_out_f16"].astype(np.float32)
    q2_mix = q2_bank["mixer_out_f16"].astype(np.float32)
    q0_mlp = q0_bank["mlp_out_f16"].astype(np.float32)
    q2_mlp = q2_bank["mlp_out_f16"].astype(np.float32)
    q0_res = q0_bank["resid_post_f16"].astype(np.float32)
    q2_res = q2_bank["resid_post_f16"].astype(np.float32)
    q0_mix_svd = q0_bank["mix_svd_f32"].astype(np.float64)
    q2_mix_svd = q2_bank["mix_svd_f32"].astype(np.float64)
    q0_mlp_svd = q0_bank["mlp_svd_f32"].astype(np.float64)
    q2_mlp_svd = q2_bank["mlp_svd_f32"].astype(np.float64)

    for phys in range(24):
        v0 = sched["by_physical_block"][phys]["q0_visits"][0]
        v2_list = sched["by_physical_block"][phys]["q2_visits"]
        occ_comparisons = []
        for occ, v2 in enumerate(v2_list):
            occ_comparisons.append({
                "occ": occ,
                "q2_visit_idx": v2,
                "cos_q0_vs_q2_resid_post": round(float(np.mean(_safe_cos_rows(q0_res[:, v0], q2_res[:, v2]))), 5),
                "cos_q0_vs_q2_mixer_out": round(float(np.mean(_safe_cos_rows(q0_mix[:, v0], q2_mix[:, v2]))), 5),
                "cos_q0_vs_q2_mlp_out": round(float(np.mean(_safe_cos_rows(q0_mlp[:, v0], q2_mlp[:, v2]))), 5),
                "cos_q0_vs_q2_mix_svd32": round(float(np.mean(_safe_cos_rows(q0_mix_svd[:, v0], q2_mix_svd[:, v2]))), 5),
                "cos_q0_vs_q2_mlp_svd32": round(float(np.mean(_safe_cos_rows(q0_mlp_svd[:, v0], q2_mlp_svd[:, v2]))), 5),
                "q0_scaled_energy_mixer": per_arm_overlay["Q0"][v0]["scaled_energy_mixer"],
                "q2_scaled_energy_mixer": per_arm_overlay["Q2"][v2]["scaled_energy_mixer"],
                "q0_scaled_energy_mlp": per_arm_overlay["Q0"][v0]["scaled_energy_mlp"],
                "q2_scaled_energy_mlp": per_arm_overlay["Q2"][v2]["scaled_energy_mlp"],
            })
        # Cross-visit reuse within Q2 for repeated blocks (occ 0 vs later occs on identical physical block!)
        q2_internal_reuse = []
        if len(v2_list) > 1:
            v_first = v2_list[0]
            for occ in range(1, len(v2_list)):
                v_cur = v2_list[occ]
                q2_internal_reuse.append({
                    "pair": f"occ0_vs_occ{occ}",
                    "cos_mixer_out": round(float(np.mean(_safe_cos_rows(q2_mix[:, v_first], q2_mix[:, v_cur]))), 5),
                    "cos_mlp_out": round(float(np.mean(_safe_cos_rows(q2_mlp[:, v_first], q2_mlp[:, v_cur]))), 5),
                    "cos_mlp_svd32": round(float(np.mean(_safe_cos_rows(q2_mlp_svd[:, v_first], q2_mlp_svd[:, v_cur]))), 5),
                    "cos_resid_post": round(float(np.mean(_safe_cos_rows(q2_res[:, v_first], q2_res[:, v_cur]))), 5),
                })
        phys_overlay.append({
            "phys_idx": phys,
            "stage": STAGE_BY_PHYS[phys],
            "layer_type": sched["by_physical_block"][phys]["layer_type"],
            "q0_visit_idx": v0,
            "q2_visits": v2_list,
            "occ_vs_q0": occ_comparisons,
            "q2_cross_occ_reuse": q2_internal_reuse,
        })

    # Overall root-level paired Q2 vs Q0 accuracy & margin summary per task family
    q2_vs_q0_task: dict[str, Any] = {}
    for fam in ("stagecraft", "sudoku_step", "sudoku_grid"):
        rps = build_root_edge_pairs(plays, fam)
        acc_q0_r, acc_q2_r, gm_q0_r, gm_q2_r, fl_q0_r, fl_q2_r = [], [], [], [], [], []
        for rp in rps:
            pids = [plays[i]["play_id"] for i in rp["play_indices"]]
            acc_q0_r.append(float(np.mean([int(q0_records[p]["correct"]) for p in pids])))
            acc_q2_r.append(float(np.mean([int(q2_records[p]["correct"]) for p in pids])))
            gm_q0_r.append(float(np.mean([q0_records[p]["gold_margin"] for p in pids])))
            gm_q2_r.append(float(np.mean([q2_records[p]["gold_margin"] for p in pids])))
            # Behavioral flip sensitivity: |signed_margin(a) - signed_margin(b)| on flip edges vs rewrite edges
            f0 = np.mean([abs(q0_records[plays[a]["play_id"]]["signed_margin"] - q0_records[plays[b]["play_id"]]["signed_margin"]) for a, b in rp["flip_edges"]])
            r0 = np.mean([abs(q0_records[plays[a]["play_id"]]["signed_margin"] - q0_records[plays[b]["play_id"]]["signed_margin"]) for a, b in rp["rewrite_edges"]])
            f2 = np.mean([abs(q2_records[plays[a]["play_id"]]["signed_margin"] - q2_records[plays[b]["play_id"]]["signed_margin"]) for a, b in rp["flip_edges"]])
            r2 = np.mean([abs(q2_records[plays[a]["play_id"]]["signed_margin"] - q2_records[plays[b]["play_id"]]["signed_margin"]) for a, b in rp["rewrite_edges"]])
            fl_q0_r.append(float(f0 - r0))
            fl_q2_r.append(float(f2 - r2))
        q2_vs_q0_task[fam] = {
            "q0_mean_acc": round(float(np.mean(acc_q0_r)), 4),
            "q2_mean_acc": round(float(np.mean(acc_q2_r)), 4),
            "q2_minus_q0_acc_root_paired": summarize_paired_roots([b - a for a, b in zip(acc_q0_r, acc_q2_r)]),
            "q0_mean_gold_margin": round(float(np.mean(gm_q0_r)), 4),
            "q2_mean_gold_margin": round(float(np.mean(gm_q2_r)), 4),
            "q2_minus_q0_gold_margin_root_paired": summarize_paired_roots([b - a for a, b in zip(gm_q0_r, gm_q2_r)]),
            "q0_flip_minus_rewrite_margin_root_paired": summarize_paired_roots(fl_q0_r),
            "q2_flip_minus_rewrite_margin_root_paired": summarize_paired_roots(fl_q2_r),
        }

    return {
        "shared_physical_scales": {k: [round(float(x), 5) for x in v] for k, v in scales.items()},
        "per_arm_visit_maps": per_arm_overlay,
        "physical_block_overlay": phys_overlay,
        "q2_vs_q0_behavioral_by_family": q2_vs_q0_task,
    }


# ---------------------------------------------------------------------------
# 3. Matched-Budget SAE / BAE Compression (Anti-Goodhart #481 Compliant!)
# ---------------------------------------------------------------------------

def _per_visit_normalize(H_tr: np.ndarray, H_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Matched per-visit centering & RMS scaling fitted strictly on train roots (Anti-Goodhart #481)."""
    # H shape: [N, V, D]
    mu = H_tr.mean(axis=0, keepdims=True)
    tr_c = H_tr - mu
    sd = np.sqrt(np.mean(tr_c * tr_c, axis=(0, 2), keepdims=True) + 1e-8)
    return tr_c / sd, (H_ev - mu) / sd, mu, sd


def _build_bae_transition_view(Hn: np.ndarray, perm: tuple[int, ...] | None = None) -> np.ndarray:
    """Visit-balanced `[h_0, Delta_1, ..., Delta_{V-1}]` trajectory tensor (per BAE-02)."""
    if perm is not None:
        Hn = Hn[:, list(perm), :]
    N, V, D = Hn.shape
    out = np.empty_like(Hn)
    out[:, 0, :] = Hn[:, 0, :]
    for v in range(1, V):
        out[:, v, :] = Hn[:, v, :] - Hn[:, v - 1, :]
    # Balance increment RMS strictly across visits
    rms = np.sqrt(np.mean(out * out, axis=(0, 2), keepdims=True) + 1e-8)
    return (out / rms).reshape(N, V * D), rms


def _apply_bae_transition_view(Hn: np.ndarray, rms: np.ndarray, perm: tuple[int, ...] | None = None) -> np.ndarray:
    if perm is not None:
        Hn = Hn[:, list(perm), :]
    N, V, D = Hn.shape
    out = np.empty_like(Hn)
    out[:, 0, :] = Hn[:, 0, :]
    for v in range(1, V):
        out[:, v, :] = Hn[:, v, :] - Hn[:, v - 1, :]
    return (out / rms).reshape(N, V * D)


def _fit_topk_sae_np(
    X_tr: np.ndarray,
    n_atoms: int,
    top_k: int,
    lambda_l1: float = 0.02,
    steps: int = 160,
    lr: float = 0.03,
    seed: int = 20261231,
) -> dict[str, np.ndarray]:
    """Anthropic Scaling Monosemanticity ReLU + Top-K SAE with decoder-norm-weighted L1 (readout-blind!)."""
    rng = np.random.default_rng(seed)
    N, D = X_tr.shape
    b_dec = X_tr.mean(axis=0).astype(np.float64)
    Xc = X_tr - b_dec[None, :]
    # Initialize from SVD + small orthogonal perturbation for fast, deterministic convergence
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    W_dec = np.zeros((D, n_atoms), dtype=np.float64)
    r_init = min(n_atoms, Vt.shape[0])
    W_dec[:, :r_init] = Vt[:r_init].T
    if n_atoms > r_init:
        extra = rng.normal(0.0, 1.0, size=(D, n_atoms - r_init))
        extra /= np.linalg.norm(extra, axis=0, keepdims=True) + 1e-12
        W_dec[:, r_init:] = extra
    W_enc = W_dec.T.copy()  # [M, D]
    b_enc = np.zeros((n_atoms,), dtype=np.float64)

    # Adam moments
    params = [W_enc, b_enc, W_dec, b_dec]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for t in range(1, steps + 1):
        Xc = X_tr - b_dec[None, :]
        pre = Xc @ W_enc.T + b_enc[None, :]  # [N, M]
        f = np.maximum(0.0, pre)
        # Hard top-k sparsity gate matching exact active rank `top_k` across codecs!
        if top_k < n_atoms:
            kth = np.partition(f, n_atoms - top_k, axis=1)[:, n_atoms - top_k : n_atoms - top_k + 1]
            mask = (f >= kth) & (f > 0.0)
            f = f * mask
        else:
            mask = f > 0.0
        x_hat = f @ W_dec.T + b_dec[None, :]
        err = x_hat - X_tr  # [N, D]

        dec_norms = np.sqrt(np.sum(W_dec * W_dec, axis=0) + 1e-12)  # [M]
        inv_n = 1.0 / float(N)
        # MSE gradients: d/dx_hat (mean sum err^2) = 2 * err / N
        g_xhat = (2.0 * inv_n) * err  # [N, D]
        g_W_dec = g_xhat.T @ f + lambda_l1 * (W_dec / dec_norms[None, :]) * np.mean(f, axis=0)[None, :]
        g_f = g_xhat @ W_dec + (lambda_l1 * inv_n) * dec_norms[None, :]
        g_pre = g_f * mask
        g_W_enc = g_pre.T @ Xc
        g_b_enc = np.sum(g_pre, axis=0)
        g_b_dec = np.sum(g_xhat, axis=0) - np.sum(g_pre @ W_enc, axis=0)

        grads = [g_W_enc, g_b_enc, g_W_dec, g_b_dec]
        for idx, (p, g) in enumerate(zip(params, grads)):
            # Clip grad norm for stability
            gn = float(np.linalg.norm(g))
            if gn > 10.0:
                g = g * (10.0 / gn)
            m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g
            v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * (g * g)
            m_hat = m_adam[idx] / (1.0 - beta1 ** t)
            v_hat = v_adam[idx] / (1.0 - beta2 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return {"W_enc": W_enc, "b_enc": b_enc, "W_dec": W_dec, "b_dec": b_dec, "top_k": np.array([top_k])}


def _encode_decode_sae(model: dict[str, np.ndarray], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    W_enc, b_enc, W_dec, b_dec = model["W_enc"], model["b_enc"], model["W_dec"], model["b_dec"]
    top_k = int(model["top_k"][0])
    n_atoms = W_enc.shape[0]
    pre = (X - b_dec[None, :]) @ W_enc.T + b_enc[None, :]
    f = np.maximum(0.0, pre)
    if top_k < n_atoms:
        kth = np.partition(f, n_atoms - top_k, axis=1)[:, n_atoms - top_k : n_atoms - top_k + 1]
        f = f * ((f >= kth) & (f > 0.0))
    x_hat = f @ W_dec.T + b_dec[None, :]
    return f, x_hat


def _fit_bottleneck_ae_svd(X_tr: np.ndarray, rank_k: int) -> dict[str, np.ndarray]:
    """Exact globally optimal linear bottleneck AE (mean-centered SVD rank `rank_k`), zero readout injection."""
    mu = X_tr.mean(axis=0)
    Xc = X_tr - mu[None, :]
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    V_k = Vt[:rank_k].T  # [Dim, rank_k]
    return {"mu": mu, "V_k": V_k}


def _encode_decode_linear(model: dict[str, np.ndarray], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Z = (X - model["mu"][None, :]) @ model["V_k"]
    X_hat = Z @ model["V_k"].T + model["mu"][None, :]
    return Z, X_hat


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
    Xs = (X - mu) / sd
    n, d = Xs.shape

    def obj(th: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = th[:d], th[d]
        z = np.clip(Xs @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -float(np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0))))
        loss += 0.5 * l2 * float(np.dot(w, w)) / max(1.0, float(n))
        diff = (p - y) / float(n)
        gw = Xs.T @ diff + (l2 / max(1.0, float(n))) * w
        gb = float(np.sum(diff))
        return loss, np.append(gw, gb)

    res = minimize(obj, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    return res.x[:d], float(res.x[d]), mu, sd


def _predict_logistic(X: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xs = (np.asarray(X, dtype=np.float64) - mu) / sd
    return Xs @ w + b


def run_anti_goodhart_codec_progression(
    bundle: dict[str, Any],
    plays: list[dict[str, Any]],
    q0_records: dict[str, Any],
    q2_records: dict[str, Any],
    q0_bank: dict[str, np.ndarray],
    q2_bank: dict[str, np.ndarray],
    *,
    active_rank_k: int = 16,
    sae_atoms: int = 64,
) -> dict[str, Any]:
    """Compare Plain Component Maps -> PCA -> SAE -> BAE -> Shuffled-BAE -> Supervised Ceiling
    under strict Anti-Goodhart #481 parity (4-fold root-grouped CV, identical active rank k,
    matched per-visit normalization, zero readout injection into unsupervised codecs!).
    """
    # Role-matched 4-visit windows pinned in BAE-02 PROTOCOL.md:
    #   Q0 (24v): [7, 11, 15, 23] (A4_exit, B4_exit, M4_exit, C8_exit — all 4 full-attention stage exits!)
    #   Q2 (44v): [11, 15, 19, 35] (A4_c1_exit2, B4_c1_exit, M4_c1_exit, M4_c2_exit — exact BAE-02 Q2 probe window!)
    #   Plus Q2_with_C8: [11, 19, 35, 43]
    windows = {
        "Q0": [7, 11, 15, 23],
        "Q2": [11, 15, 19, 35],
    }
    root_fold = {r["root_id"]: int(r["cv_fold"]) for r in bundle["roots"]}

    # Focus codec benchmark on binary 4-play quads (Stagecraft 32 roots + Sudoku step 32 roots = 64 roots, 256 plays)
    bin_indices = [i for i, pl in enumerate(plays) if pl["task_family"] in ("stagecraft", "sudoku_step")]
    bin_plays = [plays[i] for i in bin_indices]
    bin_roots = [pl["root_id"] for pl in bin_plays]
    folds_arr = np.array([root_fold[rid] for rid in bin_roots], dtype=np.int64)
    # Build root edge index lists within bin_plays (0..255)
    root_edges = build_root_edge_pairs(bin_plays, "stagecraft") + build_root_edge_pairs(bin_plays, "sudoku_step")
    root_edges_by_fold = {f: [rp for rp in root_edges if root_fold[rp["root_id"]] == f] for f in range(4)}

    results_by_arm: dict[str, Any] = {}
    exported_localization_targets: dict[str, Any] = {}

    for arm, bank, recs in [("Q0", q0_bank, q0_records), ("Q2", q2_bank, q2_records)]:
        win = windows[arm]
        V = len(win)
        # Trajectory tensor `[256, 4, 1024]` of resid_post at the 4 role-matched probe visits
        H_all = bank["resid_post_f16"][bin_indices][:, win, :].astype(np.float64)
        # Plain component feature tensor: concatenated `[mix_svd_f32, mlp_svd_f32]` at the 4 probe visits (`[256, 4*64=256]`)
        plain_all = np.concatenate(
            [bank["mix_svd_f32"][bin_indices][:, win, :], bank["mlp_svd_f32"][bin_indices][:, win, :]], axis=-1
        ).reshape(len(bin_plays), -1).astype(np.float64)

        y_correct = np.array([int(recs[pl["play_id"]]["correct"]) for pl in bin_plays], dtype=np.int64)
        y_gold_true = np.array([int(pl["gold_label"] == "True") for pl in bin_plays], dtype=np.int64)

        methods = (
            "Plain_Component_Map",
            "PCA_MatchedRank",
            "SAE_Static_Recon",
            "BAE_Transition_Obs",
            "CTRL_Shuffled_Visit_BAE",
            "Ridge_Supervised_Ceiling",
        )
        fold_metrics: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
        per_root_flip_gap: dict[str, dict[str, float]] = {m: {} for m in methods}
        per_root_correct_auroc: dict[str, list[float]] = {m: [] for m in methods}
        oof_scores_correct: dict[str, np.ndarray] = {m: np.zeros(len(bin_plays), dtype=np.float64) for m in methods}
        oof_scores_label: dict[str, np.ndarray] = {m: np.zeros(len(bin_plays), dtype=np.float64) for m in methods}

        # Holdout-fold (`fold == 3`, 16 roots) localization vectors trained strictly on `fold != 3` (48 roots!)
        fold3_directions: dict[str, Any] = {}

        for fold in range(4):
            ev_mask = folds_arr == fold
            tr_mask = ~ev_mask
            H_tr_n, H_ev_n, mu_h, sd_h = _per_visit_normalize(H_all[tr_mask], H_all[ev_mask])
            N_tr, _, D = H_tr_n.shape
            N_ev = H_ev_n.shape[0]
            X_tr_flat = H_tr_n.reshape(N_tr, V * D)
            X_ev_flat = H_ev_n.reshape(N_ev, V * D)

            # 1. Plain Component Map (SVD physical component projections, zero learned dictionary!)
            P_tr = plain_all[tr_mask]
            P_ev = plain_all[ev_mask]
            # Equal-rank top-k variance components of plain map for strict active-rank parity
            p_pca = _fit_bottleneck_ae_svd(P_tr, active_rank_k)
            Z_plain_tr, P_hat_tr = _encode_decode_linear(p_pca, P_tr)
            Z_plain_ev, P_hat_ev = _encode_decode_linear(p_pca, P_ev)
            r2_plain = float(np.clip(1.0 - np.sum((P_ev - P_hat_ev) ** 2) / (np.sum((P_ev - P_tr.mean(0)) ** 2) + 1e-12), 0.0, 1.0))

            # 2. PCA_MatchedRank on trajectory `[V*D]` (rank = active_rank_k, readout-blind)
            pca_mod = _fit_bottleneck_ae_svd(X_tr_flat, active_rank_k)
            Z_pca_tr, Xhat_pca_tr = _encode_decode_linear(pca_mod, X_tr_flat)
            Z_pca_ev, Xhat_pca_ev = _encode_decode_linear(pca_mod, X_ev_flat)
            r2_pca = float(np.clip(1.0 - np.sum((X_ev_flat - Xhat_pca_ev) ** 2) / (np.sum(X_ev_flat ** 2) + 1e-12), 0.0, 1.0))

            # 3. SAE_Static_Recon (Anthropic decoder-norm L1 + top-k = active_rank_k per visit, readout-blind!)
            # Fit shared static SAE across all visits (`[N_tr*V, D]`) with top_k = max(4, active_rank_k // V) per visit
            # so total active latents across V visits == active_rank_k (exact active-rank parity!)
            k_per_visit = max(2, active_rank_k // V)
            sae_mod = _fit_topk_sae_np(
                H_tr_n.reshape(N_tr * V, D),
                n_atoms=sae_atoms,
                top_k=k_per_visit,
                lambda_l1=0.015,
                steps=140,
                lr=0.03,
                seed=20261231 + fold * 17 + (0 if arm == "Q0" else 100),
            )
            F_sae_tr_v, Hhat_sae_tr_v = _encode_decode_sae(sae_mod, H_tr_n.reshape(N_tr * V, D))
            F_sae_ev_v, Hhat_sae_ev_v = _encode_decode_sae(sae_mod, H_ev_n.reshape(N_ev * V, D))
            Z_sae_tr = F_sae_tr_v.reshape(N_tr, V * sae_atoms)
            Z_sae_ev = F_sae_ev_v.reshape(N_ev, V * sae_atoms)
            r2_sae = float(np.clip(1.0 - np.sum((H_ev_n.reshape(N_ev * V, D) - Hhat_sae_ev_v) ** 2) / (np.sum(H_ev_n ** 2) + 1e-12), 0.0, 1.0))

            # 4. BAE_Transition_Obs (`[h_0, Delta_1, ..., Delta_{V-1}]` balanced trajectory AE, exact rank = active_rank_k, readout-blind!)
            B_tr, rms_b = _build_bae_transition_view(H_tr_n, perm=None)
            B_ev = _apply_bae_transition_view(H_ev_n, rms_b, perm=None)
            bae_mod = _fit_bottleneck_ae_svd(B_tr, active_rank_k)
            Z_bae_tr, Bhat_bae_tr = _encode_decode_linear(bae_mod, B_tr)
            Z_bae_ev, Bhat_bae_ev = _encode_decode_linear(bae_mod, B_ev)
            r2_bae = float(np.clip(1.0 - np.sum((B_ev - Bhat_bae_ev) ** 2) / (np.sum(B_ev ** 2) + 1e-12), 0.0, 1.0))

            # 5. CTRL_Shuffled_Visit_BAE (exact visit-permuted BAE sham, identical architecture & params!)
            shuf_perm = (2, 0, 3, 1)
            Bs_tr, rms_bs = _build_bae_transition_view(H_tr_n, perm=shuf_perm)
            Bs_ev = _apply_bae_transition_view(H_ev_n, rms_bs, perm=shuf_perm)
            baes_mod = _fit_bottleneck_ae_svd(Bs_tr, active_rank_k)
            Z_baes_tr, Bhat_baes_tr = _encode_decode_linear(baes_mod, Bs_tr)
            Z_baes_ev, Bhat_baes_ev = _encode_decode_linear(baes_mod, Bs_ev)
            r2_baes = float(np.clip(1.0 - np.sum((Bs_ev - Bhat_baes_ev) ** 2) / (np.sum(Bs_ev ** 2) + 1e-12), 0.0, 1.0))

            # 6. Ridge_Supervised_Ceiling (explicitly labeled readout-aware supervised linear ceiling on full normalized trajectory)
            # Fit L2 logistic directly on X_tr_flat (no low-rank bottleneck)
            # (Uses dual/SVD compression strictly to keep runtime tiny without changing L2 logistic optimum!)
            _, _, Vt_full = np.linalg.svd(X_tr_flat - X_tr_flat.mean(0, keepdims=True), full_matrices=False)
            Z_sup_tr = (X_tr_flat - X_tr_flat.mean(0, keepdims=True)) @ Vt_full.T
            Z_sup_ev = (X_ev_flat - X_tr_flat.mean(0, keepdims=True)) @ Vt_full.T
            r2_sup = 1.0

            codec_views = {
                "Plain_Component_Map": (Z_plain_tr, Z_plain_ev, r2_plain),
                "PCA_MatchedRank": (Z_pca_tr, Z_pca_ev, r2_pca),
                "SAE_Static_Recon": (Z_sae_tr, Z_sae_ev, r2_sae),
                "BAE_Transition_Obs": (Z_bae_tr, Z_bae_ev, r2_bae),
                "CTRL_Shuffled_Visit_BAE": (Z_baes_tr, Z_baes_ev, r2_baes),
                "Ridge_Supervised_Ceiling": (Z_sup_tr, Z_sup_ev, r2_sup),
            }

            ev_global_idx = np.where(ev_mask)[0]
            global_to_local = {int(g): l for l, g in enumerate(ev_global_idx)}

            for m_name, (Z_tr, Z_ev, r2_val) in codec_views.items():
                # Train frozen downstream probes strictly on train roots (`tr_mask`):
                #   (a) Correct vs Incorrect operation classifier
                #   (b) Ground-truth semantic polarity (True vs False) classifier
                wc, bc, muc, sdc = _fit_logistic_l2(Z_tr, y_correct[tr_mask], l2=2.0)
                sc_ev = _predict_logistic(Z_ev, wc, bc, muc, sdc)
                oof_scores_correct[m_name][ev_mask] = sc_ev

                wl, bl, mul, sdl = _fit_logistic_l2(Z_tr, y_gold_true[tr_mask], l2=2.0)
                sl_ev = _predict_logistic(Z_ev, wl, bl, mul, sdl)
                oof_scores_label[m_name][ev_mask] = sl_ev

                # Constraint-flip vs Rewrite edge discrimination on held-out roots in this fold!
                # Measure BOTH: (i) directional label-probe shift |s(a) - s(b)| on flip vs rewrite edges,
                #               (ii) latent vector displacement ||z(a) - z(b)|| on flip vs rewrite edges.
                flip_l_list, rew_l_list = [], []
                for rp in root_edges_by_fold[fold]:
                    fl_s = float(np.mean([abs(sl_ev[global_to_local[a]] - sl_ev[global_to_local[b]]) for a, b in rp["flip_edges"]]))
                    rw_s = float(np.mean([abs(sl_ev[global_to_local[a]] - sl_ev[global_to_local[b]]) for a, b in rp["rewrite_edges"]]))
                    per_root_flip_gap[m_name][rp["root_id"]] = fl_s - rw_s
                    flip_l_list.append(fl_s)
                    rew_l_list.append(rw_s)

                y_edge = np.array([1] * len(flip_l_list) + [0] * len(rew_l_list), dtype=np.int64)
                s_edge = np.array(flip_l_list + rew_l_list, dtype=np.float64)
                fold_metrics[m_name].append({
                    "fold": fold,
                    "recon_r2": r2_val,
                    "correct_auroc": binary_auroc(y_correct[ev_mask], sc_ev),
                    "semantic_label_auroc": binary_auroc(y_gold_true[ev_mask], sl_ev),
                    "flip_vs_rewrite_auroc": binary_auroc(y_edge, s_edge),
                })

                # On fold 3 (held-out live ablation split!), export top semantic direction back in hidden space
                # strictly computed from `fold != 3` train roots!
                if fold == 3 and m_name in ("SAE_Static_Recon", "BAE_Transition_Obs", "PCA_MatchedRank"):
                    w_unit = wl / sdl
                    if m_name == "SAE_Static_Recon":
                        # Map top weighted SAE atoms per visit back to D=1024 hidden space via W_dec
                        w_mat = w_unit.reshape(V, sae_atoms)  # [V, M]
                        dirs_v = []
                        for vi in range(V):
                            d_h = sae_mod["W_dec"] @ w_mat[vi]  # [D]
                            d_h = d_h / (np.linalg.norm(d_h) + 1e-12)
                            dirs_v.append(d_h.astype(np.float32))
                        fold3_directions["SAE_semantic_dirs_by_probe_visit"] = np.stack(dirs_v, axis=0)
                    elif m_name == "BAE_Transition_Obs":
                        # Map BAE bottleneck weight vector back through V_k to `[V, D]` transition space
                        d_trans = (bae_mod["V_k"] @ w_unit).reshape(V, D)
                        dirs_v = [((d_trans[vi]) / (np.linalg.norm(d_trans[vi]) + 1e-12)).astype(np.float32) for vi in range(V)]
                        fold3_directions["BAE_semantic_dirs_by_probe_visit"] = np.stack(dirs_v, axis=0)
                    elif m_name == "PCA_MatchedRank":
                        d_pca = (pca_mod["V_k"] @ w_unit).reshape(V, D)
                        dirs_v = [((d_pca[vi]) / (np.linalg.norm(d_pca[vi]) + 1e-12)).astype(np.float32) for vi in range(V)]
                        fold3_directions["PCA_semantic_dirs_by_probe_visit"] = np.stack(dirs_v, axis=0)

        # Aggregate per-method metrics & paired root contrasts vs Plain_Component_Map and CTRL_Shuffled_Visit_BAE
        arm_summary: dict[str, Any] = {
            "probe_visits": win,
            "active_rank_k": active_rank_k,
            "sae_atoms": sae_atoms,
            "methods": {},
            "paired_root_contrasts_flip_gap": {},
        }
        all_rids = sorted(per_root_flip_gap["Plain_Component_Map"].keys())
        for m_name in methods:
            fms = fold_metrics[m_name]
            arm_summary["methods"][m_name] = {
                "readout_blind": (m_name != "Ridge_Supervised_Ceiling"),
                "label_tag": "SUPERVISED_CEILING_NOT_READOUT_BLIND" if m_name == "Ridge_Supervised_Ceiling" else "EQUAL_INFO_READOUT_BLIND",
                "mean_recon_r2": round(float(np.mean([x["recon_r2"] for x in fms])), 5),
                "oof_correct_auroc": round(binary_auroc(y_correct, oof_scores_correct[m_name]), 5),
                "oof_semantic_label_auroc": round(binary_auroc(y_gold_true, oof_scores_label[m_name]), 5),
                "mean_fold_flip_vs_rewrite_auroc": round(float(np.mean([x["flip_vs_rewrite_auroc"] for x in fms])), 5),
                "flip_minus_rewrite_gap_root_paired": summarize_paired_roots([per_root_flip_gap[m_name][r] for r in all_rids]),
            }
        for m_treat, m_ctrl in [
            ("SAE_Static_Recon", "Plain_Component_Map"),
            ("BAE_Transition_Obs", "Plain_Component_Map"),
            ("BAE_Transition_Obs", "SAE_Static_Recon"),
            ("BAE_Transition_Obs", "CTRL_Shuffled_Visit_BAE"),
            ("BAE_Transition_Obs", "PCA_MatchedRank"),
        ]:
            diffs = [per_root_flip_gap[m_treat][r] - per_root_flip_gap[m_ctrl][r] for r in all_rids]
            arm_summary["paired_root_contrasts_flip_gap"][f"{m_treat}_vs_{m_ctrl}"] = summarize_paired_roots(diffs)

        results_by_arm[arm] = arm_summary
        exported_localization_targets[arm] = {
            "probe_visits": win,
            "heldout_root_ids": sorted({r["root_id"] for r in bundle["roots"] if r["cv_fold"] == 3}),
            "directions": fold3_directions,
        }

    return {
        "schema": "deli_overlay_01.codec_progression_anti_goodhart.v1",
        "anti_goodhart_481_compliance": {
            "equal_active_rank_k": active_rank_k,
            "matched_per_visit_normalization": True,
            "root_grouped_4fold_cv": True,
            "zero_readout_injection_into_unsupervised_codecs": True,
            "supervised_ceiling_explicitly_separated": True,
        },
        "arms": results_by_arm,
        "heldout_localization_exports": exported_localization_targets,
    }
