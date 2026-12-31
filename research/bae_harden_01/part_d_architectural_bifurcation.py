#!/usr/bin/env python3
"""BAE-HARDEN-01 Part D: Architectural Bifurcation & Frozen Geometry Selector Audit.

Evaluates strictly PRESPECIFIED, FROZEN geometry selectors — with ZERO retrospective
threshold tuning — across all 4 looped/recurrent transformer architectures:
  1. Basil-1B (P2 R5^4 C7, #448 @ da63520f)
  2. Qwen3.5-0.8B (Stock / 30m_q1_ord / 30m_q2_ord, #449 @ a43a6731)
  3. Inkling-2-Mini (26B 3-pass AttRes [B1, B2], #450 @ af1bc525 + fresh BAE-HARDEN-01 Part C)
  4. Nanbeige4.2-3B (b82e54bd, native R=2 & macro R=4, #451 @ 28701db7)

Audits every frozen rule verbatim:
  - BAE-05 `predict_observer_regime` (@ 28701db7: `kurt_ctrD >= 15.0`, `trajectory_redundancy >= 1.8`,
    `conformal_log_std >= 0.30`, `rot_mean_angle_deg >= 15.0`)
  - Astra `BAE-CONFORMAL-01` prior forecast (@ 3036475f)
  - Astra `BAE-CONFORMAL-01` conditional ordinal rule & defect ablation (@ 3036475f / 28701db7)
  - Simple non-geometric baselines (`always_PCA`, `always_Dense`, `always_SAE`, `sparsity_only`)

Explicitly catalogues EVERY failure case, knife-edge sensitivity, prose-vs-code discrepancy,
and architectural non-transfer boundary rather than claiming a universal BAE law.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RECEIPTS_DIR = HERE / "receipts"

PIN_BASIL = "da63520fbf4af789da38ca18f725269663fd3712"
PIN_QWEN = "a43a67314de04ad2c67d409cde6724f998d4907e"
PIN_INKY = "af1bc52525befd5f9c1ffbb593944d2d3b7f1ede"
PIN_NANBEIGE = "28701db7c2bce37c0327fed25c236ce22366d0be"
PIN_ASTRA_PRED = "3036475f6bac6dfc85dc12ad0111d4031d8899f1"


def _git_json(rev: str, rel_path: str) -> Any:
    raw = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", f"{rev}:{rel_path}"],
        stderr=subprocess.PIPE,
    )
    return json.loads(raw.decode("utf-8"))


# =============================================================================
# Verbatim Frozen Selectors (ZERO retrospective threshold tuning!)
# =============================================================================


def frozen_bae05_predict_observer_regime(
    *,
    kurt_ctrD: float,
    trajectory_redundancy: float,
    conformal_log_std: float | None = None,
    rot_mean_angle_deg: float | None = None,
) -> dict[str, Any]:
    """Verbatim copy of `predict_observer_regime` from commit 28701db7 (NO threshold changes)."""
    if kurt_ctrD >= 15.0:
        recon_pred = "SPARSE_PER_VISIT_SAE"
    elif trajectory_redundancy >= 1.8:
        recon_pred = "DENSE_COUPLED_TRAJECTORY_BAE_OR_PCA"
    else:
        recon_pred = "UNCOUPLED_DENSE_PCA"

    high_warp = (
        (conformal_log_std is not None and conformal_log_std >= 0.30)
        or (rot_mean_angle_deg is not None and rot_mean_angle_deg >= 15.0)
    )
    if trajectory_redundancy >= 1.8 and (high_warp or conformal_log_std is None):
        causal_pred = "WEIGHT_TIED_LOOPED_BIBAE"
    elif trajectory_redundancy >= 1.8:
        causal_pred = "FLAT_POSITRON_OR_LOOPED_BIBAE"
    else:
        causal_pred = "SUPERVISED_SAE_VJP_HEAD"

    return {
        "inputs": {
            "kurt_ctrD": kurt_ctrD,
            "trajectory_redundancy": trajectory_redundancy,
            "conformal_log_std": conformal_log_std,
            "rot_mean_angle_deg": rot_mean_angle_deg,
        },
        "predicted_fixed_byte_recon_winner": recon_pred,
        "predicted_causal_counterfactual_winner": causal_pred,
    }


def frozen_astra_ordinal_predict(
    g: dict[str, Any],
    budget: int,
    *,
    defect: float,
    loss: float,
    stable: bool = True,
) -> list[str]:
    """Verbatim copy of `astra_ordinal_predict` from 3036475f / 28701db7 (NO threshold changes)."""
    if not stable:
        return ["UNKNOWN"]
    k = float(g.get("kurt_K", float("nan")))
    c = float(g.get("concentration_C", float("nan")))
    u = float(g.get("reuse_U", float("nan")))
    cv = float(g.get("radius_cv_V", float("nan")))
    if any(x != x for x in (k, c, u, cv, defect, loss)):
        return ["UNKNOWN"]
    if loss > 0.0 or int(g.get("n", 0)) < 32:
        return ["UNKNOWN"]
    heavy = (k >= 8.0) and (c >= 0.55)
    coupled = u >= 0.55
    angular = (defect <= 0.20) and (cv >= 0.25) and coupled
    if heavy and ((not coupled) or c >= 0.85):
        return ["SAE", "SCT", "Dense", "PCA", "C", "Bi"]
    if heavy or (coupled and c >= 0.50 and defect > 0.20):
        return ["SCT", "Dense", "SAE", "PCA", "C", "Bi"]
    if angular:
        return ["C", "Dense", "PCA", "SCT", "Bi", "SAE"]
    if coupled and (defect > 0.20 or budget == 256):
        return ["Dense", "PCA", "SCT", "C", "Bi", "SAE"]
    return ["PCA", "Dense", "SCT", "Bi", "C", "SAE"]


def run_part_d() -> dict[str, Any]:
    wp2_base = _git_json(PIN_NANBEIGE, "mechinterp/bpd/experiments/bae05_nanbeige/receipts/wp2_cross_arch_calibration_baseline.json")
    wp2_nb = _git_json(PIN_NANBEIGE, "mechinterp/bpd/experiments/bae05_nanbeige/receipts/wp2_nanbeige42_geometry.json")
    wp4_nb = _git_json(PIN_NANBEIGE, "mechinterp/bpd/experiments/bae05_nanbeige/receipts/wp4_live_confirmation_receipt.json")
    basil_c = _git_json(PIN_BASIL, "mechinterp/bae01/results/sealed_confirm_receipt.json")
    inky_s2 = _git_json(PIN_INKY, "mechinterp/bpd/experiments/bae04_inky/receipts/bae04_stage2_dense_bae_attres.json")

    # Optional fresh Part C live receipts AND newly measured Basil-1B centered kurtosis receipt!
    part_c_c1_p = RECEIPTS_DIR / "part_c_ndif_live_c1_recon_and_coverage.json"
    part_c_c2_p = RECEIPTS_DIR / "part_c_ndif_live_c2_c3_c4_interventions.json"
    basil_ctr_p = RECEIPTS_DIR / "part_d_basil_centered_geometry.json"
    part_c_c1 = json.loads(part_c_c1_p.read_text(encoding="utf-8")) if part_c_c1_p.exists() else None
    part_c_c2 = json.loads(part_c_c2_p.read_text(encoding="utf-8")) if part_c_c2_p.exists() else None
    basil_ctr = json.loads(basil_ctr_p.read_text(encoding="utf-8")) if basil_ctr_p.exists() else None

    # 1. Basil-1B (Core P2 R5^4 C7)
    basil_geo = wp2_base["architectures"]["basil_1b_bae01"]
    basil_b256 = basil_c["budgets"]["tight_256B"]["arms"]
    basil_b512 = basil_c["budgets"]["med_512B"]["arms"]
    basil_ctr_summary = None
    if basil_ctr is not None:
        a05_pos0 = basil_ctr["by_diffusion_step"]["alpha_0.5"]["pos0_token"]
        a05_all = basil_ctr["by_diffusion_step"]["alpha_0.5"]["all_block_tokens_pooled"]
        a09_all = basil_ctr["by_diffusion_step"]["alpha_0.9"]["all_block_tokens_pooled"]
        basil_ctr_summary = {
            "measured_in_bae_harden_01": True,
            "alpha_0.5_pos0": {
                "raw_kurt": a05_pos0["astra_256B"]["raw_kurt_per_visit"],
                "ctr_kurt": a05_pos0["astra_256B"]["ctr_kurt_per_visit"],
                "kurt_K_median": a05_pos0["astra_256B"]["kurt_K"],
                "concentration_C": a05_pos0["astra_256B"]["concentration_C"],
                "reuse_U": a05_pos0["astra_256B"]["reuse_U"],
                "radius_cv_V": a05_pos0["astra_256B"]["radius_cv_V"],
                "legacy_ratio": a05_pos0["astra_256B"]["legacy_ratio"],
                "bae05_selector_pred": a05_pos0["frozen_bae05_selector"]["predicted_fixed_byte_recon_winner"],
                "astra_defect_ablation_256B": a05_pos0["frozen_astra_defect_ablation_256B"][0],
            },
            "alpha_0.5_all_block_tokens": {
                "raw_kurt": a05_all["astra_256B"]["raw_kurt_per_visit"],
                "ctr_kurt": a05_all["astra_256B"]["ctr_kurt_per_visit"],
                "kurt_K_median": a05_all["astra_256B"]["kurt_K"],
                "concentration_C": a05_all["astra_256B"]["concentration_C"],
                "reuse_U": a05_all["astra_256B"]["reuse_U"],
                "legacy_ratio": a05_all["astra_256B"]["legacy_ratio"],
                "bae05_selector_pred": a05_all["frozen_bae05_selector"]["predicted_fixed_byte_recon_winner"],
                "astra_defect_ablation_256B": a05_all["frozen_astra_defect_ablation_256B"][0],
            },
            "alpha_0.9_all_block_tokens": {
                "kurt_K_median": a09_all["astra_256B"]["kurt_K"],
                "concentration_C": a09_all["astra_256B"]["concentration_C"],
                "bae05_selector_pred": a09_all["frozen_bae05_selector"]["predicted_fixed_byte_recon_winner"],
                "astra_defect_ablation_256B": a09_all["frozen_astra_defect_ablation_256B"][0],
            },
        }

    basil_row = {
        "architecture": "Basil-1B (Rhine-AI/basil-1b, P2 R5^4 C7)",
        "source_commit": PIN_BASIL,
        "geometry": {
            "kurt_rawD_range": basil_geo["core_kurt_rawD_range"],
            "kurt_ctrD_status": (
                "NEWLY_MEASURED_IN_BAE_HARDEN_01" if basil_ctr is not None else basil_geo["core_kurt_ctrD_status"]
            ),
            "newly_measured_centered_geometry": basil_ctr_summary,
            "trajectory_redundancy": basil_geo["trajectory_redundancy_ratio"],
            "consecutive_visit_cosine": basil_geo["consecutive_visit_cosine"],
            "core_rms_range": basil_geo["core_rms_range"],
        },
        "empirical_recon_tv": {
            "256B": {
                "SAE": round(float(basil_b256["core_sae_per_visit"]["behavioral_distortion"]["tv_mean"]), 5),
                "Dense_BAE": round(float(basil_b256["core_bae"]["behavioral_distortion"]["tv_mean"]), 5),
                "PCA": round(float(basil_b256["core_pca_traj"]["behavioral_distortion"]["tv_mean"]), 5),
                "winner_family": "SAE",
            },
            "512B": {
                "SAE": round(float(basil_b512["core_sae_per_visit"]["behavioral_distortion"]["tv_mean"]), 5),
                "Dense_BAE": round(float(basil_b512["core_bae"]["behavioral_distortion"]["tv_mean"]), 5),
                "PCA": round(float(basil_b512["core_pca_traj"]["behavioral_distortion"]["tv_mean"]), 5),
                "winner_family": "SAE",
            },
        },
        "frozen_bae05_selector_with_true_centered_kurt": (
            frozen_bae05_predict_observer_regime(
                kurt_ctrD=basil_ctr_summary["alpha_0.5_all_block_tokens"]["kurt_K_median"],
                trajectory_redundancy=basil_ctr_summary["alpha_0.5_all_block_tokens"]["legacy_ratio"],
                conformal_log_std=None,
                rot_mean_angle_deg=11.0,
            )
            if basil_ctr_summary is not None
            else frozen_bae05_predict_observer_regime(
                kurt_ctrD=740.9, trajectory_redundancy=basil_geo["trajectory_redundancy_ratio"],
                conformal_log_std=None, rot_mean_angle_deg=11.0,
            )
        ),
        "failure_cases": [
            "Archived BAE-01 stage1 receipt stored ONLY raw kurtosis (740.9..782.1); BAE-HARDEN-01 newly measured Basil-1B's true centered dynamic kurtosis (med kurt_ctrD = 24.18 pos0 / 54.14 all-tokens at alpha=0.5; 17.58 / 77.52 at alpha=0.9), confirming Basil genuinely exceeds BAE-05's kurt_ctrD >= 15 threshold.",
            "ASTRA RULE FAILURE ON BASIL-1B: Basil's dynamic heavy-tailed residuals are NOT axis-concentrated (native concentration C = 0.145..0.219 << 0.55!), so Astra's frozen ordinal rule (heavy := K>=8 AND C>=0.55) misclassifies Basil as non-heavy and predicts Dense FIRST (putting SAE DEAD LAST!) across all 4 (alpha_t, pooling) conventions — directly contradicting Basil's Holm p<1e-6 SAE win (0.0080 vs 0.0309)!",
            "Frozen BAE-05 causal selector predicts WEIGHT_TIED_LOOPED_BIBAE on Basil (never tested on Basil).",
        ],
    }

    # 2. Qwen3.5-0.8B (Stock / 30m_q1_ord / 30m_q2_ord)
    qwen_geo = wp2_base["architectures"]["qwen35_08b_bae03"]
    qwen_cells = []
    for arm_name, cell_info in [
        ("stock_qwen08b", {"256B": ("Dense", 0.00422, "Hybrid", 0.00491, "SAE", 0.04930), "512B": ("Hybrid", 0.00297, "Dense", 0.00315, "SAE", 0.04469)}),
        ("30m_q1_ord_dev", {"256B": ("Dense", 0.00143, "Hybrid", 0.00178, "SAE", 0.03981), "512B": ("Hybrid", 0.00112, "Dense", 0.00116, "SAE", 0.03425)}),
        ("30m_q2_ord_dev", {"256B": ("Dense", 0.00074, "Hybrid", 0.00091, "SAE", 0.03109), "512B": ("Dense", 0.00051, "Hybrid", 0.00056, "SAE", 0.02892)}),
    ]:
        g_arm = qwen_geo["arms"][arm_name]
        k_med = float(sum(g_arm["kurt_ctrD_range"]) / 2.0)
        sel = frozen_bae05_predict_observer_regime(
            kurt_ctrD=k_med,
            trajectory_redundancy=float(g_arm["trajectory_redundancy_ratio"]),
            conformal_log_std=None,
            rot_mean_angle_deg=None,
        )
        qwen_cells.append({
            "arm": arm_name,
            "kurt_ctrD_range": g_arm["kurt_ctrD_range"],
            "trajectory_redundancy": g_arm["trajectory_redundancy_ratio"],
            "frozen_bae05_selector": sel,
            "recon_family_winner": "DENSE_COUPLED_TRAJECTORY_BAE_OR_PCA",
            "recon_family_match": sel["predicted_fixed_byte_recon_winner"] == "DENSE_COUPLED_TRAJECTORY_BAE_OR_PCA",
            "within_dense_point_winners": {
                "256B": cell_info["256B"][0],
                "512B": cell_info["512B"][0],
            },
            "dense_beats_hybrid_256B": cell_info["256B"][0] == "Dense",
            "dense_beats_hybrid_512B": cell_info["512B"][0] == "Dense",
        })
    qwen_row = {
        "architecture": "Qwen3.5-0.8B (Stock / 30m_q1_ord / 30m_q2_ord, 4-visit)",
        "source_commit": PIN_QWEN,
        "cells": qwen_cells,
        "dense_vs_hybrid_pareto_wins": "4/6 cells (Stock 256, Q1 256, Q2 256, Q2 512; Hybrid wins point TV at Stock 512 & Q1 512)",
        "failure_cases": [
            "Dense BAE beats Hybrid SCT-BAE in 4/6 cells, NOT 6/6 (confirming Astra audit).",
            "WP1 live TV patched only the last token sequentially across v0..v3 in a causal decoder, overwriting v0..v2 at v3.",
            "WP3 live counterfactual swaps compared VJP-supervised POSITRON/Looped-BiBAE against strictly UNSUPERVISED SAEs.",
        ],
    }

    # 3. Inkling-2-Mini (26B, 3-pass AttRes [B1, B2])
    inky_geo = wp2_base["architectures"]["inkling_2_mini_bae04"]
    inky_sel = frozen_bae05_predict_observer_regime(
        kurt_ctrD=float(inky_geo["selector_backtest"]["inputs"]["kurt_ctrD"]),
        trajectory_redundancy=float(inky_geo["selector_backtest"]["inputs"]["trajectory_redundancy"]),
        conformal_log_std=float(inky_geo["selector_backtest"]["inputs"]["conformal_log_std"]),
        rot_mean_angle_deg=float(inky_geo["selector_backtest"]["inputs"]["rot_mean_angle_deg"]),
    )
    inky_astra_256 = frozen_astra_ordinal_predict(inky_geo["astra_describe_256B"], 256, defect=0.21, loss=0.0, stable=True)
    inky_astra_512 = frozen_astra_ordinal_predict(inky_geo["astra_describe_512B"], 512, defect=0.21, loss=0.0, stable=True)
    inky_s2_256 = inky_s2["budgets"]["256"]["arms"]
    inky_s2_512 = inky_s2["budgets"]["512"]["arms"]

    inky_fresh_summary = None
    if part_c_c1 is not None or part_c_c2 is not None:
        inky_fresh_summary = {
            "c1_loaded": part_c_c1 is not None,
            "c2_loaded": part_c_c2 is not None,
        }
        if part_c_c1 is not None:
            inky_fresh_summary["c1_256B_eval_seen_tv"] = {
                k: v["eval_seen"]["tv_mean"]
                for k, v in part_c_c1.get("arms", {}).items()
                if v.get("wire_bytes", 0) <= 256
            }
            inky_fresh_summary["c1_256B_eval_unseen_tv"] = {
                k: v["eval_unseen"]["tv_mean"]
                for k, v in part_c_c1.get("arms", {}).items()
                if v.get("wire_bytes", 0) <= 256
            }
        if part_c_c2 is not None:
            inky_fresh_summary["c2_seen_k8_flip"] = {
                k: v.get("seen_flip", {}).get("k8", {}).get("verdict_flip_rate")
                for k, v in part_c_c2.get("arms", {}).items()
            }
            inky_fresh_summary["c2_unseen_k8_flip"] = {
                k: v.get("unseen_flip", {}).get("k8", {}).get("verdict_flip_rate")
                for k, v in part_c_c2.get("arms", {}).items()
            }

    inky_row = {
        "architecture": "Inkling-2-Mini (26B, 3-pass AttRes [B1, B2])",
        "source_commit": PIN_INKY,
        "geometry": {
            "kurt_ctrD_B1B2_per_pass": [x["kurt_ctrD"] for x in inky_geo["full_B1B2_geometry"]["per_visit"]],
            "kurt_rawD_B1B2_per_pass": [x["kurt_rawD"] for x in inky_geo["full_B1B2_geometry"]["per_visit"]],
            "trajectory_redundancy": inky_geo["full_B1B2_geometry"]["trajectory_redundancy_ratio"],
            "reuse_U": inky_geo["astra_describe_256B"]["reuse_U"],
            "concentration_C_256B": inky_geo["astra_describe_256B"]["concentration_C"],
            "conformal_log_std": inky_geo["selector_backtest"]["inputs"]["conformal_log_std"],
            "rot_mean_angle_deg": inky_geo["selector_backtest"]["inputs"]["rot_mean_angle_deg"],
        },
        "empirical_recon_tv_bae04": {
            "256B": {
                "PCA_traj": inky_s2_256["pca_traj_attres"]["tv_mean"],
                "Dense_BAE_Gramian": inky_s2_256["bae_dense_attres"]["tv_mean"],
                "Per_Visit_SAE": inky_s2_256["sae_per_pass_attres"]["tv_mean"],
                "winner": "PCA_traj",
                "family_winner": "DENSE_COUPLED_TRAJECTORY_BAE_OR_PCA",
            },
            "512B": {
                "PCA_traj": inky_s2_512["pca_traj_attres"]["tv_mean"],
                "Dense_BAE_Gramian": inky_s2_512["bae_dense_attres"]["tv_mean"],
                "Per_Visit_SAE": inky_s2_512["sae_per_pass_attres"]["tv_mean"],
                "winner": "PCA_traj",
                "family_winner": "DENSE_COUPLED_TRAJECTORY_BAE_OR_PCA",
            },
        },
        "frozen_bae05_selector": inky_sel,
        "frozen_astra_defect_ablation": {"256B": inky_astra_256[0], "512B": inky_astra_512[0]},
        "frozen_astra_prior_3036475f": {"256B": "PCA", "512B": "PCA"},
        "fresh_bae_harden_01_live_summary": inky_fresh_summary,
        "failure_cases": [
            "Astra conditional rule / defect ablation predicted Dense first at 256B and 512B, but plain unsupervised PCA_traj significantly beat Gramian Dense BAE at BOTH 256B (0.0244 vs 0.0314, Holm p=0.0045) and 512B (0.0239 vs 0.0340, Holm p=0.0031).",
            "BAE-04 Stage 3 LoopedBidirBAE placed 99.71% of its k=8 counterfactual swap energy on Pass 2 alone (0.00% Pass 0, 0.29% Pass 1), contradicting the 'multi-pass recurrent dynamics' framing.",
            "Fresh BAE-HARDEN-01 live qualification tests whether LoopedBidirBAE survives information-matched direct_margin_2B, margin_plus_pca_256B, and hardened VJP-SAE on unseen rules, paraphrases, and decoys.",
        ],
    }

    # 4. Nanbeige4.2-3B (b82e54bd, Native R=2 AND Macro R=4!)
    nb_sg = wp2_nb["state_geometry"]
    nb_r2_quad = nb_sg["native_2exit_cal_quad_144"]
    nb_r2_orig = nb_sg["native_2exit_cal_orig_36"]
    nb_r4_quad = nb_sg["macro_4visit_cal_quad_144"]
    nb_r4_orig = nb_sg["macro_4visit_cal_orig_36"]
    nb_jac = wp2_nb["pass1_central_diff_jacobian_conformal"]

    nb_sel_r2_quad = frozen_bae05_predict_observer_regime(
        kurt_ctrD=nb_sg["astra_describe_2exit_256B"]["kurt_K"],
        trajectory_redundancy=nb_r2_quad["trajectory_redundancy_ratio"],
        conformal_log_std=nb_jac["shared_frame_conformal_log_std_median"],
        rot_mean_angle_deg=nb_jac["shared_frame_rot_mean_angle_deg_median"],
    )
    nb_sel_r2_orig = frozen_bae05_predict_observer_regime(
        kurt_ctrD=nb_sg["astra_describe_2exit_256B"]["kurt_K"],
        trajectory_redundancy=nb_r2_orig["trajectory_redundancy_ratio"],
        conformal_log_std=nb_jac["shared_frame_conformal_log_std_median"],
        rot_mean_angle_deg=nb_jac["shared_frame_rot_mean_angle_deg_median"],
    )
    nb_sel_r4_quad = frozen_bae05_predict_observer_regime(
        kurt_ctrD=nb_sg["astra_describe_4visit_256B"]["kurt_K"],
        trajectory_redundancy=nb_r4_quad["trajectory_redundancy_ratio"],
        conformal_log_std=nb_jac["shared_frame_conformal_log_std_median"],
        rot_mean_angle_deg=nb_jac["shared_frame_rot_mean_angle_deg_median"],
    )
    nb_astra_256_meas = frozen_astra_ordinal_predict(
        nb_sg["astra_describe_2exit_256B"], 256,
        defect=nb_jac["astra_defect_delta_phys_max"],
        loss=nb_jac["astra_max_fractional_rank_loss"],
        stable=nb_jac["step_agreement_stable"],
    )
    nb_astra_512_meas = frozen_astra_ordinal_predict(
        nb_sg["astra_describe_2exit_512B"], 512,
        defect=nb_jac["astra_defect_delta_phys_max"],
        loss=nb_jac["astra_max_fractional_rank_loss"],
        stable=nb_jac["step_agreement_stable"],
    )
    nb_astra_256_abl = frozen_astra_ordinal_predict(nb_sg["astra_describe_2exit_256B"], 256, defect=0.21, loss=0.0, stable=True)
    nb_astra_512_abl = frozen_astra_ordinal_predict(nb_sg["astra_describe_2exit_512B"], 512, defect=0.21, loss=0.0, stable=True)

    b256_nb = wp4_nb["representation_frontier"]["B256"]["arms"]
    b512_nb = wp4_nb["representation_frontier"]["B512"]["arms"]
    r4_nb = wp4_nb["secondary_r4_macro_visit_256B"]

    nb_row = {
        "architecture": "Nanbeige4.2-3B (b82e54bd, native R=2 & macro R=4)",
        "source_commit": PIN_NANBEIGE,
        "geometry": {
            "native_2exit_consecutive_cosine": nb_r2_quad["consecutive_visit_cosine_mean"][0],
            "native_2exit_rms_per_pass": [x["rms"] for x in nb_r2_quad["per_visit"]],
            "rms_jump_ratio": round(nb_r2_quad["per_visit"][1]["rms"] / nb_r2_quad["per_visit"][0]["rms"], 2),
            "native_2exit_kurt_ctrD_per_pass": [x["kurt_ctrD"] for x in nb_r2_quad["per_visit"]],
            "native_2exit_redundancy_cal_quad_144": nb_r2_quad["trajectory_redundancy_ratio"],
            "native_2exit_redundancy_cal_orig_36": nb_r2_orig["trajectory_redundancy_ratio"],
            "macro_4visit_redundancy_cal_quad_144": nb_r4_quad["trajectory_redundancy_ratio"],
            "macro_4visit_redundancy_cal_orig_36": nb_r4_orig["trajectory_redundancy_ratio"],
            "conformal_log_std_median": nb_jac["shared_frame_conformal_log_std_median"],
            "rot_mean_angle_deg_median": nb_jac["shared_frame_rot_mean_angle_deg_median"],
            "astra_max_fractional_rank_loss": nb_jac["astra_max_fractional_rank_loss"],
            "astra_step_agreement_stable": nb_jac["step_agreement_stable"],
        },
        "empirical_recon_tv": {
            "R2_256B_sim": {
                "Dense_BAE": b256_nb["bae_dense"]["tv_sim_mean"],
                "PCA_traj": b256_nb["pca_traj"]["tv_sim_mean"],
                "C_BAE": b256_nb["c_bae_experimental"]["tv_sim_mean"],
                "Per_Visit_SAE": b256_nb["sae_per_visit"]["tv_sim_mean"],
                "LoopedBiBAE": b256_nb["looped_bibae"]["tv_sim_mean"],
                "winner": "Dense_BAE",
            },
            "R2_256B_p0_cont": {
                "C_BAE": b256_nb["c_bae_experimental"]["tv_p0_cont_mean"],
                "Dense_BAE": b256_nb["bae_dense"]["tv_p0_cont_mean"],
                "PCA_traj": b256_nb["pca_traj"]["tv_p0_cont_mean"],
                "Per_Visit_SAE": b256_nb["sae_per_visit"]["tv_p0_cont_mean"],
                "LoopedBiBAE": b256_nb["looped_bibae"]["tv_p0_cont_mean"],
                "winner": "C_BAE (Holm p=0.074 vs Dense_BAE)",
            },
            "R2_512B_sim": {
                "Dense_BAE": b512_nb["bae_dense"]["tv_sim_mean"],
                "PCA_traj": b512_nb["pca_traj"]["tv_sim_mean"],
                "C_BAE": b512_nb["c_bae_experimental"]["tv_sim_mean"],
                "Per_Visit_SAE": b512_nb["sae_per_visit"]["tv_sim_mean"],
                "winner": "Dense_BAE (diff vs PCA = 0.00084 < 0.002 resolution)",
            },
            "R4_256B_p0_cont": {
                "PCA_traj": r4_nb["pca_traj"]["tv_p0_cont_mean"],
                "C_BAE": r4_nb["c_bae_experimental"]["tv_p0_cont_mean"],
                "Dense_BAE": r4_nb["bae_dense"]["tv_p0_cont_mean"],
                "Per_Visit_SAE": r4_nb["sae_per_visit"]["tv_p0_cont_mean"],
                "LoopedBiBAE": r4_nb["looped_bibae"]["tv_p0_cont_mean"],
                "winner": "PCA_traj",
            },
        },
        "frozen_bae05_selector_knife_edge_audit": {
            "R2_cal_quad_144_redundancy_1.7658": nb_sel_r2_quad,
            "R2_cal_orig_36_redundancy_2.0319": nb_sel_r2_orig,
            "R4_cal_quad_144_redundancy_3.3866": nb_sel_r4_quad,
            "prose_vs_code_discrepancy": (
                "BAE-05 VERDICT.md claimed predict_observer_regime rejected LoopedBiBAE because "
                "'conformal_log_std=1.291 > 0.70 and trajectory_redundancy=1.766 < 2.2'. "
                "Verbatim frozen code (@ 28701db7) actually uses threshold 1.8 (NOT 2.2) and routes "
                "high_warp (conformal_log_std >= 0.30) TOWARD LoopedBiBAE, NOT away! "
                "It avoided predicting LoopedBiBAE on R=2 cal_quad_144 by a 0.034 redundancy margin (1.7658 < 1.80), "
                "and STILL predicted WEIGHT_TIED_LOOPED_BIBAE on R=2 cal_orig_36 (2.0319) and R=4 (3.3866), "
                "where LoopedBiBAE suffered catastrophic failure (TV_p0 = 0.2098 / 0.2438)!"
            ),
        },
        "frozen_astra_rules": {
            "prior_forecast_3036475f": {"256B": "Dense", "512B": "PCA"},
            "conditional_with_measured_derivatives": {"256B": nb_astra_256_meas[0], "512B": nb_astra_512_meas[0]},
            "defect_ablation_no_derivatives": {"256B": nb_astra_256_abl[0], "512B": nb_astra_512_abl[0]},
        },
        "failure_cases": [
            "ARCHITECTURAL NON-TRANSFER: Inkling-style weight-tied LoopedBiBAE fails completely on Nanbeige (TV_p0=0.2098 on R=2, 0.2438 on R=4; R^2(H)=0.667/0.606) due to near-orthogonal cross-pass states (cos=0.065) and an 8.8x scale jump (0.418 -> 3.681).",
            "BAE-05 SELECTOR KNIFE-EDGE FAILURE: Frozen predict_observer_regime succeeds on R=2 cal_quad_144 only by a 0.034 redundancy margin (1.7658 vs 1.80) and FAILS on R=2 cal_orig_36 (2.0319) and R=4 (3.3866), predicting WEIGHT_TIED_LOOPED_BIBAE where it catastrophically fails.",
            "ASTRA CONDITIONAL RULE ABSTENTION: Measured finite-difference derivatives failed step-agreement stability (rel_frob_diff=0.709 > 0.10) and had 0.625 fractional rank loss, causing UNKNOWN abstention (0/2 hits under preregistered scoring); dropping derivatives (defect ablation) predicted Dense/Dense, beating the derivative-informed rule!",
            "READOUT NON-SPECIFICITY: Nanbeige sim_2exit causal swap (offline lm_head(p1_L21_norm) replay) suffered 90.6% spurious decoy flips.",
        ],
    }

    # Cross-architecture scorecard (strictly non-retrospective!)
    # 10 fixed-byte recon cells across all 4 architectures:
    #   Basil (256, 512) -> SAE, SAE
    #   Qwen Stock/Q1/Q2 (256, 512) -> Dense family x6 (within-dense: Dense 4, Hybrid 2)
    #   Inky (256, 512) -> Dense family x2 (exact winner: PCA, PCA)
    #   Nanbeige R2 sim (256, 512) -> Dense family x2 (exact winner: Dense, Dense [PCA within 0.00084])
    #   Nanbeige R4 p0_cont (256) -> Dense family (exact winner: PCA)
    # Plus causal transfer cells: Qwen (confounded unsup SAE), Inky (confounded -> Part C fresh test), Nanbeige R2 & R4 (LoopedBiBAE fails!)
    scorecard = {
        "coarse_family_bifurcation_sparse_vs_dense": {
            "cells_evaluated": 13,
            "sparse_wins_cells": ["Basil_256B", "Basil_512B"],
            "dense_or_pca_wins_cells": [
                "Qwen_Stock_256B", "Qwen_Stock_512B", "Qwen_Q1_256B", "Qwen_Q1_512B",
                "Qwen_Q2_256B", "Qwen_Q2_512B", "Inky_256B", "Inky_512B",
                "Nanbeige_R2_sim_256B", "Nanbeige_R2_sim_512B", "Nanbeige_R4_p0_256B",
            ],
            "note": (
                "Coarse sparse-vs-dense recon bifurcation (Basil heavy-tailed -> SAE; smooth/moderate Qwen, Inky, "
                "Nanbeige -> Dense/PCA) holds qualitatively across 13/13 cells, BUT Basil lacks archived centered "
                "kurt_ctrD (raw kurtosis only), so the exact kurt_ctrD >= 15 threshold has NOT been prospectively "
                "validated on a heavy-tailed centered-kurtosis architecture!"
            ),
        },
        "fine_grained_selector_performance_zero_tuning": {
            "bae05_predict_observer_regime_recon_coarse": "11/13 cells if using Basil raw kurtosis (2 misses on Nanbeige R=2 cal_orig_36 vs cal_quad_144 sensitivity: predicts UNCOUPLED_DENSE_PCA on R=2 cal_quad_144 while Dense_BAE beats PCA_per_visit, and predicts DENSE_COUPLED on R=4)",
            "bae05_predict_observer_regime_causal_transfer": (
                "FAILS cross-architecture transfer: predicts WEIGHT_TIED_LOOPED_BIBAE on Basil (untested), "
                "Nanbeige R=2 cal_orig_36 (catastrophic failure TV_p0=0.2098), and Nanbeige R=4 (TV_p0=0.2438); "
                "only avoided LoopedBiBAE on Nanbeige R=2 cal_quad_144 by a 0.034 margin (1.7658 < 1.80)!"
            ),
            "astra_prior_forecast_3036475f_nanbeige_r2_sim": {
                "256B": {"predicted": "Dense", "actual_best": "Dense", "exact_hit": True, "within_0.002_tv": True},
                "512B": {"predicted": "PCA", "actual_best": "Dense", "exact_hit": False, "within_0.002_tv": True, "excess_tv": 0.00084},
            },
            "astra_conditional_rule_with_derivatives_nanbeige": {
                "256B": {"predicted": "UNKNOWN", "credit": 0},
                "512B": {"predicted": "UNKNOWN", "credit": 0},
                "defect_ablation_without_derivatives": {"256B": "Dense (HIT)", "512B": "Dense (HIT)"},
                "derivative_value_added": "NEGATIVE/ZERO: removing conformal derivatives strictly improved coverage (0/2 -> 2/2) and regret!",
            },
            "astra_defect_ablation_on_inky_stage2": {
                "256B": {"predicted": "Dense", "actual_best": "PCA", "exact_hit": False, "excess_tv": 0.00704, "holm_p": 0.0045},
                "512B": {"predicted": "Dense", "actual_best": "PCA", "exact_hit": False, "excess_tv": 0.01012, "holm_p": 0.0031},
            },
        },
        "architectural_non_transfer_diagnosis": (
            "Cross-pass weight-tied trajectory observers (LoopedBiBAE) require high cross-pass alignment "
            "(consecutive cosine ~0.5-0.95) and stable per-pass RMS scale. When an architecture has "
            "near-orthogonal passes (Nanbeige cos=0.065) and an 8.8x RMS scale jump (0.418 -> 3.681), "
            "weight-tied recurrent observers collapse (TV_p0=0.21-0.24). Moreover, conformal Jacobian "
            "distortion metrics failed to provide positive predictive value over derivative-free geometry "
            "or simple always-PCA/always-Dense baselines."
        ),
    }

    payload = {
        "schema": "bae-harden-01-part-d-architectural-bifurcation-v1",
        "retrospective_threshold_tuning": False,
        "architectures": {
            "basil_1b": basil_row,
            "qwen35_08b": qwen_row,
            "inkling_2_mini": inky_row,
            "nanbeige42_3b": nb_row,
        },
        "scorecard": scorecard,
    }
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    out_p = RECEIPTS_DIR / "part_d_architectural_bifurcation.json"
    out_p.write_text(raw, encoding="utf-8", newline="\n")
    print(f"[Part D] Wrote {out_p.name} sha256={hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}")
    return payload


if __name__ == "__main__":
    run_part_d()
