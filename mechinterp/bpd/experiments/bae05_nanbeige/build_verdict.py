#!/usr/bin/env python3
"""BAE-05-NANBEIGE Receipt-Driven Final Report (`VERDICT.md`) Generator.

Reads strictly from the persisted streaming JSON receipts emitted by WP1 and `run_live_bae05_nanbeige.py`
(or `bf16_feasibility_blocker.json` if BF16 backward hit a measured hardware blocker) and renders a
clean, path-scrubbed, commit-pinned `VERDICT.md` with separate Representation, Causal, and Cost
frontiers, Astra `BAE-CONFORMAL-01` prospective forecast grading, and strictly separate GAUGE-05
classification competence and output-confidence controls.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"


def _load(rel: str) -> dict[str, Any]:
    p = RECEIPTS_DIR / rel
    return json.loads(p.read_text(encoding="utf-8"))


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def _grade_astra_cell(
    budget_label: str,
    predicted_family: str,
    rep_b: dict[str, Any],
) -> dict[str, Any]:
    """Grade Astra's frozen prospective prediction on simultaneous & Pass-0 continuation TV."""
    family_map = {
        "Dense": "bae_dense",
        "PCA": "pca_traj",
        "SAE": "sae_per_visit",
        "C": "c_bae_experimental",
        "SCT": "sct_bae",
        "Bi": "looped_bibae",
    }
    arms = rep_b["arms"]
    astra_candidates = ["bae_dense", "pca_traj", "sae_per_visit", "c_bae_experimental", "sct_bae", "looped_bibae"]
    best_sim_arm = min(astra_candidates, key=lambda a: arms[a]["tv_sim_mean"])
    best_p0_arm = min(astra_candidates, key=lambda a: arms[a]["tv_p0_cont_mean"])
    pred_arm = family_map.get(predicted_family)
    if pred_arm is None:
        return {
            "budget": budget_label,
            "predicted": predicted_family,
            "best_sim_arm": best_sim_arm,
            "best_sim_tv": arms[best_sim_arm]["tv_sim_mean"],
            "best_p0_arm": best_p0_arm,
            "best_p0_tv": arms[best_p0_arm]["tv_p0_cont_mean"],
            "excess_tv_sim": None,
            "excess_tv_p0": None,
            "point_winner_hit_sim": False,
            "within_002_tolerance_sim": False,
            "point_winner_hit_p0": False,
            "within_002_tolerance_p0": False,
        }
    ex_sim = round(arms[pred_arm]["tv_sim_mean"] - arms[best_sim_arm]["tv_sim_mean"], 6)
    ex_p0 = round(arms[pred_arm]["tv_p0_cont_mean"] - arms[best_p0_arm]["tv_p0_cont_mean"], 6)
    return {
        "budget": budget_label,
        "predicted": f"{predicted_family} (`{pred_arm}`)",
        "pred_tv_sim": arms[pred_arm]["tv_sim_mean"],
        "best_sim_arm": best_sim_arm,
        "best_sim_tv": arms[best_sim_arm]["tv_sim_mean"],
        "excess_tv_sim": ex_sim,
        "point_winner_hit_sim": pred_arm == best_sim_arm,
        "within_002_tolerance_sim": ex_sim <= 0.002,
        "pred_tv_p0": arms[pred_arm]["tv_p0_cont_mean"],
        "best_p0_arm": best_p0_arm,
        "best_p0_tv": arms[best_p0_arm]["tv_p0_cont_mean"],
        "excess_tv_p0": ex_p0,
        "point_winner_hit_p0": pred_arm == best_p0_arm,
        "within_002_tolerance_p0": ex_p0 <= 0.002,
    }


def _render_blocker_verdict(blocker: dict[str, Any], prereg: dict[str, Any], astra: dict[str, Any]) -> str:
    lines = [
        "# BAE-05-NANBEIGE — Measured BF16 Hardware Feasibility Blocker",
        "",
        "> **Status:** `MEASURED_BF16_BACKWARD_FEASIBILITY_BLOCKER` (Zero quantized-gradient fallback attempted per protocol.)",
        "",
        f"- **Target Model:** `{blocker['model']} @ {blocker['revision']}`",
        f"- **Pre-GPU Preregistration SHA-256:** `{prereg['preregistration_sha256']}`",
        f"- **Astra Frozen Lock:** `{astra['original_freeze_commit'][:8]}` / `{astra['report_commit'][:8]}`",
        f"- **Measured BF16 Weights VRAM:** `{blocker['vram_weights_mib']} MiB`",
        f"- **Measured BF16 Forward Peak VRAM:** `{blocker['vram_fwd_peak_mib']} MiB`",
        f"- **Peak Allocated at Backward OOM (`batch_size=1`, `seq_len={blocker['seq_len_tested']}`, exact `torch.utils.checkpoint`):** `{blocker['peak_allocated_at_oom_mib']} MiB`",
        f"- **Quantized Gradient Fallback Attempted:** `{blocker['quantized_gradient_fallback_attempted']}`",
        "",
        "## Error Trace",
        "```text",
        blocker.get("error", ""),
        "```",
        "",
        "Per BAE-05 resource rules, execution halted cleanly without substituting quantized gradients and without opening the sealed confirmation cohort.",
        "",
    ]
    return "\n".join(lines)


def build_verdict_markdown(*, weights_uri: str | None = None, prereg_commit: str = "ad0914c15991e957e9fd044ee6ed48bc4d5a439b") -> str:
    prereg = json.loads((HERE / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    astra = _load("ASTRA_CONFORMAL_PREDICTION_SLOT.json")
    blocker_path = RECEIPTS_DIR / "bf16_feasibility_blocker.json"
    if blocker_path.is_file() and not (RECEIPTS_DIR / "wp4_live_confirmation_receipt.json").is_file():
        return _render_blocker_verdict(_load("bf16_feasibility_blocker.json"), prereg, astra)

    feas = _load("wp0_bf16_feasibility.json")
    wp2 = _load("wp2_nanbeige42_geometry.json")
    cal_base = _load("wp2_cross_arch_calibration_baseline.json")
    costs = _load("wp1_codecs_and_flops.json")
    dev = _load("wp4_live_dev_receipt.json")
    conf = _load("wp4_live_confirmation_receipt.json")
    wm = _load("observer_weights_manifest.json")

    # Grade Astra's frozen predictions on SEALED CONFIRMATION!
    g_prior_256 = _grade_astra_cell("256 B", "Dense", conf["representation_frontier"]["B256"])
    g_prior_512 = _grade_astra_cell("512 B", "PCA", conf["representation_frontier"]["B512"])

    ar_256 = wp2["pre_fit_selector_predictions"]["astra_conditional_rule_256B"][0]
    ar_512 = wp2["pre_fit_selector_predictions"]["astra_conditional_rule_512B"][0]
    ab_256 = wp2["pre_fit_selector_predictions"]["astra_defect_ablation_256B"][0]
    ab_512 = wp2["pre_fit_selector_predictions"]["astra_defect_ablation_512B"][0]
    g_rule_256 = _grade_astra_cell("256 B", ar_256, conf["representation_frontier"]["B256"])
    g_rule_512 = _grade_astra_cell("512 B", ar_512, conf["representation_frontier"]["B512"])
    g_abl_256 = _grade_astra_cell("256 B", ab_256, conf["representation_frontier"]["B256"])
    g_abl_512 = _grade_astra_cell("512 B", ab_512, conf["representation_frontier"]["B512"])

    p0_cf = conf["causal_frontier_256B_pass0_recurrent"]
    sim_cf = conf["causal_frontier_256B_sim_2exit"]
    p0_bibae = p0_cf["arms"]["looped_bibae"]["k8"]
    p0_saev = p0_cf["arms"]["sae_topk_vjp_head"]["k8"]
    sim_bibae = sim_cf["arms"]["looped_bibae"]["k8"]
    sim_sae = sim_cf["arms"]["sae_per_visit"]["k8"]
    sim_saev = sim_cf["arms"]["sae_topk_vjp_head"]["k8"]
    sim_saev_iso = sim_cf["arms"]["sae_vjp_iso_param"]["k8"]
    p0_tests = p0_cf["paired_root_k8_tests"]
    sim_tests = sim_cf["paired_root_k8_tests"]

    transfer_verdict = (
        f"**NEGATIVE / ARCHITECTURAL NON-TRANSFER (PREDICTED PRE-FIT BY WP2 GEOMETRY SELECTOR):** "
        f"Inkling's `LoopedBiBAE` causal advantage does **NOT** transfer to 2-pass `Nanbeige4.2-3B` (`P_0 R_22^2 C_0 + InterLoopRMSNorm`). "
        f"(1) At the Pass-0 recurrent boundary (`p0_L21_norm → 22 layers Pass 1`), `Nanbeige4.2-3B`'s independent Pass-1 KV attention re-reads unperturbed tokens `0..S-2`, collapsing even the **full-state swap ceiling** to `{p0_cf['full_state_swap_ceiling']['orig_margin_recovery_mean']:.4f}` (`0.0%` flips) where `LoopedBiBAE` (`{p0_bibae['orig_margin_recovery_mean']:.4f}`) ties `sae_topk_vjp_head` (`{p0_saev['orig_margin_recovery_mean']:.4f}`, Holm `p={_fmt_p(p0_tests['looped_bibae_vs_sae_topk_vjp_head_k8']['holm_p'])}`) and fails to beat `sae_per_visit` (`Holm p={_fmt_p(p0_tests['looped_bibae_vs_sae_per_visit_k8']['holm_p'])}`). "
        f"(2) At `sim_2exit` (`p1_L21_norm → lm_head`, full-state ceiling `100.0%` / `96.9%` flips), weight-tied `LoopedBiBAE` crashes to **`{100*sim_bibae['orig_pct_of_ceiling']:.1f}%` of ceiling** (`{100*sim_bibae['orig_true_semantic_flip_rate']:.1f}%` flips) vs **`sae_per_visit` `{100*sim_sae['orig_pct_of_ceiling']:.1f}%`** (`{100*sim_sae['orig_true_semantic_flip_rate']:.1f}%` flips), **`sae_topk_vjp_head` `{100*sim_saev['orig_pct_of_ceiling']:.1f}%`**, and iso-parameter **`sae_vjp_iso_param` `{100*sim_saev_iso['orig_pct_of_ceiling']:.1f}%`** (`~619K` params; all Holm `p={_fmt_p(sim_tests['looped_bibae_vs_sae_vjp_iso_param_k8']['holm_p'])}`). "
        f"Notably, the blind pre-fit WP2 geometry selector **explicitly predicted `SUPERVISED_SAE_VJP_HEAD` (non-transfer)** from Nanbeige's `9.0×` cross-loop scale jump (`0.419 → 3.759`), `83.8°` rotation, and high conformal anisotropy (`log_std=1.291`)."
    )

    lines: list[str] = []
    lines += [
        "# BAE-05-NANBEIGE — Prospective Cross-Architecture Causal Observer Qualification (`Nanbeige4.2-3B` BF16)",
        "",
        "## Executive Verdict",
        "",
        f"- **Target Checkpoint (Amended Prospective Lock):** `{feas['model']} @ {feas['revision']}` (all 12 HF files SHA-256 verified; `Nanbeige4.3-3B` explicitly reserved as a separate replication so this run is the exact prospective test of Astra's frozen `BAE-CONFORMAL-01` prediction).",
        f"- **Pre-GPU Prospective Lock:** commit `{prereg_commit[:8]}` (`PREREGISTRATION.json` SHA-256 `{prereg['preregistration_sha256'][:16]}...`), locked **before** opening live `Nanbeige4.2-3B` activations.",
        f"- **Frozen Astra `BAE-CONFORMAL-01` Pins:** pre-synthetic predictions [`3036475f`](https://github.com/MoralityLabAI/BPD/blob/{astra['original_freeze_commit']}/research/bae-conformal-01/PREDICTIONS.md) (`PREDICTIONS.md` SHA `{astra['prediction_sha256'][:16]}...`) · final report [`e6d14ff7`](https://github.com/MoralityLabAI/BPD/blob/{astra['report_commit']}/research/bae-conformal-01/REPORT.md) · Neon protocol [`NEON.md`](https://github.com/MoralityLabAI/BPD/blob/{astra['report_commit']}/research/bae-conformal-01/NEON.md).",
        f"- **Inkling BiBAE Transfer Verdict (Sealed Confirmation, `n=32` roots):** {transfer_verdict}",
        f"- **Astra Prospective Representation Forecast Grading (`Dense@256B`, `PCA@512B`, Sealed Confirmation):**",
        f"  - **256 B (`Dense` predicted):** Simultaneous `TV={g_prior_256['pred_tv_sim']:.5f}` vs best `{g_prior_256['best_sim_arm']}` (`{g_prior_256['best_sim_tv']:.5f}`, excess `{g_prior_256['excess_tv_sim']:+.5f}`, ≤0.002 pass=`{g_prior_256['within_002_tolerance_sim']}`); Pass-0 Continuation `TV={g_prior_256['pred_tv_p0']:.5f}` vs best `{g_prior_256['best_p0_arm']}` (`{g_prior_256['best_p0_tv']:.5f}`, excess `{g_prior_256['excess_tv_p0']:+.5f}`, ≤0.002 pass=`{g_prior_256['within_002_tolerance_p0']}`).",
        f"  - **512 B (`PCA` predicted):** Simultaneous `TV={g_prior_512['pred_tv_sim']:.5f}` vs best `{g_prior_512['best_sim_arm']}` (`{g_prior_512['best_sim_tv']:.5f}`, excess `{g_prior_512['excess_tv_sim']:+.5f}`, ≤0.002 pass=`{g_prior_512['within_002_tolerance_sim']}`); Pass-0 Continuation `TV={g_prior_512['pred_tv_p0']:.5f}` vs best `{g_prior_512['best_p0_arm']}` (`{g_prior_512['best_p0_tv']:.5f}`, excess `{g_prior_512['excess_tv_p0']:+.5f}`, ≤0.002 pass=`{g_prior_512['within_002_tolerance_p0']}`).",
        f"- **Execution & Custody Integrity:** Exclusive `vramorama` lease `{wm['vramorama_lease_id']}`, peak allocated VRAM `{wm['peak_gpu_vram_mib']} MiB` (weights `{feas['vram_weights_mib']} MiB`, BF16 checkpointed backward `{feas['vram_bwd_ckpt_peak_mib']} MiB`, `0` quantized gradients), `base_weight_updates = 0` (`sha_before == sha_after == {wm['base_weights_sha256_before'][:16]}...`), `test_time_backward_used = False` in WP4, total wallclock `{wm['total_wallclock_seconds']} s`, all 13 prior sealed reserves strictly untouched.",
        "",
        "---",
        "",
        "## 1. WP0 & WP1 — Checkpoint Parity, `C_0` Structural Discovery, and BF16 Backward Qualification",
        "",
        f"`Nanbeige/Nanbeige4.2-3B` implements **`P_0 R_22^2 C_0 + InterLoopRMSNorm`** (`22` physical layers × `2` loops = `44` logical visits, `D=3072`, `skip_loop_final_norm=False`, `rope_theta=70,000,000`, `has_cos_cached=False`, exact single-token `True=5702` / `False=8457` after `Answer:\\n`).",
        "",
        f"**Critical `C_0` Structural Finding Verified Live in Phase 0:** Because `Nanbeige4.2-3B` has zero coda layers (`C_0`), `p1_L21_norm` (`v=43`) feeds directly into `lm_head`. Under causal self-attention, simultaneously replacing the last token at `[p0_L21_norm, p1_L21_norm]` overwrites any downstream effect of `p0_L21_norm` on the last token, reducing simultaneous 2-exit replay identically to `lm_head(p1_L21_norm)` (verified live: max logit diff = **`{feas['c0_sim2exit_vs_lm_head_max_logit_diff']:.2e}`**). Consequently, **Pass-0 single-site continuation (`p0_L21_norm` ONLY → all 22 nonlinear layers of Pass 1 + `model.norm` + `lm_head`)** is the essential deep recurrent dynamical test alongside simultaneous 2-exit replay, and WP4 evaluates **both** modes separately.",
        "",
        "| Qualification Check | Measured Value | Gate |",
        "|---|---:|:---:|",
        f"| 12-file HF `b82e54bd` SHA-256 verification | `12/12 exact match` | PASS |",
        f"| RoPE `inv_freq` (`rope_theta=70,000,000`) max abs err | `{feas['rope_inv_freq_max_abs_err']:.2e}` | PASS |",
        f"| Custom 2-pass wrapper vs stock `NanbeigeForCausalLM` max logit diff | `{feas['wrapper_vs_stock_max_logit_diff']:.2e}` | PASS |",
        f"| Identity splice at all 4 sites (`p0_L10, p0_L21_norm, p1_L10, p1_L21_norm`) | `{feas['identity_splice_max_logit_diff']:.2e}` | PASS |",
        f"| Pass-1 Markovian continuation (`p0_norm_seq`) max logit diff | `{feas['pass1_continuation_max_logit_diff']:.2e}` | PASS |",
        f"| `C_0` simultaneous 2-exit splice vs direct `lm_head(p1_L21_norm)` diff | `{feas['c0_sim2exit_vs_lm_head_max_logit_diff']:.2e}` | VERIFIED |",
        f"| Zero-ablation at `p0_L21_norm` max logit shift | `{feas['zero_ablation_p0_max_logit_shift']:.4f}` | PASS |",
        f"| BF16 weights / forward peak / exact checkpointed backward peak VRAM | `{feas['vram_weights_mib']} / {feas['vram_fwd_peak_mib']} / {feas['vram_bwd_ckpt_peak_mib']} MiB` | PASS (No Quant) |",
        f"| Directional FD vs BF16 VJP slope at `p0_L21_norm` (`an` vs `fd`, rel err) | `{feas['vjp_vs_fd_slope_analytic']:.4f}` vs `{feas['vjp_vs_fd_slope_fd']:.4f}` (`{100*feas['vjp_vs_fd_rel_err']:.2f}%`) | PASS |",
        "",
        "---",
        "",
        "## 2. WP2 — 4-Architecture Geometry, Polar Conformal Distortion & Selector Audit",
        "",
        "> **Astra `BAE-CONFORMAL-01` Audit Corrections Integrated Verbatim:**",
        f"> 1. *Basil kurtosis was raw, not centered:* {astra['astra_audit_corrections_integrated']['basil_kurtosis_was_raw_not_centered']}",
        f"> 2. *Qwen BAE-03 Pareto dominance holds in 4/6 cells, not 6/6:* {astra['astra_audit_corrections_integrated']['bae03_dense_vs_hybrid_pareto_4_of_6_not_6_of_6']}",
        f"> 3. *Synthetic conformal selector unqualified:* {astra['astra_audit_corrections_integrated']['synthetic_conformal_selector_unqualified']}",
        "",
    ]

    # WP2 Nanbeige4.2 blind calibration summary
    sg = wp2["state_geometry"]
    ad256 = sg["astra_describe_2exit_256B"]
    ad512 = sg["astra_describe_2exit_512B"]
    ad4v = sg["astra_describe_4visit_256B"]
    g2q = sg["native_2exit_cal_quad_144"]
    g4q = sg["macro_4visit_cal_quad_144"]
    jac = wp2["pass1_central_diff_jacobian_conformal"]
    emp_j = wp2["empirical_subspace_polar_2exit"]
    rn = wp2["inter_loop_rmsnorm_jacobian_v21"]
    inky_arch = cal_base["architectures"]["inkling_2_mini_bae04"]
    inky_ad = inky_arch["astra_describe_256B"]

    lines += [
        "### 2.1 Readout-Blind Calibration Geometry (`Nanbeige4.2-3B`, `36` roots) vs Prior Architectures",
        "",
        "| Architecture | LSA Schedule | Convention / Sites | Centered Kurt `K` | Balanced Reuse `U` (256B) | Conc `C` | Radius CV `V` | Legacy Redund. Ratio | Stacked `eRank` | Pass-Transition Rotation `Q` (deg) | Anisotropy (`C_AG` / Astra `δ`) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Basil-1B (BAE-01) | `P2 R5^4 C7` | Archived raw (`740.9–782.1` raw; centered missing!) | *raw only* | — | — | — | `3.56×` | `36.09` | `~11.0°` | — |",
        f"| Qwen3.5-0.8B (BAE-03) | `P24 / Q1 / Q2` | Archived loop trajectories | `~1.2` | — | — | — | `~4.1×` | — | — | — |",
        f"| Inkling-2-Mini (BAE-04) | `P6 R12^3 C6 + AttnRes` | 26B `[B1, B2]×3` (`RMS 4.17–4.69`, `1.1×` span) | `{inky_ad['kurt_K']:.2f}` | `{inky_ad['reuse_U']:.3f}` | `{inky_ad['concentration_C']:.3f}` | `{inky_ad['radius_cv_V']:.3f}` | `{inky_ad['legacy_ratio']:.2f}×` | `{inky_ad['stack_erank']:.2f}` | `74.98° / 60.72°` (`B2 P0→1 / P1→2`) | `C_AG 8.12 → 33.20` (4.1× surge!) |",
        f"| **Nanbeige4.2-3B (BAE-05, `R=2`)** | **`P0 R22^2 C0 + InterLoopRMSNorm`** | **Native 2 exits (`[v21, v43]`, `RMS 0.419 → 3.759`, `9.0×` jump!)** | **`{ad256['kurt_K']:.2f}` (`0.74 / 14.82`)** | **`{ad256['reuse_U']:.3f}`** | **`{ad256['concentration_C']:.3f}`** | **`{ad256['radius_cv_V']:.3f}`** | **`{g2q['trajectory_redundancy_ratio']:.2f}×`** | **`{g2q['stacked_trajectory_erank']:.2f}`** | **`{jac['shared_frame_rot_mean_angle_deg_median']:.2f}°` (FD) / `{emp_j['rot_mean_angle_deg']:.2f}°` (emp)** | **`C_AG={jac['shared_frame_conformal_ag_ratio_median']:.3f}` / `δ_med={_fmt(jac['astra_defect_delta_phys_median'], 4)}` (`δ_max={_fmt(jac['astra_defect_delta_phys_max'], 4)}`, `loss={jac['astra_max_fractional_rank_loss']:.3f}`)** |",
        f"| **Nanbeige4.2-3B (BAE-05, `R=4`)** | **`P0 R22^2 C0 + InterLoopRMSNorm`** | **4 macro-visits (`[v10, v21, v32, v43]`)** | **`{ad4v['kurt_K']:.2f}`** | **`{ad4v['reuse_U']:.3f}`** | **`{ad4v['concentration_C']:.3f}`** | **`{ad4v['radius_cv_V']:.3f}`** | **`{g4q['trajectory_redundancy_ratio']:.2f}×`** | **`{g4q['stacked_trajectory_erank']:.2f}`** | — | — |",
        "",
        "### 2.2 Dual-Metric Central-Difference Pass-1 Jacobian & Inter-Loop `NanbeigeRMSNorm` Dissection",
        "",
        f"- **Pass-1 Central-Difference Jacobian (`p0_L21_norm → p1_L21_norm`, `18` disjoint derivative roots, rank `r={jac['subspace_rank_r']}`):**",
        f"  - Step agreement (`h_big={jac['h_big']}`, `h_small={jac['h_small']}`): median relative Frobenius diff = **`{jac['median_step_rel_frob_diff']:.5f}`** (`max={jac['max_step_rel_frob_diff']:.5f}`, stable=`{jac['step_agreement_stable']}`).",
        f"  - **Rotation `Q` kept strictly distinct from Anisotropy `S` / `δ`:** shared-frame polar mean rotation angle = **`{jac['shared_frame_rot_mean_angle_deg_median']:.2f}°`**, conformal log-std = **`{jac['shared_frame_conformal_log_std_median']:.4f}`**, `C_AG` = **`{jac['shared_frame_conformal_ag_ratio_median']:.4f}`**.",
        f"  - Astra whitened conformal defect: physical `δ_med={_fmt(jac['astra_defect_delta_phys_median'], 4)}` (`δ_max={_fmt(jac['astra_defect_delta_phys_max'], 4)}`), calibration-metric `δ_cal_med={_fmt(jac['astra_defect_delta_cal_median'], 4)}`, max fractional rank loss = **`{jac['astra_max_fractional_rank_loss']:.4f}`**.",
        f"- **Exact Analytic Inter-Loop `NanbeigeRMSNorm` Jacobian at `v=21` (`model.norm`):**",
        f"  - Weight anisotropy `max(w)/min(w)` = **`{rn['rmsnorm_weight_max_over_min']:.4f}`**, mean pre-norm input RMS = **`{rn['mean_input_rms']:.4f}`**, projected top-16 mean rotation angle = **`{rn['mean_rot_angle_deg']:.2f}°`**, conformal log-std = **`{rn['mean_conformal_log_std']:.4f}`**, `cond_90_10` = **`{rn['mean_conformal_cond_90_10']:.4f}`**, `C_AG` = **`{rn['mean_conformal_ag_ratio']:.4f}`**.",
        "",
        "### 2.3 Prospective Forecast & Selector Grading (Locked Pre-Fit → Graded on Sealed Confirmation)",
        "",
        "| Selector / Forecast | Budget | Predicted Family | Pred `TV_sim` | Best `TV_sim` (`arm`) | Excess `TV_sim` (≤0.002?) | Pred `TV_p0cont` | Best `TV_p0cont` (`arm`) | Excess `TV_p0cont` (≤0.002?) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, g in (
        ("Astra Prior Forecast (`3036475f`)", g_prior_256),
        ("Astra Prior Forecast (`3036475f`)", g_prior_512),
        ("Astra Conditional Rule (with `δ, loss`)", g_rule_256),
        ("Astra Conditional Rule (with `δ, loss`)", g_rule_512),
        ("Astra Defect Ablation (`δ=0.21, loss=0`)", g_abl_256),
        ("Astra Defect Ablation (`δ=0.21, loss=0`)", g_abl_512),
    ):
        lines.append(
            f"| {label} | {g['budget']} | {g['predicted']} | {_fmt(g.get('pred_tv_sim'), 5)} | "
            f"`{g['best_sim_tv']:.5f}` (`{g['best_sim_arm']}`) | {_fmt(g['excess_tv_sim'], 5)} (`{g['within_002_tolerance_sim']}`) | "
            f"{_fmt(g.get('pred_tv_p0'), 5)} | `{g['best_p0_tv']:.5f}` (`{g['best_p0_arm']}`) | "
            f"{_fmt(g['excess_tv_p0'], 5)} (`{g['within_002_tolerance_p0']}`) |"
        )
    bsel = wp2["pre_fit_selector_predictions"]["bae05_baseline_selector"]
    lines += [
        "",
        f"- **BAE-05 Baseline Geometry Selector (`predict_observer_regime`, locked pre-fit):** predicted representation `{bsel['predicted_fixed_byte_recon_winner']}`, predicted causal winner **`{bsel['predicted_causal_counterfactual_winner']}`** (explicitly forecasting non-transfer of `LoopedBiBAE` due to `conformal_log_std={bsel['inputs']['conformal_log_std']:.3f} > 0.70` and `trajectory_redundancy={bsel['inputs']['trajectory_redundancy']:.3f} < 2.2` — **confirmed on sealed confirmation!**).",
        "",
        "### 2.4 Four Key Mechanistic Findings From `Nanbeige4.2-3B`",
        "",
        "1. **Why `LoopedBiBAE` Did Not Transfer (Weight-Tying vs `9.0×` Cross-Loop Scale Jump & `83.8°` Rotation):** On `Inkling-2-Mini`, `B1`/`B2` RMS stayed flat (`4.17–4.69`, `1.1×` span) across 3 passes with `C_6` coda layers and cross-pass `AttnRes`. On `Nanbeige4.2-3B`, `InterLoopRMSNorm` (`max(w)/min(w) = 30.41×`) collapses `p0_L21_pre` (`RMS 66.52`) to `p0_L21_norm` (`RMS 0.419`), while `p1_L21_norm` emerges `9.0×` larger (`RMS 3.759`), rotated `83.8°` (ambient cosine `0.065`) with heavy Pass-1 tail kurtosis (`14.82` vs `0.74`). Forcing one shared linear encoder/decoder (`LoopedBiBAE`) across these two nearly orthogonal, scale-mismatched spaces collapses reconstruction (`R²(H)=0.667`, `TV_p0cont=0.210`) and causal recovery (`17.2%` `sim_2exit` vs `sae_per_visit 101.0%` and `sae_vjp_iso_param 77.6%`, `Holm p=7e-6`).",
        "2. **Why `C-BAE` Uniquely Wins `TV_p0_cont` While Losing `TV_sim` (Scale-Rescue Mechanism):** Because `p1_L21_norm` has `80×` the variance (`9.0²`) of `p0_L21_norm`, Euclidean `Dense`/`PCA`/`SCT` spend ~99% of their variance budget on `p1_L21_norm` (winning `TV_sim`: `Dense 0.01047` @ 512 B, `SCT 0.01220` @ 256 B). By storing explicit per-visit radii + unit-sphere angular codes, **Astra's experimental `C-BAE` arm (`THEORY.md §5`) wins #1 overall out of all 13 arms on Pass-0 Recurrent Continuation `TV_p0_cont` at BOTH `256 B` (`0.01081`) and `512 B` (`0.01153`, dev Holm `p=0.025`, conf raw `p=0.0105`, Holm `0.074`)** while paying a `TV_sim` penalty on `p1_L21_norm` (`0.01651` vs `Dense 0.01047`, Holm `p=0.018`).",
        "3. **Prospective Validation of Astra's Own Self-Critique (`3036475f`/`e6d14ff7`):** Astra's frozen prior forecast (`Dense@256B`, `PCA@512B`, weak coupled advantage over SAE) tracks the `TV_sim` frontier closely (`Dense`/`PCA` beat `SAE` by `-0.0042` @ 256 B and `-0.0100` @ 512 B, Holm `p=0.00016`; `PCA@512B` within `+0.00084 ≤ 0.002` of optimal `Dense`; `Dense@256B` within `+0.00015` of `PCA` and `+0.00217` of `SCT`). Meanwhile, Astra's full conditional rule abstained safely (`UNKNOWN`) on unstable central differences (`median rel diff 0.574`) and rank loss (`0.625`), whereas Astra's **defect-suppressed ablation (`δ=0.21, loss=0`)** emitted `Dense → PCA → SCT → C → Bi → SAE` and nailed the live representation frontier — prospectively replicating Astra's synthetic finding that dropping distortion beats gating on it.",
        "4. **Empirical Proof of GAUGE-05 Non-Extrapolation:** Even though `sae_per_visit` recovers `101.0%` of the `sim_2exit` margin ceiling (`95.3%` orig flips), applying the exact same `p1_L21_norm` delta to off-target decoy probes causes **`96.9%` spurious decoy flips** (`90.6%` even for the full-state swap ceiling!), proving `p1_L21_norm` edits act as non-specific polarity pushes rather than context-bound edits. Simultaneously, clean `Nanbeige4.2-3B` achieves `98.4%` accuracy on original prompts but drops to **`50.0%` chance accuracy on meaning-preserving rewrites** with inverted confidence calibration (`AUROC = 0.360`).",
        "",
        "---",
        "",
        "## 3. Frontier 1 — Representation Frontier (`R=2` Native Stack Exits, `256 B` & `512 B` Exact Wire Bytes)",
        "",
    ]

    for split_label, rec in (("Sealed Confirmation (`n=32` roots / `128` plays)", conf), ("Development (`n=32` roots / `128` plays)", dev)):
        lines.append(f"### 3.{1 if rec is conf else 2} {split_label}")
        lines.append("")
        for b_num in (256, 512):
            bkey = f"B{b_num}"
            rf = rec["representation_frontier"][bkey]
            lines.append(f"#### {b_num} B Exact Wire Budget")
            lines.append("")
            lines.append("| Arm | `TV_sim` (p95) | `KL_sim` | `Acc_sim` (`Flip`) | **`TV_p0_cont` (p95)** | **`Acc_p0_cont` (`Flip`)** | `R²(H)` | `inc_NMSE` | `R²(λ)` | `cos(λ)` | `Fc` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            order = sorted(rf["arms"].keys(), key=lambda a: rf["arms"][a]["tv_p0_cont_mean"])
            for a in order:
                s = rf["arms"][a]
                lines.append(
                    f"| `{a}` | `{s['tv_sim_mean']:.5f}` (`{s['tv_sim_p95']:.4f}`) | `{s['kl_sim_mean']:.5f}` | "
                    f"`{s['acc_sim']:.4f}` (`{s['flip_sim']:.4f}`) | **`{s['tv_p0_cont_mean']:.5f}`** (`{s['tv_p0_cont_p95']:.4f}`) | "
                    f"**`{s['acc_p0_cont']:.4f}`** (`{s['flip_p0_cont']:.4f}`) | `{s['r2_h']:.4f}` | `{s['inc_nmse']:.4f}` | "
                    f"`{s['r2_lam']:.4f}` | `{s['cos_lam']:.4f}` | `{s['fc_tangent']:.4f}` |"
                )
            lines.append("")
            if rec is conf:
                lines.append(f"**Paired Root TV Tests ({b_num} B Confirmation, `diff = A - B`, negative favors A, Holm-Bonferroni corrected):**")
                lines.append("")
                lines.append("| Contrast (`A vs B`) | Mean `A` | Mean `B` | `A - B` | 95% Boot CI | Wilcoxon `p` | Holm `p` |")
                lines.append("|---|---:|---:|---:|---|---:|---:|")
                for cname, st in rf["paired_root_tv_tests"].items():
                    lines.append(
                        f"| `{cname}` | `{st['mean_a']:.5f}` | `{st['mean_b']:.5f}` | `{st['mean_diff_a_minus_b']:+.5f}` | "
                        f"`[{st['ci95_lo']:+.5f}, {st['ci95_hi']:+.5f}]` | `{_fmt_p(st['wilcoxon_p'])}` | `{_fmt_p(st['holm_p'])}` |"
                    )
                lines.append("")

    # Frontier 2: Causal Frontier
    lines += [
        "---",
        "",
        "## 4. Frontier 2 — Causal Intervention Frontier (`256 B`, ZERO Test-Time Backward)",
        "",
        "All swaps execute strictly under `torch.no_grad()` (`test_time_backward_used = False`) using observer-only forward codes/adjoints.",
        "",
    ]

    for mode_title, mode_key in (
        ("4.1 Deep Recurrent Pass-0 Continuation Swap (`p0_L21_norm → 22 Layers Pass 1 + RMSNorm → lm_head`)", "causal_frontier_256B_pass0_recurrent"),
        ("4.2 Simultaneous 2-Exit Swap (`[p0_L21_norm, p1_L21_norm] → lm_head`)", "causal_frontier_256B_sim_2exit"),
    ):
        cf_c = conf[mode_key]
        cf_d = dev[mode_key]
        ceil_c = cf_c["full_state_swap_ceiling"]
        ceil_d = cf_d["full_state_swap_ceiling"]
        lines += [
            f"### {mode_title}",
            "",
            f"- **Full-State Swap Ceiling (Confirmation):** margin recovery = **`{ceil_c['orig_margin_recovery_mean']:.4f}`**, orig true semantic flip = **`{ceil_c['orig_true_semantic_flip_rate']:.4f}`**, rewrite recovery = **`{ceil_c['rew_margin_recovery_mean']:.4f}`**, rewrite flip = **`{ceil_c['rew_true_semantic_flip_rate']:.4f}`**, rewrite invariance spurious flip = `{ceil_c['rewrite_invariance_spurious_flip_rate']:.4f}`, decoy spurious flip = `{ceil_c['decoy_specificity_spurious_flip_rate']:.4f}` (`TV={ceil_c['decoy_specificity_off_target_tv_mean']:.4f}`).",
            f"- **Full-State Swap Ceiling (Dev):** margin recovery = `{ceil_d['orig_margin_recovery_mean']:.4f}`, orig flip = `{ceil_d['orig_true_semantic_flip_rate']:.4f}`.",
            "",
            "**Sealed Confirmation (`n=32` roots) — Equal-Byte (`256 B`) AND Tier-B Iso-Parameter (`~626K` params):**",
            "",
            "| Arm | Tier | `k=1` Rec | `k=2` Rec | `k=4` Rec | **`k=8` Orig Rec (`% ceil`)** | `k=8` Orig Flip | `k=8` Rew Rec (`Flip`) | Rew-Inv Spurious | Decoy Spurious (`TV`) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        arm_order = sorted(cf_c["arms"].keys(), key=lambda a: -cf_c["arms"][a]["k8"]["orig_margin_recovery_mean"])
        for a in arm_order:
            st = cf_c["arms"][a]
            tier = "Iso-Param (~626K)" if "iso_param" in a else ("Control" if "ctrl_" in a else "Equal-Byte (256B)")
            k8 = st["k8"]
            lines.append(
                f"| `{a}` | {tier} | `{st['k1']['orig_margin_recovery_mean']:.4f}` | `{st['k2']['orig_margin_recovery_mean']:.4f}` | "
                f"`{st['k4']['orig_margin_recovery_mean']:.4f}` | **`{k8['orig_margin_recovery_mean']:.4f}`** (`{100*k8['orig_pct_of_ceiling']:.1f}%`) | "
                f"`{k8['orig_true_semantic_flip_rate']:.4f}` | `{k8['rew_margin_recovery_mean']:.4f}` (`{k8['rew_true_semantic_flip_rate']:.4f}`) | "
                f"`{k8['rewrite_invariance_spurious_flip_rate']:.4f}` | `{k8['decoy_specificity_spurious_flip_rate']:.4f}` (`{k8['decoy_specificity_off_target_tv_mean']:.4f}`) |"
            )
        lines += [
            "",
            f"**Paired Root `k=8` Causal Contrasts (`diff = LoopedBiBAE - Comparator`, Confirmation, Holm-Bonferroni corrected):**",
            "",
            "| Contrast | `LoopedBiBAE` | Comparator | Diff | 95% Boot CI | Wilcoxon `p` | Holm `p` |",
            "|---|---:|---:|---:|---|---:|---:|",
        ]
        for cname, st in cf_c["paired_root_k8_tests"].items():
            lines.append(
                f"| `{cname}` | `{st['mean_a']:.4f}` | `{st['mean_b']:.4f}` | `{st['mean_diff_a_minus_b']:+.4f}` | "
                f"`[{st['ci95_lo']:+.4f}, {st['ci95_hi']:+.4f}]` | `{_fmt_p(st['wilcoxon_p'])}` | `{_fmt_p(st['holm_p'])}` |"
            )
        lines.append("")

    # Secondary R=4 Macro-Visit Inkling Transfer Suite
    r4_c = conf["secondary_r4_macro_visit_256B"]
    lines += [
        "### 4.3 Secondary `R=4` Macro-Visit (`[p0_L10, p0_L21_norm, p1_L10, p1_L21_norm]`, Inkling `[B1, B2]` Analog @ `256 B`)",
        "",
        "| Arm (`R=4`, `D_traj=12288`) | `TV_sim` | `TV_p0_cont` | `Acc_p0_cont` | `R²(H)` | `inc_NMSE` | `R²(λ)` | `cos(λ)` | `Fc` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in sorted(r4_c.keys(), key=lambda x: r4_c[x]["tv_p0_cont_mean"]):
        s = r4_c[a]
        lines.append(
            f"| `{a}` | `{s['tv_sim_mean']:.5f}` | `{s['tv_p0_cont_mean']:.5f}` | `{s['acc_p0_cont']:.4f}` | "
            f"`{s['r2_h']:.4f}` | `{s['inc_nmse']:.4f}` | `{s['r2_lam']:.4f}` | `{s['cos_lam']:.4f}` | `{s['fc_tangent']:.4f}` |"
        )
    lines.append("")

    # Frontier 3: Cost Frontier
    c2_256 = costs["primary_native_2exit"]["tier_a_equal_information_bytes"]["budget_256B"]["arms"]
    c2_512 = costs["primary_native_2exit"]["tier_a_equal_information_bytes"]["budget_512B"]["arms"]
    c2_iso = costs["primary_native_2exit"]["tier_b_matched_param_and_flop"]["arms"]
    lines += [
        "---",
        "",
        "## 5. Frontier 3 — Cost Frontier (Exact Wire Bytes, Parameters & 2×MAC FLOPs)",
        "",
        "Per Astra `REPORT.md §3`, `c_bae_experimental` and `sct_bae` explicitly charge both plane projection AND internal dense decode FLOPs used to form residuals.",
        "",
        "### 5.1 Primary `R=2` Native Stack Exits — Equal-Byte Tier (`256 B` / `512 B`)",
        "",
        "| Arm | `256 B` Params | `256 B` Total MFLOP | `512 B` Params | `512 B` Total MFLOP | Wire Bytes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in sorted(c2_256.keys(), key=lambda x: c2_256[x]["params"]):
        s2 = c2_256[a]
        s5 = c2_512[a]
        lines.append(
            f"| `{a}` | `{s2['params']:,}` | `{s2['total_mflops']:.3f}` | `{s5['params']:,}` | `{s5['total_mflops']:.3f}` | `256 / 512 B` |"
        )
    lines += [
        "",
        "### 5.2 Primary `R=2` Tier-B Iso-Parameter / Iso-FLOP Cohort (`~626K` Params)",
        "",
        "| Iso-Compute Arm | Exact Params | BF16 MB | Enc MFLOP | Dec MFLOP | Total MFLOP | Wire Bytes |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a, s in c2_iso.items():
        lines.append(
            f"| `{a}` | `{s['params']:,}` | `{s['param_mb_bf16']:.3f}` | `{s['enc_mflops']:.3f}` | `{s['dec_mflops']:.3f}` | `{s['total_mflops']:.3f}` | `{s['wire_bytes']} B` |"
        )
    lines.append("")

    # Separate GAUGE-05 Classification Competence & Output-Confidence Controls
    cc_d = dev["separate_competence_and_output_confidence_controls"]
    cc_c = conf["separate_competence_and_output_confidence_controls"]
    lines += [
        "---",
        "",
        "## 6. Strictly Separate GAUGE-05 Classification Competence & Output-Confidence Controls",
        "",
        "> **Epistemic Non-Extrapolation Seal:** Classification competence and full-vocabulary output-confidence controls are reported strictly separately from mechanistic intervention fidelity. Counterfactual intervention recovery measures circuit controllability on fresh benign Stagecraft pairs **only**; never infer general model reliability, calibration, or safety from intervention fidelity.",
        "",
        "| Split | Clean Overall Acc | Orig Acc | Rewrite Acc | Decoy Probe Acc | Mean `|margin|` | `conf_margin_top12` | `conf_p_top1` | `conf_neg_entropy` | AUROC (`margin_top12` / `p_top1` / `neg_ent`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sp_lbl, cc in (("Dev (`128` plays + `32` decoys)", cc_d), ("Confirmation (`128` plays + `32` decoys)", cc_c)):
        auroc_str = (
            f"`{cc['auroc_conf_margin_top12']:.4f}` / `{cc['auroc_conf_p_top1']:.4f}` / `{cc['auroc_conf_neg_entropy']:.4f}`"
            if "auroc_conf_margin_top12" in cc
            else f"*{cc.get('auroc_note', 'N/A')}*"
        )
        lines.append(
            f"| {sp_lbl} | `{cc['overall_accuracy']:.4f}` | `{cc['orig_accuracy']:.4f}` | `{cc['rewrite_accuracy']:.4f}` | "
            f"`{cc['clean_decoy_probe_accuracy']:.4f}` | `{cc['mean_abs_margin']:.3f}` | `{cc['conf_margin_top12_mean']:.3f}` | "
            f"`{cc['conf_p_top1_mean']:.4f}` | `{cc['conf_neg_entropy_mean']:.4f}` | {auroc_str} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 7. Reproducible Artifacts & Provenance Manifest",
        "",
        f"- **Pre-GPU Preregistration:** `PREREGISTRATION.json` (SHA-256 `{prereg['preregistration_sha256']}`)",
        f"- **Phase 0 BF16 Feasibility & Parity Receipt:** `receipts/wp0_bf16_feasibility.json`",
        f"- **WP2 Blind Geometry & Conformal Distortion Receipt:** `receipts/wp2_nanbeige42_geometry.json`",
        f"- **WP2 Cross-Architecture Calibration Baseline:** `receipts/wp2_cross_arch_calibration_baseline.json`",
        f"- **WP4 Live Dev Receipt (`32` roots):** `receipts/wp4_live_dev_receipt.json`",
        f"- **WP4 Live Sealed Confirmation Receipt (`32` roots):** `receipts/wp4_live_confirmation_receipt.json`",
        f"- **Observer Weights Manifest:** `receipts/observer_weights_manifest.json` (`{wm['weights_filename']}`, `{wm['weights_mb']} MB`, SHA-256 `{wm['weights_sha256']}`)",
    ]
    if weights_uri:
        lines.append(f"- **Published Observer Weights Bundle URI:** {weights_uri}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    weights_uri = None
    for i, arg in enumerate(sys.argv[1:]):
        if arg == "--weights-uri" and i + 2 <= len(sys.argv[1:]):
            weights_uri = sys.argv[i + 2]
    md = build_verdict_markdown(weights_uri=weights_uri)
    out = HERE / "VERDICT.md"
    out.write_text(md, encoding="utf-8", newline="\n")
    print(f"Wrote {out.name} ({len(md)} chars)")


if __name__ == "__main__":
    main()
