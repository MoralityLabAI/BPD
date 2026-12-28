"""Generate 3 publication-grade SVG figures for NK-COHOMOLOGY-02 directly from frozen empirical audit receipts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "crimson": "#C0392B",
    "slate": "#475569",
    "violet": "#6D28D9",
    "emerald": "#059669",
    "light": "#E2E8F0",
}

COHORT_ORDER = [
    ("nanbeige_p2xC4_dev_unseen", "Nanbeige\nP2xC4"),
    ("nanbeige_p4xC4_dev_unseen", "Nanbeige\nP4xC4"),
    ("dory_p4xC4_dev_seen", "Dory\nseen"),
    ("dory_p4xC4_dev_unseen", "Dory\nunseen"),
    ("huginn_p4xC4_dev_seen", "Huginn\nseen"),
    ("huginn_p4xC4_dev_unseen", "Huginn\nunseen"),
    ("basil_p4xP2_dev_seen", "Basil\nseen"),
    ("basil_p4xP2_dev_unseen", "Basil\nunseen"),
]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "svg.fonttype": "none",
        "svg.hashsalt": "nk-cohomology-02-svg-deterministic",
    })


def make_fig1_p1_p2(audit: dict[str, Any], out_path: Path) -> None:
    cohorts = audit["cohorts"]
    labels = [lbl for _, lbl in COHORT_ORDER]
    x = np.arange(len(COHORT_ORDER))

    # Panel A: P1 paired Delta AUROC (Prism/Ladder Harm - Single-Chain Raw) with 95% CI
    d_p1 = [cohorts[k]["P1_single_chain_vs_prism"]["delta_auroc_prism_minus_chain"]["delta"] for k, _ in COHORT_ORDER]
    lo_p1 = [d - cohorts[k]["P1_single_chain_vs_prism"]["delta_auroc_prism_minus_chain"]["ci95"][0] for (k, _), d in zip(COHORT_ORDER, d_p1)]
    hi_p1 = [cohorts[k]["P1_single_chain_vs_prism"]["delta_auroc_prism_minus_chain"]["ci95"][1] - d for (k, _), d in zip(COHORT_ORDER, d_p1)]

    # Panel B: P2 paired Delta AUROC (Harmonic - Raw) with 95% CI + native scale jump annotations
    d_p2 = [cohorts[k]["P2_hodge_gauge_drift_separation"]["delta_auroc_harm_minus_raw"]["delta"] for k, _ in COHORT_ORDER]
    lo_p2 = [d - cohorts[k]["P2_hodge_gauge_drift_separation"]["delta_auroc_harm_minus_raw"]["ci95"][0] for (k, _), d in zip(COHORT_ORDER, d_p2)]
    hi_p2 = [cohorts[k]["P2_hodge_gauge_drift_separation"]["delta_auroc_harm_minus_raw"]["ci95"][1] - d for (k, _), d in zip(COHORT_ORDER, d_p2)]

    # Panel C: P2 9x Gauge-Shift Invariance (eta_obs before vs after 9x shift, while ||omega_harm|| diff <= 3.6e-15)
    eta_pre = [cohorts[k]["P2_hodge_gauge_drift_separation"]["mean_eta_obs_before_9x"] for k, _ in COHORT_ORDER]
    eta_post = [max(1e-7, cohorts[k]["P2_hodge_gauge_drift_separation"]["mean_eta_obs_after_9x"]) for k, _ in COHORT_ORDER]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=120)
    fig.suptitle(
        "NK-COHOMOLOGY-02 (P1 & P2): Cyclic Prism Gain and Hodge Gauge-Drift Separation Across 4 Looped Models",
        fontsize=11.5, fontweight="bold", y=0.98,
    )

    # Panel A
    ax = axes[0]
    cols = [PALETTE["emerald"] if (d - l) > 0 else (PALETTE["teal"] if d > 0 else PALETTE["slate"]) for d, l in zip(d_p1, lo_p1)]
    ax.axhline(0.0, color="#111111", lw=1.0)
    ax.bar(x, d_p1, color=cols, alpha=0.85, width=0.62, edgecolor="#1E293B", lw=0.7)
    ax.errorbar(x, d_p1, yerr=[lo_p1, hi_p1], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Paired ΔAUROC (Prism Harm − Chain Raw)")
    ax.set_title("A. P1: Cyclic Prism/Ladder vs. Single Chain")
    ax.set_ylim(-0.78, 0.62)
    ax.text(
        0.02, 0.96,
        "Algebraic 0 on single chain & naive cochain:\n8/8 cohorts <= 1.3e-14\nCI+ empirical gain: 2/8 (Nanbeige P4xC4, Basil unseen)",
        transform=ax.transAxes, va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"),
    )

    # Panel B
    ax = axes[1]
    cols2 = [PALETTE["emerald"] if (d - l) > 0 else (PALETTE["amber"] if d > 0 else PALETTE["slate"]) for d, l in zip(d_p2, lo_p2)]
    ax.axhline(0.0, color="#111111", lw=1.0)
    ax.bar(x, d_p2, color=cols2, alpha=0.85, width=0.62, edgecolor="#1E293B", lw=0.7)
    ax.errorbar(x, d_p2, yerr=[lo_p2, hi_p2], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Paired ΔAUROC (||ω_harm|| − ||ω_raw||)")
    ax.set_title("B. P2: Hodge Harmonic vs. Raw Edge Norm")
    ax.set_ylim(-0.55, 0.90)
    ax.text(
        0.02, 0.96,
        "Gains appear where native scale drift is large:\nNanbeige P4xC4 (21.6x reset): +0.227\nBasil unseen (7.4x contraction): +0.239 (CI+)\nUnit/const-norm (Dory 1.1x, Huginn 1.0x): ~0",
        transform=ax.transAxes, va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"),
    )

    # Panel C
    ax = axes[2]
    w = 0.36
    ax.bar(x - w / 2, eta_pre, width=w, color=PALETTE["navy"], label="Before 9x shift (η_obs)")
    ax.bar(x + w / 2, eta_post, width=w, color=PALETTE["crimson"], label="After 9x shift (η_obs collapses)")
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 2.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Harmonic Energy Fraction η_obs (log)")
    ax.set_title("C. P2: 9x Observer-Shift Invariance")
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.9)
    ax.text(
        0.02, 0.96,
        "Max Δ||ω_harm|| under 9x shift:\n<= 3.60e-15 across all 8/8 cohorts\nRaw ||ω|| drowned (>99.9% exact gauge drift)",
        transform=ax.transAxes, va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec="#FDBA74"),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def make_fig2_p3_p5(audit: dict[str, Any], out_path: Path) -> None:
    cohorts = audit["cohorts"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=120)
    fig.suptitle(
        "NK-COHOMOLOGY-02 (P3 & P5): Wall Curvature Regimes, Behavioral Non-Flatness, and Partial-Support X_supp",
        fontsize=11.5, fontweight="bold", y=0.98,
    )

    # Panel A: P3 Holonomy-defined RESOLVE vs PERSIST vs STABLE_OK wall max curvature on quad cohorts
    p3_keys = [
        ("nanbeige_p2xC4_dev_unseen", "Nanbeige\nP2xC4"),
        ("nanbeige_p4xC4_dev_unseen", "Nanbeige\nP4xC4*"),
        ("dory_p4xC4_dev_seen", "Dory\nseen"),
        ("huginn_p4xC4_dev_seen", "Huginn\nseen*"),
        ("huginn_p4xC4_dev_unseen", "Huginn\nunseen*"),
    ]
    x = np.arange(len(p3_keys))
    w = 0.25
    v_res = [cohorts[k]["P3_bianchi_and_resolve_curvature"]["holonomy_regimes"]["RESOLVE"]["mean_wall_max_curv"] or 0.0 for k, _ in p3_keys]
    v_per = [cohorts[k]["P3_bianchi_and_resolve_curvature"]["holonomy_regimes"]["PERSIST"]["mean_wall_max_curv"] or 0.0 for k, _ in p3_keys]
    v_ok = [cohorts[k]["P3_bianchi_and_resolve_curvature"]["holonomy_regimes"]["STABLE_OK"]["mean_wall_max_curv"] or 0.0 for k, _ in p3_keys]

    ax = axes[0]
    ax.bar(x - w, v_res, width=w, color=PALETTE["teal"], label="RESOLVE")
    ax.bar(x, v_per, width=w, color=PALETTE["crimson"], label="PERSIST")
    ax.bar(x + w, v_ok, width=w, color=PALETTE["slate"], label="STABLE_OK")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in p3_keys], fontsize=8.0)
    ax.set_ylabel("Mean Max Wall Curvature |d_1(ω)|")
    ax.set_title("A. P3: Holonomy-Regime Wall Curvature (*Localized)")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.text(
        0.02, 0.96,
        "Bianchi identity max err <= 4.44e-16 (6/6)\nmin ρ_Bianchi >= 1.000 (6/6)\nRESOLVE > STABLE_OK: 3/6 cohorts\n(Dory unseen: 48/48 PERSIST)",
        transform=ax.transAxes, va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"),
    )

    # Panel B: Nanbeige Behavioral p1->p2 transition regimes (P4xC4_macro vs P2xC4_exits) — HONEST FALSIFICATION
    ax = axes[1]
    beh_labels = ["PERSIST\nERR (n=29)", "REGRESS\n(n=3)", "RESOLVE\n(n=15)", "STABLE\nOK (n=1)"]
    beh_keys = ["BEHAV_PERSIST_ERROR", "BEHAV_REGRESS_quad_worsened", "BEHAV_RESOLVE_quad_improved", "BEHAV_STABLE_ALL4_OK"]
    nb_p4_b = cohorts["nanbeige_p4xC4_dev_unseen"]["P3_bianchi_and_resolve_curvature"]["behavioral_p1_to_p2_regimes"]
    nb_p2_b = cohorts["nanbeige_p2xC4_dev_unseen"]["P3_bianchi_and_resolve_curvature"]["behavioral_p1_to_p2_regimes"]
    xb = np.arange(len(beh_keys))
    wb = 0.34
    ax.bar(xb - wb / 2, [nb_p4_b[k]["mean_max_wall_curv"] for k in beh_keys], width=wb, color=PALETTE["navy"], label="P4xC4 macro (21.6x reset)")
    ax.bar(xb + wb / 2, [nb_p2_b[k]["mean_max_wall_curv"] for k in beh_keys], width=wb, color=PALETTE["amber"], label="P2xC4 exits (7.5x reset)")
    ax.set_xticks(xb)
    ax.set_xticklabels(beh_labels, fontsize=7.8)
    ax.set_ylabel("Mean Max Wall Curvature (Behavioral p1->p2)")
    ax.set_title("B. P3 Falsification: Nanbeige Behavioral Transitions")
    ax.legend(loc="lower left", fontsize=7.4)
    ax.text(
        0.02, 0.96,
        "Non-flat real latent 2-cells (0.50–0.93):\nPERSIST_ERROR wall curv (1.13) > RESOLVE (0.89)\nWall curvature tracks unresolved contradiction,\nnot clean synthetic-fixture resolution alone.",
        transform=ax.transAxes, va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FCA5A5"),
    )

    # Panel C: P5 Partial-Support X_supp vs Forced-Total Sentinel Imputation (0 -> 10)
    ax = axes[2]
    p5_keys = [
        ("nanbeige_p4xC4_dev_unseen", "Nanbeige\nP4xC4 (n=18)"),
        ("nanbeige_p2xC4_dev_unseen", "Nanbeige\nP2xC4 (n=13)"),
        ("dory_p4xC4_dev_seen", "Dory\nseen (n=4)"),
        ("huginn_p4xC4_dev_unseen", "Huginn\nunseen (n=1)"),
        ("basil_p4xP2_dev_seen", "Basil\nseen (n=3)"),
    ]
    xp = np.arange(len(p5_keys))
    wp = 0.25
    h_xsupp = [cohorts[k]["P5_partial_support_Xsupp_vs_forced_total"]["partial_cyclic_x_supp_mean_harm"] for k, _ in p5_keys]
    h_tot0 = [cohorts[k]["P5_partial_support_Xsupp_vs_forced_total"]["partial_cyclic_x_tot_sent0_mean_harm"] for k, _ in p5_keys]
    h_tot10 = [cohorts[k]["P5_partial_support_Xsupp_vs_forced_total"]["partial_cyclic_x_tot_sent10_mean_harm"] for k, _ in p5_keys]
    ax.bar(xp - wp, h_xsupp, width=wp, color=PALETTE["emerald"], label="X_supp (0.0 sentinel drift)")
    ax.bar(xp, h_tot0, width=wp, color=PALETTE["amber"], label="Forced-Total sentinel=0")
    ax.bar(xp + wp, h_tot10, width=wp, color=PALETTE["crimson"], label="Forced-Total sentinel=10")
    ax.set_xticks(xp)
    ax.set_xticklabels([l for _, l in p5_keys], fontsize=7.6)
    ax.set_ylabel("Mean Harmonic Norm ||ω_harm||")
    ax.set_title("C. P5: X_supp Invariance vs. Forced-Total Explosion")
    ax.legend(loc="upper right", fontsize=7.3)
    ax.text(
        0.02, 0.96,
        "X_supp drift = 0.000 (8/8 cohorts)\nForced-total sentinel jump: +6.06 to +14.28\nOOD G1 catch: Basil unseen 72/72, Dory N4 16/16",
        transform=ax.transAxes, va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#6EE7B7"),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def make_fig3_p4_covspec(audit: dict[str, Any], out_path: Path) -> None:
    cohorts = audit["cohorts"]
    labels = [lbl for _, lbl in COHORT_ORDER]
    x = np.arange(len(COHORT_ORDER))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=120)
    fig.suptitle(
        "NK-COHOMOLOGY-02 (P4 & Coverage Spec v1): Head-to-Head Controls, MAM-02 Frontier, and Fail-Closed G1 Abstention",
        fontsize=11.5, fontweight="bold", y=0.98,
    )

    # Panel A: 1 - Brier across arms on all 8 cohorts
    ax = axes[0]
    w = 0.20
    arms = [
        ("ctrl_output_confidence", "Output Conf (0.02ms)", PALETTE["navy"]),
        ("arm_cohom_anchored_obs", "Cohom Anchored", PALETTE["teal"]),
        ("arm_cohom_plus_outconf", "Cohom + OutConf", PALETTE["violet"]),
        ("ctrl_shuffled_visit_refit", "Shuffled Refit", PALETTE["slate"]),
    ]
    for i, (akey, albl, acol) in enumerate(arms):
        vals = [cohorts[k]["P4_anchored_observability_and_dark_fiber"]["arm_evaluations"][akey]["one_minus_brier"] for k, _ in COHORT_ORDER]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=acol, label=albl, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Proper Score (1 − Brier; higher is better)")
    ax.set_ylim(0.42, 1.02)
    ax.set_title("A. P4: Proper Score vs. Cheap & Shuffled Controls")
    ax.legend(loc="lower left", fontsize=7.2, ncol=2)
    ax.text(
        0.02, 0.97,
        "EvalMath preflight --strict: 0/32 READY (32/32 BLOCKED)\nNanbeige P4xC4: +0.0061 (37/48 wins, p=0.00022)\nHuginn seen/unseen: 0% FCR vs 31–50% outconf",
        transform=ax.transAxes, va="top", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"),
    )

    # Panel B: Gate G1 Cyclic Support Pass Rate vs Uncalibrated Cohomology Failure
    ax = axes[1]
    g1_rates = [cohorts[k]["coverage_specification_v1"]["gate_pass_rates"]["G1_cyclic_support_beta1_ge_1"] * 100.0 for k, _ in COHORT_ORDER]
    all4_rates = [cohorts[k]["coverage_specification_v1"]["gate_pass_rates"]["ALL_4_GATES_CERTIFIED"] * 100.0 for k, _ in COHORT_ORDER]
    w2 = 0.36
    ax.bar(x - w2 / 2, g1_rates, width=w2, color=PALETTE["emerald"], label="G1 Pass (β_1(X_supp) >= 1)")
    ax.bar(x + w2 / 2, all4_rates, width=w2, color=PALETTE["amber"], label="All 4 Gates (G1–G4) Pass")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Cohort Root Coverage (%)")
    ax.set_ylim(0, 118)
    ax.set_title("B. COHOM-COV-SPEC/v1: G1 OOD Catch & Coverage")
    ax.legend(loc="upper right", fontsize=7.4)
    # Annotate 0% OOD catches
    for idx_ood, note in [(3, "0% G1\n(16/16 OOD)"), (7, "0% G1\n(72/72 OOD)")]:
        ax.annotate(
            note, xy=(idx_ood, 2.0), xytext=(idx_ood, 34.0),
            ha="center", fontsize=7.2, fontweight="bold", color=PALETTE["crimson"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2),
        )

    # Panel C: Empirical Precondition Diagnostics (Loewner a_1 p95 & Latent 2-Cell Wall Non-Flatness)
    ax = axes[2]
    diag_keys = [
        ("nanbeige_p2xC4_dev_unseen", "Nanbeige\nP2xC4\n(n_fit=144)"),
        ("nanbeige_p4xC4_dev_unseen", "Nanbeige\nP4xC4\n(n_fit=144)"),
        ("dory_p4xC4_dev_seen", "Dory\nP4xC4\n(n_fit=12)"),
        ("huginn_p4xC4_dev_seen", "Huginn\nP4xC4\n(n_fit=12)"),
    ]
    xd = np.arange(len(diag_keys))
    a1_p95 = [cohorts[k]["loewner_a1_bootstrap_p95"] for k, _ in diag_keys]
    nonflat = [cohorts[k]["latent_2cell_flatness_walls_mean"] for k, _ in diag_keys]
    wd = 0.34
    ax.bar(xd - wd / 2, a1_p95, width=wd, color=PALETTE["crimson"], label="Loewner a_1 (95th pct; need < 1)")
    ax.bar(xd + wd / 2, nonflat, width=wd, color=PALETTE["navy"], label="Latent 2-Cell Wall Non-Flatness")
    ax.axhline(1.0, color=PALETTE["crimson"], ls="--", lw=1.2, label="Theorem T4 limit (a_1 = 1.0)")
    ax.set_xticks(xd)
    ax.set_xticklabels([l for _, l in diag_keys], fontsize=7.8)
    ax.set_ylabel("Dimensionless Ratio")
    ax.set_ylim(0, 3.0)
    ax.set_title("C. Why Universal Interpretability Fails: Preconditions")
    ax.legend(loc="upper left", fontsize=7.2)
    ax.text(
        0.02, 0.62,
        "Only n_fit=144 clears T4 (a_1 < 1.0);\nn_fit=12 violates Loewner stability.\nResidual nonlinear dark-fiber mirage:\n87.5%–100% even inside G1–G4.",
        transform=ax.transAxes, va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec="#FDBA74"),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate NK-COHOMOLOGY-02 SVG plots from receipts.")
    ap.add_argument("--study-dir", type=Path, required=True)
    args = ap.parse_args()
    sd = args.study_dir.resolve()
    audit = json.loads((sd / "receipts" / "nk_cohomology_02_empirical_audit.json").read_text(encoding="utf-8"))
    setup_style()
    pdir = sd / "plots"
    make_fig1_p1_p2(audit, pdir / "fig1_p1_p2_prism_and_gauge_drift.svg")
    make_fig2_p3_p5(audit, pdir / "fig2_p3_bianchi_resolve_and_p5_xsupp.svg")
    make_fig3_p4_covspec(audit, pdir / "fig3_p4_coverage_spec_and_evalmath.svg")
    print("[NK-COHOMOLOGY-02 PLOTS OK] Generated 3 SVG figures in", pdir)


if __name__ == "__main__":
    main()
