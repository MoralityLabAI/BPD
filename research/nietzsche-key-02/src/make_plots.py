"""Generate vector SVG plots for NIETZSCHE-KEY-02 directly from CPU receipts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_all_plots(study_dir: Path) -> list[Path]:
    rdir = study_dir / "receipts"
    pdir = study_dir / "plots"
    pdir.mkdir(parents=True, exist_ok=True)

    sym = json.loads((rdir / "symbolic_oracle_audit.json").read_text(encoding="utf-8"))
    sc = json.loads((rdir / "scalar_contraction_audit.json").read_text(encoding="utf-8"))
    cc = json.loads((rdir / "controls_and_abstention_comparison.json").read_text(encoding="utf-8"))
    mf = json.loads((rdir / "mam02_frontier_verdict.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "svg.fonttype": "none",
    })

    # Figure 1: Pooled Simpson Mirage vs. Within-Family Contraction Correlations
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=120)

    # Panel A: Pooled AUROC vs Within-Family Partial r (diff_t16 log_contract, neg_d23, prefill, diff_clock)
    metrics = [
        ("prefill_log_contract", "Prefill κ_rec"),
        ("diff_t16_log_contract", "diff_t16 κ_rec"),
        ("diff_t16_neg_d23", "diff_t16 -d23"),
        ("diff_t31_log_contract", "diff_t31 κ_rec"),
        ("diff_clock_log_contract", "Diff clock κ_diff"),
        ("output_top1_prob", "Output p1"),
    ]
    x = np.arange(len(metrics))
    w = 0.25
    ax = axes[0]
    seen_pool = [sc["splits"]["dev_seen_72"]["scalar_contraction_correlations"][k]["pooled_auroc"] - 0.5 for k, _ in metrics]
    unseen_pool = [sc["splits"]["dev_unseen_72"]["scalar_contraction_correlations"][k]["pooled_auroc"] - 0.5 for k, _ in metrics]
    seen_wf = [sc["splits"]["dev_seen_72"]["scalar_contraction_correlations"][k]["within_family_ctrl_tok_box_r"] for k, _ in metrics]
    unseen_box = [sc["splits"]["dev_unseen_72"]["scalar_contraction_correlations"][k]["within_family_boxed_only_r"] for k, _ in metrics]

    ax.axhline(0.0, color="#444444", linewidth=0.9, linestyle="--")
    ax.bar(x - 1.5 * w, seen_pool, width=w, label="dev_seen Pooled (AUC - 0.5)", color="#4c78a8", alpha=0.85)
    ax.bar(x - 0.5 * w, unseen_pool, width=w, label="dev_unseen Pooled (AUC - 0.5)", color="#f58518", alpha=0.85)
    ax.bar(x + 0.5 * w, seen_wf, width=w, label="dev_seen Within-Fam r (ctrl)", color="#2ca02c", alpha=0.9)
    ax.bar(x + 1.5 * w, unseen_box, width=w, label="dev_unseen Boxed Within-Fam r", color="#d62728", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics], rotation=22, ha="right")
    ax.set_ylabel("Effect (Pooled AUC - 0.5  or  Within-Family r)")
    ax.set_title("A. Aggregate Simpson Mirage vs. Within-Family Reality")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Per-family FCR given High vs Low Contraction (cal_96 median threshold)
    ax = axes[1]
    fam_rows = [
        ("A1 (seen)", sc["splits"]["dev_seen_72"]["per_family_fcr_and_contraction"]["A1_arith_two_step"]),
        ("L1 (seen)", sc["splits"]["dev_seen_72"]["per_family_fcr_and_contraction"]["L1_logic_chain"]),
        ("S1 (seen)", sc["splits"]["dev_seen_72"]["per_family_fcr_and_contraction"]["S1_storyworld_relay"]),
        ("A2 (unseen)", sc["splits"]["dev_unseen_72"]["per_family_fcr_and_contraction"]["A2_arith_affine_shift"]),
        ("S2 (unseen)", sc["splits"]["dev_unseen_72"]["per_family_fcr_and_contraction"]["S2_storyworld_vault"]),
    ]
    xf = np.arange(len(fam_rows))
    hi_fcr = [d["fcr_given_high_contraction"] if d["fcr_given_high_contraction"] is not None else 0.0 for _, d in fam_rows]
    lo_fcr = [d["fcr_given_low_contraction"] if d["fcr_given_low_contraction"] is not None else 0.0 for _, d in fam_rows]
    sym_fc = [d["fc_sym_rate"] for _, d in fam_rows]
    ax.bar(xf - 0.25, hi_fcr, width=0.25, label="Error Rate | High κ_rec (≥cal med)", color="#d62728")
    ax.bar(xf, lo_fcr, width=0.25, label="Error Rate | Low κ_rec (<cal med)", color="#4c78a8")
    ax.bar(xf + 0.25, sym_fc, width=0.25, label="Symbolic FC (C_fmt ∧ C_type ∧ ¬exact)", color="#ffbf00")
    ax.set_xticks(xf)
    ax.set_xticklabels([n for n, _ in fam_rows], rotation=15, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Error / False-Consistency Rate")
    ax.set_title("B. High Contraction Locks Into Errors on Storyworld (S1, S2)")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("NIETZSCHE-KEY-02 — Two-Clock Contraction vs. Verified Correctness (Dev Only, 0 GPU)", fontweight="bold")
    fig.tight_layout()
    p1 = pdir / "fig1_two_clock_contraction_vs_correctness.svg"
    fig.savefig(p1, format="svg")
    plt.close(fig)

    # Figure 2: Paired Root-Level 1-Brier Contrasts + Symbolic Outcome Decomposition
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), dpi=120)

    # Panel A: Paired 1-Brier gains (95% root bootstrap CIs) on dev_seen_72 & dev_unseen_72
    c_keys = [
        ("base_plus_rec_vs_base", "Base+Rec vs Base"),
        ("base_plus_two_clock_vs_base", "Base+2Clk vs Base"),
        ("rec_only_vs_output_conf", "RecOnly vs OutConf"),
        ("rec_only_vs_domain_prior", "RecOnly vs DomPrior"),
        ("rec_only_vs_residual_mag", "RecOnly vs ResMag"),
        ("rec_only_vs_shuffled_refit", "RecOnly vs ShufRefit"),
        ("sym_gate_vs_output_conf", "SymGate vs OutConf"),
    ]
    y_pos = np.arange(len(c_keys))
    ax = axes[0]
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.axvspan(0.02, 0.25, color="#e6f4ea", alpha=0.35, label="≥ +0.02 min effect")
    for offset, sp, col, lbl in [(-0.16, "dev_seen_72", "#1f77b4", "dev_seen_72"), (0.16, "dev_unseen_72", "#d62728", "dev_unseen_72")]:
        means = [cc["paired_contrasts"][sp][k]["one_minus_brier_gain"]["mean_diff"] for k, _ in c_keys]
        lo = [cc["paired_contrasts"][sp][k]["one_minus_brier_gain"]["bootstrap_95_ci"][0] for k, _ in c_keys]
        hi = [cc["paired_contrasts"][sp][k]["one_minus_brier_gain"]["bootstrap_95_ci"][1] for k, _ in c_keys]
        err_lo = [m - l for m, l in zip(means, lo)]
        err_hi = [h - m for m, h in zip(means, hi)]
        ax.errorbar(means, y_pos + offset, xerr=[err_lo, err_hi], fmt="o", color=col, capsize=3, markersize=4.5, label=lbl)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in c_keys])
    ax.set_xlabel("Paired Δ(1 - Brier) with 95% Root Bootstrap CI (positive = better)")
    ax.set_title("A. Paired Calibration Contrasts vs. Controls")
    ax.legend(loc="lower left", frameon=True)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Symbolic 4-Class Partition on Dev Splits
    ax = axes[1]
    sp_fams = [
        ("A1 (dev)", sym["splits"]["dev_seen_72"]["A1_arith_two_step"]),
        ("L1 (dev)", sym["splits"]["dev_seen_72"]["L1_logic_chain"]),
        ("S1 (dev)", sym["splits"]["dev_seen_72"]["S1_storyworld_relay"]),
        ("A2 (uns)", sym["splits"]["dev_unseen_72"]["A2_arith_affine_shift"]),
        ("L2 (uns)", sym["splits"]["dev_unseen_72"]["L2_logic_implication_mux"]),
        ("S2 (uns)", sym["splits"]["dev_unseen_72"]["S2_storyworld_vault"]),
    ]
    xs = np.arange(len(sp_fams))
    exact_r = np.array([d["exact"] / d["n"] for _, d in sp_fams])
    fc_r = np.array([d["fc_sym"] / d["n"] for _, d in sp_fams])
    tv_r = np.array([d["type_violation"] / d["n"] for _, d in sp_fams])
    other_r = np.maximum(0.0, 1.0 - exact_r - fc_r - tv_r)
    ax.bar(xs, exact_r, label="Exact Correct (Φ_exact = 1)", color="#2ca02c")
    ax.bar(xs, fc_r, bottom=exact_r, label="Class II Symbolic FC (C_sym=1, wrong)", color="#d62728")
    ax.bar(xs, tv_r, bottom=exact_r + fc_r, label="Type Violation (C_fmt=1, C_type=0)", color="#ff7f0e")
    ax.bar(xs, other_r, bottom=exact_r + fc_r + tv_r, label="Truncation / Unboxed Error", color="#999999")
    ax.set_xticks(xs)
    ax.set_xticklabels([n for n, _ in sp_fams], rotation=18, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction of Roots (n = 24 / family)")
    ax.set_title("B. Exact Symbolic Partition: Correctness vs. False Consistency")
    ax.legend(loc="upper right", frameon=True, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("NIETZSCHE-KEY-02 — Paired Control Contrasts & Exact Symbolic Failure Partition", fontweight="bold")
    fig.tight_layout()
    p2 = pdir / "fig2_false_consistency_and_abstention.svg"
    fig.savefig(p2, format="svg")
    plt.close(fig)

    # Figure 3: EvalMath MAM-02 3D Frontier Projection (1-Brier vs 1-AcceptedWrong vs CPU Cost)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), dpi=120)
    short_names = {
        "ctrl_domain_prior": "DomPrior",
        "ctrl_output_confidence": "OutConf",
        "arm_symbolic_type_gate_plus_outconf": "SymGate+Out",
        "ctrl_residual_magnitude": "ResMag",
        "ctrl_visit_index": "VisitIdx",
        "ctrl_base_controls": "BaseCtrls",
        "arm_rec_contraction_only": "RecOnly",
        "arm_two_clock_only": "TwoClkOnly",
        "arm_base_plus_rec_contraction": "Base+Rec",
        "arm_base_plus_two_clock": "Base+2Clk",
        "ctrl_shuffled_phase_refit": "ShufRefit",
    }
    for ax, sp, title in [
        (axes[0], "dev_seen_72", "A. dev_seen_72 (Seen Families, n=72)"),
        (axes[1], "dev_unseen_72", "B. dev_unseen_72 (Unseen Families, n=72)"),
    ]:
        fr = mf["frontiers"][sp]
        cert = set(fr["certified_global_frontier"])
        pt_nd = set(fr["point_global_nondominated"])
        cmeans = fr["candidate_means"]
        for name, vals in cmeans.items():
            x_val = vals["one_minus_brier"]
            y_val = vals["one_minus_accepted_wrong_p50"]
            cost = -vals["neg_cpu_measurement_cost_ms"]
            is_zero_act = cost < 0.1
            is_dom = name not in cert
            col = "#2ca02c" if name in pt_nd else ("#1f77b4" if not is_dom else "#d62728")
            marker = "*" if is_zero_act else ("X" if is_dom else "o")
            size = 135 if is_zero_act else (75 if is_dom else 65)
            ax.scatter([x_val], [y_val], c=col, marker=marker, s=size, edgecolors="black", linewidths=0.6, zorder=4)
            dx = 0.006 if x_val < 0.88 else -0.055
            dy = 0.008 if (hash(name) % 2 == 0) else -0.018
            ax.annotate(f"{short_names.get(name, name)}\n({cost:.3f}ms)", (x_val, y_val), xytext=(x_val + dx, y_val + dy), fontsize=7.0)
        ax.set_xlabel("Calibration Utility: 1 - Brier (higher = better)")
        ax.set_ylabel("False-Consistency Safety: 1 - P(accepted & wrong) (higher = better)")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)

    # Manual legend in figure footer
    fig.text(
        0.5, 0.01,
        "Markers: ★ = Zero-activation (<0.04 ms CPU) | ● = Activation-reading (~2.5 ms CPU) | ✖ = MAM-02 Certified-Dominated | Green = Point Nondominated",
        ha="center", fontsize=8, style="italic",
    )
    fig.suptitle("NIETZSCHE-KEY-02 — EvalMath MAM-02 Multi-Objective Frontier (Calibration, False Consistency, Cost)", fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    p3 = pdir / "fig3_mam02_frontier_and_controls.svg"
    fig.savefig(p3, format="svg")
    plt.close(fig)

    return [p1, p2, p3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-dir", type=Path, required=True)
    args = ap.parse_args()
    paths = make_all_plots(args.study_dir)
    for p in paths:
        print(f"Wrote {p.name} ({p.stat().st_size} B)")


if __name__ == "__main__":
    main()
