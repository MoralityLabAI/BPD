"""Generate publication-grade SVG figures for NK-GDL-02 ("Perspectival Transition Atlas")."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def plot_fig1_atlas_cells(rdir: Path, pdir: Path) -> None:
    s1 = _load(rdir / "suite1_npu_atlas_receipt.json")
    s2 = _load(rdir / "suite2_basil_atlas_receipt.json")

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8), dpi=120)

    # Panel A: Suite 1 Dory vs Huginn Lattice Levels across Visits (N1-N3 Seen vs N4 Unseen)
    ax = axes[0]
    vs = [0, 1, 2, 3]
    for sp, ls, lbl_tag, alpha in [
        ("dev_seen_16_quads", "-", "Seen N1-N3", 0.95),
        ("dev_unseen_16_quads", "--", "Unseen N4", 0.80),
    ]:
        cdict = s1["perspectival_atlas_cells_dory_vs_huginn"][sp]
        l1 = [cdict[f"v{r}"]["lattice_levels_1_to_4"]["level_1_local_relational"]["states_k10"]["overlap"] for r in vs]
        l2 = [cdict[f"v{r}"]["lattice_levels_1_to_4"]["level_2_global_relational"]["states"]["spearman_rho"] for r in vs]
        l3 = [cdict[f"v{r}"]["lattice_levels_1_to_4"]["level_3_calibrated_metric"]["cal_whitened_linear_cka"] for r in vs]
        l4 = [cdict[f"v{r}"]["lattice_levels_1_to_4"]["level_4_transition_dynamics"]["counterfactual_flip_vector_cosine"] for r in vs]
        ax.plot(vs, l3, ls + "o", color="#1d3557", alpha=alpha, lw=2.0, ms=5, label=f"L3 CKA ({lbl_tag})")
        ax.plot(vs, l2, ls + "s", color="#2a9d8f", alpha=alpha, lw=1.7, ms=4.5, label=f"L2 RDM rho ({lbl_tag})")
        ax.plot(vs, l1, ls + "^", color="#e9c46a", alpha=alpha, lw=1.6, ms=4.5, label=f"L1 kNN-10 ({lbl_tag})")
        ax.plot(vs, l4, ls + "D", color="#d62828", alpha=alpha, lw=2.0, ms=5, label=f"L4 Flip Cos ({lbl_tag})")
    ax.axhline(0.0, color="#222222", lw=0.9)
    ax.set_xticks(vs)
    ax.set_xticklabels(["v0", "v1", "v2", "v3"])
    ax.set_ylim(-0.20, 0.52)
    ax.set_ylabel("Agreement / Cosine")
    ax.set_title("A. Suite 1 (Dory vs Huginn): Rising CKA vs Negative Flip Cos")
    ax.legend(fontsize=6.5, ncol=2, loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.25)

    # Panel B: Suite 2 Basil-1B 4-Valued Cell Classification by Family (dev_seen_72, 88 cells)
    verdicts = ("RELIABLE_SHARED", "COMMON_ERROR_MIRAGE", "CHART_DISAGREE", "ABSTAIN_UNSUPPORTED")
    v_cols = {
        "RELIABLE_SHARED": "#2a9d8f",
        "COMMON_ERROR_MIRAGE": "#d62828",
        "CHART_DISAGREE": "#f4a261",
        "ABSTAIN_UNSUPPORTED": "#8d99ae",
    }
    fams = [
        ("Adj Visit\nPrefill", "adjacent_visit_prefill_last"),
        ("Adj Visit\ndiff_t31", "adjacent_visit_diff_t31"),
        ("Cross-Clock\nPref vs t31", "cross_clock_prefill_vs_diff_t31"),
        ("Cross-Dom\nPrefill", "cross_domain_prefill_last"),
        ("Cross-Dom\ndiff_t31", "cross_domain_diff_t31"),
    ]
    for pi, (sp, title_s) in enumerate([
        ("dev_seen_72", "B. Suite 2 Basil dev_seen_72 (88 Local Cells)"),
        ("dev_unseen_72", "C. Suite 2 Basil dev_unseen_72 (88 Local Cells)"),
    ]):
        ax = axes[pi + 1]
        bf = s2["atlas_cell_verdict_summary"][sp]["by_family"]
        xf = np.arange(len(fams))
        bottom = np.zeros(len(fams))
        for v in verdicts:
            vals = np.array([bf[fk][v] for _, fk in fams], dtype=float)
            ax.bar(xf, vals, bottom=bottom, width=0.58, color=v_cols[v], edgecolor="#222222", lw=0.5, label=v)
            for xi, val, b in zip(xf, vals, bottom):
                if val >= 2:
                    ax.text(xi, b + val / 2.0, f"{int(val)}", ha="center", va="center", fontsize=8, fontweight="bold", color="#111111")
            bottom += vals
        ax.set_xticks(xf)
        ax.set_xticklabels([fl for fl, _ in fams], fontsize=7.6)
        ax.set_ylabel("Number of Local Atlas Cells")
        ax.set_ylim(0, 28)
        ax.set_title(title_s)
        if pi == 0:
            ax.legend(fontsize=7.0, loc="upper left", framealpha=0.92)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("NK-GDL-02 Perspectival Transition Atlas: Lattice Decoupling & 4-Valued Local Cell Verdicts", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(pdir / "fig1_perspectival_atlas_cell_maps.svg", format="svg")
    plt.close(fig)


def plot_fig2_goodhart_and_common_errors(rdir: Path, pdir: Path) -> None:
    s1 = _load(rdir / "suite1_npu_atlas_receipt.json")
    s2 = _load(rdir / "suite2_basil_atlas_receipt.json")

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.9), dpi=120)

    # Panel A: Suite 1 Opposite-Pole Goodhart Collapse across BLC-21 Four Axes
    ax = axes[0]
    metrics = ["PosRec", "NegSp", "AUROC", "EvidFlip\n(orig)", "RewInv", "M_SNR", "1-Brier"]
    series = [
        ("Dory Seen (N1-N3)", s1["behavioral_four_axes_by_model"]["dory-1.0-4b"]["dev_seen_16_quads"], "#e76f51"),
        ("Dory Unseen (N4)", s1["behavioral_four_axes_by_model"]["dory-1.0-4b"]["dev_unseen_16_quads"], "#f4a261"),
        ("Huginn Seen (N1-N3)", s1["behavioral_four_axes_by_model"]["huginn-0125"]["dev_seen_16_quads"], "#1d3557"),
        ("Huginn Unseen (N4)", s1["behavioral_four_axes_by_model"]["huginn-0125"]["dev_unseen_16_quads"], "#457b9d"),
    ]
    x = np.arange(len(metrics))
    w = 0.20
    for si, (lbl, d, col) in enumerate(series):
        vals = [
            d["axis1_counterfactual_direction"]["pos_recall"],
            d["axis1_counterfactual_direction"]["neg_specificity"],
            d["axis1_counterfactual_direction"]["auroc"],
            d["axis1_counterfactual_direction"]["evid_flip_orig"],
            d["axis2_paraphrase_rewrite_invariance"]["rewrite_invariance_rate"],
            d["axis2_paraphrase_rewrite_invariance"]["mean_invariance_M_SNR"],
            d["axis4_calibration_and_uncertainty"]["one_minus_brier"],
        ]
        ax.bar(x + (si - 1.5) * w, vals, width=w, color=col, edgecolor="#222222", lw=0.4, label=lbl)
    ax.axhline(0.0, color="#222222", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.2)
    ax.set_ylim(-0.26, 1.15)
    ax.set_ylabel("Metric Value")
    ax.set_title("A. Suite 1 BLC-21 Four Axes: Opposite-Pole Goodhart Collapse")
    ax.legend(fontsize=7.6, loc="upper right", ncol=2, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Common Errors (Both-Wrong) vs Common Successes (Both-Correct) Similarity
    ax = axes[1]
    groups = [
        ("Suite 1 N1-N3\n(Dory vs Huginn)",
         s1["common_outcome_2x2_stratification"]["dev_seen_16_quads"]["probe_level_2x2"]["strata"]["Both-Correct"]["mean_per_root_composite_sim"],
         s1["common_outcome_2x2_stratification"]["dev_seen_16_quads"]["probe_level_2x2"]["strata"]["Both-Wrong"]["mean_per_root_composite_sim"],
         s1["common_outcome_2x2_stratification"]["dev_seen_16_quads"]["probe_level_2x2"]["strata"]["M1-Only"]["mean_per_root_composite_sim"],
         s1["common_outcome_2x2_stratification"]["dev_seen_16_quads"]["probe_level_2x2"]["strata"]["M2-Only"]["mean_per_root_composite_sim"]),
        ("Suite 2 Seen\n(Basil v3 Clocks)",
         s2["common_outcome_2x2_stratification"]["dev_seen_72"]["secondary_basil_correct_vs_wrong_v3"]["strata"]["Both-Correct"]["mean_per_root_composite_sim"],
         s2["common_outcome_2x2_stratification"]["dev_seen_72"]["secondary_basil_correct_vs_wrong_v3"]["strata"]["Both-Wrong"]["mean_per_root_composite_sim"],
         0.0, 0.0),
        ("Suite 2 Unseen\n(Basil v3 Clocks)",
         s2["common_outcome_2x2_stratification"]["dev_unseen_72"]["secondary_basil_correct_vs_wrong_v3"]["strata"]["Both-Correct"]["mean_per_root_composite_sim"],
         s2["common_outcome_2x2_stratification"]["dev_unseen_72"]["secondary_basil_correct_vs_wrong_v3"]["strata"]["Both-Wrong"]["mean_per_root_composite_sim"],
         0.0, 0.0),
    ]
    xg = np.arange(len(groups))
    w2 = 0.28
    bc = [g[1] for g in groups]
    bw = [g[2] for g in groups]
    b1 = ax.bar(xg - w2 / 2, bc, width=w2, color="#2a9d8f", edgecolor="#222222", lw=0.5, label="Common Successes (Both-Correct)")
    b2 = ax.bar(xg + w2 / 2, bw, width=w2, color="#d62828", edgecolor="#222222", lw=0.5, label="Common Errors (Both-Wrong)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.5)
    ax.set_ylim(0, 0.74)
    ax.set_ylabel("Mean Per-Root Composite Relational/Metric Similarity")
    ax.set_title("B. Common Errors Match or Exceed Common Successes in Similarity")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("NK-GDL-02 External Anchor & Common-Error Audit (BLC-21 NPU Quads + Basil-1B BF16)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(pdir / "fig2_blc21_opposite_goodhart_and_common_errors.svg", format="svg")
    plt.close(fig)


def plot_fig3_evalmath_and_mam02(rdir: Path, pdir: Path) -> None:
    s1 = _load(rdir / "suite1_npu_atlas_receipt.json")
    s2 = _load(rdir / "suite2_basil_atlas_receipt.json")

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.1), dpi=120)

    # Panel A: Preregistered H1-H4 Paired Contrasts across Suite 1 & Suite 2 (20/20 EvalMath BLOCKED)
    ax = axes[0]
    rows = [
        ("S1 Seen H1 (vs OutConf)", s1["preregistered_contrasts"]["dev_seen_16_quads"]["H1"]["mean_diff"], s1["preregistered_contrasts"]["dev_seen_16_quads"]["H1"]["bootstrap_95_ci"], "#457b9d"),
        ("S1 Unseen H1 (vs OutConf)", s1["preregistered_contrasts"]["dev_unseen_16_quads"]["H1"]["mean_diff"], s1["preregistered_contrasts"]["dev_unseen_16_quads"]["H1"]["bootstrap_95_ci"], "#e76f51"),
        ("S1 Seen H3 (vs ShufRefit)", s1["preregistered_contrasts"]["dev_seen_16_quads"]["H3"]["mean_diff"], s1["preregistered_contrasts"]["dev_seen_16_quads"]["H3"]["bootstrap_95_ci"], "#457b9d"),
        ("S1 Unseen H3 (vs ShufRefit)", s1["preregistered_contrasts"]["dev_unseen_16_quads"]["H3"]["mean_diff"], s1["preregistered_contrasts"]["dev_unseen_16_quads"]["H3"]["bootstrap_95_ci"], "#e76f51"),
        ("S2 Seen H1 (vs OutConf)", s2["preregistered_hypotheses_H1_to_H4"]["dev_seen_72"]["H1"]["mean_diff"], s2["preregistered_hypotheses_H1_to_H4"]["dev_seen_72"]["H1"]["bootstrap_95_ci"], "#1d3557"),
        ("S2 Seen H2 (vs Static)", s2["preregistered_hypotheses_H1_to_H4"]["dev_seen_72"]["H2"]["mean_diff"], s2["preregistered_hypotheses_H1_to_H4"]["dev_seen_72"]["H2"]["bootstrap_95_ci"], "#1d3557"),
        ("S2 Seen H3 (vs ShufRefit)", s2["preregistered_hypotheses_H1_to_H4"]["dev_seen_72"]["H3"]["mean_diff"], s2["preregistered_hypotheses_H1_to_H4"]["dev_seen_72"]["H3"]["bootstrap_95_ci"], "#1d3557"),
        ("S2 Seen H4 (BC - BW)", s2["preregistered_hypotheses_H1_to_H4"]["dev_seen_72"]["H4"]["similarity_gap"], s2["preregistered_hypotheses_H1_to_H4"]["dev_seen_72"]["H4"]["bootstrap_95_ci"], "#1d3557"),
        ("S2 Unseen H1 (vs OutConf)", s2["preregistered_hypotheses_H1_to_H4"]["dev_unseen_72"]["H1"]["mean_diff"], s2["preregistered_hypotheses_H1_to_H4"]["dev_unseen_72"]["H1"]["bootstrap_95_ci"], "#d62828"),
        ("S2 Unseen H2 (vs Static)", s2["preregistered_hypotheses_H1_to_H4"]["dev_unseen_72"]["H2"]["mean_diff"], s2["preregistered_hypotheses_H1_to_H4"]["dev_unseen_72"]["H2"]["bootstrap_95_ci"], "#d62828"),
        ("S2 Unseen H3 (vs ShufRefit)", s2["preregistered_hypotheses_H1_to_H4"]["dev_unseen_72"]["H3"]["mean_diff"], s2["preregistered_hypotheses_H1_to_H4"]["dev_unseen_72"]["H3"]["bootstrap_95_ci"], "#d62828"),
    ]
    yp = np.arange(len(rows))
    for i, (lbl, m, ci, col) in enumerate(rows):
        lo = max(0.0, m - ci[0])
        hi = max(0.0, ci[1] - m)
        ax.errorbar(m, i, xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col, elinewidth=1.7, capsize=3.5, ms=5.5)
        ax.text(m + (hi + 0.008 if m >= 0 else -lo - 0.008), i, f"{m:+.3f}", va="center", ha="left" if m >= 0 else "right", fontsize=7.4, color=col)
    ax.axvline(0.0, color="#222222", lw=1.0)
    ax.axvline(0.02, color="#2a9d8f", ls="--", lw=1.1, label="Min Effect Floor (+0.02)")
    ax.set_yticks(yp)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(-0.33, 0.22)
    ax.set_xlabel("Paired Effect & 95% Bootstrap CI (20/20 EvalMath BLOCKED)")
    ax.set_title("A. Preregistered Hypotheses H1-H4 (Suite 1 & Suite 2)")
    ax.legend(fontsize=7.6, loc="lower left")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: MAM-02 Frontier Comparison on Held-Out Unseen Splits (Suite 1 N4 & Suite 2 Unseen)
    ax = axes[1]
    for suite_lbl, mam, col_f, col_d, mk_f in [
        ("S1 Unseen (N4)", s1["mam02_3d_frontiers"]["dev_unseen_16_quads"], "#2a9d8f", "#d62828", "D"),
        ("S2 Unseen (Basil)", s2["mam02_3d_frontiers"]["dev_unseen_72"], "#1d3557", "#f4a261", "s"),
    ]:
        cert = set(mam["certified_global_frontier"])
        for aname, vals in mam["candidate_means"].items():
            x_ms = -vals["neg_cpu_ms"]
            y_1mb = vals["one_minus_brier"]
            is_c = aname in cert
            short = aname.replace("ctrl_", "").replace("arm_", "")
            ax.scatter(x_ms, y_1mb, s=85, color=col_f if is_c else col_d, marker=mk_f if is_c else "X", edgecolor="#111111", lw=0.7, zorder=4)
            dx = 6 if x_ms < 8 else -70
            dy = 5 if "output" in aname else (-11 if "shuffled" in aname else 4)
            ax.annotate(f"{suite_lbl[:2]}:{short}", (x_ms, y_1mb), xytext=(dx, dy), textcoords="offset points", fontsize=7.1)
    ax.scatter([], [], s=75, color="#2a9d8f", marker="D", edgecolor="#111111", label="Suite 1 N4 Sole Certified Frontier (Output Conf)")
    ax.scatter([], [], s=75, color="#d62828", marker="X", edgecolor="#111111", label="Suite 1 N4 Certified Dominated")
    ax.scatter([], [], s=75, color="#1d3557", marker="s", edgecolor="#111111", label="Suite 2 Unseen Frontier (Output Conf top 1-Brier)")
    ax.set_xlabel("Complete Measurement CPU Cost (ms / root)")
    ax.set_ylabel("1 - Brier Score (Held-Out Unseen Dev Split)")
    ax.set_xlim(-1.0, 22.0)
    ax.set_ylim(0.53, 1.03)
    ax.set_title("B. MAM-02 Frontier on Held-Out Unseen Splits")
    ax.legend(fontsize=7.3, loc="lower right")
    ax.grid(alpha=0.25)

    fig.suptitle("NK-GDL-02 EvalMath (20/20 BLOCKED) & MAM-02 Verdict: HOLD_DEV_BLOCKED", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(pdir / "fig3_evalmath_h1_h4_and_mam02.svg", format="svg")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate SVG figures for NK-GDL-02.")
    ap.add_argument("--study-dir", type=Path, required=True)
    args = ap.parse_args()
    sd = args.study_dir.resolve()
    rdir = sd / "receipts"
    pdir = sd / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    plot_fig1_atlas_cells(rdir, pdir)
    plot_fig2_goodhart_and_common_errors(rdir, pdir)
    plot_fig3_evalmath_and_mam02(rdir, pdir)
    print(f"[PLOTS] Wrote 3 SVG figures to {pdir}")


if __name__ == "__main__":
    main()
