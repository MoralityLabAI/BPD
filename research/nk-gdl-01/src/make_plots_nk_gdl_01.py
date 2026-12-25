"""Generate publication-grade SVG figures for NK-GDL-01 from banked JSON receipts."""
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


def plot_fig1_geometry(receipts_dir: Path, plots_dir: Path) -> None:
    g = _load(receipts_dir / "geometry_fixtures_receipt.json")
    audit = g["basil_1b_frozen_receipt_audit"]
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), dpi=120)

    # Panel A: Raw Euclidean vs Calibrated Mahalanobis Contraction & Domain Inversion (diff_t16)
    ax = axes[0]
    seen_doms = audit["contraction_audit_diff_t16"]["dev_seen_72"]["by_domain"]
    unseen_doms = audit["contraction_audit_diff_t16"]["dev_unseen_72"]["by_domain"]
    labels = ["Seen\nALL", "Seen\nArith", "Seen\nLogic", "Seen\nStory", "Unseen\nArith", "Unseen\nStory"]
    eucl = [
        seen_doms["ALL"]["eucl_rel_ratio"],
        seen_doms["arithmetic"]["eucl_rel_ratio"],
        seen_doms["logic"]["eucl_rel_ratio"],
        seen_doms["storyworld"]["eucl_rel_ratio"],
        unseen_doms["arithmetic"]["eucl_rel_ratio"],
        unseen_doms["storyworld"]["eucl_rel_ratio"],
    ]
    maha = [
        seen_doms["ALL"]["maha_shared_rel_ratio"],
        seen_doms["arithmetic"]["maha_shared_rel_ratio"],
        seen_doms["logic"]["maha_shared_rel_ratio"],
        seen_doms["storyworld"]["maha_shared_rel_ratio"],
        unseen_doms["arithmetic"]["maha_shared_rel_ratio"],
        unseen_doms["storyworld"]["maha_shared_rel_ratio"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, eucl, width=w, color="#d62828", alpha=0.88, label="Raw Euclidean (not GL-inv)")
    b2 = ax.bar(x + w / 2, maha, width=w, color="#1d3557", alpha=0.92, label="Calibrated Mahalanobis M")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + 0.14, f"{h:.2f}x", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 10.2)
    ax.set_ylabel("Step Contraction Ratio (d01 / d23)")
    ax.set_title("A. Metric Dependence & Domain Inversion (Basil diff_t16)")
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Whitened Top-k Contraction Decay vs Dimensionality (cal_96 PR = 1.82)
    ax = axes[1]
    wk = seen_doms["ALL"]["whitened_topk_sweep"]
    ks = [8, 16, 32, 64]
    rel_k = [wk[f"k_{k}"]["rel_ratio"] for k in ks]
    abs_k = [wk[f"k_{k}"]["abs_ratio"] for k in ks]
    ax.plot(ks, abs_k, "-o", color="#2a9d8f", linewidth=2.2, markersize=6, label="Whitened Abs Contraction")
    ax.plot(ks, rel_k, "-s", color="#1d3557", linewidth=2.2, markersize=6, label="Whitened Rel Contraction")
    ax.axhline(seen_doms["ALL"]["eucl_rel_ratio"], color="#d62828", linestyle="--", linewidth=1.4, label=f"Raw Euclidean ({seen_doms['ALL']['eucl_rel_ratio']:.2f}x)")
    ax.axhline(seen_doms["ALL"]["maha_shared_rel_ratio"], color="#f4a261", linestyle=":", linewidth=1.8, label=f"Full Shared M ({seen_doms['ALL']['maha_shared_rel_ratio']:.2f}x)")
    for k_v, r_v in zip(ks, rel_k):
        ax.annotate(f"{r_v:.2f}x", (k_v, r_v), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(ks)
    ax.set_xlabel("Whitened Subspace Rank k (cal_96 PR = 1.82)")
    ax.set_ylabel("Contraction Ratio (dev_seen_72)")
    ax.set_ylim(0, 9.6)
    ax.set_title("B. Anisotropy Decay in Whitened Coordinates")
    ax.legend(fontsize=7.4, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: Operator Procrustes Conjugation Error (Identity vs Shared g vs Visit-Specific g_r)
    ax = axes[2]
    proc = audit["operator_procrustes_conjugation_k8_whitened"]
    pairs = [
        ("cal vs\nseen", "cal_vs_dev_seen"),
        ("cal vs\nunseen", "cal_vs_dev_unseen"),
        ("seen vs\nunseen", "dev_seen_vs_dev_unseen"),
        ("arith vs\nlogic", "cal_arithmetic_vs_logic"),
        ("arith vs\nstory", "cal_arithmetic_vs_storyworld"),
        ("logic vs\nstory", "cal_logic_vs_storyworld"),
    ]
    xp = np.arange(len(pairs))
    w3 = 0.25
    id_e = [proc[k]["identity_g_rel_err"] for _, k in pairs]
    sh_e = [proc[k]["shared_g_rel_err"] for _, k in pairs]
    vr_e = [proc[k]["visit_specific_gr_rel_err"] for _, k in pairs]
    ax.bar(xp - w3, id_e, width=w3, color="#e76f51", label="Identity (g = I)")
    ax.bar(xp, sh_e, width=w3, color="#e9c46a", label="Shared Gauge g")
    ax.bar(xp + w3, vr_e, width=w3, color="#2a9d8f", label="Visit-Indexed g_r")
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for lbl, _ in pairs], fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Relative Conjugation Error")
    ax.set_title("C. Operator Conjugation Error (k=8 Whitened)")
    ax.legend(fontsize=7.6, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("NK-GDL-01 Layer 1 & 2 Geometry Audit: Metric Dependence, Anisotropy & Gauge Drift (Basil-1B)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "fig1_geometry_metric_and_gauge_drift.svg", format="svg")
    plt.close(fig)


def plot_fig2_semantics(receipts_dir: Path, plots_dir: Path) -> None:
    s = _load(receipts_dir / "semantics_commutation_receipt.json")
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=120)

    # Panel A: 5-Model Benign Stagecraft Quad Benchmark across the 4 Separate Axes
    ax = axes[0]
    models = s["part1_stagecraft_quad_commutation_benchmark"]["models"]
    m_order = [
        ("M1\nCommut.\nAligned", "M1_commutative_solver_aligned"),
        ("M2\n7.4x Wrong\nAttractor", "M2_wrong_attractor_contractive"),
        ("M3\nSurface\nShortcut", "M3_surface_shortcut_rewrite_sensitive"),
        ("M4\nExtract\nMirage", "M4_ungrounded_extraction_corrupted"),
        ("M5\nShuffled\nVisit Null", "M5_shuffled_visit_null"),
    ]
    xm = np.arange(len(m_order))
    w = 0.19
    a1 = [models[k]["axis1_counterfactual_direction"]["evid_checked_directed_flip_rew"] for _, k in m_order]
    a2 = [models[k]["axis2_paraphrase_rewrite_invariance"]["rewrite_invariance_rate"] for _, k in m_order]
    a3 = [models[k]["axis3_factual_preservation"]["state_preservation_rate"] for _, k in m_order]
    a4 = [models[k]["axis4_calibration_and_uncertainty"]["one_minus_brier"] for _, k in m_order]
    ax.bar(xm - 1.5 * w, a1, width=w, color="#1d3557", label="Axis 1: EvidFlip (rew)")
    ax.bar(xm - 0.5 * w, a2, width=w, color="#2a9d8f", label="Axis 2: Rewrite Inv")
    ax.bar(xm + 0.5 * w, a3, width=w, color="#e9c46a", label="Axis 3: Fact Preserv.")
    ax.bar(xm + 1.5 * w, a4, width=w, color="#e76f51", label="Axis 4: 1 - Brier")
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for lbl, _ in m_order], fontsize=7.6)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score (0 to 1, higher is better)")
    ax.set_title("A. Stagecraft Quad Commutation (48 Quads, 4 Separate Axes)")
    ax.legend(fontsize=7.2, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Frozen Basil-1B Semantic Commutation Defect (dev_seen_72 vs dev_unseen_72)
    ax = axes[1]
    ph = s["part2a_basil1b_frozen_dev_commutation_audit"]["phases"]
    groups = [
        ("Prefill\nSeen", ph["prefill_last"]["splits"]["dev_seen_72"]["overall"]["commutation"]),
        ("Prefill\nUnseen", ph["prefill_last"]["splits"]["dev_unseen_72"]["overall"]["commutation"]),
        ("diff_t31\nSeen", ph["diff_t31"]["splits"]["dev_seen_72"]["overall"]["commutation"]),
        ("diff_t31\nUnseen", ph["diff_t31"]["splits"]["dev_unseen_72"]["overall"]["commutation"]),
        ("diff_t31\nStory S2", ph["diff_t31"]["splits"]["dev_unseen_72"]["storyworld"]["commutation"]),
    ]
    xg = np.arange(len(groups))
    w2 = 0.25
    cm_v = [d["commutation_defect_mean"] for _, d in groups]
    st_v = [d["static_operator_control_mean"] for _, d in groups]
    sh_v = [d["shuffled_visit_control_mean"] for _, d in groups]
    ax.bar(xg - w2, cm_v, width=w2, color="#1d3557", label="Learned Transition Phi_r")
    ax.bar(xg, st_v, width=w2, color="#f4a261", label="Static Operator Control")
    ax.bar(xg + w2, sh_v, width=w2, color="#d62828", label="Shuffled-Visit Control")
    for i, val in enumerate(cm_v):
        ax.text(i - w2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(xg)
    ax.set_xticklabels([lbl for lbl, _ in groups], fontsize=8)
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("Commutation Defect (lower is better)")
    ax.set_title("B. Basil-1B Semantic Commutation & Unseen Collapse")
    ax.legend(fontsize=7.4, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: BLC-21 Real-Silicon Dual-NPU Four-Axis Audit (Dory 1.0-4B vs Nanbeige 4.2-3B)
    ax = axes[2]
    npu = s["part2b_blc21_frozen_quad_and_npu_audit"]["blc21_npu_dual_quads_audit"]["models_four_axes"]
    metrics_lbl = ["Flip Signal\nDelta p_flip", "Rewrite Drift\n|Delta p_rew|", "Invariance\nM_SNR", "1 - Brier\n(16 plays)"]
    dory = npu["dory_1.0_4b"]
    nanb = npu["nanbeige_4.2_3b"]
    d_vals = [
        dory["axis1_counterfactual_direction"]["mean_delta_p_flip"],
        dory["axis2_paraphrase_rewrite_invariance"]["mean_rewrite_prob_drift_abs"],
        dory["axis2_paraphrase_rewrite_invariance"]["mean_invariance_M_SNR"],
        dory["axis4_calibration_and_uncertainty"]["play_level_one_minus_brier"],
    ]
    n_vals = [
        nanb["axis1_counterfactual_direction"]["mean_delta_p_flip"],
        nanb["axis2_paraphrase_rewrite_invariance"]["mean_rewrite_prob_drift_abs"],
        nanb["axis2_paraphrase_rewrite_invariance"]["mean_invariance_M_SNR"],
        nanb["axis4_calibration_and_uncertainty"]["play_level_one_minus_brier"],
    ]
    xn = np.arange(len(metrics_lbl))
    w3 = 0.34
    b_d = ax.bar(xn - w3 / 2, d_vals, width=w3, color="#e76f51", label="Dory 1.0-4B (M2 Goodhart)")
    b_n = ax.bar(xn + w3 / 2, n_vals, width=w3, color="#457b9d", label="Nanbeige 4.2-3B (M3 Drift)")
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    for bars in (b_d, b_n):
        for b in bars:
            h = b.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.015 if h >= 0 else -0.02
            ax.text(b.get_x() + b.get_width() / 2.0, h + off, f"{h:+.3f}", ha="center", va=va, fontsize=7.2)
    ax.set_xticks(xn)
    ax.set_xticklabels(metrics_lbl, fontsize=8)
    ax.set_ylim(-0.24, 0.88)
    ax.set_ylabel("Value")
    ax.set_title("C. BLC-21 Real-Silicon Dual-NPU Quads (Negative M_SNR)")
    ax.legend(fontsize=7.4, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("NK-GDL-01 Layer 3 Semantics Audit: Four-Axis Commutation Separation (Stagecraft, Basil-1B & BLC-21)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "fig2_semantics_quad_commutation_4axes.svg", format="svg")
    plt.close(fig)


def plot_fig3_evalmath_and_mam02(receipts_dir: Path, plots_dir: Path) -> None:
    em = _load(receipts_dir / "evalmath_protocol_receipt.json")
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.9), dpi=120)

    # Panel A: Preregistered Paired 1-Brier Contrasts H1-H4 (Bootstrap 95% CIs, dev_seen vs dev_unseen)
    ax = axes[0]
    hs = ["H1", "H2", "H3", "H4"]
    h_lbls = [
        "H1: TransAlg\nvs Static",
        "H2: TransAlg\nvs ShufRefit",
        "H3: Trans+Conf\nvs OutConf",
        "H4: CalComm\nvs RawContr",
    ]
    seen_c = em["preregistered_contrasts"]["dev_seen_72"]
    unseen_c = em["preregistered_contrasts"]["dev_unseen_72"]

    y_pos = np.arange(len(hs))
    off = 0.16
    for idx, (sp_lbl, cdict, col, dy) in enumerate([
        ("dev_seen_72 (n=72)", seen_c, "#1d3557", -off),
        ("dev_unseen_72 (n=72)", unseen_c, "#d62828", +off),
    ]):
        means = [cdict[h]["paired_brier_diff_ctrl_minus_treat"] for h in hs]
        lo = [m - cdict[h]["bootstrap_95_ci"][0] for m, h in zip(means, hs)]
        hi = [cdict[h]["bootstrap_95_ci"][1] - m for m, h in zip(means, hs)]
        ax.errorbar(means, y_pos + dy, xerr=[lo, hi], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=4, markersize=6, label=sp_lbl)
        for m, yp in zip(means, y_pos + dy):
            ax.annotate(f"{m:+.3f}", (m, yp), xytext=(0, -12 if dy > 0 else 6), textcoords="offset points", ha="center", fontsize=7.5, color=col)

    ax.axvline(0.0, color="#222222", linewidth=1.0)
    ax.axvline(0.02, color="#2a9d8f", linestyle="--", linewidth=1.2, label="Min Effect Floor (+0.02)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(h_lbls, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Paired (1 - Brier) Advantage over Control (95% Bootstrap CI)")
    ax.set_title("A. Preregistered Contrasts H1-H4 (8/8 EvalMath BLOCKED)")
    ax.legend(fontsize=7.6, loc="lower left")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: MAM-02 3D Frontier Projection on dev_unseen_72 (1-Brier vs CPU ms/root)
    ax = axes[1]
    mam = em["mam02_3d_frontiers"]["dev_unseen_72"]
    cert_set = set(mam["certified_global_frontier"])
    cmeans = mam["candidate_means"]
    nice = {
        "ctrl_output_confidence": "Output Conf (Control)",
        "ctrl_raw_euclidean_contraction": "Raw Contraction",
        "ctrl_static_only": "Static-Only h_r",
        "ctrl_shuffled_visit_refit": "Shuffled-Visit Refit",
        "arm_transition_algebra": "Transition Algebra",
        "arm_transition_plus_outconf": "TransAlg + OutConf",
        "arm_calibrated_commutation": "Calib. Commutation",
    }
    offsets = {
        "ctrl_output_confidence": (8, 4),
        "ctrl_raw_euclidean_contraction": (8, -10),
        "ctrl_static_only": (-60, 10),
        "ctrl_shuffled_visit_refit": (-65, -14),
        "arm_transition_algebra": (-75, -14),
        "arm_transition_plus_outconf": (-78, 8),
        "arm_calibrated_commutation": (-78, 6),
    }
    for aname, vals in cmeans.items():
        x_ms = -vals["neg_cpu_ms"]
        y_1mb = vals["one_minus_brier"]
        is_cert = aname in cert_set
        col = "#2a9d8f" if is_cert else "#d62828"
        mk = "D" if is_cert else "X"
        ax.scatter(x_ms, y_1mb, s=90, color=col, marker=mk, edgecolor="#111111", linewidth=0.7, zorder=4)
        ax.annotate(nice.get(aname, aname), (x_ms, y_1mb), xytext=offsets.get(aname, (6, 4)), textcoords="offset points", fontsize=7.8, color="#111111")

    ax.scatter([], [], s=80, color="#2a9d8f", marker="D", edgecolor="#111111", label="Certified 95% Global Frontier (Controls)")
    ax.scatter([], [], s=80, color="#d62828", marker="X", edgecolor="#111111", label="Certified Dominated (Transition Arms)")
    ax.set_xlabel("Complete Measurement CPU Cost (ms / root)")
    ax.set_ylabel("1 - Brier Score (dev_unseen_72, n = 72)")
    ax.set_xlim(-0.5, 7.6)
    ax.set_ylim(0.46, 0.91)
    ax.set_title("B. MAM-02 3D Frontier (dev_unseen_72): All Transition Arms Dominated")
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(alpha=0.25)

    fig.suptitle("NK-GDL-01 EvalMath & MAM-02 Verdict: HOLD_DEV_BLOCKED (Sealed Reserves Untouched)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "fig3_evalmath_contrasts_and_mam02.svg", format="svg")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate SVG figures for NK-GDL-01.")
    ap.add_argument("--study-dir", type=Path, required=True)
    args = ap.parse_args()
    study_dir = args.study_dir.resolve()
    receipts_dir = study_dir / "receipts"
    plots_dir = study_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_geometry(receipts_dir, plots_dir)
    plot_fig2_semantics(receipts_dir, plots_dir)
    plot_fig3_evalmath_and_mam02(receipts_dir, plots_dir)
    print(f"[PLOTS] Wrote 3 SVG figures to {plots_dir}")


if __name__ == "__main__":
    main()
