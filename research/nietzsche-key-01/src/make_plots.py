"""Generate publication-grade SVG figures for NIETZSCHE-KEY-01 stability atlas & BAE verdict."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfd",
    })


def plot_fig1_stability_atlas(atlas: dict[str, Any], out_path: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=150)

    # Panel A: 4x4 Recurrent Visit CKA at diff_t16
    cka_rec = np.asarray(atlas["within_pass_recurrent_stability"]["diff_t16"]["cka_seen_4x4"])
    im0 = axes[0].imshow(cka_rec, vmin=0.0, vmax=1.0, cmap="viridis")
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels(["v0", "v1", "v2", "v3"])
    axes[0].set_yticks(range(4)); axes[0].set_yticklabels(["v0", "v1", "v2", "v3"])
    axes[0].set_title("A. Within-Pass Recurrent CKA (t=16)")
    axes[0].set_xlabel("Recurrent Visit (R5^4)"); axes[0].set_ylabel("Recurrent Visit (R5^4)")
    for i in range(4):
        for j in range(4):
            val = cka_rec[i, j]
            axes[0].text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val < 0.6 else "black", fontsize=8.5)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel B: 6x6 Diffusion Timestep CKA at core_v3
    ad = atlas["across_diffusion_timestep_stability"]["core_v3"]
    cka_diff = np.asarray(ad["cka_seen_6x6"])
    steps = [f"t{s}" for s in ad["steps"]]
    im1 = axes[1].imshow(cka_diff, vmin=0.0, vmax=1.0, cmap="magma")
    axes[1].set_xticks(range(len(steps))); axes[1].set_xticklabels(steps)
    axes[1].set_yticks(range(len(steps))); axes[1].set_yticklabels(steps)
    axes[1].set_title("B. Across-Diffusion CKA (Visit v3)")
    axes[1].set_xlabel("Diffusion Step t"); axes[1].set_ylabel("Diffusion Step t")
    for i in range(len(steps)):
        for j in range(len(steps)):
            val = cka_diff[i, j]
            axes[1].text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val < 0.6 else "black", fontsize=8)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel C: Seed-Noise Cosine Stability & Effective Rank across (t, visit)
    snr_atlas = atlas.get("seed_noise_snr_atlas", {})
    t_keys = ["prefill_last", "diff_t0", "diff_t4", "diff_t8", "diff_t16", "diff_t24", "diff_t31"]
    t_labels = ["prefill", "t0", "t4", "t8", "t16", "t24", "t31"]
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
    if snr_atlas:
        for vi, vname in enumerate(("core_v0", "core_v1", "core_v2", "core_v3")):
            ys = [snr_atlas[tk][vname]["seed_cos_mean"] for tk in t_keys if tk in snr_atlas]
            axes[2].plot(range(len(ys)), ys, marker="o", lw=2.0, color=colors[vi], label=vname)
        axes[2].set_ylim(0.0, 1.05)
        axes[2].set_ylabel("Seed-A vs Seed-B Cosine Similarity")
        axes[2].set_title("C. Noise-Seed Stability by (t, Visit)")
    else:
        for vi, vname in enumerate(("core_v0", "core_v1", "core_v2", "core_v3")):
            ys = [atlas["per_phase_geometry"][tk][vname]["dev_seen_eff_rank"] for tk in t_keys]
            axes[2].plot(range(len(ys)), ys, marker="o", lw=2.0, color=colors[vi], label=vname)
        axes[2].set_ylabel("Effective Rank (dev_seen)")
        axes[2].set_title("C. Effective Rank by (t, Visit)")
    axes[2].set_xticks(range(len(t_labels))); axes[2].set_xticklabels(t_labels, rotation=20)
    axes[2].set_xlabel("Phase / Diffusion Timestep")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_readout_comparison(readouts: dict[str, Any], out_path: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=150)

    pk = "diff_t16"
    p16 = readouts["phases"][pk]
    rk = f"k{readouts['primary_rank']}"
    arms = [
        ("Visit-wise", p16["methods"]["visit_wise"]),
        ("Shared", p16["methods"]["shared_readout"]),
        (f"PCA-Sh ({rk})", p16["rank_sweep"][rk]["pca_shared"]),
        (f"BAE-Lin ({rk})", p16["rank_sweep"][rk]["bae_shared_lin"]),
        (f"BAE-1bit ({rk})", p16["rank_sweep"][rk]["bae_shared_1bit"]),
        (f"Rand ({rk})", p16["rank_sweep"][rk]["ctrl_random_subspace"]),
        ("Shuf-Post", p16["methods"]["ctrl_shuffled_phase_postfit"]),
        ("Shuf-Refit", p16["methods"]["ctrl_shuffled_phase_refit"]),
    ]
    labels = [a[0] for a in arms]
    seen_vals = [a[1]["oracle_seen"]["mean_bit_bal_acc"] for a in arms]
    unseen_vals = [a[1]["oracle_unseen"]["mean_bit_bal_acc"] for a in arms]
    x = np.arange(len(labels))
    w = 0.36
    axes[0].bar(x - w / 2, seen_vals, w, label="Dev Seen (L1, A1, S1)", color="#2b5c8f")
    axes[0].bar(x + w / 2, unseen_vals, w, label="Dev Unseen (L2, A2, S2)", color="#e07a5f")
    axes[0].axhline(0.50, color="#555555", ls="--", lw=1.0, label="Chance (0.50)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=28, ha="right")
    axes[0].set_ylim(0.35, 1.02)
    axes[0].set_ylabel("Mean Oracle Bit Balanced Accuracy")
    axes[0].set_title(f"A. Readouts vs Baselines & Controls ({pk})")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Trajectory across prefill + diffusion steps
    t_keys = ["prefill_last", "diff_t0", "diff_t4", "diff_t8", "diff_t16", "diff_t24", "diff_t31"]
    t_lbls = ["prefill", "t0", "t4", "t8", "t16", "t24", "t31"]
    series = [
        ("Shared (seen)", [readouts["phases"][tk]["methods"]["shared_readout"]["oracle_seen"]["mean_bit_bal_acc"] for tk in t_keys], "#2b5c8f", "-"),
        ("BAE-Lin k16 (seen)", [readouts["phases"][tk]["rank_sweep"][rk]["bae_shared_lin"]["oracle_seen"]["mean_bit_bal_acc"] for tk in t_keys], "#1b9e77", "-"),
        ("BAE-Lin k16 (unseen)", [readouts["phases"][tk]["rank_sweep"][rk]["bae_shared_lin"]["oracle_unseen"]["mean_bit_bal_acc"] for tk in t_keys], "#e07a5f", "--"),
        ("Random k16 (seen)", [readouts["phases"][tk]["rank_sweep"][rk]["ctrl_random_subspace"]["oracle_seen"]["mean_bit_bal_acc"] for tk in t_keys], "#777777", ":"),
        ("Shuf-Refit (seen)", [readouts["phases"][tk]["methods"]["ctrl_shuffled_phase_refit"]["oracle_seen"]["mean_bit_bal_acc"] for tk in t_keys], "#b2182b", "-."),
    ]
    for lbl, ys, col, ls in series:
        axes[1].plot(range(len(t_keys)), ys, marker="o", lw=1.9, ls=ls, color=col, label=lbl)
    axes[1].axhline(0.50, color="#444444", ls="--", lw=0.9)
    axes[1].set_xticks(range(len(t_lbls))); axes[1].set_xticklabels(t_lbls)
    axes[1].set_ylim(0.40, 1.02)
    axes[1].set_xlabel("Phase / Diffusion Timestep")
    axes[1].set_ylabel("Mean Oracle Bit Balanced Accuracy")
    axes[1].set_title("B. Oracle Stability Across Diffusion Trajectory")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(frameon=False, fontsize=7.8, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_recon_vs_behavioral(readouts: dict[str, Any], out_path: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), dpi=150)

    pk = "diff_t16"
    p16 = readouts["phases"][pk]
    ranks = [4, 8, 16, 32]
    pca_r2 = [p16["rank_sweep"][f"k{k}"]["pca_shared"]["reconstruction_seen"]["r2"] for k in ranks]
    bae_r2 = [p16["rank_sweep"][f"k{k}"]["bae_shared_lin"]["reconstruction_seen"]["r2"] for k in ranks]
    b1b_r2 = [p16["rank_sweep"][f"k{k}"]["bae_shared_1bit"]["reconstruction_seen"]["r2"] for k in ranks]
    rnd_r2 = [p16["rank_sweep"][f"k{k}"]["ctrl_random_subspace"]["reconstruction_seen"]["r2_mean"] for k in ranks]

    axes[0].plot(ranks, pca_r2, marker="s", lw=2, color="#2b5c8f", label="PCA Shared (Unsupervised)")
    axes[0].plot(ranks, bae_r2, marker="o", lw=2, color="#1b9e77", label="BAE-Linear Shared")
    axes[0].plot(ranks, b1b_r2, marker="^", lw=2, color="#d95f02", label="BAE-1bit Shared")
    axes[0].plot(ranks, rnd_r2, marker="x", lw=1.8, ls="--", color="#666666", label="Random Orthonormal Subspace")
    axes[0].set_xticks(ranks)
    axes[0].set_xlabel("Bottleneck Rank k")
    axes[0].set_ylabel("Held-Out Activation Reconstruction R^2")
    axes[0].set_title(f"A. Reconstruction Fidelity vs Rank ({pk}, dev_seen)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8.2)

    # Panel B: Behavioral Error Calibration (Brier Score, lower is better)
    rk = f"k{readouts['primary_rank']}"
    b_arms = [
        ("Output-Only\nConf", p16["methods"]["ctrl_output_confidence"]["behavioral_seen"]["brier"], p16["methods"]["ctrl_output_confidence"]["behavioral_unseen"]["brier"]),
        ("Shared\nReadout", p16["methods"]["shared_readout"]["behavioral_seen"]["brier"], p16["methods"]["shared_readout"]["behavioral_unseen"]["brier"]),
        ("Visit-wise\nReadout", p16["methods"]["visit_wise"]["behavioral_seen"]["brier"], p16["methods"]["visit_wise"]["behavioral_unseen"]["brier"]),
        (f"PCA-Sh\n({rk})", p16["rank_sweep"][rk]["pca_shared"]["behavioral_seen"]["brier"], p16["rank_sweep"][rk]["pca_shared"]["behavioral_unseen"]["brier"]),
        (f"BAE-Lin\n({rk})", p16["rank_sweep"][rk]["bae_shared_lin"]["behavioral_seen"]["brier"], p16["rank_sweep"][rk]["bae_shared_lin"]["behavioral_unseen"]["brier"]),
        (f"BAE-1bit\n({rk})", p16["rank_sweep"][rk]["bae_shared_1bit"]["behavioral_seen"]["brier"], p16["rank_sweep"][rk]["bae_shared_1bit"]["behavioral_unseen"]["brier"]),
        ("Combo\n(Out+BAE)", p16["methods"]["combo_output_plus_bae"]["behavioral_seen"]["brier"], p16["methods"]["combo_output_plus_bae"]["behavioral_unseen"]["brier"]),
        (f"Random\n({rk})", p16["rank_sweep"][rk]["ctrl_random_subspace"]["behavioral_seen"]["brier_mean"], p16["rank_sweep"][rk]["ctrl_random_subspace"]["behavioral_unseen"]["brier_mean"]),
    ]
    x = np.arange(len(b_arms))
    w = 0.36
    axes[1].bar(x - w / 2, [a[1] for a in b_arms], w, label="Dev Seen Brier (lower=better)", color="#2b5c8f")
    axes[1].bar(x + w / 2, [a[2] for a in b_arms], w, label="Dev Unseen Brier (lower=better)", color="#e07a5f")
    axes[1].axhline(b_arms[0][1], color="#2b5c8f", ls="--", lw=0.9, alpha=0.7)
    axes[1].set_xticks(x); axes[1].set_xticklabels([a[0] for a in b_arms], fontsize=8)
    axes[1].set_ylabel("Verified Behavioral Error Brier Score")
    axes[1].set_title(f"B. Behavioral Sufficiency: Brier vs Output-Only ({pk})")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_behavior_and_coverage(behavior: dict[str, Any], readouts: dict[str, Any], out_path: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), dpi=150)

    # Panel A: Verified accuracy per family across seen (dev_seen_72) & unseen (dev_unseen_72)
    fams = []
    accs = []
    err_lo = []
    err_hi = []
    cols = []
    for split_k, col in (("dev_seen_72", "#2b5c8f"), ("dev_unseen_72", "#e07a5f")):
        for fname, fd in behavior[split_k]["per_family"].items():
            fams.append(fname.replace("_", "\n"))
            a = fd["accuracy"]
            lo, hi = fd["wilson_95ci"]
            accs.append(a)
            err_lo.append(max(0.0, a - lo))
            err_hi.append(max(0.0, hi - a))
            cols.append(col)
    x = np.arange(len(fams))
    axes[0].bar(x, accs, color=cols, alpha=0.9)
    axes[0].errorbar(x, accs, yerr=[err_lo, err_hi], fmt="none", ecolor="black", capsize=4, lw=1.2)
    axes[0].set_xticks(x); axes[0].set_xticklabels(fams, fontsize=8)
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_ylabel("Verified Exact-Match Accuracy")
    axes[0].set_title("A. Independent Basil-1B Behavioral Accuracy (95% Wilson CI)")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Selective Risk across Coverage levels (dev_seen_72, diff_t16)
    p16 = readouts["phases"]["diff_t16"]
    rk = f"k{readouts['primary_rank']}"
    cov_pts = [50, 60, 80, 100]
    cov_keys = ["risk_at_50pct", "risk_at_60pct", "risk_at_80pct", "risk_at_100pct"]
    curves = [
        ("Output-Only Conf", p16["methods"]["ctrl_output_confidence"]["behavioral_seen"], "#111111", "-"),
        ("Combo (Out+BAE)", p16["methods"]["combo_output_plus_bae"]["behavioral_seen"], "#1b9e77", "--"),
        (f"BAE-Lin ({rk})", p16["rank_sweep"][rk]["bae_shared_lin"]["behavioral_seen"], "#d95f02", "-."),
        ("Shared Readout", p16["methods"]["shared_readout"]["behavioral_seen"], "#7570b3", ":"),
    ]
    for lbl, bdict, col, ls in curves:
        ys = [bdict[ck] for ck in cov_keys]
        axes[1].plot(cov_pts, ys, marker="o", lw=2.0, ls=ls, color=col, label=f"{lbl} (AURC={bdict['aurc']:.3f})")
    axes[1].set_xticks(cov_pts)
    axes[1].set_xlabel("Coverage (%)")
    axes[1].set_ylabel("Selective Verified Error Rate (Risk)")
    axes[1].set_title("B. Selective Risk-Coverage Curve (dev_seen_72, diff_t16)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-dir", type=Path, required=True)
    args = p.parse_args()
    rdir = args.study_dir / "receipts"
    pdir = args.study_dir / "plots"
    atlas = json.loads((rdir / "stability_atlas.json").read_text(encoding="utf-8"))
    readouts = json.loads((rdir / "readout_comparison.json").read_text(encoding="utf-8"))
    behavior = json.loads((rdir / "behavioral_summary.json").read_text(encoding="utf-8"))
    plot_fig1_stability_atlas(atlas, pdir / "fig1_stability_atlas_2d.svg")
    plot_fig2_readout_comparison(readouts, pdir / "fig2_readout_comparison_seen_unseen.svg")
    plot_fig3_recon_vs_behavioral(readouts, pdir / "fig3_recon_vs_behavioral_sufficiency.svg")
    plot_fig4_behavior_and_coverage(behavior, readouts, pdir / "fig4_behavior_and_coverage.svg")
    print(f"Generated 4 SVG plots in {pdir}")


if __name__ == "__main__":
    main()
