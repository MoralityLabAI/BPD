"""Generate 3 deterministic SVG figures + top-level verdict JSON for NK-SPIRAL-BEHOLDER-GPU-01."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SD = Path(__file__).resolve().parent.parent
PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "crimson": "#C0392B",
    "slate": "#475569",
    "violet": "#6D28D9",
    "emerald": "#059669",
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "svg.fonttype": "none",
        "svg.hashsalt": "nk-spiral-beholder-gpu-01-svg",
    })


def make_fig1_part_a(out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=120)
    fig.suptitle(
        "Part A (NK-SPIRAL-01 Real-Model RTX 5080 Audit): Linear vs MLP-SN, Real-LLM CE-W Attractors, and H-NEW Sham Audit",
        fontsize=11.0, fontweight="bold", y=0.98,
    )

    # Panel A: Linear M_v vs MLP-SN dev AUROC across real banks
    banks = ["nb43\n(6v)", "inky\n(6v)", "nb43\n(macro8)", "basil\nseen", "basil\nunseen", "dory\nseen"]
    lin_au = [0.9708, 0.8046, 0.9339, 0.9105, 0.3637, 0.8974]
    mlp_au = [0.9528, 0.8391, 0.8223, 0.8071, 0.8147, 0.7250]
    x = np.arange(len(banks))
    w = 0.36
    ax = axes[0]
    ax.bar(x - w / 2, lin_au, width=w, color=PALETTE["navy"], label="Lin-M (M_v-orthonormal)")
    ax.bar(x + w / 2, mlp_au, width=w, color=PALETTE["teal"], label="MLP-Semi-SN (GPU 3-seed)")
    ax.set_xticks(x)
    ax.set_xticklabels(banks, fontsize=7.8)
    ax.set_ylabel("Dev Probe AUROC")
    ax.set_ylim(0.2, 1.08)
    ax.set_title("A. R1/R5: Lin-M vs MLP-SN (e_V <= TC 100%)")
    ax.legend(loc="lower left", fontsize=7.4)
    ax.text(
        0.02, 0.97,
        "44-visit M_v prevents 6.04e8 explosion (Lin-M prod L=1.98)\nBasil unseen OOD rescue: 0.364 -> 0.815\nNonlinear ker-chain leakage stays high: 0.80–0.90",
        transform=ax.transAxes, va="top", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1"),
    )

    # Panel B: R2/R3 Direct Real-LLM CE-W Wrong-Answer Attractor Witnesses
    ax = axes[1]
    cew_labels = ["inky\nLin-M\n(n=22)", "inky\nMLP-SN\n(n=22)", "nb43 44v\nLin-M\n(n=61)", "nb43 6v\nLin-M*\n(n=85)", "nb43 m8\nMLP-SN*\n(n=61)"]
    low_def_pct = [68.2, 81.8, 55.7, 55.3, 67.2]
    strict_cew = [68.2, 81.8, 55.7, 0.0, 0.0]
    xb = np.arange(len(cew_labels))
    ax.bar(xb - w / 2, low_def_pct, width=w, color=PALETTE["amber"], label="REINFORCE_WRONG w/ defect <= cal_med (%)")
    ax.bar(xb + w / 2, strict_cew, width=w, color=PALETTE["crimson"], label="Direct CE-W (low defect AND r_max < 1) (%)")
    ax.set_xticks(xb)
    ax.set_xticklabels(cew_labels, fontsize=7.5)
    ax.set_ylabel("% of REINFORCE_WRONG Trajectories")
    ax.set_ylim(0, 105)
    ax.set_title("B. R2/R3: Direct Real-LLM CE-W Witnesses")
    ax.legend(loc="upper right", fontsize=7.0)
    ax.text(
        0.02, 0.72,
        "92–100% holonomy modes contract\n(53–81% complex inward spirals)\n*Coarse 6v/m8: 3–8% cross-pass modes >1\nLow defect never certifies correctness",
        transform=ax.transAxes, va="top", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FEF2F2", ec="#FCA5A5"),
    )

    # Panel C: R6 H-NEW Stopped-Omega/Zeta vs Uniform vs 30 Matched Random Kraft Shams
    ax = axes[2]
    r6_banks = ["nb43\n44v", "inky\n6v", "dory\nseen", "basil\nunseen"]
    unif_au = [0.9286, 0.8642, 0.6168, 0.2402]
    best_oz = [0.9365, 0.8802, 0.8719, 0.6486]
    sham_p95 = [0.9400, 0.8827, 0.8969, 0.6837]
    xr = np.arange(len(r6_banks))
    wr = 0.25
    ax.bar(xr - wr, unif_au, width=wr, color=PALETTE["slate"], label="Uniform / Ordinary PCA")
    ax.bar(xr, best_oz, width=wr, color=PALETTE["violet"], label="Best H-NEW (Omega / Zeta)")
    ax.bar(xr + wr, sham_p95, width=wr, color=PALETTE["crimson"], label="Random Kraft Sham (p95, n=30)")
    ax.set_xticks(xr)
    ax.set_xticklabels(r6_banks, fontsize=7.8)
    ax.set_ylabel("Dev AUROC")
    ax.set_ylim(0.15, 1.08)
    ax.set_title("C. R6 (H-NEW): 0/9 Splits Beat Sham p95")
    ax.legend(loc="lower left", fontsize=7.1)
    ax.text(
        0.02, 0.97,
        "H-NEW explicitly NOT derived from\nuncomputable Omega or shtuka theory.\nGains over uniform trace to late-visit\nupweighting, matched by random Kraft shams.",
        transform=ax.transAxes, va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec="#FDBA74"),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def make_fig2_part_b_transfer(out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=120)
    fig.suptitle(
        "Part B (BEHOLDER-RIVER-02 GPU): Exact O(d) Invariance, Cross-Family Transfer Recovery & LOFO Basil OOD",
        fontsize=11.0, fontweight="bold", y=0.98,
    )

    # Panel A: StrandB3 Collapse Repair across 4 cross-family transfer regimes
    ax = axes[0]
    regimes = ["Sample 64B\nnb43->inky\n(ZS)", "Full 64B\nnb43->inky\n(ZS/PassCal)", "Raw H6\ninky->nb43\n(2304->3072)", "Raw H6\nnb43->inky\n(3072->2304)"]
    raw_base = [0.4207, 0.4342, 0.5000, 0.5000]  # cheap_spectral for cross-width where raw_SSE inapplicable
    cs_zs = [0.6233, 0.5865, 0.7453, 0.5920]
    cs_pc = [0.6088, 0.6120, 0.6639, 0.7432]
    x = np.arange(len(regimes))
    w = 0.26
    ax.axhline(0.5, color="#111111", ls=":", lw=1.0)
    ax.bar(x - w, raw_base, width=w, color=PALETTE["crimson"], label="StrandB3 Raw SSE / Spectral Baseline")
    ax.bar(x, cs_zs, width=w, color=PALETTE["teal"], label="CanonSpiral Zero-Shot (0 target labels)")
    ax.bar(x + w, cs_pc, width=w, color=PALETTE["emerald"], label="CanonSpiral PassCal (2.32% params) / Looped")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=7.3)
    ax.set_ylabel("Cross-Family Transfer AUROC")
    ax.set_ylim(0.30, 0.88)
    ax.set_title("A. Repairing StrandB3 Transfer Collapse")
    ax.legend(loc="upper left", fontsize=6.9)
    ax.text(
        0.02, 0.74,
        "O(d) rot & S_d perm cos = 1.0000000\nTiny 15.8K beats 276K Looped on ZS\nUDA (CORAL+MMD) hurt AUROC vs ZS",
        transform=ax.transAxes, va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec="#6EE7B7"),
    )

    # Panel B: Suite 3 LOFO (nb43 + inky -> basil_dev_unseen_72, 2048d, N=72)
    ax = axes[1]
    arms_b = ["CanonSpiral\nSSE_Tiny\n(ZS, 0 Basil)", "Cheap\nSpectral\n(ZS)", "Clock\nMLP\n(Basil cal)", "CanonSpiral\nLooped\n(ZS)", "Cheap Spec\nIn-Domain\n(Basil cal)", "PCA Ridge\nIn-Domain\n(OOD crash)"]
    au_b = [0.8109, 0.7946, 0.6440, 0.6319, 0.4911, 0.0757]
    cols_b = [PALETTE["emerald"], PALETTE["teal"], PALETTE["slate"], PALETTE["amber"], PALETTE["slate"], PALETTE["crimson"]]
    xb = np.arange(len(arms_b))
    ax.axhline(0.5, color="#111111", ls=":", lw=1.0)
    ax.bar(xb, au_b, width=0.60, color=cols_b, alpha=0.9, edgecolor="#1E293B", lw=0.7)
    ax.set_xticks(xb)
    ax.set_xticklabels(arms_b, fontsize=7.0)
    ax.set_ylabel("AUROC on basil_dev_unseen_72 (N=72)")
    ax.set_ylim(0.0, 0.96)
    ax.set_title("B. LOFO Cross-Width Zero-Shot -> Basil OOD")
    ax.text(
        0.02, 0.96,
        "Trained ONLY on nb43(3072d)+inky(2304d)\n0 Basil data/labels -> 0.8109 AUROC!\nMahalanobis tau_OOD auto-abstains 100%\non OOD shift (OOD sep AUROC = 1.000)",
        transform=ax.transAxes, va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1"),
    )

    # Panel C: Within-Bank nb43 Controls (Looped vs Non-Looped vs Shuffled vs Raw SSE)
    ax = axes[2]
    arms_c = ["Raw SSE\n(coord)", "Non-Loop\nParam\n(276K)", "Shuffled\nVisit\n(276K)", "CanonSpiral\nLooped\n(276K)", "PCA\nRidge", "Cheap\nSpectral", "Clock\nOnly"]
    hive_au = [0.9408, 0.8679, 0.8573, 0.8550, 0.7814, 0.6862, 0.5969]
    raw_au = [0.0, 0.9211, 0.9223, 0.9230, 0.0, 0.8158, 0.6536]
    xc = np.arange(len(arms_c))
    wc = 0.36
    ax.bar(xc - wc / 2, hive_au, width=wc, color=PALETTE["navy"], label="Full 64B Hive nb43_dev (N=95)")
    ax.bar(xc + wc / 2, raw_au, width=wc, color=PALETTE["violet"], label="Raw H6 nb43_dev (N=100; 0=n/a)")
    ax.set_xticks(xc)
    ax.set_xticklabels(arms_c, fontsize=7.0)
    ax.set_ylabel("Within-Bank AUROC")
    ax.set_ylim(0.45, 1.05)
    ax.set_title("C. Honest Controls: No Looped/Order Gain on V=6")
    ax.legend(loc="lower left", fontsize=7.0)
    ax.text(
        0.02, 0.97,
        "Looped == Non-Looped Param-Matched\nShuffled Visit == Unshuffled (Gram encodes order)\nExact O(d) trades -0.086 in-domain vs Raw SSE",
        transform=ax.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec="#FDBA74"),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def make_fig3_t1_t2_evalmath(out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=120)
    fig.suptitle(
        "Part B (NK-RIVER T1/T2 Purity, Selective Risk-Coverage, and Unmodified EvalMath Preflight Gate)",
        fontsize=11.0, fontweight="bold", y=0.98,
    )

    # Panel A: NK-RIVER T2 Clock Contamination (|AUROC - 0.5|, lower is purer)
    ax = axes[0]
    t2_sets = ["basil\nunseen\n(quart)", "dory\nunseen\n(quart)", "dory\nType-B\n(n=48)", "inky\nType-B\n(n=6)", "basil\nseen*\n(quart)"]
    clk_cont = [0.5000, 0.5000, 0.3542, 0.3333, 0.5000]
    cs_free = [0.2389, 0.1000, 0.0156, 0.0000, 0.4870]
    x = np.arange(len(t2_sets))
    w = 0.35
    ax.bar(x - w / 2, clk_cont, width=w, color=PALETTE["crimson"], label="Clock / PCA / Bae64B Baseline")
    ax.bar(x + w / 2, cs_free, width=w, color=PALETTE["emerald"], label="CanonSpiral Clock-Free (u_geom)")
    ax.axhline(0.10, color=PALETTE["navy"], ls="--", lw=1.0, label="Purity Target (<= 0.10)")
    ax.set_xticks(x)
    ax.set_xticklabels(t2_sets, fontsize=7.6)
    ax.set_ylabel("Clock Contamination |AUROC - 0.5| (lower better)")
    ax.set_ylim(0.0, 0.60)
    ax.set_title("A. NK-RIVER T2 Clock Purity (*basil_seen still fails)")
    ax.legend(loc="upper right", fontsize=6.9)
    ax.text(
        0.02, 0.96,
        "T1 micro (154 pairs): ClockFree 0.5844\nvs ClockOnly 0.4903 (+0.0941)\nbasil_unseen T2 cut >52%: 0.500 -> 0.239",
        transform=ax.transAxes, va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1"),
    )

    # Panel B: Calibrated Selective Risk-Coverage (1 - Brier vs Coverage)
    ax = axes[1]
    covs = [100, 85, 70]
    raw_1mb = [0.9109, 0.9382, 0.9698]
    raw_au = [0.9257, 0.9518, 0.9609]
    hive_1mb = [0.8503, 0.8671, 0.8848]
    hive_au = [0.8602, 0.8800, 0.8986]
    ax.plot(covs, raw_1mb, "o-", color=PALETTE["navy"], lw=2.0, label="raw_nb43 1-Brier (AURC=0.024)")
    ax.plot(covs, raw_au, "s--", color=PALETTE["teal"], lw=1.8, label="raw_nb43 AUROC")
    ax.plot(covs, hive_1mb, "o-", color=PALETTE["amber"], lw=2.0, label="hive_nb43 1-Brier (AURC=0.090)")
    ax.plot(covs, hive_au, "s--", color=PALETTE["violet"], lw=1.8, label="hive_nb43 AUROC")
    ax.invert_xaxis()
    ax.set_xticks(covs)
    ax.set_xticklabels(["100%", "85%", "70%"])
    ax.set_xlabel("Coverage After Calibrated Abstention τ")
    ax.set_ylabel("Selective Score (higher is better)")
    ax.set_ylim(0.82, 0.99)
    ax.set_title("B. Calibrated Abstention Risk-Coverage")
    ax.legend(loc="lower right", fontsize=7.0)
    ax.text(
        0.02, 0.96,
        "Platt ECE: 0.036 (raw) / 0.026 (hive)\nAuto-OOD abstention on basil_unseen &\nnb43->inky raw ZS: 100.0%",
        transform=ax.transAxes, va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec="#6EE7B7"),
    )

    # Panel C: Unmodified EvalMath Preflight --strict (0/17 READY, sham floor vs effect)
    ax = axes[2]
    em_names = ["basil72\nUDA vs\nPCA", "raw_nb100\nLoop vs\nClock", "hive_nb95\nLoop vs\nClock", "hive_nb95\nLoop vs\nSpec", "raw_nb100\nLoop vs\nSpec"]
    effs = [0.4319, 0.0720, 0.0674, 0.0506, 0.0332]
    floors = [0.5199, 0.3054, 0.2564, 0.2564, 0.3054]
    xe = np.arange(len(em_names))
    ax.bar(xe - w / 2, effs, width=w, color=PALETTE["teal"], label="Observed Mean Paired Δ(1-Brier)")
    ax.bar(xe + w / 2, floors, width=w, color=PALETTE["crimson"], label="Exact 95%/95% Nonparam Sham Floor")
    ax.set_xticks(xe)
    ax.set_xticklabels(em_names, fontsize=7.3)
    ax.set_ylabel("Effect / Variation Floor")
    ax.set_ylim(0.0, 0.62)
    ax.set_title("C. EvalMath --strict (bc45006d): 0/17 READY")
    ax.legend(loc="upper right", fontsize=7.0)
    ax.text(
        0.02, 0.96,
        "17/17 BLOCKED (confirmation_authorized=false)\nRoot-level fit-seed Brier dispersion\ndrives sham floor (0.23–0.52) above Δ",
        transform=ax.transAxes, va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FEF2F2", ec="#FCA5A5"),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def build_verdict_json() -> None:
    part_a = json.loads((SD / "receipts/part_a_nk_spiral_real_gpu.json").read_text(encoding="utf-8"))
    part_b = json.loads((SD / "receipts/part_b_beholder_transfer_gpu.json").read_text(encoding="utf-8"))
    prereg = json.loads((SD / "PREREGISTRATION.json").read_text(encoding="utf-8"))

    em_files = sorted((SD / "receipts/evalmath").glob("*_preflight.json"))
    em_ready = 0
    for pf in em_files:
        doc = json.loads(pf.read_text(encoding="utf-8"))
        assert doc.get("schema") == "EvalMath/mechinterp-power-report/v2"
        if doc.get("confirmation_authorized") is True:
            em_ready += 1

    verdict = {
        "schema": "NK-SPIRAL-BEHOLDER-GPU-01-VERDICT/v1",
        "experiment_id": prereg["experiment_id"],
        "overall_verdict": "HOLD_DEV_BLOCKED_TRANSFER_REPAIRED_AND_SPIRAL_AUDITED",
        "confirmation_authorized": False,
        "confirmation_splits_opened": False,
        "protected_sealed_reserves_reads": 0,
        "production_safety_claim": False,
        "cryptanalytic_content": False,
        "h_new_omega_zeta_scope": prereg["scope_and_hygiene"]["h_new_omega_zeta_scope"],
        "hardware_envelope": {
            "gpu": "NVIDIA GeForce RTX 5080 Laptop GPU",
            "scheduler": "vramorama run --vram 2560",
            "part_a_peak_vram_mib": part_a["hardware_and_runtime"]["peak_memory_allocated_mib"],
            "part_b_peak_vram_mib": part_b["execution_envelope"]["peak_cuda_memory_allocated_mib"],
            "paid_compute_usd": 0.0,
        },
        "evalmath_overall": {
            "evalmath_preflight_blob_sha1": "bc45006d675378ab963aae42dd3270939e25e150",
            "ready": em_ready,
            "total": len(em_files),
            "all_blocked": (em_ready == 0),
        },
        "pinned_upstream_commits": prereg["pinned_upstream_commits"],
        "key_outcomes": {
            "part_a_telescope_holds_fraction": 1.0,
            "part_a_nb43_44v_mv_vs_eu_prod_L": {"lin_m": 1.982, "lin_eu": 6.04e8},
            "part_a_basil_unseen_mlp_sn_rescue_auroc": {"lin_m": 0.3637, "mlp_sn": 0.8147},
            "part_a_direct_cew_witness_rate": {"inky_mlp_sn": 0.8182, "inky_lin_m": 0.6818, "nb43_44v_lin_m": 0.5574},
            "part_a_r6_hnew_beats_random_kraft_p95_splits": [0, 9],
            "part_b_od_perm_canonicalized": True,
            "part_b_sample_nb43_to_inky_zs_auroc": {"raw_sse_strandb3": 0.4207, "canonspiral_sse_tiny": 0.6233, "canonspiral_looped": 0.6088},
            "part_b_raw_cross_width_transfer_auroc": {"inky_to_nb43_tiny_zs": 0.7453, "nb43_to_inky_passcal": 0.7432, "lofo_to_basil_unseen72_tiny_zs": 0.8109},
            "part_b_looped_beats_nonlooped_param_matched": False,
            "part_b_uda_beats_zs_on_auroc": False,
            "part_b_t2_basil_unseen_contamination_reduction": {"baseline": 0.5000, "canonspiral_clockfree": 0.2389},
            "part_b_auto_ood_abstention_on_unseen_transfer": 1.0,
        },
        "component_receipt_sha256": {
            "PREREGISTRATION.json": sha256_file(SD / "PREREGISTRATION.json"),
            "receipts/part_a_nk_spiral_real_gpu.json": sha256_file(SD / "receipts/part_a_nk_spiral_real_gpu.json"),
            "receipts/part_b_beholder_transfer_gpu.json": sha256_file(SD / "receipts/part_b_beholder_transfer_gpu.json"),
        },
    }
    (SD / "receipts/nk_spiral_beholder_gpu_01_verdict.json").write_text(
        json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def main() -> None:
    setup_style()
    pdir = SD / "plots"
    make_fig1_part_a(pdir / "fig1_part_a_nk_spiral_real_gpu.svg")
    make_fig2_part_b_transfer(pdir / "fig2_part_b_canonical_transfer_gpu.svg")
    make_fig3_t1_t2_evalmath(pdir / "fig3_t1_t2_abstention_evalmath.svg")
    build_verdict_json()
    print("[NK-SPIRAL-BEHOLDER-GPU-01 PLOTS & VERDICT OK]")


if __name__ == "__main__":
    main()
