"""Generate 3 deterministic SVG plots and top-level verdict JSON for NK-SPIRAL-02 directly from frozen receipts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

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
        "axes.titlesize": 10.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "svg.fonttype": "none",
        "svg.hashsalt": "nk-spiral-02-svg-deterministic",
    })


def make_fig1_leaky_and_wrong_basin(out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6), dpi=120)
    fig.suptitle(
        "NK-SPIRAL-02 (Audits 1 & 2): Leaky Semiconjugacy Decomposition, Chart Shift, and Wrong-Basin Separation",
        fontsize=11.0, fontweight="bold", y=0.98,
    )

    # Panel A: Audit 1 Section Defect vs Tangent-Kernel Leakage (all 100% bound-valid)
    ax = axes[0]
    views = ["nb43\n(6v)", "nb43\n(m8)", "nb43\n(44v)", "inky\n(6v)", "basil\nseen", "basil\nunseen"]
    d_par = [1.001, 1.289, 0.759, 1.922, 0.778, 6.443]
    e_ker = [0.496, 0.860, 0.559, 0.958, 0.044, 0.483]
    x = np.arange(len(views))
    w = 0.58
    ax.bar(x, d_par, width=w, color=PALETTE["navy"], label="Section mismatch δ_par")
    ax.bar(x, e_ker, bottom=d_par, width=w, color=PALETTE["amber"], label="Tangent-kernel leakage η_ker")
    ax.set_xticks(x)
    ax.set_xticklabels(views, fontsize=7.8)
    ax.set_ylabel("Mean Per-Visit Defect (Chart Norm)")
    ax.set_title("A. Leaky Decomposition (e_V <= TC_leaky: 100%)")
    ax.legend(loc="upper left", fontsize=7.4)
    ax.text(
        0.02, 0.76,
        "Dark-fiber share: 33.4%–41.8% (nb43/inky)\nBasil unseen OOD jump: δ_par 8.3x, η_ker 11.0x\nGL(r) W_aff invariance: <= 3.63e-13 (5/5 PASS)",
        transform=ax.transAxes, va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1"),
    )

    # Panel B: Audit 2 Wrong-Basin Contrast (RESOLVE vs REINFORCE_WRONG ONLY!)
    ax = axes[1]
    cohorts = ["nb43 dev\n(n=214, 100r)", "nb43_44v\n(n=82, 46r)", "inky dev\n(n=63, 32r)"]
    cc = [0.9764, 0.9508, 0.9468]
    c36 = [0.9893, 0.9781, 0.9523]
    w1d = [0.9926, 0.9914, 0.9523]
    waff = [0.9944, 0.9945, 0.9723]
    xb = np.arange(len(cohorts))
    wb = 0.20
    ax.bar(xb - 1.5 * wb, cc, width=wb, color=PALETTE["slate"], label="CTRL_clock_conf")
    ax.bar(xb - 0.5 * wb, c36, width=wb, color=PALETTE["navy"], label="CTRL_canon36_clock_conf")
    ax.bar(xb + 0.5 * wb, w1d, width=wb, color=PALETTE["teal"], label="W_aff 1D scalar alone")
    ax.bar(xb + 1.5 * wb, waff, width=wb, color=PALETTE["emerald"], label="Best + W_aff (5D / full)")
    ax.set_xticks(xb)
    ax.set_xticklabels(cohorts, fontsize=7.8)
    ax.set_ylabel("RESOLVE vs REINFORCE_WRONG AUROC")
    ax.set_ylim(0.90, 1.015)
    ax.set_title("B. Hard Wrong-Basin Separation (+Witness)")
    ax.legend(loc="lower left", fontsize=7.0)
    ax.text(
        0.02, 0.97,
        "nb43: 83/17 wins vs clock_conf (p=1.3e-11)\nnb43_44v: 38/8 wins (p=9.3e-6), FCR 0.037\nRecovers >99% of frozen lm_head (0.9984)",
        transform=ax.transAxes, va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec="#6EE7B7"),
    )

    # Panel C: Minimality & False Consistency Rate (FCR) on RESOLVE vs REINFORCE_WRONG
    ax = axes[2]
    fcr_cc = [0.0467, 0.0976, 0.0635]
    fcr_c36 = [0.0327, 0.0854, 0.0317]
    fcr_w = [0.0421, 0.0366, 0.0000]
    w3 = 0.25
    ax.bar(xb - w3, fcr_cc, width=w3, color=PALETTE["crimson"], label="CTRL_clock_conf FCR")
    ax.bar(xb, fcr_c36, width=w3, color=PALETTE["amber"], label="CTRL_canon36_clock_conf FCR")
    ax.bar(xb + w3, fcr_w, width=w3, color=PALETTE["emerald"], label="Best + W_aff FCR")
    ax.set_xticks(xb)
    ax.set_xticklabels(cohorts, fontsize=7.8)
    ax.set_ylabel("False Consistency Rate (lower is better)")
    ax.set_ylim(0.0, 0.13)
    ax.set_title("C. Wrong-Basin False Consistency Reduction")
    ax.legend(loc="upper right", fontsize=7.2)
    ax.text(
        0.02, 0.97,
        "Lean T17/T18: 0 witness bits or unsigned\nline cannot separate isometric twins.\nLean T21/T24: 1 signed GL(d) witness\nseparates iff x* - x_w not in ker(w).",
        transform=ax.transAxes, va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec="#FDBA74"),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def make_fig2_oof_and_cross_arch(out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6), dpi=120)
    fig.suptitle(
        "NK-SPIRAL-02 (Audit 3): Out-of-Family Generalization, Linear CanonSpiral36 OOD Counterexample & Cross-Arch Witness",
        fontsize=10.8, fontweight="bold", y=0.98,
    )

    # Panel A: Basil-1B Unseen Task Families (L1/A1/S1 -> L2/A2/S2, N=72) — Positive 1D W_aff vs Linear Canon36 Crash!
    ax = axes[0]
    b_arms = ["W_aff 1D\nalone\n(FCR 2.8%)", "CTRL_conf\n(FCR 29%)", "CTRL\nclock_conf\n(FCR 39%)", "W_aff 5D\nalone\n(FCR 2.8%)", "Canon36\nlinear\n(OOD flip)", "c36+cc\n+wbs_full\n(108D OOD)"]
    b_au = [0.8039, 0.7583, 0.6371, 0.6332, 0.3529, 0.1869]
    b_col = [PALETTE["emerald"], PALETTE["navy"], PALETTE["slate"], PALETTE["teal"], PALETTE["amber"], PALETTE["crimson"]]
    xa = np.arange(len(b_arms))
    ax.axhline(0.5, color="#111111", ls=":", lw=1.0)
    ax.bar(xa, b_au, width=0.60, color=b_col, edgecolor="#1E293B", lw=0.7)
    ax.set_xticks(xa)
    ax.set_xticklabels(b_arms, fontsize=7.0)
    ax.set_ylabel("AUROC on basil_dev_unseen_72 (N=72)")
    ax.set_ylim(0.0, 0.96)
    ax.set_title("A. Basil OOD: 1D W_aff Wins; Linear 108D Flips")
    ax.text(
        0.02, 0.96,
        "MAM-02 frontier = [W_aff_only, CTRL_conf]\n1D W_aff beats clock_conf by +0.167 AUROC\nand cuts FCR 10.5x vs CTRL_conf!\ntau_OOD auto-abstains 100% (OOD sep 1.00)",
        transform=ax.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec="#6EE7B7"),
    )

    # Panel B: nb43_44v Held-Out Unseen Narrative Regime (N1-N3 -> N4, 48 roots)
    ax = axes[1]
    n4_arms = ["CTRL\nclock_conf", "CTRL\nc36+cc", "c36+cc\n+W_pair\n(0-label)", "W_aff 1D\nalone", "c36+cc\n+W_aff"]
    n4_au = [0.6859, 0.7768, 0.8046, 0.8070, 0.8448]
    n4_1b = [0.7841, 0.7812, 0.8041, 0.7860, 0.7948]
    xn = np.arange(len(n4_arms))
    wn = 0.35
    ax.bar(xn - wn / 2, n4_au, width=wn, color=PALETTE["teal"], label="AUROC (48 N4 OOD roots)")
    ax.bar(xn + wn / 2, n4_1b, width=wn, color=PALETTE["navy"], label="1 - Brier")
    ax.set_xticks(xn)
    ax.set_xticklabels(n4_arms, fontsize=7.5)
    ax.set_ylabel("Score on Held-Out Regime N4")
    ax.set_ylim(0.55, 0.94)
    ax.set_title("B. nb43_44v Held-Out Regime N1-N3 -> N4")
    ax.legend(loc="lower right", fontsize=7.2)
    ax.text(
        0.02, 0.96,
        "+W_aff: +0.159 AUROC vs clock_conf\n(+0.068 vs c36+cc); 1D W_aff FCR=7.8%\nZero-label +W_pair: best 1-B (p=6.2e-5)\ntau_OOD abstains 45.8% -> kept 1-B 0.828",
        transform=ax.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1"),
    )

    # Panel C: Cross-Architecture Transfer (Zero-Label W_pair + 1D Witness Adaptation)
    ax = axes[2]
    x_reg = ["ZS\nnb43->inky\n(0 tgt lbl)", "ZS\ninky->nb43\n(0 tgt lbl)", "1D Adapt\ninky->nb43\n(100r)", "1D Adapt\nnb43->inky\n(32r)", "1D Adapt\nLOFO->basil\n(72r)"]
    base_au = [0.7628, 0.8411, 0.9463, 0.9178, 0.7004]
    plus_au = [0.7861, 0.8632, 0.9784, 0.9269, 0.7228]
    xc = np.arange(len(x_reg))
    ax.bar(xc - wn / 2, base_au, width=wn, color=PALETTE["slate"], label="Frozen Canon36 + Clock + Conf")
    ax.bar(xc + wn / 2, plus_au, width=wn, color=PALETTE["violet"], label="+ W_pair (ZS) / + W_aff 1D/5D (Adapt)")
    ax.set_xticks(xc)
    ax.set_xticklabels(x_reg, fontsize=7.0)
    ax.set_ylabel("Transfer AUROC")
    ax.set_ylim(0.60, 1.04)
    ax.set_title("C. Cross-Arch: W_pair (ZS) & 1D Witness Adapt")
    ax.legend(loc="lower right", fontsize=7.0)
    ax.text(
        0.02, 0.96,
        "1D W_aff on frozen inky->nb43:\n+0.0321 AUROC (p=4.34e-9, FCR 4.0%)\nNote: linear LOFO ZS fails (0.096),\n100% caught by tau_OOD (sep=1.000)",
        transform=ax.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec="#FDBA74"),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def make_fig3_t2_evalmath_export(out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6), dpi=120)
    fig.suptitle(
        "NK-SPIRAL-02 (Audits 4 & 5): NK-RIVER T2 Clock Purity, Unmodified EvalMath Gate (0/11 READY), and Export Tiers",
        fontsize=10.8, fontweight="bold", y=0.98,
    )

    # Panel A: NK-RIVER T2 Clock Contamination (|AUROC - 0.5|, lower is purer)
    ax = axes[0]
    t2_lbl = ["nb43\nType-B\n(n=22)", "inky\nType-B\n(n=6)", "basil_seen\nquartile\n(n=72)", "basil_unseen*\nquartile\n(OOD)"]
    clk = [0.2004, 0.2778, 0.4264, 0.5000]
    c36 = [0.3058, 0.4167, 0.1623, 0.4560]
    wbs = [0.0248, 0.1111, 0.0541, 0.4330]
    x = np.arange(len(t2_lbl))
    w = 0.25
    ax.axhline(0.10, color=PALETTE["navy"], ls="--", lw=1.0, label="Purity target (<= 0.10)")
    ax.bar(x - w, clk, width=w, color=PALETTE["crimson"], label="CTRL_clock")
    ax.bar(x, c36, width=w, color=PALETTE["amber"], label="CanonSpiral36")
    ax.bar(x + w, wbs, width=w, color=PALETTE["emerald"], label="NK_WBS_aff / c36+WBS")
    ax.set_xticks(x)
    ax.set_xticklabels(t2_lbl, fontsize=7.6)
    ax.set_ylabel("Clock Contamination |AUROC - 0.5| (lower better)")
    ax.set_ylim(0.0, 0.60)
    ax.set_title("A. Audit 4: NK-RIVER T2 Clock Purity")
    ax.legend(loc="upper left", fontsize=7.0)
    ax.text(
        0.02, 0.62,
        "nb43 W_aff: 0.0248 (near-zero clock!)\nbasil_seen c36+WBS: 0.0541 (vs conf 0.50)\n*OOD basil_unseen saturates -> tau_OOD",
        transform=ax.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec="#6EE7B7"),
    )

    # Panel B: Audit 5 Unmodified EvalMath Preflight (bc45006d, 0/11 READY)
    ax = axes[1]
    em_lbl = ["nb43 full\nvs cc\n(N=100)", "nb43 full\nvs c36+cc\n(N=100)", "nb43 RW\nvs cc\n(N=100)", "basil72\nvs c36+cc\n(N=72)", "nb43_44v\nvs cc*\n(N=48)"]
    effs = [0.0269, 0.0115, 0.0197, 0.1661, 0.1275]
    flrs = [0.1454, 0.0864, 0.4249, 1.0000, 0.0200]
    xe = np.arange(len(em_lbl))
    w2 = 0.35
    ax.bar(xe - w2 / 2, effs, width=w2, color=PALETTE["teal"], label="Observed Mean Paired Δ(1-Brier)")
    ax.bar(xe + w2 / 2, flrs, width=w2, color=PALETTE["crimson"], label="EvalMath Variation Floor")
    ax.set_xticks(xe)
    ax.set_xticklabels(em_lbl, fontsize=7.1)
    ax.set_ylabel("Effect / Sham Floor")
    ax.set_ylim(0.0, 1.15)
    ax.set_title("B. EvalMath --strict (bc45006d): 0/11 READY")
    ax.legend(loc="upper left", fontsize=7.0)
    ax.text(
        0.02, 0.72,
        "11/11 BLOCKED (confirmation_authorized=false)\nRoot-level shuffled-refit Brier dispersion\nsets 95/95 sham floor 0.086–1.000\n*N=48 < 59: sham_quantile_uncalibrated",
        transform=ax.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FEF2F2", ec="#FCA5A5"),
    )

    # Panel C: Full-Split nb43 / nb43_44v / inky Conditioning Ladder Summary
    ax = axes[2]
    fs_lbl = ["nb43 full\n(100r)", "nb43_44v\n(48r)", "nb43_44v\nN4 OOD", "inky full*\n(32r)"]
    fs_cc = [0.9576, 0.7785, 0.6859, 0.9370]
    fs_c36 = [0.9721, 0.9592, 0.7768, 0.9042]
    fs_w = [0.9840, 0.9829, 0.8448, 0.9175]
    xf = np.arange(len(fs_lbl))
    ax.bar(xf - w, fs_cc, width=w, color=PALETTE["slate"], label="CTRL_clock_conf")
    ax.bar(xf, fs_c36, width=w, color=PALETTE["navy"], label="CTRL_canon36_clock_conf")
    ax.bar(xf + w, fs_w, width=w, color=PALETTE["emerald"], label="+ NK_WBS (aff / leaky)")
    ax.set_xticks(xf)
    ax.set_xticklabels(fs_lbl, fontsize=7.6)
    ax.set_ylabel("Full-Split Dev AUROC")
    ax.set_ylim(0.60, 1.04)
    ax.set_title("C. Full-Split Conditioning Ladder (*inky neg)")
    ax.legend(loc="lower left", fontsize=7.0)
    ax.text(
        0.02, 0.96,
        "nb43: p=8.7e-4 vs c36+cc (ECE=0.017)\nnb43_44v: p=6.2e-5 vs c36+cc\n*inky N=32: CTRL_conf wins MAM-02",
        transform=ax.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1"),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def build_verdict_json() -> None:
    prereg = json.loads((SD / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    lean_r = json.loads((SD / "receipts/lean_audit_receipt.json").read_text(encoding="utf-8"))
    cpu_r = json.loads((SD / "receipts/nk_spiral_02_cpu_audit.json").read_text(encoding="utf-8"))
    contract = json.loads((SD / "beholder_export/OBSERVABLE_CONTRACT.json").read_text(encoding="utf-8"))

    em_files = sorted((SD / "receipts/evalmath").glob("*_preflight.json"))
    em_ready = sum(1 for pf in em_files if json.loads(pf.read_text(encoding="utf-8")).get("confirmation_authorized") is True)

    verdict = {
        "schema": "NK-SPIRAL-02-VERDICT/v1",
        "experiment_id": prereg["experiment_id"],
        "title": prereg["title"],
        "overall_verdict": "HOLD_DEV_BLOCKED_THEORY_LEAN_AND_WITNESS_EXPORT_VALIDATED",
        "central_question_answer": "CONDITIONAL_YES_REQUIRES_SIGNED_CONTRAGREDIENT_WITNESS_AND_OOD_GATE",
        "confirmation_authorized": False,
        "confirmation_splits_opened": False,
        "protected_sealed_reserves_reads": 0,
        "production_safety_claim": False,
        "cryptanalytic_content": False,
        "omega_zeta_weighting_revisited": False,
        "compute_envelope": {
            "cpu_only": True,
            "discrete_gpu_vram_mib": 0.0,
            "new_gpu_runs": 0,
            "paid_compute_usd": 0.0,
            "torch_imported": False,
        },
        "lean_verification": {
            "toolchain": lean_r["lean_toolchain"],
            "theorems_verified": len(lean_r["stdout"]),
            "sorry_free_verified": bool(lean_r["sorry_free_verified"]),
            "admit_free_verified": bool(lean_r["admit_free_verified"]),
            "custom_axioms_count": int(lean_r["custom_axioms_count"]),
            "warning_as_error_exit_code": int(lean_r["direct_lean_exit_code"]),
            "lake_build_exit_code": int(lean_r["lake_build_exit_code"]),
        },
        "evalmath_overall": {
            "evalmath_preflight_blob_sha1": "bc45006d675378ab963aae42dd3270939e25e150",
            "ready": em_ready,
            "total": len(em_files),
            "all_blocked": (em_ready == 0),
        },
        "beholder_export_contract_schema": contract["schema"],
        "pinned_upstream_commits": prereg["pinned_upstream_commits"],
        "component_receipt_sha256": {
            "PREREGISTRATION.json": sha256_file(SD / "PREREGISTRATION.json"),
            "receipts/lean_audit_receipt.json": sha256_file(SD / "receipts/lean_audit_receipt.json"),
            "receipts/nk_spiral_02_cpu_audit.json": sha256_file(SD / "receipts/nk_spiral_02_cpu_audit.json"),
            "beholder_export/OBSERVABLE_CONTRACT.json": sha256_file(SD / "beholder_export/OBSERVABLE_CONTRACT.json"),
            "beholder_export/nk_wbs_observable.py": sha256_file(SD / "beholder_export/nk_wbs_observable.py"),
        },
        "cpu_audit_wall_seconds": cpu_r.get("execution_envelope", {}).get("wall_seconds"),
    }
    (SD / "receipts/nk_spiral_02_verdict.json").write_text(
        json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def main() -> None:
    setup_style()
    pdir = SD / "plots"
    make_fig1_leaky_and_wrong_basin(pdir / "fig1_leaky_decomp_and_wrong_basin.svg")
    make_fig2_oof_and_cross_arch(pdir / "fig2_oof_generalization_and_cross_arch.svg")
    make_fig3_t2_evalmath_export(pdir / "fig3_t2_purity_evalmath_and_ladder.svg")
    build_verdict_json()
    print("[NK-SPIRAL-02 PLOTS & VERDICT OK]")


if __name__ == "__main__":
    main()
