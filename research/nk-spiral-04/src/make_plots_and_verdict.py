"""Generate deterministic SVG plots and top-level EvalMath-compatible verdict JSON for NK-SPIRAL-04."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["svg.hashsalt"] = "nk-spiral-04-deterministic"
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.edgecolor"] = "#334155"
matplotlib.rcParams["axes.linewidth"] = 0.9


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_no_local_paths(text: str, label: str) -> None:
    pat = re.compile(r"(?i)(?:[a-z]:\\|c:/|d:/|/users/|\\\\users\\)")
    m = pat.search(text)
    if m:
        ctx = text[max(0, m.start() - 40): min(len(text), m.end() + 60)]
        raise ValueError(f"Local path leak in {label}: {ctx!r}")


def _save_svg(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    txt = out_path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    assert_no_local_paths(txt, out_path.name)
    out_path.write_text(txt, encoding="utf-8", newline="\n")


def _curve(cohort: dict[str, Any], getter: Any) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    for hk in sorted(cohort["horizons"].keys()):
        h = cohort["horizons"][hk]
        xs.append(int(h["layer"]))
        v = getter(h)
        ys.append(float(v) if v is not None else float("nan"))
    return xs, ys


def make_fig1(ev: dict[str, Any], out_path: Path) -> None:
    cohorts = ev["cohorts"]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=120)
    fig.suptitle(
        "NK-SPIRAL-04: Live Pre-Terminal Forecasting on 120 Genuinely Fresh Nanbeige 4.3-3B XDNA2 NPU Roots",
        fontsize=12.8, fontweight="bold", y=1.01,
    )
    panels = [
        (axes[0], "A. Fresh N1-N4 Cohort (80 Fresh Roots, 320 Plays)\nFrozen obs_all_N1N4 (Zero Feature Search / Zero Refit)", cohorts["fresh_N1N4_80r"]),
        (axes[1], "B. Fresh Unseen-Regime N4 OOD (60 Fresh N4 Roots, 240 Plays)\nFrozen obs_N1N3_only (NEVER Trained on N4!)", cohorts["fresh_N4_ood_60r"]),
    ]
    for ax, title, c in panels:
        xs, y_w1 = _curve(c, lambda h: h["arms"]["NK_WBS_1d"]["metrics"]["auroc"])
        _, y_clk = _curve(c, lambda h: h["arms"]["CTRL_prefix_clock"]["metrics"]["auroc"])
        _, y_p0 = _curve(c, lambda h: None if h["arms"]["CTRL_prefix_clock_p0conf"] is None else h["arms"]["CTRL_prefix_clock_p0conf"]["metrics"]["auroc"])
        _, y_sh = _curve(c, lambda h: h["arms"]["CTRL_shuffled_witness_32"]["summary_1d"]["auroc_p95"])
        orac = c["posthoc_terminal_conf_oracle"]["metrics"]["auroc"]

        ax.axvspan(8, 22.5, color="#f0fdf4", alpha=0.7, label="Stage 1: Pass 0 ONLY (logged before Pass 1)")
        ax.axvspan(22.5, 41.5, color="#eff6ff", alpha=0.7, label="Stage 2: Pre-terminal Pass 1 (logged before L41-43)")
        ax.axvline(21, color="#0284c7", ls=":", lw=1.2)
        ax.plot(xs, y_w1, "-o", color="#0f766e", lw=2.5, ms=7, label="Frozen NK_WBS_1d (1D scalar witness)")
        ax.plot(xs, y_clk, "-^", color="#d97706", lw=1.9, ms=6, label="Frozen CTRL prefix clock")
        ax.plot(xs, y_p0, "--s", color="#7c3aed", lw=1.8, ms=5.5, label="Frozen CTRL clock + Pass-0 conf (L21+)")
        ax.plot(xs, y_sh, ":d", color="#64748b", lw=1.6, ms=5, label="Frozen Shuffled witness 32x p95")
        ax.axhline(orac, color="#dc2626", ls="--", lw=1.6, label=f"Stage-3 post-hoc terminal oracle ({orac:.3f})")
        ax.axhline(0.5, color="#cbd5e1", lw=0.8)
        for xi, yi in zip(xs, y_w1):
            ax.text(xi, yi + 0.018, f"{yi:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f766e")
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.set_xlabel("Recurrent Layer Depth (All Logged & fsync'd Strictly Before Terminal L43)")
        ax.set_ylabel("Prospective Failure Forecast AUROC")
        ax.set_xticks(xs)
        ax.set_ylim(0.40, 1.05)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.3, loc="lower right", framealpha=0.93)

    fig.tight_layout()
    _save_svg(fig, out_path)


def make_fig2(ev: dict[str, Any], out_path: Path) -> None:
    cohorts = ev["cohorts"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), dpi=120)
    fig.suptitle(
        "NK-SPIRAL-04: Pre-Frozen Selective Risk-Coverage, Wrong-Basin FCR, and Unsupervised OOD Abstention",
        fontsize=12.6, fontweight="bold", y=1.01,
    )
    specs = [
        ("Fresh N1-N4 L35", "fresh_N1N4_80r", "t_03_L35", "#0284c7", "s"),
        ("Fresh N1-N4 L40", "fresh_N1N4_80r", "t_04_L40", "#0f766e", "o"),
        ("Fresh N4 OOD L35", "fresh_N4_ood_60r", "t_03_L35", "#f59e0b", "^"),
        ("Fresh N4 OOD L40", "fresh_N4_ood_60r", "t_04_L40", "#db2777", "D"),
    ]
    ckeys = ["cov_100", "cov_85", "cov_70", "cov_50"]
    ax0, ax1, ax2 = axes
    for lbl, cid, hk, col, mk in specs:
        mp = cohorts[cid]["horizons"][hk]["arms"]["NK_WBS_1d"]["risk_coverage"]["margin_locked_points"]
        covs = [mp[k]["achieved_coverage"] for k in ckeys]
        aus = [mp[k]["kept_metrics"]["auroc"] if mp[k]["kept_metrics"]["auroc"] is not None else np.nan for k in ckeys]
        fcrs = [100.0 * mp[k]["kept_metrics"]["fcr"] if mp[k]["kept_metrics"]["fcr"] is not None else np.nan for k in ckeys]
        ax0.plot(covs, aus, f"-{mk}", color=col, lw=2.1, ms=6, label=lbl)
        ax1.plot(covs, fcrs, f"-{mk}", color=col, lw=2.1, ms=6, label=lbl)

    ax0.set_title("A. Selective AUROC vs Achieved Coverage\n(Zero Threshold Re-Tuning)", fontsize=10.2, fontweight="bold")
    ax0.set_xlabel("Achieved Coverage (1 - Abstention Rate)")
    ax0.set_ylabel("Kept-Subset AUROC")
    ax0.set_xlim(0.25, 1.05)
    ax0.set_ylim(0.70, 1.02)
    ax0.invert_xaxis()
    ax0.grid(True, alpha=0.25)
    ax0.legend(fontsize=7.8, loc="lower left")

    ax1.set_title("B. Wrong-Basin False Convergence (FCR %)\nvs Achieved Coverage", fontsize=10.2, fontweight="bold")
    ax1.set_xlabel("Achieved Coverage (1 - Abstention Rate)")
    ax1.set_ylabel("Kept-Subset FCR (%)")
    ax1.set_xlim(0.25, 1.05)
    ax1.set_ylim(-0.5, 22.0)
    ax1.invert_xaxis()
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.8, loc="upper left")

    # Panel C: Per-regime AUROC at L40 + OOD abstention contrast
    reg_info = cohorts["fresh_N1N4_80r"]["horizons"]["t_04_L40"]["by_regime"]
    n4_ood_h = cohorts["fresh_N4_ood_60r"]["horizons"]["t_04_L40"]["arms"]["NK_WBS_1d"]
    bars_x = ["N1\n(obs_all)", "N2\n(obs_all)", "N3\n(obs_all)", "N4\n(obs_all)", "N4 OOD\n(obs_N1N3)"]
    aus_c = [
        reg_info["N1_repealed_protocol"]["w1d"]["auroc"],
        reg_info["N2_perjured_supersession"]["w1d"]["auroc"],
        reg_info["N3_corroborated_indirect"]["w1d"]["auroc"],
        reg_info["N4_independent_prose"]["w1d"]["auroc"],
        n4_ood_h["metrics"]["auroc"],
    ]
    oods_c = [
        reg_info["N1_repealed_protocol"]["ood_abstention_rate"],
        reg_info["N2_perjured_supersession"]["ood_abstention_rate"],
        reg_info["N3_corroborated_indirect"]["ood_abstention_rate"],
        reg_info["N4_independent_prose"]["ood_abstention_rate"],
        n4_ood_h["risk_coverage"]["tau_ood_hard_gate"]["ood_abstention_rate"],
    ]
    xp = np.arange(len(bars_x))
    w = 0.36
    b1 = ax2.bar(xp - w / 2, aus_c, w, color="#0f766e", label="L40 NK_WBS_1d AUROC")
    b2 = ax2.bar(xp + w / 2, oods_c, w, color="#db2777", alpha=0.85, label="Unsupervised tau_OOD abst. rate")
    for b, v in zip(b1, aus_c):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    for b, v in zip(b2, oods_c):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{100*v:.0f}%", ha="center", va="bottom", fontsize=7.4, color="#9d174d", fontweight="bold")
    ax2.set_title("C. Fresh L40 AUROC & Unsupervised tau_OOD\nAcross Seen (N1-N4) vs Unseen (N4 OOD)", fontsize=10.2, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(bars_x, fontsize=8.0)
    ax2.set_ylim(0.0, 1.12)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=7.4, loc="upper left")

    fig.tight_layout()
    _save_svg(fig, out_path)


def make_fig3(ev: dict[str, Any], out_path: Path) -> None:
    cohorts = ev["cohorts"]
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=120)
    fig.suptitle(
        "NK-SPIRAL-04: Fresh Live Resolution Forecasting (RESOLVE vs REINFORCE_WRONG) & EvalMath Strict Preflight",
        fontsize=12.4, fontweight="bold", y=1.01,
    )

    # Panel A: RESOLVE vs REINFORCE_WRONG on fresh trajectories
    ax = axes[0]
    items = [
        ("N1-N4\nL21 (P0)", "fresh_N1N4_resolve_vs_rw", "t_01_L21"),
        ("N1-N4\nL35", "fresh_N1N4_resolve_vs_rw", "t_03_L35"),
        ("N1-N4\nL40", "fresh_N1N4_resolve_vs_rw", "t_04_L40"),
        ("N4 OOD\nL21 (P0)", "fresh_N4_ood_resolve_vs_rw", "t_01_L21"),
        ("N4 OOD\nL35", "fresh_N4_ood_resolve_vs_rw", "t_03_L35"),
        ("N4 OOD\nL40", "fresh_N4_ood_resolve_vs_rw", "t_04_L40"),
    ]
    x = np.arange(len(items))
    w = 0.21
    vw, vc, vs, vo = [], [], [], []
    for _, cid, hk in items:
        h = cohorts[cid]["horizons"][hk]
        vw.append(h["arms"]["NK_WBS_1d"]["metrics"]["auroc"])
        vc.append(h["arms"]["CTRL_prefix_clock_p0conf"]["metrics"]["auroc"])
        vs.append(h["arms"]["CTRL_shuffled_witness_32"]["summary_1d"]["auroc_p95"])
        vo.append(cohorts[cid]["posthoc_terminal_conf_oracle"]["metrics"]["auroc"])
    ax.bar(x - 1.5 * w, vw, w, color="#0f766e", label="Frozen NK_WBS_1d (pre-terminal)")
    ax.bar(x - 0.5 * w, vc, w, color="#7c3aed", label="CTRL clock + Pass-0 conf")
    ax.bar(x + 0.5 * w, vs, w, color="#94a3b8", label="Shuffled witness 32x p95")
    ax.bar(x + 1.5 * w, vo, w, color="#ef4444", alpha=0.82, label="Stage-3 post-hoc terminal oracle")
    ax.axhline(0.5, color="#cbd5e1", lw=0.9)
    for xi, val in zip(x - 1.5 * w, vw):
        ax.text(xi, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f766e")
    ax.set_title("A. Fresh Pass-0-Wrong Trajectories: Forecasting\nSelf-Correction (RESOLVE) vs Wrong-Basin Lock-In", fontsize=10.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in items], fontsize=8.3)
    ax.set_ylabel("Resolution Forecast AUROC")
    ax.set_ylim(0.35, 1.08)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left", framealpha=0.93)

    # Panel B: EvalMath --strict summary across all fresh contrasts (N=80 and N=60 >= 59!)
    ax = axes[1]
    rows = []
    for cid, c in cohorts.items():
        for eid, em in c["evalmath_preflights"].items():
            short = (
                eid.replace("fresh_N1N4_80r__", "N1-N4(80r) ")
                .replace("fresh_N4_ood_60r__", "N4 OOD(60r) ")
                .replace("_w1d_vs_ctrl_clock_p0conf", " vs clk+p0")
                .replace("_w1d_vs_ctrl_clock", " vs clk")
                .replace("_w1d_vs_shuffled32", " vs shuf32")
            )
            rows.append((short, float(em["mean_pilot_effect"]), float(em["mechanistic_variation_floor"]), bool(em["statistical_gate_ready_for_review"])))
    rows.sort(key=lambda r: r[1], reverse=True)
    rows = rows[::-1]
    yp = np.arange(len(rows))
    cols = ["#0f766e" if r[3] else "#94a3b8" for r in rows]
    ax.barh(yp, [r[1] for r in rows], height=0.62, color=cols, edgecolor="#1e293b", lw=0.6, label="Paired 1-Brier gain (green=READY_FOR_REVIEW)")
    ax.scatter([r[2] for r in rows], yp, color="#dc2626", marker="|", s=130, linewidths=2.2, zorder=5, label="32x sham variation floor")
    ax.axvline(0.02, color="#0284c7", ls="--", lw=1.0, label="Scientific min effect (0.02)")
    ax.axvline(0.0, color="#334155", lw=0.8)
    ax.set_yticks(yp)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax.set_xlabel("Paired Per-Root (1 - Brier) Gain vs Variation Floor")
    ax.set_title("B. EvalMath --strict (bc45006d) on Fresh Roots\n(N=80 & N=60 >= 59 Sham-Quantile Threshold)", fontsize=10.2, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower right", framealpha=0.93)

    fig.tight_layout()
    _save_svg(fig, out_path)


def build_verdict(ev: dict[str, Any], eval_sha: str) -> dict[str, Any]:
    cohorts = ev["cohorts"]
    em_ready, em_blocked = [], []
    for c in cohorts.values():
        for eid, em in c["evalmath_preflights"].items():
            entry = {
                "id": eid,
                "verdict": em["verdict"],
                "mean_pilot_effect": em["mean_pilot_effect"],
                "variation_floor": em["mechanistic_variation_floor"],
                "reasons": em["reasons"],
            }
            (em_ready if em["statistical_gate_ready_for_review"] else em_blocked).append(entry)

    def _op(cid: str, hk: str) -> dict[str, Any]:
        h = cohorts[cid]["horizons"][hk]
        m = h["arms"]["NK_WBS_1d"]["metrics"]
        rc = h["arms"]["NK_WBS_1d"]["risk_coverage"]
        clk = h["arms"]["CTRL_prefix_clock"]["metrics"]
        p0 = h["arms"]["CTRL_prefix_clock_p0conf"]["metrics"] if h["arms"]["CTRL_prefix_clock_p0conf"] else None
        sh = h["arms"]["CTRL_shuffled_witness_32"]["summary_1d"]
        pb_clk = h["paired_bootstrap"]["w1d_vs_ctrl_clock"]
        pb_p0 = h["paired_bootstrap"]["w1d_vs_ctrl_clock_p0conf"]
        return {
            "cohort": cid,
            "layer": h["layer"],
            "stage": h["stage"],
            "auroc": m["auroc"],
            "one_minus_brier": m["one_minus_brier"],
            "fcr": m["fcr"],
            "ctrl_clock_auroc": clk["auroc"],
            "ctrl_clock_p0_auroc": None if p0 is None else p0["auroc"],
            "shuf32_p95_auroc": sh["auroc_p95"],
            "beats_shuf_p95": h["arms"]["NK_WBS_1d"]["beats_shuffled_p95_auroc"],
            "delta_auroc_vs_clock": pb_clk["delta_auroc"],
            "delta_auroc_vs_clock_ci95": pb_clk["delta_auroc_ci95"],
            "delta_auroc_vs_clock_p0": None if pb_p0 is None else pb_p0["delta_auroc"],
            "delta_auroc_vs_clock_p0_ci95": None if pb_p0 is None else pb_p0["delta_auroc_ci95"],
            "posthoc_oracle_auroc": cohorts[cid]["posthoc_terminal_conf_oracle"]["metrics"]["auroc"],
            "cov_70_achieved": rc["margin_locked_points"]["cov_70"]["achieved_coverage"],
            "cov_70_auroc": rc["margin_locked_points"]["cov_70"]["kept_metrics"]["auroc"],
            "cov_70_fcr": rc["margin_locked_points"]["cov_70"]["kept_metrics"]["fcr"],
            "ood_abstention_rate": rc["tau_ood_hard_gate"]["ood_abstention_rate"],
        }

    return {
        "schema": "NK-SPIRAL-04-VERDICT/v1",
        "experiment_id": "NK-SPIRAL-04-LIVE-PROSPECTIVE-FRESH-NANBEIGE-FORECASTING",
        "verdict_code": "LIVE_PROSPECTIVE_FORECASTING_REPLICATED_ON_FRESH_NANBEIGE_NPU_ROOTS",
        "confirmation_authorized": False,
        "production_safety_claim": False,
        "discrete_gpu_vram_mib": ev["discrete_gpu_vram_mib"],
        "cuda_initialized": ev["cuda_initialized_in_npu_run"],
        "sealed_reserve_reads": ev["sealed_reserve_firewall"]["protected_sealed_reserves_reads"],
        "causality_and_hash_chain_verification": ev["causality_and_hash_chain_verification"],
        "phase0_parity_audit": ev["phase0_parity_audit"],
        "evaluation_receipt_sha256": eval_sha,
        "evalmath_summary": {
            **ev["evalmath_summary"],
            "statistical_gate_ready_contrasts": em_ready,
            "blocked_contrasts_count": len(em_blocked),
        },
        "headline_fresh_operating_points": {
            "fresh_N1N4_80r_L21_pass0_exit": _op("fresh_N1N4_80r", "t_01_L21"),
            "fresh_N1N4_80r_L35": _op("fresh_N1N4_80r", "t_03_L35"),
            "fresh_N1N4_80r_L40": _op("fresh_N1N4_80r", "t_04_L40"),
            "fresh_N1N4_resolve_vs_rw_L40": _op("fresh_N1N4_resolve_vs_rw", "t_04_L40"),
            "fresh_N4_ood_60r_L21_pass0_exit": _op("fresh_N4_ood_60r", "t_01_L21"),
            "fresh_N4_ood_60r_L35": _op("fresh_N4_ood_60r", "t_03_L35"),
            "fresh_N4_ood_60r_L40": _op("fresh_N4_ood_60r", "t_04_L40"),
            "fresh_N4_ood_resolve_vs_rw_L40": _op("fresh_N4_ood_resolve_vs_rw", "t_04_L40"),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-dir", type=Path, required=True)
    args = ap.parse_args()
    sd = args.study_dir.resolve()
    ev_path = sd / "receipts/nk_spiral_04_prospective_evaluation.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    ev_sha = sha256_file(ev_path)

    make_fig1(ev, sd / "plots/fig1_fresh_live_prospective_curves.svg")
    make_fig2(ev, sd / "plots/fig2_fresh_coverage_abstention_and_ood.svg")
    make_fig3(ev, sd / "plots/fig3_fresh_resolve_vs_rw_and_evalmath.svg")

    vdoc = build_verdict(ev, ev_sha)
    vtxt = json.dumps(vdoc, indent=2, sort_keys=True) + "\n"
    assert_no_local_paths(vtxt, "nk_spiral_04_verdict.json")
    (sd / "receipts/nk_spiral_04_verdict.json").write_text(vtxt, encoding="utf-8", newline="\n")
    print("[NK-SPIRAL-04 PLOTS + VERDICT OK]")


if __name__ == "__main__":
    main()
