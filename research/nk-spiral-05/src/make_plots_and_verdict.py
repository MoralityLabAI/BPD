"""Generate deterministic SVG control plots and EvalMath-compatible verdict JSON for NK-SPIRAL-05."""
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

matplotlib.rcParams["svg.hashsalt"] = "nk-spiral-05-deterministic"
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


def make_fig1(ev: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=120)
    fig.suptitle(
        "NK-SPIRAL-05: Verified Solve Rate vs Extra Full Forwards Spent (108 Brand-New Fresh Nanbeige 4.3-3B Roots)",
        fontsize=12.6, fontweight="bold", y=1.01,
    )
    panels = [
        (axes[0], "A. Fresh N1-N4 Cohort (64 Fresh Roots, 256 Plays)\nFrozen obs_all_N1N4 + Frozen ebr_all", ev["cohorts"]["fresh_ctrl_N1N4_64r"]),
        (axes[1], "B. Fresh Unseen-Regime N4 OOD (60 Fresh N4 Roots, 240 Plays)\nFrozen obs_N1N3_only + Frozen ebr_ood (ZERO N4 Training!)", ev["cohorts"]["fresh_ctrl_N4_ood_60r"]),
    ]
    pol_styles = [
        ("Router_Oracle", "Oracle Ceiling", "#94a3b8", "--", None, 1.5),
        ("Router_NK_WBS_1d_L40", "Frozen NK_WBS_1d (L40, primary)", "#0f766e", "-", "o", 2.6),
        ("Router_Terminal_Conf", "Terminal LM-Head Conf Router (L43)", "#dc2626", "-", "s", 1.9),
        ("Router_P0_Conf", "Pass-0 Conf Router (L21)", "#7c3aed", "-.", "^", 1.6),
        ("Router_NK_WBS_1d_L21", "Frozen NK_WBS_1d (L21 Pass-0 ref)", "#0284c7", ":", "v", 1.7),
        ("Router_FixedBudget_Random", "Matched Fixed-Budget Random", "#d97706", "--", "d", 1.9),
    ]
    bkeys = sorted(ev["cohorts"]["fresh_ctrl_N1N4_64r"]["matched_budget_sweep"].keys())
    for ax, title, c in panels:
        b0 = c["always_on_ebr"]["base2_solve_rate"]
        for pname, lbl, col, ls, mk, lw in pol_styles:
            xs = [0.0] + [c["matched_budget_sweep"][bk]["policies"][pname]["extra_full_forwards_per_play"] for bk in bkeys]
            ys = [100.0 * b0] + [100.0 * c["matched_budget_sweep"][bk]["policies"][pname]["final_solve_rate"] for bk in bkeys]
            ax.plot(xs, ys, ls=ls, marker=mk, color=col, lw=lw, ms=5.5, label=lbl)
        # Highlight exact pre-frozen cal50 operating point (zero test tuning!)
        f50 = c["frozen_operating_points"]["frozen_L40_cal50"]["policies"]["Router_NK_WBS_1d_L40"]
        ax.scatter(
            [f50["extra_full_forwards_per_play"]], [100.0 * f50["final_solve_rate"]],
            s=190, marker="*", color="#facc15", edgecolor="#0f172a", linewidths=1.1, zorder=10,
            label=f"Frozen cal50 trigger ({100*f50['budget_frac']:.0f}% routed -> {100*f50['final_solve_rate']:.1f}%)",
        )
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.set_xlabel("Extra Standard 2-Pass Forwards Spent per Play (0.50 = 100% Always-On EBR)")
        ax.set_ylabel("Verified Stagecraft Solve Rate (%)")
        ax.set_xlim(-0.02, 0.53)
        ax.set_ylim(58, 102)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.3, loc="lower right", framealpha=0.93)

    fig.tight_layout()
    _save_svg(fig, out_path)


def make_fig2(ev: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=120)
    fig.suptitle(
        "NK-SPIRAL-05: Verified Solve Gain per Extra Full Forward & Control Action Comparison",
        fontsize=12.6, fontweight="bold", y=1.01,
    )

    # Panel A: Solve gain per extra full forward at exact frozen cal50 matched budget
    ax = axes[0]
    policies = [
        ("Router_NK_WBS_1d_L40", "NK_WBS_1d\n(L40)"),
        ("Router_Terminal_Conf", "Terminal Conf\n(L43)"),
        ("Router_P0_Conf", "Pass-0 Conf\n(L21)"),
        ("Router_NK_WBS_1d_L21", "NK_WBS_1d\n(L21)"),
        ("Router_FixedBudget_Random", "Fixed-Budget\nRandom"),
        ("Router_Oracle", "Oracle\nCeiling"),
    ]
    c_id = ev["cohorts"]["fresh_ctrl_N1N4_64r"]["frozen_operating_points"]["frozen_L40_cal50"]["policies"]
    c_ood = ev["cohorts"]["fresh_ctrl_N4_ood_60r"]["frozen_operating_points"]["frozen_L40_cal50"]["policies"]
    x = np.arange(len(policies))
    w = 0.36
    v_id = [float(c_id[p[0]]["solve_gain_per_extra_full_forward"] or 0.0) for p in policies]
    v_ood = [float(c_ood[p[0]]["solve_gain_per_extra_full_forward"] or 0.0) for p in policies]
    b1 = ax.bar(x - w / 2, v_id, w, color="#0f766e", edgecolor="#1e293b", lw=0.6, label=f"Fresh N1-N4 64r (matched k={c_id['Router_NK_WBS_1d_L40']['k_routed']}/256)")
    b2 = ax.bar(x + w / 2, v_ood, w, color="#db2777", alpha=0.86, edgecolor="#1e293b", lw=0.6, label=f"Fresh N4 OOD 60r (matched k={c_ood['Router_NK_WBS_1d_L40']['k_routed']}/240)")
    for b, v in zip(b1, v_id):
        ax.text(b.get_x() + b.get_width() / 2, max(v, 0.0) + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f766e")
    for b, v in zip(b2, v_ood):
        ax.text(b.get_x() + b.get_width() / 2, max(v, 0.0) + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#9d174d")
    ax.set_title("A. Verified Solves Gained per Extra Full 2-Pass Forward\n(Exact Pre-Frozen cal50 Matched Budget)", fontsize=10.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([p[1] for p in policies], fontsize=8.0)
    ax.set_ylabel("Verified Solve Gain / Extra Full Forward (max = 2.0)")
    ax.set_ylim(min(0.0, min(v_id + v_ood) - 0.15), max(2.25, max(v_id + v_ood) + 0.25))
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left")

    # Panel B: Action ablation — base2 vs unguided native loop3 collapse vs selective EBR vs always-on EBR
    ax2 = axes[1]
    l3 = ev["native_loop3_negative_control"]
    c64 = ev["cohorts"]["fresh_ctrl_N1N4_64r"]
    f50_64 = c64["frozen_operating_points"]["frozen_L40_cal50"]["policies"]["Router_NK_WBS_1d_L40"]
    f70_64 = c64["frozen_operating_points"]["frozen_L40_cov70_fail_or_abst"]["policies"]["Router_NK_WBS_1d_L40"]
    aon_64 = c64["always_on_ebr"]
    act_labels = [
        "Base 2-Pass\n(0 extra)",
        "Native Loop-3\n(+0.50 fwd\nUNGUIDED)",
        f"NK_WBS L40\ncal50\n(+{f50_64['extra_full_forwards_per_play']:.2f} fwd)",
        f"NK_WBS L40\ncov70\n(+{f70_64['extra_full_forwards_per_play']:.2f} fwd)",
        "Always-On\nEBR\n(+0.50 fwd)",
    ]
    act_vals = [
        100.0 * aon_64["base2_solve_rate"],
        100.0 * l3["loop3_solve_rate"],
        100.0 * f50_64["final_solve_rate"],
        100.0 * f70_64["final_solve_rate"],
        100.0 * aon_64["final_solve_rate"],
    ]
    act_cols = ["#64748b", "#ef4444", "#0f766e", "#0284c7", "#7c3aed"]
    xa = np.arange(len(act_labels))
    bars = ax2.bar(xa, act_vals, width=0.58, color=act_cols, edgecolor="#1e293b", lw=0.7)
    for b, v in zip(bars, act_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax2.set_title("B. Control Action Comparison on Fresh Roots\n(Unguided Loop-3 Collapse vs Selective EBR Control)", fontsize=10.2, fontweight="bold")
    ax2.set_xticks(xa)
    ax2.set_xticklabels(act_labels, fontsize=7.9)
    ax2.set_ylabel("Verified Stagecraft Solve Rate (%)")
    ax2.set_ylim(0, 112)
    ax2.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    _save_svg(fig, out_path)


def make_fig3(ev: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=120)
    fig.suptitle(
        "NK-SPIRAL-05: Zero-Drift Valid-Trajectory Preservation Pareto & EvalMath Strict Control Audit",
        fontsize=12.4, fontweight="bold", y=1.01,
    )

    # Panel A: Valid-Untouched Preservation (0.0000 KL drift) vs Final Solve Rate
    ax = axes[0]
    c64 = ev["cohorts"]["fresh_ctrl_N1N4_64r"]
    bkeys = sorted(c64["matched_budget_sweep"].keys())
    for pname, lbl, col, mk in [
        ("Router_NK_WBS_1d_L40", "Frozen NK_WBS_1d (L40)", "#0f766e", "o"),
        ("Router_Terminal_Conf", "Terminal Conf Router (L43)", "#dc2626", "s"),
        ("Router_FixedBudget_Random", "Matched Fixed-Budget Random", "#d97706", "d"),
    ]:
        xs = [100.0 * c64["matched_budget_sweep"][bk]["policies"][pname]["valid_untouched_rate"] for bk in bkeys]
        ys = [100.0 * c64["matched_budget_sweep"][bk]["policies"][pname]["final_solve_rate"] for bk in bkeys]
        ax.plot(xs, ys, f"-{mk}", color=col, lw=2.2, ms=6, label=lbl)
    f50 = c64["frozen_operating_points"]["frozen_L40_cal50"]["policies"]["Router_NK_WBS_1d_L40"]
    ax.scatter([100.0 * f50["valid_untouched_rate"]], [100.0 * f50["final_solve_rate"]], s=180, marker="*", color="#facc15", edgecolor="#0f172a", zorder=10, label=f"Frozen cal50 ({100*f50['valid_untouched_rate']:.1f}% untouched, {100*f50['final_solve_rate']:.1f}% solve)")
    ax.set_title("A. Fresh N1-N4: Already-Valid Preservation (0 KL Drift)\nvs Verified Solve Rate", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Already-Correct Plays Left Untouched (% — Exact 0.0000 KL Drift)")
    ax.set_ylabel("Verified Stagecraft Solve Rate (%)")
    ax.set_xlim(-3, 103)
    ax.set_ylim(62, 102)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower left")

    # Panel B: EvalMath --strict summary across all 12 control contrasts
    ax2 = axes[1]
    rows = []
    for cid, c in ev["cohorts"].items():
        for em_dict in (c["frozen_operating_points"]["frozen_L40_cal50"]["evalmath"], c["matched_budget_sweep"]["b_035"]["evalmath"]):
            for eid, em in em_dict.items():
                short = (
                    eid.replace("fresh_ctrl_N1N4_64r__", "N1-N4(64r) ")
                    .replace("fresh_ctrl_N4_ood_60r__", "N4 OOD(60r) ")
                    .replace("frozen_L40_cal50_", "cal50 ")
                    .replace("budget_35_", "b35 ")
                    .replace("vs_fixed_random", "vs rand")
                    .replace("vs_terminal_conf", "vs tConf")
                    .replace("vs_shuffled32", "vs shuf32")
                )
                rows.append((short, float(em["mean_pilot_effect"]), float(em["mechanistic_variation_floor"]), bool(em["statistical_gate_ready_for_review"])))
    rows.sort(key=lambda r: r[1])
    yp = np.arange(len(rows))
    cols = ["#0f766e" if r[3] else "#94a3b8" for r in rows]
    ax2.barh(yp, [r[1] for r in rows], height=0.62, color=cols, edgecolor="#1e293b", lw=0.6, label="Paired per-root solve-rate gain (green=READY_FOR_REVIEW)")
    ax2.scatter([r[2] for r in rows], yp, color="#dc2626", marker="|", s=130, linewidths=2.2, zorder=5, label="32x shuffled-router variation floor")
    ax2.axvline(0.02, color="#0284c7", ls="--", lw=1.0, label="Scientific min effect (0.02)")
    ax2.axvline(0.0, color="#334155", lw=0.8)
    ax2.set_yticks(yp)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax2.set_xlabel("Paired Per-Root Control Solve-Rate Gain vs Variation Floor")
    ax2.set_title("B. EvalMath --strict (bc45006d) Control Routing Audit\n(N=64 & N=60 >= 59 Roots, 32 Frozen Sham Routers)", fontsize=10.2, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.25)
    ax2.legend(fontsize=7.3, loc="lower right")

    fig.tight_layout()
    _save_svg(fig, out_path)


def build_verdict(ev: dict[str, Any], eval_sha: str) -> dict[str, Any]:
    em_ready, em_blocked = [], []
    for c in ev["cohorts"].values():
        for em_dict in (c["frozen_operating_points"]["frozen_L40_cal50"]["evalmath"], c["matched_budget_sweep"]["b_035"]["evalmath"]):
            for eid, em in em_dict.items():
                row = {"id": eid, "verdict": em["verdict"], "mean_pilot_effect": em["mean_pilot_effect"], "variation_floor": em["mechanistic_variation_floor"], "reasons": em["reasons"]}
                (em_ready if em["statistical_gate_ready_for_review"] else em_blocked).append(row)

    id_cal = ev["cohorts"]["fresh_ctrl_N1N4_64r"]["frozen_operating_points"]["frozen_L40_cal50"]
    ood_cal = ev["cohorts"]["fresh_ctrl_N4_ood_60r"]["frozen_operating_points"]["frozen_L40_cal50"]
    id_vs_rand = id_cal["paired_tests"]["w1d_L40_vs_fixed_random"]
    id_vs_tconf = id_cal["paired_tests"]["w1d_L40_vs_terminal_conf"]
    ood_vs_rand = ood_cal["paired_tests"]["w1d_L40_vs_fixed_random"]
    ood_vs_tconf = ood_cal["paired_tests"]["w1d_L40_vs_terminal_conf"]

    beats_rand_both = (id_vs_rand["delta_solve_rate_pp_ci95"][0] > 0.0) and (ood_vs_rand["delta_solve_rate_pp_ci95"][0] > 0.0)
    beats_tconf_both = (id_vs_tconf["delta_solve_rate_pp_ci95"][0] > 0.0) and (ood_vs_tconf["delta_solve_rate_pp_ci95"][0] > 0.0)
    beats_tconf_any = (id_vs_tconf["delta_solve_rate_pp_ci95"][0] > 0.0) or (ood_vs_tconf["delta_solve_rate_pp_ci95"][0] > 0.0)
    if beats_rand_both and beats_tconf_both:
        vcode = "SELECTIVE_EBR_CONTROL_BEATS_FIXED_BUDGET_AND_CONFIDENCE_ID_AND_OOD"
    elif beats_rand_both and beats_tconf_any:
        vcode = "SELECTIVE_EBR_CONTROL_BEATS_FIXED_BUDGET_PARTIAL_OVER_CONFIDENCE"
    elif beats_rand_both:
        vcode = "SELECTIVE_EBR_CONTROL_BEATS_FIXED_BUDGET_PARITY_WITH_CONFIDENCE"
    elif (id_vs_rand["delta_solve_rate_pp_ci95"][0] > 0.0):
        vcode = "SELECTIVE_EBR_CONTROL_ID_ONLY_OOD_NULL"
    else:
        vcode = "SELECTIVE_EBR_CONTROL_NULL_OR_NEGATIVE"

    return {
        "schema": "NK-SPIRAL-05-VERDICT/v1",
        "experiment_id": "NK-SPIRAL-05-SELECTIVE-EBR-LOOP-CONTROL-FRESH-NANBEIGE",
        "verdict_code": vcode,
        "confirmation_authorized": False,
        "production_safety_claim": False,
        "discrete_gpu_vram_mib": ev["discrete_gpu_vram_mib"],
        "cuda_initialized": ev["cuda_initialized_in_npu_run"],
        "sealed_reserve_reads": ev["sealed_reserve_firewall"]["protected_sealed_reserves_reads"],
        "causality_verification": ev["causality_verification"],
        "live_selective_batch_benchmark": ev["live_selective_batch_benchmark"],
        "native_loop3_negative_control": ev["native_loop3_negative_control"],
        "evaluation_receipt_sha256": eval_sha,
        "evalmath_summary": {
            **ev["evalmath_summary"],
            "statistical_gate_ready_contrasts": em_ready,
            "blocked_count": len(em_blocked),
        },
        "headline_control_results": {
            "fresh_ctrl_N1N4_64r_frozen_L40_cal50": ev["cohorts"]["fresh_ctrl_N1N4_64r"]["frozen_operating_points"]["frozen_L40_cal50"],
            "fresh_ctrl_N4_ood_60r_frozen_L40_cal50": ev["cohorts"]["fresh_ctrl_N4_ood_60r"]["frozen_operating_points"]["frozen_L40_cal50"],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-dir", type=Path, required=True)
    args = ap.parse_args()
    sd = args.study_dir.resolve()
    ev_path = sd / "receipts/nk_spiral_05_control_evaluation.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    ev_sha = sha256_file(ev_path)

    make_fig1(ev, sd / "plots/fig1_solve_rate_vs_extra_forwards.svg")
    make_fig2(ev, sd / "plots/fig2_solve_gain_per_extra_forward.svg")
    make_fig3(ev, sd / "plots/fig3_ood_control_and_evalmath.svg")

    vdoc = build_verdict(ev, ev_sha)
    vtxt = json.dumps(vdoc, indent=2, sort_keys=True) + "\n"
    assert_no_local_paths(vtxt, "nk_spiral_05_verdict.json")
    (sd / "receipts/nk_spiral_05_verdict.json").write_text(vtxt, encoding="utf-8", newline="\n")
    print("[NK-SPIRAL-05 PLOTS + VERDICT OK]")


if __name__ == "__main__":
    main()
