"""Generate deterministic SVG plots, top-level verdict JSON, and Beholder prospective contract for NK-SPIRAL-03."""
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

matplotlib.rcParams["svg.hashsalt"] = "nk-spiral-03-deterministic"
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.edgecolor"] = "#334155"
matplotlib.rcParams["axes.linewidth"] = 0.9


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _extract_curve(cohort: dict[str, Any], arm: str, metric: str = "auroc") -> tuple[list[int], list[float]]:
    xs, ys = [], []
    for hk in sorted(cohort["horizons"].keys()):
        h = cohort["horizons"][hk]
        xs.append(int(h["horizon_t"]))
        if arm == "CTRL_primary":
            cname = h["primary_prefix_control_name"]
            val = h["arms"][cname]["metrics"][metric]
        elif arm == "SHUF_1d_p95":
            val = h["arms"]["CTRL_shuffled_witness_32"]["summary_1d"]["auroc_p95"]
        elif arm == "SHUF_1d_mean":
            val = h["arms"]["CTRL_shuffled_witness_32"]["summary_1d"]["auroc_mean"]
        else:
            val = h["arms"][arm]["metrics"][metric]
        ys.append(float(val) if val is not None else float("nan"))
    return xs, ys


def make_fig1(audit: dict[str, Any], out_path: Path) -> None:
    cohorts = audit["cohorts"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=120)
    fig.suptitle(
        "NK-SPIRAL-03: Prospective Prefix-Only Wrong-Basin Anticipation Across Recurrent Visits",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    c_w1 = "#0f766e"
    c_wpx = "#2563eb"
    c_wpl = "#7c3aed"
    c_ctrl = "#d97706"
    c_shuf = "#64748b"
    c_orac = "#dc2626"

    # Panel A: Basil-1B Prefill Unseen Families
    ax = axes[0, 0]
    cb = cohorts["basil_prefill_dev_unseen_72"]
    xs, y_w1 = _extract_curve(cb, "NK_WBS_1d")
    _, y_wp = _extract_curve(cb, "NK_WBS_prefix")
    _, y_ct = _extract_curve(cb, "CTRL_primary")
    _, y_sh = _extract_curve(cb, "SHUF_1d_p95")
    orac = cb["posthoc_terminal_conf_oracle"]["metrics"]["auroc"]
    ax.axvspan(-0.3, 5.3, color="#ecfdf5", alpha=0.65, label="Prefill (strictly pre-denoising / pre-output)")
    ax.plot(xs, y_w1, "-o", color=c_w1, lw=2.3, ms=6, label="NK_WBS_1d (frozen scalar)")
    ax.plot(xs, y_wp, "--s", color=c_wpx, lw=1.7, ms=5, alpha=0.85, label="NK_WBS_prefix 5D (OOD collapse!)")
    ax.plot(xs, y_ct, "-^", color=c_ctrl, lw=1.8, ms=5.5, label="CTRL prefix clock")
    ax.plot(xs, y_sh, ":d", color=c_shuf, lw=1.6, ms=4.5, label="Shuffled witness 32x p95")
    ax.axhline(orac, color=c_orac, ls="--", lw=1.6, label=f"Post-hoc output conf oracle ({orac:.3f})")
    ax.axhline(0.5, color="#cbd5e1", ls="-", lw=0.8)
    ax.set_title("A. Basil-1B Prefill Unseen Families (L1/A1/S1 -> L2/A2/S2, N=72)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Prefill Visit Horizon t (all 0..5 occur BEFORE denoising)")
    ax.set_ylabel("Failure Anticipation AUROC")
    ax.set_ylim(0.05, 1.02)
    ax.set_xticks(xs)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower left", framealpha=0.92)

    # Panel B: Nanbeige 4.3-3B Centipede (100 dev roots)
    ax = axes[0, 1]
    cn = cohorts["nb43_full_dev_100r"]
    xs, y_w1 = _extract_curve(cn, "NK_WBS_1d")
    _, y_pl = _extract_curve(cn, "NK_WBS_prefix_plus_ctrl")
    _, y_ct = _extract_curve(cn, "CTRL_primary")
    _, y_sh = _extract_curve(cn, "SHUF_1d_p95")
    orac = cn["posthoc_terminal_conf_oracle"]["metrics"]["auroc"]
    ax.axvspan(-0.3, 4.45, color="#eff6ff", alpha=0.65, label="Strictly pre-final horizons (t <= 4)")
    ax.axvline(2.0, color="#0284c7", ls=":", lw=1.2, alpha=0.8)
    ax.text(2.06, 0.48, "Pass-0 exit\n(before Pass 1)", fontsize=7.5, color="#0369a1")
    ax.plot(xs, y_w1, "-o", color=c_w1, lw=2.2, ms=6, label="NK_WBS_1d")
    ax.plot(xs, y_pl, "-s", color=c_wpl, lw=2.1, ms=5.5, label="NK_WBS_prefix + prefix ctrl")
    ax.plot(xs, y_ct, "-^", color=c_ctrl, lw=1.8, ms=5.5, label="CTRL prefix clock + conf")
    ax.plot(xs, y_sh, ":d", color=c_shuf, lw=1.6, ms=4.5, label="Shuffled witness 32x p95")
    ax.axhline(orac, color=c_orac, ls="--", lw=1.6, label=f"Post-hoc terminal conf oracle ({orac:.3f})")
    ax.set_title("B. Nanbeige 4.3-3B Centipede (100 dev roots, 400 plays)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Visit Horizon t (t=0..4 pre-final; t=5 terminal ref)")
    ax.set_ylabel("Failure Anticipation AUROC")
    ax.set_ylim(0.42, 1.02)
    ax.set_xticks(xs)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower right", framealpha=0.92)

    # Panel C: Nanbeige 4.3-3B Stage-B 44-Visit (dev_unseen & held-out unseen N4)
    ax = axes[1, 0]
    c4 = cohorts["nb43_44v_dev_unseen_48r"]
    cn4 = cohorts["nb43_44v_oof_N1N3_to_N4_48r"]
    lmap = c4["layer_map"]
    x_lyrs = [int(lmap[str(i)]) if str(i) in lmap else int(lmap[i]) for i in range(6)]
    _, y4_w1 = _extract_curve(c4, "NK_WBS_1d")
    _, yn4_w1 = _extract_curve(cn4, "NK_WBS_1d")
    _, yn4_ct = _extract_curve(cn4, "CTRL_primary")
    _, yn4_sh = _extract_curve(cn4, "SHUF_1d_p95")
    orac_n4 = cn4["posthoc_terminal_conf_oracle"]["metrics"]["auroc"]
    ax.axvspan(8, 41.5, color="#eff6ff", alpha=0.65, label="Pre-terminal layers (L10..L40)")
    ax.axvline(21, color="#0284c7", ls=":", lw=1.2)
    ax.text(21.4, 0.46, "Pass-0\nexit (L21)", fontsize=7.5, color="#0369a1")
    ax.plot(x_lyrs, y4_w1, "-o", color=c_w1, lw=2.2, ms=6, label="NK_WBS_1d (dev_unseen 48r)")
    ax.plot(x_lyrs, yn4_w1, "-s", color=c_wpx, lw=2.3, ms=6, label="NK_WBS_1d (unseen N1-N3 -> N4 OOD)")
    ax.plot(x_lyrs, yn4_ct, "-^", color=c_ctrl, lw=1.7, ms=5.5, label="CTRL prefix clock (N4 OOD)")
    ax.plot(x_lyrs, yn4_sh, ":d", color=c_shuf, lw=1.5, ms=4.5, label="Shuffled witness 32x p95 (N4)")
    ax.axhline(orac_n4, color=c_orac, ls="--", lw=1.6, label=f"Post-hoc N4 conf oracle ({orac_n4:.3f})")
    ax.set_title("C. Nanbeige 4.3-3B Stage-B 44-Visit: Mid-Pass-1 Phase Transition", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Recurrent Layer Depth (L10..L40 pre-final; L43 terminal)")
    ax.set_ylabel("Failure Anticipation AUROC")
    ax.set_ylim(0.42, 1.02)
    ax.set_xticks(x_lyrs)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.4, loc="lower right", framealpha=0.92)

    # Panel D: Inkling-2-Mini Centipede (32 dev roots)
    ax = axes[1, 1]
    ci = cohorts["inky_full_dev_32r"]
    xs, y_w1 = _extract_curve(ci, "NK_WBS_1d")
    _, y_wp = _extract_curve(ci, "NK_WBS_prefix")
    _, y_ct = _extract_curve(ci, "CTRL_primary")
    _, y_sh = _extract_curve(ci, "SHUF_1d_p95")
    orac = ci["posthoc_terminal_conf_oracle"]["metrics"]["auroc"]
    ax.axvspan(-0.3, 4.45, color="#eff6ff", alpha=0.65, label="Strictly pre-final horizons (t <= 4)")
    ax.plot(xs, y_w1, "-o", color=c_w1, lw=2.2, ms=6, label="NK_WBS_1d")
    ax.plot(xs, y_wp, "-s", color=c_wpx, lw=1.9, ms=5.5, label="NK_WBS_prefix 5D")
    ax.plot(xs, y_ct, "-^", color=c_ctrl, lw=1.8, ms=5.5, label="CTRL prefix clock + conf")
    ax.plot(xs, y_sh, ":d", color=c_shuf, lw=1.6, ms=4.5, label="Shuffled witness 32x p95")
    ax.axhline(orac, color=c_orac, ls="--", lw=1.6, label=f"Post-hoc terminal conf oracle ({orac:.3f})")
    ax.set_title("D. Inkling-2-Mini Centipede (32 dev roots, honest small-N)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Visit Horizon t (t=0..4 pre-final; t=5 terminal ref)")
    ax.set_ylabel("Failure Anticipation AUROC")
    ax.set_ylim(0.42, 1.02)
    ax.set_xticks(xs)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower right", framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_svg(fig, out_path)


def make_fig2(audit: dict[str, Any], out_path: Path) -> None:
    cohorts = audit["cohorts"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), dpi=120)
    fig.suptitle(
        "NK-SPIRAL-03: Locked Selective Risk-Coverage, Wrong-Basin FCR, and Unsupervised OOD Abstention",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )

    specs = [
        ("Basil prefill OOD (t=1)", "basil_prefill_dev_unseen_72", "t_01", "#0f766e", "o"),
        ("nb43 Pass-0 exit (t=2)", "nb43_full_dev_100r", "t_02", "#2563eb", "s"),
        ("nb43_44v dev (L40)", "nb43_44v_dev_unseen_48r", "t_04", "#7c3aed", "^"),
        ("nb43_44v N4 OOD (L40)", "nb43_44v_oof_N1N3_to_N4_48r", "t_04", "#db2777", "D"),
        ("inky small-N (t=3)", "inky_full_dev_32r", "t_03", "#d97706", "v"),
    ]
    cov_keys = ["cov_100", "cov_85", "cov_70", "cov_50"]

    ax0, ax1, ax2 = axes
    for label, cid, hk, color, mk in specs:
        mp = cohorts[cid]["horizons"][hk]["arms"]["NK_WBS_1d"]["risk_coverage"]["margin_locked_points"]
        covs = [mp[k]["achieved_coverage"] for k in cov_keys]
        aus = [mp[k]["kept_metrics"]["auroc"] if mp[k]["kept_metrics"]["auroc"] is not None else np.nan for k in cov_keys]
        fcrs = [100.0 * mp[k]["kept_metrics"]["fcr"] if mp[k]["kept_metrics"]["fcr"] is not None else np.nan for k in cov_keys]
        ax0.plot(covs, aus, f"-{mk}", color=color, lw=2.0, ms=6, label=label)
        ax1.plot(covs, fcrs, f"-{mk}", color=color, lw=2.0, ms=6, label=label)

    ax0.set_title("A. Selective AUROC vs Achieved Coverage\n(Cal-Locked Margin Thresholds)", fontsize=10.2, fontweight="bold")
    ax0.set_xlabel("Achieved Coverage (1 - Abstention Rate)")
    ax0.set_ylabel("Kept-Subset AUROC")
    ax0.set_xlim(0.25, 1.05)
    ax0.set_ylim(0.75, 1.01)
    ax0.invert_xaxis()
    ax0.grid(True, alpha=0.25)
    ax0.legend(fontsize=7.6, loc="lower left", framealpha=0.92)

    ax1.set_title("B. Wrong-Basin False Convergence (FCR %)\nvs Achieved Coverage", fontsize=10.2, fontweight="bold")
    ax1.set_xlabel("Achieved Coverage (1 - Abstention Rate)")
    ax1.set_ylabel("False-Convergence Rate on Kept (%)")
    ax1.set_xlim(0.25, 1.05)
    ax1.set_ylim(-0.5, 14.0)
    ax1.invert_xaxis()
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.6, loc="upper left", framealpha=0.92)

    # Panel C: Unsupervised tau_OOD hard-gate abstention rate (Seen vs Unseen OOD)
    ood_specs = [
        ("Basil seen\n(t=1)", "basil_prefill_dev_seen_72", "t_01", "#64748b"),
        ("Basil OOD\n(t=1)", "basil_prefill_dev_unseen_72", "t_01", "#0f766e"),
        ("Basil OOD\n(t=4)", "basil_prefill_dev_unseen_72", "t_04", "#0d9488"),
        ("nb43 dev\n(t=2)", "nb43_full_dev_100r", "t_02", "#64748b"),
        ("44v dev\n(L40)", "nb43_44v_dev_unseen_48r", "t_04", "#64748b"),
        ("44v N4 OOD\n(L40)", "nb43_44v_oof_N1N3_to_N4_48r", "t_04", "#db2777"),
        ("inky dev\n(t=3)", "inky_full_dev_32r", "t_03", "#d97706"),
    ]
    labels_c = [s[0] for s in ood_specs]
    vals_c = [100.0 * cohorts[s[1]]["horizons"][s[2]]["arms"]["NK_WBS_1d"]["risk_coverage"]["tau_ood_hard_gate"]["ood_abstention_rate"] for s in ood_specs]
    cols_c = [s[3] for s in ood_specs]
    xpos = np.arange(len(labels_c))
    bars = ax2.bar(xpos, vals_c, color=cols_c, width=0.62, edgecolor="#1e293b", linewidth=0.7)
    for b, v in zip(bars, vals_c):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.axhline(5.0, color="#94a3b8", ls="--", lw=1.1, label="Nominal 5% ID calibration tail")
    ax2.set_title("C. Unsupervised tau_OOD(t) Hard-Gate\nAbstention (Seen vs Unseen OOD)", fontsize=10.2, fontweight="bold")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(labels_c, fontsize=7.8)
    ax2.set_ylabel("OOD Hard-Gate Abstention Rate (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=7.6, loc="upper left")

    fig.tight_layout()
    _save_svg(fig, out_path)


def make_fig3(audit: dict[str, Any], out_path: Path) -> None:
    cohorts = audit["cohorts"]
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=120)
    fig.suptitle(
        "NK-SPIRAL-03: Pre-Terminal Wrong-Basin Separation (RESOLVE vs REINFORCE_WRONG) & EvalMath Strict Preflight",
        fontsize=12.6,
        fontweight="bold",
        y=1.01,
    )

    # Panel A: RESOLVE vs REINFORCE_WRONG pre-terminal anticipation
    ax = axes[0]
    rw_items = [
        ("nb43\nt=0", "nb43_resolve_vs_rw_100r", "t_00"),
        ("nb43\nt=2 (P0)", "nb43_resolve_vs_rw_100r", "t_02"),
        ("nb43\nt=4", "nb43_resolve_vs_rw_100r", "t_04"),
        ("44v\nL21 (P0)", "nb43_44v_resolve_vs_rw", "t_01"),
        ("44v\nL35", "nb43_44v_resolve_vs_rw", "t_03"),
        ("44v\nL40", "nb43_44v_resolve_vs_rw", "t_04"),
        ("inky\nt=3", "inky_resolve_vs_rw_32r", "t_03"),
    ]
    x = np.arange(len(rw_items))
    w = 0.20
    v_w1, v_ct, v_sh, v_or = [], [], [], []
    for _, cid, hk in rw_items:
        h = cohorts[cid]["horizons"][hk]
        v_w1.append(h["arms"]["NK_WBS_1d"]["metrics"]["auroc"])
        v_ct.append(h["arms"][h["primary_prefix_control_name"]]["metrics"]["auroc"])
        v_sh.append(h["arms"]["CTRL_shuffled_witness_32"]["summary_1d"]["auroc_p95"])
        v_or.append(cohorts[cid]["posthoc_terminal_conf_oracle"]["metrics"]["auroc"])

    ax.bar(x - 1.5 * w, v_w1, w, color="#0f766e", label="Prospective NK_WBS_1d (pre-final)")
    ax.bar(x - 0.5 * w, v_ct, w, color="#d97706", label="Prefix clock / conf control")
    ax.bar(x + 0.5 * w, v_sh, w, color="#94a3b8", label="Shuffled witness 32x p95")
    ax.bar(x + 1.5 * w, v_or, w, color="#ef4444", alpha=0.80, label="Post-hoc terminal conf oracle")
    ax.axhline(0.5, color="#cbd5e1", ls="-", lw=0.9)
    for xi, val in zip(x - 1.5 * w, v_w1):
        ax.text(xi, val + 0.014, f"{val:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0f766e")
    ax.set_title("A. Pre-Terminal RESOLVE vs REINFORCE_WRONG\n(Identical Pass-0 Wrong Verdict -> Divergent Basins)", fontsize=10.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in rw_items], fontsize=8.3)
    ax.set_ylabel("Wrong-Basin Separation AUROC")
    ax.set_ylim(0.38, 1.07)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower left", framealpha=0.93)

    # Panel B: EvalMath --strict summary (pilot effect vs mechanistic variation floor)
    ax = axes[1]
    rows = []
    for cid, c in cohorts.items():
        for eid, em in c["evalmath_preflights"].items():
            # Focus on the primary vs-control and vs-shuffled contrasts
            short = (
                eid.replace("basil_prefill_dev_unseen_72__", "Basil OOD ")
                .replace("basil_prefill_dev_seen_72__", "Basil seen ")
                .replace("basil_diff_dev_unseen_72__", "Basil diff ")
                .replace("nb43_full_dev_100r__", "nb43 full ")
                .replace("nb43_resolve_vs_rw_100r__", "nb43 RW ")
                .replace("nb43_44v_dev_unseen_48r__", "44v dev ")
                .replace("nb43_44v_oof_N1N3_to_N4_48r__", "44v N4 ")
                .replace("inky_full_dev_32r__", "inky ")
                .replace("_vs_CTRL_prefix_clock_conf", " vs clk+c")
                .replace("_vs_CTRL_prefix_clock", " vs clk")
                .replace("_vs_shuffled32", " vs shuf32")
            )
            rows.append((short, float(em["mean_pilot_effect"]), float(em["mechanistic_variation_floor"]), bool(em["statistical_gate_ready_for_review"])))
    # Show top 14 by pilot effect (keep plot crisp and legible)
    rows.sort(key=lambda r: r[1], reverse=True)
    rows = rows[:14][::-1]
    y_pos = np.arange(len(rows))
    effs = [r[1] for r in rows]
    flrs = [r[2] for r in rows]
    cols = ["#0f766e" if r[3] else "#94a3b8" for r in rows]
    ax.barh(y_pos, effs, height=0.62, color=cols, edgecolor="#1e293b", linewidth=0.6, label="Mean paired 1-Brier gain (green=READY_FOR_REVIEW)")
    ax.scatter(flrs, y_pos, color="#dc2626", marker="|", s=140, linewidths=2.2, zorder=5, label="Mechanistic variation floor (32x sham)")
    ax.axvline(0.02, color="#0284c7", ls="--", lw=1.0, label="Scientific min effect (0.02)")
    ax.axvline(0.0, color="#334155", ls="-", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax.set_xlabel("Paired Per-Root (1 - Brier) Gain vs Variation Floor")
    ax.set_title("B. EvalMath --strict (bc45006d) Top 14 Pre-Final Contrasts\n(Statistical Gate vs Shuffled-Witness Variation Floor)", fontsize=10.3, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower right", framealpha=0.93)

    fig.tight_layout()
    _save_svg(fig, out_path)


def build_verdict_and_contract(audit: dict[str, Any], study_dir: Path, audit_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    cohorts = audit["cohorts"]
    em_sum = audit["evalmath_summary"]

    def _pick(cid: str, hk: str, arm: str = "NK_WBS_1d") -> dict[str, Any]:
        h = cohorts[cid]["horizons"][hk]
        ct_name = h["primary_prefix_control_name"]
        m = h["arms"][arm]["metrics"]
        ct = h["arms"][ct_name]["metrics"]
        sh = h["arms"]["CTRL_shuffled_witness_32"]["summary_1d" if arm == "NK_WBS_1d" else "summary_prefix"]
        rc = h["arms"][arm]["risk_coverage"]
        pb_key = "w1d_vs_primary_ctrl" if arm == "NK_WBS_1d" else ("wplus_vs_primary_ctrl" if arm == "NK_WBS_prefix_plus_ctrl" else "wprefix_vs_primary_ctrl")
        pb = h["paired_bootstrap"][pb_key]
        orac = cohorts[cid]["posthoc_terminal_conf_oracle"]
        return {
            "cohort": cid,
            "horizon": hk,
            "is_strictly_pre_final": h["is_strictly_pre_final"],
            "arm": arm,
            "auroc": m["auroc"],
            "one_minus_brier": m["one_minus_brier"],
            "fcr": m["fcr"],
            "primary_ctrl_name": ct_name,
            "primary_ctrl_auroc": ct["auroc"],
            "primary_ctrl_fcr": ct["fcr"],
            "delta_auroc_vs_ctrl": pb["delta_auroc"],
            "delta_auroc_ci95": pb["delta_auroc_ci95"],
            "two_sided_sign_p": pb["two_sided_sign_p"],
            "shuffled_p95_auroc": sh["auroc_p95"],
            "beats_shuffled_p95": bool(m["auroc"] is not None and m["auroc"] > sh["auroc_p95"]),
            "posthoc_oracle_auroc": orac["metrics"]["auroc"] if orac else None,
            "posthoc_oracle_fcr": orac["metrics"]["fcr"] if orac else None,
            "cov_70_achieved": rc["margin_locked_points"]["cov_70"]["achieved_coverage"],
            "cov_70_auroc": rc["margin_locked_points"]["cov_70"]["kept_metrics"]["auroc"],
            "cov_70_fcr": rc["margin_locked_points"]["cov_70"]["kept_metrics"]["fcr"],
            "ood_hard_gate_abstention": rc["tau_ood_hard_gate"]["ood_abstention_rate"],
            "cpu_ms_per_traj": h["cpu_ms_per_traj"],
        }

    key_operating_points = {
        "basil_prefill_unseen_t1": _pick("basil_prefill_dev_unseen_72", "t_01", "NK_WBS_1d"),
        "basil_prefill_unseen_t3": _pick("basil_prefill_dev_unseen_72", "t_03", "NK_WBS_1d"),
        "basil_prefill_unseen_t4": _pick("basil_prefill_dev_unseen_72", "t_04", "NK_WBS_1d"),
        "basil_diff_unseen_s0": _pick("basil_diff_dev_unseen_72", "t_00", "NK_WBS_1d"),
        "nb43_full_pass0_exit_t2_1d": _pick("nb43_full_dev_100r", "t_02", "NK_WBS_1d"),
        "nb43_full_pass0_exit_t2_plus": _pick("nb43_full_dev_100r", "t_02", "NK_WBS_prefix_plus_ctrl"),
        "nb43_full_prefinal_t4_plus": _pick("nb43_full_dev_100r", "t_04", "NK_WBS_prefix_plus_ctrl"),
        "nb43_resolve_vs_rw_pass0_exit_t2": _pick("nb43_resolve_vs_rw_100r", "t_02", "NK_WBS_1d"),
        "nb43_44v_dev_L35": _pick("nb43_44v_dev_unseen_48r", "t_03", "NK_WBS_1d"),
        "nb43_44v_dev_L40": _pick("nb43_44v_dev_unseen_48r", "t_04", "NK_WBS_1d"),
        "nb43_44v_oof_N4_L35": _pick("nb43_44v_oof_N1N3_to_N4_48r", "t_03", "NK_WBS_1d"),
        "nb43_44v_oof_N4_L40": _pick("nb43_44v_oof_N1N3_to_N4_48r", "t_04", "NK_WBS_1d"),
        "nb43_44v_resolve_vs_rw_L40": _pick("nb43_44v_resolve_vs_rw", "t_04", "NK_WBS_1d"),
        "inky_full_t3": _pick("inky_full_dev_32r", "t_03", "NK_WBS_1d"),
    }

    # Collect EvalMath READY_FOR_REVIEW list explicitly
    em_ready_ids = []
    em_blocked_ids = []
    for cid, c in cohorts.items():
        for eid, em in c["evalmath_preflights"].items():
            if em["statistical_gate_ready_for_review"]:
                em_ready_ids.append({
                    "id": eid,
                    "mean_pilot_effect": em["mean_pilot_effect"],
                    "variation_floor": em["mechanistic_variation_floor"],
                })
            else:
                em_blocked_ids.append({
                    "id": eid,
                    "mean_pilot_effect": em["mean_pilot_effect"],
                    "variation_floor": em["mechanistic_variation_floor"],
                    "reasons": em["reasons"],
                })

    verdict = {
        "schema": "NK-SPIRAL-03-VERDICT/v1",
        "experiment_id": "NK-SPIRAL-03-PROSPECTIVE-PREFIX-NK-WBS-OBSERVER",
        "verdict_code": "PROSPECTIVE_PRE_TERMINAL_ANTICIPATION_SUPPORTED_WITH_EXPLICIT_OOD_AND_DEPTH_BOUNDARIES",
        "confirmation_authorized": False,
        "production_safety_claim": False,
        "sealed_reserve_reads": audit["sealed_reserve_firewall"]["protected_sealed_reserves_reads"],
        "cpu_only_verified": bool(audit["execution_envelope"]["cpu_only"] and not audit["execution_envelope"]["torch_imported"]),
        "causality_and_gl_self_test": audit["causality_and_gl_self_test"],
        "audit_receipt_sha256": audit_sha256,
        "evalmath_summary": {
            **em_sum,
            "statistical_gate_ready_contrasts": em_ready_ids,
            "blocked_count": len(em_blocked_ids),
        },
        "key_prospective_operating_points": key_operating_points,
        "honest_negatives_and_boundaries": [
            "Basil-1B unseen-family (L2/A2/S2) 5D NK_WBS_prefix and NK_WBS_prefix+ctrl collapse OOD (AUROC 0.095-0.646) because multi-step velocity/RMS signs invert under task-family shift; ONLY the minimal 1D GL(r)-invariant scalar NK_WBS_1d(t) transfers OOD (0.883-0.907 prefill AUROC, 2.78% FCR).",
            "Basil-1B in-family (dev_seen_72): prefix clock (0.841-0.872) matches or slightly exceeds NK_WBS_1d (0.805-0.848) in AUROC, although NK_WBS_1d cuts false convergence in half (4.17% vs 8.33-9.72%).",
            "Nanbeige 4.3-3B Stage-B 44-visit unseen regime (N1-N3 -> N4): Pass-0 layers L10/L21/L28 are strictly null (0.517-0.606, indistinguishable from prefix clock 0.524-0.610); genuine OOD anticipation emerges ONLY after the mid-Pass-1 phase transition at L35 (0.779) and L40 (0.917, FCR 3.65%).",
            "Inkling-2-Mini (32 dev roots): positive pre-final directional signal (+0.044 to +0.068 at t=2,3; RESOLVE vs RW 0.876 at t=3), but 95% root bootstrap CIs cross zero at N=32 and terminal CTRL (0.932 at t=5) overtakes NK_WBS_1d (0.835).",
            "EvalMath --strict enforces strict root-level Brier variation floors against 32 shuffled-witness shams; contrasts failing the variation floor or sample-size rule remain BLOCKED and sealed confirmation sets remain untouched (0 reads).",
        ],
        "beholder_recommendation": {
            "primary_ood_safe_signal": "NK_WBS_1d(t) = standardized GL(r)-invariant Mahalanobis basin log-ratio Lambda_t(H_t) from frozen training-root chart",
            "in_distribution_enhancement": "NK_WBS_prefix_plus_ctrl(t) ONLY when unsupervised tau_OOD(t) gate does NOT fire",
            "recommended_operating_regime": "Dual-gate abstention: (1) unsupervised Mahalanobis OOD radius tau_OOD(t) flags domain shift (82-90% abstention on unseen Basil L2/A2/S2 and nb43_44v N4), (2) cal-locked Platt margin gate at 70% target coverage cuts pre-terminal FCR to 0.0-4.2% with AUROC 0.934-0.988 on kept trajectories.",
        },
    }

    contract = {
        "schema": "BEHOLDER-PROSPECTIVE-NK-WBS-CONTRACT/v1",
        "module_path": "research/nk-spiral-03/beholder_export/prospective_nk_wbs.py",
        "class_name": "ProspectiveNKWBSObserver",
        "runtime_dependencies": ["numpy"],
        "forbidden_dependencies": ["torch", "future_visits_gt_t", "terminal_lm_head_verdict"],
        "causality_guarantee": audit["causality_and_gl_self_test"],
        "ood_safety_rule": "Drop multi-step prefix velocity features (NK_WBS_prefix) and clock fusion whenever ood_max > tau_ood_prefix[t]; fall back to minimal 1D GL(r)-invariant scalar NK_WBS_1d(t) or abstain.",
        "verified_pre_final_operating_points": key_operating_points,
        "upstream_lineage": [
            "NK-SPIRAL-01 @ 0532eada",
            "NK-SPIRAL-BEHOLDER-GPU-01 @ 7d04cd3a",
            "NK-SPIRAL-02 @ 64089081",
        ],
    }
    return verdict, contract


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-dir", type=Path, required=True)
    args = ap.parse_args()
    sd = args.study_dir.resolve()
    audit_path = sd / "receipts/nk_spiral_03_prospective_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit_sha = sha256_file(audit_path)

    make_fig1(audit, sd / "plots/fig1_prospective_prefix_curves.svg")
    make_fig2(audit, sd / "plots/fig2_coverage_abstention_risk.svg")
    make_fig3(audit, sd / "plots/fig3_wrong_basin_anticipation_and_evalmath.svg")

    verdict, contract = build_verdict_and_contract(audit, sd, audit_sha)
    v_txt = json.dumps(verdict, indent=2, sort_keys=True) + "\n"
    c_txt = json.dumps(contract, indent=2, sort_keys=True) + "\n"
    assert_no_local_paths(v_txt, "nk_spiral_03_verdict.json")
    assert_no_local_paths(c_txt, "PROSPECTIVE_CONTRACT.json")

    (sd / "receipts/nk_spiral_03_verdict.json").write_text(v_txt, encoding="utf-8", newline="\n")
    (sd / "beholder_export/PROSPECTIVE_CONTRACT.json").write_text(c_txt, encoding="utf-8", newline="\n")
    print("[PLOTS + VERDICT + CONTRACT OK]")


if __name__ == "__main__":
    main()
