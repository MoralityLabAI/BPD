"""Zero-dependency pure-Python publication-grade vector SVG generator for DQC-LOOP-02.

Generates four multi-panel SVG figures under `research/bpd_foundations/dqc_loop02/plots/`:
  1. actuator_expressivity_and_decomposition.svg  (Sections 1-3: discrete/continuous scaling + 3-term decomposition)
  2. fresh_cohort_12dev_arms.svg                  (Section 4: 12 fresh DEV roots ITT arms + clean5 corruption cap)
  3. frc_prevalence_and_cover_maintenance.svg     (Section 6: raw vs balanced acc illusion + N_cover(k) vs TinyLoRA)
  4. evaluator_aware_training_dynamics.svg        (Section 7: JVP expansion vs T + accuracy/leakage/cover comparison)
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

COLORS = {
    "hybrid": "#0072B2",
    "bpd_carry": "#56B4E9",
    "pca_carry": "#009E73",
    "coda_readout": "#D55E00",
    "coda_history": "#E69F00",
    "action_sufficient_d8": "#6A3D9A",
    "obs_regression_d8": "#A6761D",
    "random_carry": "#CC79A7",
    "full_carry_learned": "#222222",
    "shuffled_observation": "#7F7F7F",
    "fixed_best_action": "#66A61E",
    "random_action_sham": "#999999",
    "no_op_disturbed": "#B22222",
    "offline_searched": "#1B9E77",
}

LABELS = {
    "hybrid": "Hybrid PCA+BPD (d=8)",
    "coda_readout": "Coda Readout (d=8)",
    "coda_history": "Coda History (d=8, 1buf)",
    "pca_carry": "PCA Carry (d=8)",
    "bpd_carry": "BPD Carry (d=8)",
    "action_sufficient_d8": "Action-Sufficient (d=8)",
    "obs_regression_d8": "Obs Regression Ctrl (d=8)",
    "random_carry": "Random Carry (d=8)",
    "full_carry_learned": "Full-Carry Learned (768-D)",
    "shuffled_observation": "Shuffled Obs Sham",
    "fixed_best_action": "Fixed Best Action",
    "random_action_sham": "Random Action Sham",
    "no_op_disturbed": "No-Op Disturbed",
}


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #1F2937; }",
        "  .title { font-size: 16px; font-weight: 700; }",
        "  .subtitle { font-size: 11px; fill: #4B5563; }",
        "  .panel-title { font-size: 13px; font-weight: 700; fill: #111827; }",
        "  .axis-label { font-size: 11px; font-weight: 600; fill: #374151; }",
        "  .tick { font-size: 10px; fill: #4B5563; }",
        "  .legend { font-size: 10.5px; fill: #1F2937; }",
        "  .note { font-size: 9.5px; fill: #6B7280; font-style: italic; }",
        "  .grid { stroke: #E5E7EB; stroke-width: 1; }",
        "  .axis { stroke: #374151; stroke-width: 1.2; }",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
        f'<text x="{w/2:.1f}" y="26" text-anchor="middle" class="title">{_esc(title)}</text>',
        f'<text x="{w/2:.1f}" y="44" text-anchor="middle" class="subtitle">{_esc(subtitle)}</text>',
    ]


def _bounds(vals: list[float], floor_zero: bool = True) -> tuple[float, float]:
    lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
    if abs(hi - lo) < 1e-9:
        lo, hi = lo - 0.1, hi + 0.1
    span = hi - lo
    lo -= 0.08 * span
    hi += 0.10 * span
    if floor_zero:
        lo = max(0.0, lo)
    return lo, hi


def _line_panel(
    svg: list[str], px: float, py: float, pw: float, ph: float,
    title: str, x_ticks: list[str], xlabel: str, ylabel: str,
    series: list[dict[str, Any]], hlines: list[dict[str, Any]] | None = None,
    y_bounds: tuple[float, float] | None = None, floor_zero: bool = True,
) -> None:
    svg.append(f'<text x="{px+pw/2:.1f}" y="{py-10:.1f}" text-anchor="middle" class="panel-title">{_esc(title)}</text>')
    ys = [v for s in series for v in s["y"] if math.isfinite(v)]
    if hlines:
        ys.extend([h["y"] for h in hlines if math.isfinite(h["y"])])
    ylo, yhi = y_bounds if y_bounds is not None else _bounds(ys, floor_zero=floor_zero)

    def _x(i: int) -> float:
        return px + (pw / 2 if len(x_ticks) <= 1 else (i / (len(x_ticks) - 1)) * pw)

    def _y(v: float) -> float:
        return py + ph - ((v - ylo) / max(yhi - ylo, 1e-12)) * ph

    for k in range(6):
        yv = ylo + (k / 5.0) * (yhi - ylo)
        yy = _y(yv)
        svg.append(f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px+pw:.1f}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{px-6:.1f}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:.2f}</text>')
    for i, lbl in enumerate(x_ticks):
        xx = _x(i)
        svg.append(f'<line x1="{xx:.1f}" y1="{py:.1f}" x2="{xx:.1f}" y2="{py+ph:.1f}" class="grid" stroke-dasharray="2,3"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py+ph+15:.1f}" text-anchor="middle" class="tick">{_esc(lbl)}</text>')
    svg.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px:.1f}" y2="{py+ph:.1f}" class="axis"/>')
    svg.append(f'<line x1="{px:.1f}" y1="{py+ph:.1f}" x2="{px+pw:.1f}" y2="{py+ph:.1f}" class="axis"/>')
    svg.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+33:.1f}" text-anchor="middle" class="axis-label">{_esc(xlabel)}</text>')
    svg.append(f'<text x="{px-44:.1f}" y="{py+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {px-44:.1f} {py+ph/2:.1f})" class="axis-label">{_esc(ylabel)}</text>')

    for hl in (hlines or []):
        yy = _y(hl["y"])
        col = hl.get("color", "#DC2626")
        svg.append(f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px+pw:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="1.5" stroke-dasharray="5,3"/>')
        if hl.get("label"):
            svg.append(f'<text x="{px+pw-4:.1f}" y="{yy-4:.1f}" text-anchor="end" class="tick" fill="{col}">{_esc(hl["label"])}</text>')

    for s in series:
        pts = [f"{_x(i):.1f},{_y(v):.1f}" for i, v in enumerate(s["y"]) if math.isfinite(v)]
        dsh = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        if len(pts) >= 2:
            svg.append(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="2.3"{dsh} points="{" ".join(pts)}"/>')
        for i, v in enumerate(s["y"]):
            if math.isfinite(v):
                svg.append(f'<circle cx="{_x(i):.1f}" cy="{_y(v):.1f}" r="3.6" fill="{s["color"]}" stroke="#FFFFFF" stroke-width="0.9"/>')


def plot_actuator_and_decomposition(disc: dict[str, Any], cont: dict[str, Any], cal: dict[str, Any], out_svg: Path) -> None:
    d_roots = disc["roots"]
    c_roots = cont["roots"]
    rm = cal["write_rank_scaling_mean"]

    bars = [
        ("Discrete orig16", 100.0 * np.mean([r["menus"]["original16"]["query"]["gain_vs_noop"] for r in d_roots]), "#7F7F7F"),
        ("Discrete global64", 100.0 * np.mean([r["menus"]["global64"]["query"]["gain_vs_noop"] for r in d_roots]), "#999999"),
        ("Discrete local64", 100.0 * np.mean([r["menus"]["local64"]["query"]["gain_vs_noop"] for r in d_roots]), "#56B4E9"),
        ("Cont rand_local (m=32)", 100.0 * np.mean([r["arms"]["random_local"]["query_search"]["gain"] for r in c_roots]), "#CC79A7"),
        ("Cont rand_global (m=32)", 100.0 * np.mean([r["arms"]["random_global"]["query_search"]["gain"] for r in c_roots]), "#CC79A7"),
        ("Cont local (m=16)", rm["16"]["local"]["mean_query_gain_pp"], "#009E73"),
        ("Cont global (m=32)", rm["32"]["global"]["mean_query_gain_pp"], "#E69F00"),
        ("Cont local (m=32)", rm["32"]["local"]["mean_query_gain_pp"], "#0072B2"),
        ("Cont global (m=64)", rm["64"]["global"]["mean_query_gain_pp"], "#D55E00"),
        ("Cont local (m=64)", rm["64"]["local"]["mean_query_gain_pp"], "#0072B2"),
    ]

    W, H = 1180, 470
    svg = _header(
        W, H,
        "DQC-LOOP-02 Sections 1-3: Actuator Expressivity & Exact Three-Term Failure Decomposition",
        "Six saved DQC-LOOP-01 exposed DEV roots | Exact 1% FP32 dose (0.00/128 searched corruptions across all arms)",
    )

    # Panel A: Horizontal bar chart of query attainable gain vs no-op (pp)
    px, py, pw, ph = 185.0, 82.0, 405.0, 330.0
    svg.append(f'<text x="{px+pw/2:.1f}" y="{py-12:.1f}" text-anchor="middle" class="panel-title">A. Held-Out Query Attainable Gain vs No-Op (pp)</text>')
    xmax = max(21.0, max(v for _, v, _ in bars) * 1.15)
    for k in range(6):
        xv = (k / 5.0) * xmax
        xx = px + (xv / xmax) * pw
        svg.append(f'<line x1="{xx:.1f}" y1="{py:.1f}" x2="{xx:.1f}" y2="{py+ph:.1f}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py+ph+15:.1f}" text-anchor="middle" class="tick">+{xv:.0f} pp</text>')
    svg.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px:.1f}" y2="{py+ph:.1f}" class="axis"/>')
    svg.append(f'<line x1="{px:.1f}" y1="{py+ph:.1f}" x2="{px+pw:.1f}" y2="{py+ph:.1f}" class="axis"/>')
    g15 = px + (15.0 / xmax) * pw
    svg.append(f'<line x1="{g15:.1f}" y1="{py:.1f}" x2="{g15:.1f}" y2="{py+ph:.1f}" stroke="#DC2626" stroke-width="1.6" stroke-dasharray="5,3"/>')
    svg.append(f'<text x="{g15-4:.1f}" y="{py+13:.1f}" text-anchor="end" class="tick" fill="#DC2626">+15 pp Gate</text>')

    rh = ph / len(bars)
    for i, (lbl, val, col) in enumerate(bars):
        cy = py + (i + 0.5) * rh
        bw = max(2.0, (val / xmax) * pw)
        svg.append(f'<text x="{px-8:.1f}" y="{cy+3.5:.1f}" text-anchor="end" class="tick">{_esc(lbl)}</text>')
        svg.append(f'<rect x="{px:.1f}" y="{cy-9.5:.1f}" width="{bw:.1f}" height="19" rx="2" fill="{col}" fill-opacity="0.86"/>')
        svg.append(f'<text x="{px+bw+5:.1f}" y="{cy+3.5:.1f}" class="tick">+{val:.2f} pp</text>')

    # Panel B: Stacked Failure Budget 1 - P = (1 - U) + (U - U_phi) + (U_phi - P)
    bx, by, bwp, bhp = 670.0, 82.0, 465.0, 330.0
    svg.append(f'<text x="{bx+bwp/2:.1f}" y="{by-12:.1f}" text-anchor="middle" class="panel-title">B. Failure Decomposition 1-P = (1-U) + (U-U_phi) + (U_phi-P)</text>')
    # Extract exact percentages for Hybrid (d=8)
    u_o16 = 100.0 * np.mean([r["menus"]["original16"]["query"]["exact_attainable"] for r in d_roots])
    up_o16 = 100.0 * np.mean([r["menus"]["original16"]["fibers"]["hybrid"]["1"]["hindsight_fiber_ceiling"] for r in d_roots])
    p_o16 = 100.0 * np.mean([r["menus"]["original16"]["policies"]["hybrid"]["acc"] for r in d_roots])

    u_l64 = 100.0 * np.mean([r["menus"]["local64"]["query"]["exact_attainable"] for r in d_roots])
    up_l64_b1 = 100.0 * np.mean([r["menus"]["local64"]["fibers"]["hybrid"]["1"]["hindsight_fiber_ceiling"] for r in d_roots])
    up_l64_b2 = 100.0 * np.mean([r["menus"]["local64"]["fibers"]["hybrid"]["2"]["hindsight_fiber_ceiling"] for r in d_roots])
    p_l64 = 100.0 * np.mean([r["menus"]["local64"]["policies"]["hybrid"]["acc"] for r in d_roots])

    u_c32 = 100.0 * rm["32"]["local"]["mean_query_acc"]
    p_c32 = 100.0 * cal["controllers_mean"]["local32_e2e_mlp"]["hybrid"]["mean_query_acc"]
    u_c64 = 100.0 * rm["64"]["local"]["mean_query_acc"]
    p_c64 = 100.0 * cal["controllers_mean"]["local64_e2e_mlp"]["action_sufficient_d8"]["mean_query_acc"]

    stacks = [
        ("Disc orig16 (b=1)", 100.0 - u_o16, max(0.0, u_o16 - up_o16), max(0.0, up_o16 - p_o16)),
        ("Disc local64 (b=1)", 100.0 - u_l64, max(0.0, u_l64 - up_l64_b1), max(0.0, up_l64_b1 - p_l64)),
        ("Disc local64 (b=2)", 100.0 - u_l64, max(0.0, u_l64 - up_l64_b2), max(0.0, up_l64_b2 - p_l64)),
        ("Cont local32 (d=8)*", 100.0 - u_c32, 0.0, max(0.0, u_c32 - p_c32)),
        ("Cont local64 (d=8)*", 100.0 - u_c64, 0.0, max(0.0, u_c64 - p_c64)),
    ]
    for k in range(6):
        yv = k * 15.0
        yy = by + bhp - (yv / 75.0) * bhp
        svg.append(f'<line x1="{bx:.1f}" y1="{yy:.1f}" x2="{bx+bwp:.1f}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{bx-6:.1f}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:.0f}%</text>')
    svg.append(f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{bx:.1f}" y2="{by+bhp:.1f}" class="axis"/>')
    svg.append(f'<line x1="{bx:.1f}" y1="{by+bhp:.1f}" x2="{bx+bwp:.1f}" y2="{by+bhp:.1f}" class="axis"/>')

    col_w = bwp / len(stacks)
    for i, (lbl, act_imp, obs_amb, pol_reg) in enumerate(stacks):
        cx = bx + (i + 0.5) * col_w
        bw_s = col_w * 0.56
        x0 = cx - bw_s / 2
        y_cur = by + bhp
        for val, col in ((act_imp, "#374151"), (obs_amb, "#E69F00"), (pol_reg, "#0072B2")):
            sh = (val / 75.0) * bhp
            if sh > 0.3:
                svg.append(f'<rect x="{x0:.1f}" y="{y_cur-sh:.1f}" width="{bw_s:.1f}" height="{sh:.1f}" fill="{col}" fill-opacity="0.88"/>')
                y_cur -= sh
        svg.append(f'<text x="{cx:.1f}" y="{by+bhp+15:.1f}" text-anchor="middle" class="tick">{_esc(lbl)}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{y_cur-5:.1f}" text-anchor="middle" class="tick">{act_imp+obs_amb+pol_reg:.1f}%</text>')

    # Legend for Panel B
    for lx, col, txt in ((675, "#374151", "Actuation Deficit (1-U)"), (835, "#E69F00", "Obs Ambiguity (U-U_phi)"), (995, "#0072B2", "Policy Regret (U_phi-P)")):
        svg.append(f'<rect x="{lx}" y="438" width="12" height="9" fill="{col}"/>')
        svg.append(f'<text x="{lx+16}" y="446" class="legend">{_esc(txt)}</text>')
    svg.append(f'<text x="{W/2:.1f}" y="{H-6:.1f}" text-anchor="middle" class="note">*Continuous bars use searched lower bound U_search (unquantized d=8); retrospective exposed calibration only.</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg) + "\n", encoding="utf-8")


def plot_fresh_cohort(fresh: dict[str, Any], out_svg: Path) -> None:
    ds = fresh["dev_summary_itt"]
    arms = ds["summary_by_arm"]
    prim = ds["primary_contrast"]
    lock_act = fresh["fit_lock"]["locked_actuator"]
    srch = ds["actuator_searched_summary"][lock_act]

    order = [
        "hybrid", "coda_readout", "coda_history", "pca_carry", "bpd_carry",
        "action_sufficient_d8", "obs_regression_d8", "random_carry",
        "full_carry_learned", "shuffled_observation", "fixed_best_action",
        "random_action_sham", "no_op_disturbed",
    ]
    W, H = 1160, 540
    sub = (
        f"Locked Actuator: {lock_act}64 (searched DEV gain +{srch['mean_query_mandatory_gain_pp']:.2f} pp) | "
        f"Primary: Hybrid vs {prim['locked_strongest_coda']} = {prim['mean_effect_pp']:+.2f} pp "
        f"(95% CI [{prim['root_bootstrap_95ci_pp'][0]:+.2f}, {prim['root_bootstrap_95ci_pp'][1]:+.2f}] pp, Holm p={prim['holm_adjusted_p']:.4f})"
    )
    svg = _header(W, H, "DQC-LOOP-02 Section 4: Fresh Prospective Developmental Cohort (12 Independent DEV Roots, ITT)", sub)

    px, py, pw, ph = 210.0, 82.0, 445.0, 395.0
    svg.append(f'<text x="{px+pw/2:.1f}" y="{py-12:.1f}" text-anchor="middle" class="panel-title">A. Held-Out Exact Verifier Accuracy (%) vs Searched Bound</text>')
    accs = [100.0 * arms[a]["mean_query_acc"] for a in order]
    stds = [100.0 * arms[a]["std_query_acc"] / math.sqrt(ds["n_dev_roots"]) for a in order]
    srch_acc = 100.0 * srch["mean_query_mandatory_acc"]
    xlo = max(0.0, min(accs) - 8.0)
    xhi = min(100.0, max(max(accs) + 6.0, srch_acc + 5.0))

    def _xa(v: float) -> float:
        return px + ((v - xlo) / max(xhi - xlo, 1e-6)) * pw

    for k in range(6):
        xv = xlo + (k / 5.0) * (xhi - xlo)
        xx = _xa(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{py:.1f}" x2="{xx:.1f}" y2="{py+ph:.1f}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py+ph+15:.1f}" text-anchor="middle" class="tick">{xv:.0f}%</text>')
    svg.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px:.1f}" y2="{py+ph:.1f}" class="axis"/>')
    svg.append(f'<line x1="{px:.1f}" y1="{py+ph:.1f}" x2="{px+pw:.1f}" y2="{py+ph:.1f}" class="axis"/>')

    noop_x = _xa(100.0 * arms["no_op_disturbed"]["mean_query_acc"])
    svg.append(f'<line x1="{noop_x:.1f}" y1="{py:.1f}" x2="{noop_x:.1f}" y2="{py+ph:.1f}" stroke="#B22222" stroke-width="1.3" stroke-dasharray="4,3"/>')
    sx = _xa(srch_acc)
    svg.append(f'<line x1="{sx:.1f}" y1="{py:.1f}" x2="{sx:.1f}" y2="{py+ph:.1f}" stroke="#1B9E77" stroke-width="1.8" stroke-dasharray="6,3"/>')
    svg.append(f'<text x="{sx-4:.1f}" y="{py+13:.1f}" text-anchor="end" class="tick" fill="#1B9E77">Offline Searched LB: {srch_acc:.1f}%</text>')

    rh = ph / len(order)
    for i, a in enumerate(order):
        cy = py + (i + 0.5) * rh
        val, se = accs[i], stds[i]
        bw = max(2.0, _xa(val) - px)
        col = COLORS.get(a, "#4B5563")
        svg.append(f'<text x="{px-8:.1f}" y="{cy+3.5:.1f}" text-anchor="end" class="tick">{_esc(LABELS[a])}</text>')
        svg.append(f'<rect x="{px:.1f}" y="{cy-9:.1f}" width="{bw:.1f}" height="18" rx="2" fill="{col}" fill-opacity="0.85"/>')
        svg.append(f'<line x1="{_xa(max(xlo, val-se)):.1f}" y1="{cy:.1f}" x2="{_xa(min(xhi, val+se)):.1f}" y2="{cy:.1f}" stroke="#111827" stroke-width="1.3"/>')
        svg.append(f'<text x="{_xa(val)+5:.1f}" y="{cy+3.5:.1f}" class="tick">{val:.2f}%</text>')

    # Panel B: Clean 5-blank Gross Corruption (pp)
    bx, by, bwp, bhp = 735.0, 82.0, 385.0, 395.0
    svg.append(f'<text x="{bx+bwp/2:.1f}" y="{by-12:.1f}" text-anchor="middle" class="panel-title">B. Clean 5-Blank Gross Corruption (pp) vs 5 pp Cap</text>')
    corrs = [arms[a]["mean_clean5_gross_corr_pp"] for a in order]
    cmax = max(6.0, max(corrs) * 1.25)

    def _xb(v: float) -> float:
        return bx + (v / cmax) * bwp

    for k in range(6):
        xv = (k / 5.0) * cmax
        xx = _xb(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{by:.1f}" x2="{xx:.1f}" y2="{by+bhp:.1f}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{by+bhp+15:.1f}" text-anchor="middle" class="tick">{xv:.1f} pp</text>')
    svg.append(f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{bx:.1f}" y2="{by+bhp:.1f}" class="axis"/>')
    svg.append(f'<line x1="{bx:.1f}" y1="{by+bhp:.1f}" x2="{bx+bwp:.1f}" y2="{by+bhp:.1f}" class="axis"/>')
    cap_x = _xb(5.0)
    svg.append(f'<line x1="{cap_x:.1f}" y1="{by:.1f}" x2="{cap_x:.1f}" y2="{by+bhp:.1f}" stroke="#DC2626" stroke-width="1.8" stroke-dasharray="5,3"/>')
    svg.append(f'<text x="{cap_x-4:.1f}" y="{by+13:.1f}" text-anchor="end" class="tick" fill="#DC2626">5.0 pp Cap</text>')

    for i, a in enumerate(order):
        cy = by + (i + 0.5) * rh
        val = corrs[i]
        col = COLORS.get(a, "#4B5563")
        svg.append(f'<rect x="{bx:.1f}" y="{cy-9:.1f}" width="{max(1.0, _xb(val)-bx):.1f}" height="18" rx="2" fill="{col}" fill-opacity="0.78"/>')
        svg.append(f'<text x="{_xb(val)+5:.1f}" y="{cy+3.5:.1f}" class="tick">{val:.2f} pp</text>')

    svg.append(f'<text x="{W/2:.1f}" y="{H-12:.1f}" text-anchor="middle" class="note">Fresh namespace DQC-LOOP-02-fresh (12 FIT + 12 DEV roots; confirmation_authorized=false, heldout_sealed=false). Offline searched LB is non-deployable.</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg) + "\n", encoding="utf-8")


def plot_frc_prevalence_and_cover(frc: dict[str, Any], out_svg: Path) -> None:
    by_k = frc["summary_by_k"]
    lora = frc["localized_tinylora_k1_summary"]
    ks = [str(r["k"]) for r in by_k]

    W, H = 1180, 445
    svg = _header(
        W, H,
        "DQC-LOOP-02 Section 6: Prevalence-Aware FRC Audit & Safe-Action-Cover Stability",
        "Six saved DQC-LOOP-01 DEV roots (retrospective exposed only) | Exposing the raw-accuracy prevalence illusion & TinyLoRA cover invariance",
    )

    s_prev = [
        {"name": "Failure Prevalence", "color": "#7F7F7F", "dash": "2,3", "y": [r["mean_failure_prevalence"] for r in by_k]},
        {"name": "Full Refit (n=64) Raw Acc", "color": "#D55E00", "y": [r["full_refit_n64_mean"]["hybrid"]["accuracy"] for r in by_k]},
        {"name": "Stale k=0 Raw Acc", "color": "#E69F00", "dash": "5,3", "y": [r["stale_k0_mean"]["hybrid"]["accuracy"] for r in by_k]},
        {"name": "Full Refit (n=64) Bal Acc", "color": "#0072B2", "y": [r["full_refit_n64_mean"]["hybrid"]["balanced_accuracy"] for r in by_k]},
        {"name": "Stale k=0 Bal Acc", "color": "#009E73", "dash": "5,3", "y": [r["stale_k0_mean"]["hybrid"]["balanced_accuracy"] for r in by_k]},
    ]
    _line_panel(
        svg, 70, 86, 480, 260,
        "A. Raw Accuracy Illusion vs Balanced Accuracy (Hybrid d=8)",
        ks, "Ordinary Supervised Update Round k", "Rate / Accuracy",
        s_prev, hlines=[{"y": 0.50, "color": "#111827", "label": "Chance Bal Acc (0.50)"}],
        y_bounds=(0.40, 0.92), floor_zero=False,
    )

    # Panel B: Safe-Action-Cover N_cover & local64 Attainable U across k in {0, 1, 2, 4} vs TinyLoRA k=1!
    cov_ks = [r for r in by_k if "action_cover_mean" in r]
    x_lbls = [f"Ord k={r['k']}" for r in cov_ks] + ["TinyLoRA k=1"]
    ncovs = [r["action_cover_mean"]["local64"]["mean_n_cover_exact"] for r in cov_ks] + [lora["action_cover_mean"]["local64"]["mean_n_cover_exact"]]
    u_vals = [10.0 * r["action_cover_mean"]["local64"]["mean_U"] for r in cov_ks] + [10.0 * lora["action_cover_mean"]["local64"]["mean_U"]]
    s_cov = [
        {"name": "local64 Exact N_cover", "color": "#0072B2", "y": ncovs},
        {"name": "10 x local64 Attainable U", "color": "#009E73", "dash": "5,3", "y": u_vals},
    ]
    _line_panel(
        svg, 650, 86, 480, 260,
        "B. Safe-Action-Cover N_cover & Attainable U: Ordinary vs TinyLoRA",
        x_lbls, "Weight Update Regime", "N_cover / 10 x U",
        s_cov, y_bounds=(0.0, 10.5), floor_zero=True,
    )

    # Legend
    items = [
        ("Failure Prev", "#7F7F7F", "2,3"), ("Full-64 Raw Acc", "#D55E00", ""),
        ("Full-64 Bal Acc", "#0072B2", ""), ("Stale Bal Acc", "#009E73", "5,3"),
        ("Exact N_cover (Panel B)", "#0072B2", ""), ("10x Attainable U (Panel B)", "#009E73", "5,3"),
    ]
    lx = 65.0
    for txt, col, dsh in items:
        ds = f' stroke-dasharray="{dsh}"' if dsh else ""
        svg.append(f'<line x1="{lx:.1f}" y1="406" x2="{lx+18:.1f}" y2="406" stroke="{col}" stroke-width="2.3"{ds}/>')
        svg.append(f'<text x="{lx+22:.1f}" y="410" class="legend">{_esc(txt)}</text>')
        lx += 180.0
    svg.append(f'<text x="{W/2:.1f}" y="{H-10:.1f}" text-anchor="middle" class="note">Ordinary k=1 collapses clean5 (88.4->61.6%) and local64 U (55.0->24.9%); localized TinyLoRA k=1 retains clean5 (84.5%) and exact N_cover=8.83.</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg) + "\n", encoding="utf-8")


def plot_evaluator_aware_training(tr: dict[str, Any], out_svg: Path) -> None:
    sv = tr["summary_by_variant"]
    Ts = ["1", "2", "4", "8", "16", "32"]
    v_meta = [
        ("ordinary_supervision", "Ordinary CE", "#7F7F7F", ""),
        ("isotropic_jacobian_reg", "Isotropic Jacobian Reg", "#D55E00", "5,3"),
        ("hidden_fiber_coda_null_reg", "Hidden-Fiber Coda-Null Reg", "#0072B2", ""),
    ]

    W, H = 1180, 445
    svg = _header(
        W, H,
        "DQC-LOOP-02 Section 7: Evaluator-Aware Recurrent Training (Exploratory Fresh Roots)",
        "Comparing ordinary supervision, isotropic Jacobian regularization, and Coda-null hidden-fiber regularization across T=1..32",
    )

    s_jvp = [
        {"name": lbl, "color": col, "dash": dsh, "y": [sv[v]["mean_jvp_sigma_max_by_T"][t] for t in Ts]}
        for v, lbl, col, dsh in v_meta
    ]
    _line_panel(
        svg, 70, 86, 470, 260,
        "A. Finite-Time JVP Expansion sigma_max(K_T) vs Depth T",
        Ts, "Recurrence Depth T (passes)", "Sampled JVP sigma_max(K_T)",
        s_jvp, floor_zero=True,
    )

    # Panel B: Grouped bar chart of Clean5@T8 (%), Shift8@T8 (%), 100*NullLeak@t8 (%), local64 N_cover
    bx, by, bwp, bhp = 635.0, 86.0, 500.0, 260.0
    svg.append(f'<text x="{bx+bwp/2:.1f}" y="{by-10:.1f}" text-anchor="middle" class="panel-title">B. Reasoning Fidelity, Hidden-Fiber Leakage &amp; Action Cover</text>')
    groups = [
        ("Clean5 @T8 (%)", [100.0 * sv[v]["mean_clean5_T8"] for v, _, _, _ in v_meta]),
        ("Shift8 @T8 (%)", [100.0 * sv[v]["mean_shift8_T8"] for v, _, _, _ in v_meta]),
        ("10x Leak@t8 (%)", [1000.0 * sv[v]["mean_null_leakage_t8"] for v, _, _, _ in v_meta]),
        ("10x local64 N_cov", [10.0 * sv[v]["mean_local64_n_cover"] for v, _, _, _ in v_meta]),
    ]
    ymax = max(100.0, max(v for _, vs in groups for v in vs) * 1.15)
    for k in range(6):
        yv = (k / 5.0) * ymax
        yy = by + bhp - (yv / ymax) * bhp
        svg.append(f'<line x1="{bx:.1f}" y1="{yy:.1f}" x2="{bx+bwp:.1f}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{bx-6:.1f}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:.0f}</text>')
    svg.append(f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{bx:.1f}" y2="{by+bhp:.1f}" class="axis"/>')
    svg.append(f'<line x1="{bx:.1f}" y1="{by+bhp:.1f}" x2="{bx+bwp:.1f}" y2="{by+bhp:.1f}" class="axis"/>')

    gw = bwp / len(groups)
    for gi, (glbl, vals) in enumerate(groups):
        gx = bx + (gi + 0.5) * gw
        svg.append(f'<text x="{gx:.1f}" y="{by+bhp+16:.1f}" text-anchor="middle" class="tick">{_esc(glbl)}</text>')
        bw_i = gw * 0.22
        for vi, ((_, _, col, _), val) in enumerate(zip(v_meta, vals)):
            x0 = gx + (vi - 1.5) * bw_i + 2.0
            bh_i = (val / ymax) * bhp
            svg.append(f'<rect x="{x0:.1f}" y="{by+bhp-bh_i:.1f}" width="{bw_i-3:.1f}" height="{bh_i:.1f}" rx="1.5" fill="{col}" fill-opacity="0.86"/>')
            svg.append(f'<text x="{x0+(bw_i-3)/2:.1f}" y="{by+bhp-bh_i-3:.1f}" text-anchor="middle" class="tick">{val:.1f}</text>')

    # Legend
    lx = 230.0
    for _, lbl, col, dsh in v_meta:
        ds = f' stroke-dasharray="{dsh}"' if dsh else ""
        svg.append(f'<line x1="{lx:.1f}" y1="406" x2="{lx+20:.1f}" y2="406" stroke="{col}" stroke-width="2.5"{ds}/>')
        svg.append(f'<text x="{lx+25:.1f}" y="410" class="legend">{_esc(lbl)}</text>')
        lx += 245.0
    svg.append(f'<text x="{W/2:.1f}" y="{H-10:.1f}" text-anchor="middle" class="note">Exploratory training lane (DQC-LOOP-02-eval-train); sampled JVP spectra are not full operator norms.</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--plots-dir", type=Path, required=True)
    args = p.parse_args()
    args.plots_dir.mkdir(parents=True, exist_ok=True)

    generated = []
    p_disc = args.results_dir / "dqc02_discrete_exposed.json"
    p_cont = args.results_dir / "dqc02_continuous_exposed.json"
    p_cal = args.results_dir / "section23_exposed_calibration.json"
    if p_disc.is_file() and p_cont.is_file() and p_cal.is_file():
        out1 = args.plots_dir / "actuator_expressivity_and_decomposition.svg"
        plot_actuator_and_decomposition(
            json.loads(p_disc.read_text(encoding="utf-8")),
            json.loads(p_cont.read_text(encoding="utf-8")),
            json.loads(p_cal.read_text(encoding="utf-8")),
            out1,
        )
        generated.append(str(out1))

    p_fresh = args.results_dir / "dqc02_fresh_cohort_receipt.json"
    if p_fresh.is_file():
        out2 = args.plots_dir / "fresh_cohort_12dev_arms.svg"
        plot_fresh_cohort(json.loads(p_fresh.read_text(encoding="utf-8")), out2)
        generated.append(str(out2))

    p_frc = args.results_dir / "section6_frc_prevalence_and_cover.json"
    if p_frc.is_file():
        out3 = args.plots_dir / "frc_prevalence_and_cover_maintenance.svg"
        plot_frc_prevalence_and_cover(json.loads(p_frc.read_text(encoding="utf-8")), out3)
        generated.append(str(out3))

    p_tr = args.results_dir / "section7_evaluator_aware_training.json"
    if p_tr.is_file():
        out4 = args.plots_dir / "evaluator_aware_training_dynamics.svg"
        plot_evaluator_aware_training(json.loads(p_tr.read_text(encoding="utf-8")), out4)
        generated.append(str(out4))

    print(json.dumps({"status": "PASS", "generated_svgs": generated}, indent=2))


if __name__ == "__main__":
    main()
