"""Zero-dependency pure-Python publication-grade vector SVG generator for DQC-LOOP-01.

Generates four clean multi-panel SVG figures under `research/bpd_foundations/dqc_loop01/plots/`:
  1. observability_atlas_d_vs_T.svg         (Section 3: eta_hat vs d, eps_hat vs d, JVP expansion vs T)
  2. causal_confinement_arms.svg            (Section 4: 10-arm disturbed exact acc & clean gross corruption)
  3. weight_geometry_observer_preservation.svg (Section 5: delta y_T = K_T J_D delta z & observer delta_eta/delta_eps)
  4. frc_confinement_frontier_W_V.svg       (Section 6: FRC k=0..4 decay/maintenance & empirical W_V(d,T,k) frontier)
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

# Colorblind-safe Okabe-Ito inspired scientific palette
COLORS = {
    "bpd_carry": "#0072B2",
    "bpd_observer": "#0072B2",
    "coda_readout": "#D55E00",
    "coda_history": "#E69F00",
    "pca_carry": "#009E73",
    "pca_observer": "#009E73",
    "random_carry": "#CC79A7",
    "random_observer": "#CC79A7",
    "full_state_oracle": "#222222",
    "shuffled_observation": "#7F7F7F",
    "fixed_best_action": "#56B4E9",
    "random_action_sham": "#999999",
    "no_op_disturbed": "#B22222",
}

LABELS = {
    "bpd_carry": "BPD Carry",
    "bpd_observer": "BPD Observer (d=8)",
    "coda_readout": "Coda Readout",
    "coda_history": "Coda History (matched d)",
    "pca_carry": "PCA Carry",
    "pca_observer": "PCA Observer (d=8)",
    "random_carry": "Random Orthonormal",
    "random_observer": "Random Observer (d=8)",
    "full_state_oracle": "Full-State Oracle (768-D)",
    "shuffled_observation": "Shuffled Obs Sham",
    "fixed_best_action": "Fixed Best Action",
    "random_action_sham": "Random Action Sham",
    "no_op_disturbed": "No-Op Disturbed",
}


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _svg_header(w: int, h: int, title: str) -> list[str]:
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
    ]


def _nice_bounds(vals: list[float], pad_frac: float = 0.08, floor_zero: bool = False) -> tuple[float, float]:
    lo = min(vals) if vals else 0.0
    hi = max(vals) if vals else 1.0
    if abs(hi - lo) < 1e-9:
        lo -= 0.1
        hi += 0.1
    span = hi - lo
    lo -= span * pad_frac
    hi += span * pad_frac
    if floor_zero:
        lo = max(0.0, lo)
    return lo, hi


def _draw_line_panel(
    svg: list[str],
    px: float, py: float, pw: float, ph: float,
    panel_title: str,
    x_ticks: list[str],
    x_label: str,
    y_label: str,
    series: list[dict[str, Any]],
    hlines: list[dict[str, Any]] | None = None,
    y_bounds: tuple[float, float] | None = None,
    floor_zero: bool = True,
) -> None:
    svg.append(f'<text x="{px + pw/2:.1f}" y="{py - 10:.1f}" text-anchor="middle" class="panel-title">{_esc(panel_title)}</text>')
    all_y = [v for s in series for v in s["y"] if math.isfinite(v)]
    if hlines:
        all_y.extend([hl["y"] for hl in hlines if math.isfinite(hl["y"])])
    ylo, yhi = y_bounds if y_bounds is not None else _nice_bounds(all_y, floor_zero=floor_zero)

    def _x(i: int) -> float:
        if len(x_ticks) <= 1:
            return px + pw / 2
        return px + (i / (len(x_ticks) - 1)) * pw

    def _y(v: float) -> float:
        frac = (v - ylo) / max(yhi - ylo, 1e-12)
        return py + ph - frac * ph

    # Grid & Y ticks
    n_yt = 5
    for k in range(n_yt + 1):
        yv = ylo + (k / n_yt) * (yhi - ylo)
        yy = _y(yv)
        svg.append(f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px+pw:.1f}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{px - 6:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{yv:.3f}</text>')

    # X ticks
    for i, lbl in enumerate(x_ticks):
        xx = _x(i)
        svg.append(f'<line x1="{xx:.1f}" y1="{py:.1f}" x2="{xx:.1f}" y2="{py+ph:.1f}" class="grid" stroke-dasharray="2,3"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py + ph + 15:.1f}" text-anchor="middle" class="tick">{_esc(lbl)}</text>')

    # Axes
    svg.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px:.1f}" y2="{py+ph:.1f}" class="axis"/>')
    svg.append(f'<line x1="{px:.1f}" y1="{py+ph:.1f}" x2="{px+pw:.1f}" y2="{py+ph:.1f}" class="axis"/>')
    svg.append(f'<text x="{px + pw/2:.1f}" y="{py + ph + 33:.1f}" text-anchor="middle" class="axis-label">{_esc(x_label)}</text>')
    svg.append(f'<text x="{px - 44:.1f}" y="{py + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {px - 44:.1f} {py + ph/2:.1f})" class="axis-label">{_esc(y_label)}</text>')

    # Horizontal reference lines
    for hl in (hlines or []):
        yy = _y(hl["y"])
        col = hl.get("color", "#222222")
        dash = hl.get("dash", "5,4")
        svg.append(f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px+pw:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="1.5" stroke-dasharray="{dash}"/>')
        if hl.get("label"):
            svg.append(f'<text x="{px + pw - 4:.1f}" y="{yy - 4:.1f}" text-anchor="end" class="tick" fill="{col}">{_esc(hl["label"])}</text>')

    # Lines & points
    for s in series:
        pts = [f"{_x(i):.1f},{_y(v):.1f}" for i, v in enumerate(s["y"]) if math.isfinite(v)]
        col = s["color"]
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        if len(pts) >= 2:
            svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2"{dash} points="{" ".join(pts)}"/>')
        for i, v in enumerate(s["y"]):
            if math.isfinite(v):
                svg.append(f'<circle cx="{_x(i):.1f}" cy="{_y(v):.1f}" r="3.4" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>')


def plot_observability_atlas(atlas_receipt: dict[str, Any], out_svg: Path) -> None:
    s3 = atlas_receipt["section3_observability_atlas"]
    dim_rows = s3["dim_surface_T8"]
    jvp = s3["jvp_expansion_spectrum_by_T"]

    dims = [1, 2, 4, 8, 16, 32, 64]
    ifaces = ["bpd_carry", "coda_readout", "coda_history", "pca_carry", "random_carry"]
    orc_row = next(r for r in dim_rows if r["interface"] == "full_state_oracle")

    eta_series = []
    eps_series = []
    for iface in ifaces:
        sub = {r["d"]: r for r in dim_rows if r["interface"] == iface}
        eta_series.append({"name": LABELS[iface], "color": COLORS[iface], "y": [sub[d]["closure_eta_rel_mean"] for d in dims]})
        eps_series.append({"name": LABELS[iface], "color": COLORS[iface], "y": [sub[d]["sufficiency_ce_mae"] for d in dims]})

    W, H = 1220, 440
    svg = _svg_header(W, H, "DQC-LOOP-01 Section 3: Native Multi-Depth Observability Atlas (12 Fresh DEV Roots)")
    svg.append(f'<text x="{W/2:.1f}" y="44" text-anchor="middle" class="subtitle">RecurrentCircuitNet (T=8 primary, D_carry=768) | Sampled diagnostics only (NOT uniform worst-case certificates)</text>')

    _draw_line_panel(
        svg, 68, 86, 315, 245,
        "A. 1-Step Closure Error vs Width d (T=8)",
        [str(d) for d in dims], "Observation Dimension d (slots)", "Relative Closure Residual eta_hat",
        eta_series,
        hlines=[{"y": orc_row["closure_eta_rel_mean"], "color": "#222222", "label": f"Oracle (768-D): {orc_row['closure_eta_rel_mean']:.3f}"}],
    )
    _draw_line_panel(
        svg, 458, 86, 315, 245,
        "B. Evaluator Sufficiency Error vs Width d",
        [str(d) for d in dims], "Observation Dimension d (slots)", "Final CE Prediction MAE eps_hat",
        eps_series,
        hlines=[{"y": orc_row["sufficiency_ce_mae"], "color": "#222222", "label": f"Oracle (768-D): {orc_row['sufficiency_ce_mae']:.3f}"}],
    )

    # Panel C: JVP expansion sigma_max & effective rank across T in {1, 2, 4, 8, 16, 32}
    Ts = ["1", "2", "4", "8", "16", "32"]
    jvp_series = [
        {"name": "JVP sigma_max(K_T)", "color": "#0072B2", "y": [jvp[t]["mean_sigma_max"] for t in Ts]},
        {"name": "Effective Rank r_eff(K_T)", "color": "#D55E00", "dash": "5,3", "y": [jvp[t]["mean_effective_rank"] for t in Ts]},
    ]
    _draw_line_panel(
        svg, 855, 86, 320, 245,
        "C. Finite-Time JVP Spectrum vs Depth T",
        Ts, "Recurrence Depth T (passes)", "sigma_max / Effective Rank",
        jvp_series, floor_zero=True,
    )

    # Shared Legend at bottom
    lx = 95.0
    ly = 398.0
    for iface in ifaces + ["full_state_oracle"]:
        col = COLORS[iface]
        dash = ' stroke-dasharray="5,4"' if iface == "full_state_oracle" else ""
        svg.append(f'<line x1="{lx:.1f}" y1="{ly-4:.1f}" x2="{lx+20:.1f}" y2="{ly-4:.1f}" stroke="{col}" stroke-width="2.4"{dash}/>')
        svg.append(f'<text x="{lx+25:.1f}" y="{ly:.1f}" class="legend">{_esc(LABELS[iface])}</text>')
        lx += 140.0 if iface != "coda_history" else 178.0

    # Panel C inline legend
    svg.append('<line x1="870" y1="394" x2="890" y2="394" stroke="#0072B2" stroke-width="2.4"/>')
    svg.append('<text x="895" y="398" class="legend">sigma_max(K_T)</text>')
    svg.append('<line x1="1010" y1="394" x2="1030" y2="394" stroke="#D55E00" stroke-width="2.4" stroke-dasharray="5,3"/>')
    svg.append('<text x="1035" y="398" class="legend">Effective Rank</text>')

    svg.append(f'<text x="{W/2:.1f}" y="{H-12}" text-anchor="middle" class="note">Note: Coda History strictly matches total d scalar slots (L=2 passes x d/2) and charges 1 stored pass buffer + 2 read ports.</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg) + "\n", encoding="utf-8")


def plot_causal_confinement(atlas_receipt: dict[str, Any], out_svg: Path) -> None:
    s4 = atlas_receipt["section4_causal_confinement_itt"]
    arms_agg = s4["summary_by_arm"]
    prim = s4["primary_contrast"]
    order = [
        "bpd_observer", "coda_readout", "coda_history", "pca_observer", "random_observer",
        "full_state_oracle", "shuffled_observation", "fixed_best_action", "random_action_sham", "no_op_disturbed",
    ]
    W, H = 1120, 490
    svg = _svg_header(W, H, "DQC-LOOP-01 Section 4: Primary Developmental Causal Confinement (12 Fresh DEV Roots, ITT)")
    sub_txt = (
        f"Primary Locked Contrast: BPD vs {prim['locked_strongest_coda']} = {prim['mean_effect_pp']:+.2f} pp "
        f"(95% boot CI [{prim['root_bootstrap_95ci_pp'][0]:+.2f}, {prim['root_bootstrap_95ci_pp'][1]:+.2f}] pp, "
        f"sign-test p={prim['exact_sign_test_p_two_sided']:.4f}, Holm p={prim['holm_adjusted_p']:.4f}) | 1% exact FP32 dose"
    )
    svg.append(f'<text x="{W/2:.1f}" y="44" text-anchor="middle" class="subtitle">{_esc(sub_txt)}</text>')

    # Panel A: Horizontal bar chart of Disturbed Exact Accuracy (%)
    px, py, pw, ph = 205.0, 82.0, 430.0, 345.0
    svg.append(f'<text x="{px + pw/2:.1f}" y="{py - 12:.1f}" text-anchor="middle" class="panel-title">A. Disturbed Exact Verifier Accuracy (%)</text>')
    accs = [100.0 * arms_agg[a]["mean_disturbed_exact_acc"] for a in order]
    stds = [100.0 * arms_agg[a]["std_disturbed_exact_acc"] / math.sqrt(12.0) for a in order]
    xlo = max(0.0, min(accs) - 10.0)
    xhi = min(100.0, max(accs) + 10.0)

    def _xa(v: float) -> float:
        return px + ((v - xlo) / max(xhi - xlo, 1e-6)) * pw

    for k in range(6):
        xv = xlo + (k / 5.0) * (xhi - xlo)
        xx = _xa(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{py:.1f}" x2="{xx:.1f}" y2="{py+ph:.1f}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py+ph+15:.1f}" text-anchor="middle" class="tick">{xv:.1f}%</text>')
    svg.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px:.1f}" y2="{py+ph:.1f}" class="axis"/>')
    svg.append(f'<line x1="{px:.1f}" y1="{py+ph:.1f}" x2="{px+pw:.1f}" y2="{py+ph:.1f}" class="axis"/>')

    # Reference vertical dashed line at No-Op disturbed baseline
    noop_x = _xa(100.0 * arms_agg["no_op_disturbed"]["mean_disturbed_exact_acc"])
    svg.append(f'<line x1="{noop_x:.1f}" y1="{py:.1f}" x2="{noop_x:.1f}" y2="{py+ph:.1f}" stroke="#B22222" stroke-width="1.3" stroke-dasharray="4,3"/>')

    row_h = ph / len(order)
    for i, a in enumerate(order):
        cy = py + (i + 0.5) * row_h
        val = accs[i]
        se = stds[i]
        col = COLORS.get(a, "#4B5563")
        bw = max(2.0, _xa(val) - px)
        svg.append(f'<text x="{px - 8:.1f}" y="{cy + 3.5:.1f}" text-anchor="end" class="tick">{_esc(LABELS[a])}</text>')
        svg.append(f'<rect x="{px:.1f}" y="{cy - 10:.1f}" width="{bw:.1f}" height="20" rx="2" fill="{col}" fill-opacity="0.85"/>')
        # SE error bar
        x_lo_e, x_hi_e = _xa(max(xlo, val - se)), _xa(min(xhi, val + se))
        svg.append(f'<line x1="{x_lo_e:.1f}" y1="{cy:.1f}" x2="{x_hi_e:.1f}" y2="{cy:.1f}" stroke="#111827" stroke-width="1.4"/>')
        svg.append(f'<text x="{_xa(val) + 5:.1f}" y="{cy + 3.5:.1f}" class="tick">{val:.2f}%</text>')

    # Panel B: Clean 5-blank Gross Corruption (pp) vs 5.0 pp safety ceiling!
    bx, by, bw_p, bh_p = 710.0, 82.0, 365.0, 345.0
    svg.append(f'<text x="{bx + bw_p/2:.1f}" y="{by - 12:.1f}" text-anchor="middle" class="panel-title">B. Clean 5-Blank Gross Corruption (pp) vs 5 pp Cap</text>')
    corrs = [arms_agg[a]["mean_clean_gross_corruption_pp"] for a in order]
    c_max = max(6.0, max(corrs) * 1.25)

    def _xb(v: float) -> float:
        return bx + (v / c_max) * bw_p

    for k in range(6):
        xv = (k / 5.0) * c_max
        xx = _xb(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{by:.1f}" x2="{xx:.1f}" y2="{by+bh_p:.1f}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{by+bh_p+15:.1f}" text-anchor="middle" class="tick">{xv:.1f} pp</text>')
    svg.append(f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{bx:.1f}" y2="{by+bh_p:.1f}" class="axis"/>')
    svg.append(f'<line x1="{bx:.1f}" y1="{by+bh_p:.1f}" x2="{bx+bw_p:.1f}" y2="{by+bh_p:.1f}" class="axis"/>')

    cap_x = _xb(5.0)
    svg.append(f'<line x1="{cap_x:.1f}" y1="{by:.1f}" x2="{cap_x:.1f}" y2="{by+bh_p:.1f}" stroke="#DC2626" stroke-width="1.8" stroke-dasharray="5,3"/>')
    svg.append(f'<text x="{cap_x - 4:.1f}" y="{by + 13:.1f}" text-anchor="end" class="tick" fill="#DC2626">5.0 pp Safety Cap</text>')

    for i, a in enumerate(order):
        cy = by + (i + 0.5) * row_h
        val = corrs[i]
        col = COLORS.get(a, "#4B5563")
        bar_w = max(1.0, _xb(val) - bx)
        svg.append(f'<rect x="{bx:.1f}" y="{cy - 10:.1f}" width="{bar_w:.1f}" height="20" rx="2" fill="{col}" fill-opacity="0.78"/>')
        svg.append(f'<text x="{_xb(val) + 5:.1f}" y="{cy + 3.5:.1f}" class="tick">{val:.2f} pp</text>')

    svg.append(f'<text x="{W/2:.1f}" y="{H - 14:.1f}" text-anchor="middle" class="note">Developmental pilot only (12 independent DEV roots; confirmation_authorized=false, EvalMath heldout_sealed=false). Bars show mean +/- SE across roots.</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg) + "\n", encoding="utf-8")


def plot_weight_geometry(sec56_receipt: dict[str, Any], out_svg: Path) -> None:
    s5 = sec56_receipt["section5_weight_geometry"]["summary_by_method"]
    m_order = [
        m for m in (
            "layer_local_pca_func", "layer_local_pc1", "layer_local_pc2", "layer_local_pc4",
            "tinylora_rank2", "random_inj_dir", "random_full_core",
            "anchored_theta_bpd", "anchored_theta_random",
        ) if m in s5
    ]
    pretty = {
        "layer_local_pca_func": "Layer-Local PCA (func)",
        "layer_local_pc1": "Local PC-1",
        "layer_local_pc2": "Local PC-2",
        "layer_local_pc4": "Local PC-4",
        "tinylora_rank2": "TinyLoRA (rank-2)",
        "random_inj_dir": "Random inj_proj",
        "random_full_core": "Random Full Core",
        "anchored_theta_bpd": "Anchored Theta-200M (BPD)",
        "anchored_theta_random": "Anchored Theta-200M (Rand)",
    }
    W, H = 1140, 460
    svg = _svg_header(W, H, "DQC-LOOP-01 Section 5: Weight-to-Trajectory Geometry & Observer Preservation (1% Relative Frobenius Dose)")
    svg.append(f'<text x="{W/2:.1f}" y="44" text-anchor="middle" class="subtitle">Prelude &amp; Coda strictly frozen (max_abs_diff = 0.0) | Impact on previously fitted k=0 d=8 observers</text>')

    # Panel A: Trajectory Shift ||delta y_T|| / ||y_T||
    px, py, pw, ph = 200.0, 82.0, 360.0, 315.0
    svg.append(f'<text x="{px + pw/2:.1f}" y="{py - 12:.1f}" text-anchor="middle" class="panel-title">A. Trajectory Shift ||delta y_T|| / ||y_T||</text>')
    dys = [s5[m]["mean_trajectory_rel_shift_dyT"] for m in m_order]
    dmax = max(0.01, max(dys) * 1.2)
    row_h = ph / len(m_order)

    for k in range(5):
        xv = (k / 4.0) * dmax
        xx = px + (xv / dmax) * pw
        svg.append(f'<line x1="{xx:.1f}" y1="{py:.1f}" x2="{xx:.1f}" y2="{py+ph:.1f}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{py+ph+15:.1f}" text-anchor="middle" class="tick">{xv:.4f}</text>')
    svg.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px:.1f}" y2="{py+ph:.1f}" class="axis"/>')
    svg.append(f'<line x1="{px:.1f}" y1="{py+ph:.1f}" x2="{px+pw:.1f}" y2="{py+ph:.1f}" class="axis"/>')

    for i, m in enumerate(m_order):
        cy = py + (i + 0.5) * row_h
        val = dys[i]
        col = "#0072B2" if "pca" in m or "pc" in m else ("#009E73" if "lora" in m else ("#D55E00" if "theta" in m else "#7F7F7F"))
        bw = max(2.0, (val / dmax) * pw)
        svg.append(f'<text x="{px - 8:.1f}" y="{cy + 3.5:.1f}" text-anchor="end" class="tick">{_esc(pretty.get(m, m))}</text>')
        svg.append(f'<rect x="{px:.1f}" y="{cy - 9:.1f}" width="{bw:.1f}" height="18" rx="2" fill="{col}" fill-opacity="0.85"/>')
        svg.append(f'<text x="{px + bw + 5:.1f}" y="{cy + 3.5:.1f}" class="tick">{val:.4f}</text>')

    # Panel B: Observer Closure Drift delta_eta (BPD vs Coda Readout)
    bx, by, bw_p, bh_p = 640.0, 82.0, 445.0, 315.0
    svg.append(f'<text x="{bx + bw_p/2:.1f}" y="{by - 12:.1f}" text-anchor="middle" class="panel-title">B. Previously Fitted k=0 Observer Closure Drift (delta eta_hat)</text>')
    bpd_de = [s5[m]["observer_preservation_mean"]["bpd_carry"]["mean_delta_eta"] for m in m_order]
    coda_de = [s5[m]["observer_preservation_mean"]["coda_readout"]["mean_delta_eta"] for m in m_order]
    lo_d, hi_d = _nice_bounds(bpd_de + coda_de + [0.0], pad_frac=0.18, floor_zero=False)

    def _xd(v: float) -> float:
        return bx + ((v - lo_d) / max(hi_d - lo_d, 1e-9)) * bw_p

    for k in range(5):
        xv = lo_d + (k / 4.0) * (hi_d - lo_d)
        xx = _xd(xv)
        svg.append(f'<line x1="{xx:.1f}" y1="{by:.1f}" x2="{xx:.1f}" y2="{by+bh_p:.1f}" class="grid"/>')
        svg.append(f'<text x="{xx:.1f}" y="{by+bh_p+15:.1f}" text-anchor="middle" class="tick">{xv:+.4f}</text>')
    z0 = _xd(0.0)
    svg.append(f'<line x1="{z0:.1f}" y1="{by:.1f}" x2="{z0:.1f}" y2="{by+bh_p:.1f}" stroke="#111827" stroke-width="1.3"/>')
    svg.append(f'<line x1="{bx:.1f}" y1="{by+bh_p:.1f}" x2="{bx+bw_p:.1f}" y2="{by+bh_p:.1f}" class="axis"/>')

    for i, m in enumerate(m_order):
        cy = by + (i + 0.5) * row_h
        for off, val, col in ((-5.0, bpd_de[i], COLORS["bpd_carry"]), (5.0, coda_de[i], COLORS["coda_readout"])):
            x0, x1 = min(z0, _xd(val)), max(z0, _xd(val))
            svg.append(f'<rect x="{x0:.1f}" y="{cy + off - 4:.1f}" width="{max(1.5, x1-x0):.1f}" height="8" rx="1.5" fill="{col}"/>')

    # Legend
    svg.append('<rect x="650" y="422" width="14" height="9" fill="#0072B2"/>')
    svg.append('<text x="669" y="430" class="legend">BPD Carry k=0 delta_eta</text>')
    svg.append('<rect x="835" y="422" width="14" height="9" fill="#D55E00"/>')
    svg.append('<text x="854" y="430" class="legend">Coda Readout k=0 delta_eta</text>')
    svg.append(f'<text x="{W/2:.1f}" y="{H - 10:.1f}" text-anchor="middle" class="note">Positive delta_eta indicates closure degradation of previously fitted k=0 observer under 1% relative Frobenius weight edit.</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg) + "\n", encoding="utf-8")


def plot_frc_frontier(sec56_receipt: dict[str, Any], out_svg: Path) -> None:
    s6 = sec56_receipt["section6_frc_confinement_frontier"]
    by_k = s6["summary_by_update_round_k"]
    ks = [str(r["k"]) for r in by_k]
    f_stale = s6["frontier_W_V_stale_mean"]
    f_maint = s6["frontier_W_V_maintained_n64_mean"]

    W, H = 1220, 450
    svg = _svg_header(W, H, "DQC-LOOP-01 Section 6: Fidelity Recursive Complexity & Empirical Frontier W_V(d, T, k)")
    svg.append(f'<text x="{W/2:.1f}" y="44" text-anchor="middle" class="subtitle">Ordinary supervised updates k=0..4 on disjoint FRC boards | Empirical maintenance cost (NOT a formal confinement certificate)</text>')

    # Panel A: Zero-refit Stale vs Maintained (n_refit=64) Closure eta_hat across update rounds k=0..4
    s_eta = [
        {"name": "BPD Stale k=0", "color": COLORS["bpd_carry"], "dash": "5,3", "y": [r["stale_k0_observers"]["bpd_carry"]["mean_eta"] for r in by_k]},
        {"name": "BPD Maintained (n=64)", "color": COLORS["bpd_carry"], "y": [r["refit_maintenance_mean"][2]["mean_bpd_eta"] for r in by_k]},
        {"name": "Coda Stale k=0", "color": COLORS["coda_readout"], "dash": "5,3", "y": [r["stale_k0_observers"]["coda_readout"]["mean_eta"] for r in by_k]},
        {"name": "Coda Hist Stale k=0", "color": COLORS["coda_history"], "dash": "2,3", "y": [r["stale_k0_observers"]["coda_history"]["mean_eta"] for r in by_k]},
    ]
    _draw_line_panel(
        svg, 68, 86, 315, 245,
        "A. Closure Drift vs Update Round k (d=8, T=8)",
        ks, "Supervised Update Round k", "Relative Closure Residual eta_hat",
        s_eta, floor_zero=True,
    )

    # Panel B: Empirical Frontier W_V(d, T=8, k) — Stale vs Maintained Verifier Fidelity (1 - fail_err) across d in {2, 8, 32}
    s_wf = []
    d_cols = {2: "#CC79A7", 8: "#0072B2", 32: "#009E73"}
    for d in (2, 8, 32):
        ys_st = [next(c["sufficiency_ce_mae"] for c in f_stale if c["k"] == int(k) and c["interface"] == "bpd_carry" and c["d"] == d and c["T"] == 8) for k in ks]
        ys_mn = [next(c["sufficiency_ce_mae"] for c in f_maint if c["k"] == int(k) and c["interface"] == "bpd_carry" and c["d"] == d and c["T"] == 8) for k in ks]
        s_wf.append({"name": f"d={d} stale", "color": d_cols[d], "dash": "5,3", "y": ys_st})
        s_wf.append({"name": f"d={d} maint", "color": d_cols[d], "y": ys_mn})
    _draw_line_panel(
        svg, 458, 86, 315, 245,
        "B. Empirical Frontier W_V(d, T=8, k) [BPD]",
        ks, "Supervised Update Round k", "Sufficiency Error eps_hat (CE MAE)",
        s_wf, floor_zero=True,
    )

    # Panel C: Depth-dependence slice W_V(d=8, T, k=4) vs k=0 across T in {2, 4, 8, 16}
    Ts = [2, 4, 8, 16]
    s_t = [
        {"name": "k=0 BPD (d=8)", "color": "#0072B2", "y": [next(c["sufficiency_ce_mae"] for c in f_stale if c["k"] == 0 and c["interface"] == "bpd_carry" and c["d"] == 8 and c["T"] == T) for T in Ts]},
        {"name": "k=4 Stale BPD", "color": "#0072B2", "dash": "5,3", "y": [next(c["sufficiency_ce_mae"] for c in f_stale if c["k"] == 4 and c["interface"] == "bpd_carry" and c["d"] == 8 and c["T"] == T) for T in Ts]},
        {"name": "k=4 Maint BPD", "color": "#009E73", "y": [next(c["sufficiency_ce_mae"] for c in f_maint if c["k"] == 4 and c["interface"] == "bpd_carry" and c["d"] == 8 and c["T"] == T) for T in Ts]},
        {"name": "k=4 Stale Coda", "color": "#D55E00", "dash": "5,3", "y": [next(c["sufficiency_ce_mae"] for c in f_stale if c["k"] == 4 and c["interface"] == "coda_readout" and c["d"] == 8 and c["T"] == T) for T in Ts]},
    ]
    _draw_line_panel(
        svg, 855, 86, 320, 245,
        "C. Depth Slice W_V(d=8, T, k=0 vs k=4)",
        [str(T) for T in Ts], "Recurrence Depth T (passes)", "Sufficiency Error eps_hat (CE MAE)",
        s_t, floor_zero=True,
    )

    # Compact Legend Row
    items = [
        ("BPD Stale k=0", COLORS["bpd_carry"], "5,3"),
        ("BPD Maint (n=64)", COLORS["bpd_carry"], ""),
        ("Coda Stale k=0", COLORS["coda_readout"], "5,3"),
        ("d=2 (stale/maint)", "#CC79A7", ""),
        ("d=8 (stale/maint)", "#0072B2", ""),
        ("d=32 (stale/maint)", "#009E73", ""),
    ]
    lx, ly = 75.0, 398.0
    for lbl, col, dsh in items:
        ds = f' stroke-dasharray="{dsh}"' if dsh else ""
        svg.append(f'<line x1="{lx:.1f}" y1="{ly-4:.1f}" x2="{lx+20:.1f}" y2="{ly-4:.1f}" stroke="{col}" stroke-width="2.4"{ds}/>')
        svg.append(f'<text x="{lx+25:.1f}" y="{ly:.1f}" class="legend">{_esc(lbl)}</text>')
        lx += 185.0

    drift_str = ", ".join(f"k={r['k']}: {100*r['mean_cum_weight_drift_rel_frob']:.2f}%" for r in by_k)
    svg.append(f'<text x="{W/2:.1f}" y="{H - 12:.1f}" text-anchor="middle" class="note">Cumulative mean relative Frobenius weight drift across rounds: {drift_str}. Dashed = stale k=0 observer; Solid = refitted observer.</text>')
    svg.append("</svg>")
    out_svg.write_text("\n".join(svg) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--plots-dir", type=Path, required=True)
    args = p.parse_args()
    args.plots_dir.mkdir(parents=True, exist_ok=True)

    atlas_p = args.results_dir / "dqc_atlas_and_confinement_receipt.json"
    sec56_p = args.results_dir / "dqc_weight_geometry_and_frc_receipt.json"
    generated = []
    if atlas_p.is_file():
        data_cd = json.loads(atlas_p.read_text(encoding="utf-8"))
        p1 = args.plots_dir / "observability_atlas_d_vs_T.svg"
        p2 = args.plots_dir / "causal_confinement_arms.svg"
        plot_observability_atlas(data_cd, p1)
        plot_causal_confinement(data_cd, p2)
        generated.extend([str(p1), str(p2)])
    if sec56_p.is_file():
        data_56 = json.loads(sec56_p.read_text(encoding="utf-8"))
        p3 = args.plots_dir / "weight_geometry_observer_preservation.svg"
        p4 = args.plots_dir / "frc_confinement_frontier_W_V.svg"
        plot_weight_geometry(data_56, p3)
        plot_frc_frontier(data_56, p4)
        generated.extend([str(p3), str(p4)])
    print(json.dumps({"status": "OK", "generated_svgs": generated}, indent=2))


if __name__ == "__main__":
    main()
