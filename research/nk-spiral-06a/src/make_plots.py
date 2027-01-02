"""Stage 5: Deterministic Pure-Python SVG Plot Generator for NK-SPIRAL-06A.

Generates clean, publication-grade, deterministic LF-only SVG figures with zero
timestamps or non-deterministic IDs:
  - plots/fig1_observational_geometry_and_controls.svg
  - plots/fig2_live_causal_transfer_vs_controls.svg
  - plots/fig3_domain_breakdown_and_evalmath.svg
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

STUDY_DIR = Path(__file__).resolve().parents[1]
RECEIPTS_DIR = STUDY_DIR / "receipts"
PLOTS_DIR = STUDY_DIR / "plots"

PAIR_ORDER = [
    "basil->nanbeige",
    "nanbeige->basil",
    "basil->dory",
    "dory->basil",
    "nanbeige->dory",
    "dory->nanbeige",
]
SHORT_PAIR = {
    "basil->nanbeige": "B->NB",
    "nanbeige->basil": "NB->B",
    "basil->dory": "B->D",
    "dory->basil": "D->B",
    "nanbeige->dory": "NB->D",
    "dory->nanbeige": "D->NB",
}


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _write_svg(path: Path, width: int, height: int, body: List[str]) -> None:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>',
        '  text { font-family: "DejaVu Sans", Arial, Helvetica, sans-serif; fill: #1f2937; }',
        '  .title { font-size: 16px; font-weight: 700; }',
        '  .subtitle { font-size: 11px; fill: #4b5563; }',
        '  .axis-label { font-size: 11px; font-weight: 600; }',
        '  .tick { font-size: 10px; fill: #374151; }',
        '  .val { font-size: 9.5px; font-weight: 600; }',
        '  .legend { font-size: 10.5px; }',
        '</style>',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
    ] + body + ['</svg>']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def make_fig1(stage2: Dict[str, Any]) -> None:
    """Fig 1: Held-out Zero-Refit Transported Concept Decoding & CKA vs Shuffled/Random Controls."""
    W, H = 960, 440
    body: List[str] = []
    body.append('<text x="24" y="30" class="title">NK-SPIRAL-06A Fig 1: Held-Out Cross-Model Zero-Refit Concept Decoding vs Controls (72 Test Roots)</text>')
    body.append('<text x="24" y="48" class="subtitle">Train-only alignment maps evaluated on held-out test roots using target model B\'s frozen train-fit concept decoder (zero refitting)</text>')

    # Left panel: Grouped bars for all 6 directed pairs (Transported vs Shuffled-32 vs Target Native)
    x0, y0, pw, ph = 64, 92, 540, 260
    body.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>')
    for tick in [0.0, 0.25, 0.50, 0.75, 1.0]:
        yy = y0 + ph - tick * ph
        body.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        body.append(f'<text x="{x0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{tick*100:.0f}%</text>')
    body.append(f'<text x="18" y="{y0+ph/2:.1f}" transform="rotate(-90 18 {y0+ph/2:.1f})" text-anchor="middle" class="axis-label">Held-Out Test Concept Accuracy</text>')

    group_w = pw / len(PAIR_ORDER)
    bw = 18
    for idx, pkey in enumerate(PAIR_ORDER):
        pr = stage2["directed_pairs"][pkey]
        tgt = pr["target"]
        acc_tr = pr["winner_test"]["test_zero_refit_decoding"]["overall"]
        acc_sh = pr["control_shuffled_32_root_perms"]["overall_acc_mean"]
        acc_sh95 = pr["control_shuffled_32_root_perms"]["overall_acc_p95"]
        acc_nat = stage2["native_models"][tgt]["test_linear_decoding"]["overall"]
        cx = x0 + (idx + 0.5) * group_w

        # Native ceiling bar (light slate)
        h_nat = max(0.0, min(1.0, acc_nat)) * ph
        body.append(f'<rect x="{cx - 1.5*bw - 2:.1f}" y="{y0 + ph - h_nat:.1f}" width="{bw}" height="{h_nat:.1f}" fill="#94a3b8"/>')
        body.append(f'<text x="{cx - bw - 2:.1f}" y="{y0 + ph - h_nat - 4:.1f}" text-anchor="middle" class="val">{acc_nat*100:.0f}%</text>')

        # Transported bar (royal blue)
        h_tr = max(0.0, min(1.0, acc_tr)) * ph
        body.append(f'<rect x="{cx - 0.5*bw:.1f}" y="{y0 + ph - h_tr:.1f}" width="{bw}" height="{h_tr:.1f}" fill="#2563eb"/>')
        body.append(f'<text x="{cx:.1f}" y="{y0 + ph - h_tr - 4:.1f}" text-anchor="middle" class="val" fill="#1d4ed8">{acc_tr*100:.0f}%</text>')

        # Shuffled-32 mean + p95 cap (amber/red)
        h_sh = max(0.0, min(1.0, acc_sh)) * ph
        y_sh95 = y0 + ph - max(0.0, min(1.0, acc_sh95)) * ph
        body.append(f'<rect x="{cx + 0.5*bw + 2:.1f}" y="{y0 + ph - h_sh:.1f}" width="{bw}" height="{h_sh:.1f}" fill="#f59e0b"/>')
        body.append(f'<line x1="{cx + bw + 2:.1f}" y1="{y_sh95:.1f}" x2="{cx + bw + 2:.1f}" y2="{y0 + ph - h_sh:.1f}" stroke="#b45309" stroke-width="1.5"/>')
        body.append(f'<line x1="{cx + bw - 2:.1f}" y1="{y_sh95:.1f}" x2="{cx + bw + 6:.1f}" y2="{y_sh95:.1f}" stroke="#b45309" stroke-width="1.5"/>')

        body.append(f'<text x="{cx:.1f}" y="{y0 + ph + 16}" text-anchor="middle" class="tick" font-weight="700">{_esc(SHORT_PAIR[pkey])}</text>')
        body.append(f'<text x="{cx:.1f}" y="{y0 + ph + 29}" text-anchor="middle" class="tick">CKA {pr["raw_test_linear_cka"]:.2f}</text>')

    # Legend under left panel
    ly = y0 + ph + 52
    for lx, col, lbl in [
        (x0, "#94a3b8", "Target Native B Ceiling"),
        (x0 + 170, "#2563eb", "Transported A->B (Zero-Refit)"),
        (x0 + 370, "#f59e0b", "Shuffled-32 Mean (cap = p95)"),
    ]:
        body.append(f'<rect x="{lx}" y="{ly-9}" width="12" height="12" fill="{col}"/>')
        body.append(f'<text x="{lx+17}" y="{ly+1}" class="legend">{_esc(lbl)}</text>')

    # Right panel: Native vs PCA-32 vs Random-32 Subspace Control per Model
    rx0, ry0, rpw, rph = 640, 92, 295, 260
    body.append(f'<rect x="{rx0}" y="{ry0}" width="{rpw}" height="{rph}" fill="#f9fafb" stroke="#d1d5db"/>')
    body.append(f'<text x="{rx0 + rpw/2:.1f}" y="{ry0 - 10}" text-anchor="middle" class="axis-label">Native vs PCA-32 vs Random-32</text>')
    for tick in [0.0, 0.25, 0.50, 0.75, 1.0]:
        yy = ry0 + rph - tick * rph
        body.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rpw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
    models = ["basil", "nanbeige", "dory"]
    mlbls = {"basil": "Basil-1B", "nanbeige": "NB-4.3-3B", "dory": "Dory-4B"}
    gw2 = rpw / len(models)
    bw2 = 20
    for idx, m in enumerate(models):
        nm = stage2["native_models"][m]
        v_full = nm["test_linear_decoding"]["overall"]
        v_pca = nm["control_unsupervised_pca_k32"]["test_linear_decoding"]["overall"]
        v_rnd = nm["control_random_subspace_k32_32draws"]["overall_acc_mean"]
        cx = rx0 + (idx + 0.5) * gw2
        for off, val, col in [(-bw2 - 2, v_full, "#0f766e"), (0, v_pca, "#6366f1"), (bw2 + 2, v_rnd, "#ef4444")]:
            hh = max(0.0, min(1.0, val)) * rph
            body.append(f'<rect x="{cx + off - bw2/2:.1f}" y="{ry0 + rph - hh:.1f}" width="{bw2}" height="{hh:.1f}" fill="{col}"/>')
            body.append(f'<text x="{cx + off:.1f}" y="{ry0 + rph - hh - 4:.1f}" text-anchor="middle" class="val">{val*100:.0f}%</text>')
        body.append(f'<text x="{cx:.1f}" y="{ry0 + rph + 16}" text-anchor="middle" class="tick" font-weight="700">{mlbls[m]}</text>')
    for lx, col, lbl in [(rx0, "#0f766e", "Full"), (rx0 + 62, "#6366f1", "PCA-32"), (rx0 + 145, "#ef4444", "Rand-32")]:
        body.append(f'<rect x="{lx}" y="{ly-9}" width="12" height="12" fill="{col}"/>')
        body.append(f'<text x="{lx+17}" y="{ly+1}" class="legend">{lbl}</text>')

    _write_svg(PLOTS_DIR / "fig1_observational_geometry_and_controls.svg", W, H, body)


def make_fig2(stage4: Dict[str, Any]) -> None:
    """Fig 2: Live XDNA2 NPU Causal Intervention Delta_Margin & Flip Rate vs Matched-L2 Controls."""
    W, H = 980, 460
    body: List[str] = []
    body.append('<text x="24" y="30" class="title">NK-SPIRAL-06A Fig 2: Live XDNA2 NPU Sphere-Preserving Cross-Model Causal Intervention Transfer</text>')
    body.append('<text x="24" y="48" class="subtitle">72 held-out counterfactual test roots injected via DeliHookBus at dev-calibrated exact L2 chord dose (0.0 MiB discrete GPU VRAM)</text>')

    pairs = stage4["directed_pair_causal_contrasts"]

    # Panel A: Mean Delta_margin across all 6 directed pairs vs Within ceiling, Shuffled, PCA_nuisance, Random_mean
    x0, y0, pw, ph = 68, 92, 540, 270
    all_vals = []
    for pkey in PAIR_ORDER:
        pc = pairs[pkey]
        all_vals.extend([
            pc["within_ceiling_delta_margin"],
            pc["transfer_mean_delta_margin"],
            pc["transfer_mean_delta_margin"] - pc["vs_shuffled_delta_margin"]["mean_diff"],
            pc["transfer_mean_delta_margin"] - pc["vs_random_mean_delta_margin"]["mean_diff"],
            pc["transfer_mean_delta_margin"] - pc["vs_pca_nuisance_delta_margin"]["mean_diff"],
        ])
    ymax = max(2.0, math.ceil(max(all_vals) * 1.18))
    ymin = min(-1.0, math.floor(min(all_vals) * 1.15))
    yrng = max(ymax - ymin, 1e-6)

    def y_of(v: float) -> float:
        return y0 + ph - ((v - ymin) / yrng) * ph

    body.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>')
    y_zero = y_of(0.0)
    body.append(f'<line x1="{x0}" y1="{y_zero:.1f}" x2="{x0+pw}" y2="{y_zero:.1f}" stroke="#6b7280" stroke-width="1.2"/>')
    step = max(1.0, round(yrng / 5.0))
    t_val = math.ceil(ymin / step) * step
    while t_val <= ymax + 1e-6:
        yy = y_of(t_val)
        body.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        body.append(f'<text x="{x0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{t_val:+.1f}</text>')
        t_val += step
    body.append(f'<text x="18" y="{y0+ph/2:.1f}" transform="rotate(-90 18 {y0+ph/2:.1f})" text-anchor="middle" class="axis-label">Mean Target Logit Shift (Delta Margin)</text>')

    gw = pw / len(PAIR_ORDER)
    bw = 13
    for idx, pkey in enumerate(PAIR_ORDER):
        pc = pairs[pkey]
        v_within = pc["within_ceiling_delta_margin"]
        v_tr = pc["transfer_mean_delta_margin"]
        v_sh = v_tr - pc["vs_shuffled_delta_margin"]["mean_diff"]
        v_pca = v_tr - pc["vs_pca_nuisance_delta_margin"]["mean_diff"]
        v_rnd = v_tr - pc["vs_random_mean_delta_margin"]["mean_diff"]
        cx = x0 + (idx + 0.5) * gw
        bars = [
            (-2 * bw - 3, v_within, "#94a3b8"),
            (-bw - 1.5, v_tr, "#2563eb"),
            (0.0, v_sh, "#f59e0b"),
            (bw + 1.5, v_pca, "#8b5cf6"),
            (2 * bw + 3, v_rnd, "#ef4444"),
        ]
        for off, val, col in bars:
            yv = y_of(val)
            top = min(yv, y_zero)
            hh = max(1.0, abs(yv - y_zero))
            body.append(f'<rect x="{cx + off - bw/2:.1f}" y="{top:.1f}" width="{bw}" height="{hh:.1f}" fill="{col}"/>')
        # Label transfer value
        yt_lbl = y_of(v_tr) - 5 if v_tr >= 0 else y_of(v_tr) + 12
        body.append(f'<text x="{cx - bw - 1.5:.1f}" y="{yt_lbl:.1f}" text-anchor="middle" class="val" fill="#1d4ed8">{v_tr:+.2f}</text>')
        ret_str = f"{pc['retention_ratio']*100:.0f}%" if pc["retention_ratio"] is not None else "n/a"
        body.append(f'<text x="{cx:.1f}" y="{y0 + ph + 16}" text-anchor="middle" class="tick" font-weight="700">{_esc(SHORT_PAIR[pkey])}</text>')
        body.append(f'<text x="{cx:.1f}" y="{y0 + ph + 29}" text-anchor="middle" class="tick">Ret {ret_str}</text>')

    ly = y0 + ph + 54
    for lx, col, lbl in [
        (x0, "#94a3b8", "Within B->B"),
        (x0 + 100, "#2563eb", "Transfer A->B"),
        (x0 + 210, "#f59e0b", "Shuffled A->B"),
        (x0 + 325, "#8b5cf6", "PCA Nuisance"),
        (x0 + 440, "#ef4444", "Random-5 Mean"),
    ]:
        body.append(f'<rect x="{lx}" y="{ly-9}" width="12" height="12" fill="{col}"/>')
        body.append(f'<text x="{lx+16}" y="{ly+1}" class="legend">{_esc(lbl)}</text>')

    # Panel B: Counterfactual Flip Rate (Transfer vs Within vs Shuffled vs Random-5)
    rx0, ry0, rpw, rph = 648, 92, 310, 270
    body.append(f'<rect x="{rx0}" y="{ry0}" width="{rpw}" height="{rph}" fill="#f9fafb" stroke="#d1d5db"/>')
    body.append(f'<text x="{rx0 + rpw/2:.1f}" y="{ry0 - 10}" text-anchor="middle" class="axis-label">Counterfactual Flip Rate (Matched L2)</text>')
    for tick in [0.0, 0.25, 0.50, 0.75, 1.0]:
        yy = ry0 + rph - tick * rph
        body.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rpw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        body.append(f'<text x="{rx0-6}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{tick*100:.0f}%</text>')
    gw2 = rpw / len(PAIR_ORDER)
    bw2 = 11
    for idx, pkey in enumerate(PAIR_ORDER):
        pc = pairs[pkey]
        cx = rx0 + (idx + 0.5) * gw2
        for off, val, col in [
            (-1.5 * bw2 - 1, pc["within_flip_rate"], "#94a3b8"),
            (-0.5 * bw2, pc["transfer_flip_rate"], "#2563eb"),
            (0.5 * bw2 + 1, pc["shuffled_flip_rate"], "#f59e0b"),
            (1.5 * bw2 + 2, pc["random_mean_flip_rate"], "#ef4444"),
        ]:
            hh = max(1.0, min(1.0, val) * rph)
            body.append(f'<rect x="{cx + off - bw2/2:.1f}" y="{ry0 + rph - hh:.1f}" width="{bw2}" height="{hh:.1f}" fill="{col}"/>')
        body.append(f'<text x="{cx:.1f}" y="{ry0 + rph + 16}" text-anchor="middle" class="tick" font-weight="700">{_esc(SHORT_PAIR[pkey])}</text>')
        body.append(f'<text x="{cx:.1f}" y="{ry0 + rph + 29}" text-anchor="middle" class="tick">{pc["transfer_flip_rate"]*100:.0f}%</text>')

    _write_svg(PLOTS_DIR / "fig2_live_causal_transfer_vs_controls.svg", W, H, body)


def make_fig3(stage4: Dict[str, Any]) -> None:
    """Fig 3: Per-Domain Causal Transfer Heatmap & EvalMath --strict Verdicts."""
    W, H = 980, 440
    body: List[str] = []
    body.append('<text x="24" y="30" class="title">NK-SPIRAL-06A Fig 3: Domain-Specific Causal Transfer (CAL / TEMP / ARITH) &amp; EvalMath Audit</text>')
    body.append('<text x="24" y="48" class="subtitle">Left: Mean live-NPU Delta Margin per domain (24 test roots/domain). Right: Unmodified EvalMath preflight.py (bc45006d) bounded-margin status</text>')

    pairs = stage4["directed_pair_causal_contrasts"]
    domains = ["CAL", "TEMP", "ARITH"]

    # Left panel: 6x3 heatmap of Transfer Delta_margin (with retention % inside cell)
    hx0, hy0, cw, ch = 120, 95, 118, 44
    for j, dom in enumerate(domains):
        body.append(f'<text x="{hx0 + (j + 0.5)*cw:.1f}" y="{hy0 - 10}" text-anchor="middle" class="axis-label">{dom}</text>')

    all_dm = [pairs[p]["by_domain"][d]["transfer_delta_margin"] for p in PAIR_ORDER for d in domains]
    scale = max(2.0, max(abs(v) for v in all_dm))
    for i, pkey in enumerate(PAIR_ORDER):
        body.append(f'<text x="{hx0 - 10}" y="{hy0 + (i + 0.5)*ch + 4:.1f}" text-anchor="end" class="tick" font-weight="700">{_esc(pkey)}</text>')
        for j, dom in enumerate(domains):
            ds = pairs[pkey]["by_domain"][dom]
            dm = ds["transfer_delta_margin"]
            fl = ds["transfer_flip_rate"]
            t = max(-1.0, min(1.0, dm / scale))
            if t >= 0:
                r = int(245 - 180 * t)
                g = int(248 - 110 * t)
                b = int(255 - 15 * t)
            else:
                u = -t
                r = int(255 - 15 * u)
                g = int(245 - 170 * u)
                b = int(245 - 170 * u)
            fill = f"#{r:02x}{g:02x}{b:02x}"
            xx = hx0 + j * cw
            yy = hy0 + i * ch
            body.append(f'<rect x="{xx}" y="{yy}" width="{cw-4}" height="{ch-4}" rx="4" fill="{fill}" stroke="#cbd5e1"/>')
            txt_col = "#ffffff" if abs(t) > 0.62 else "#111827"
            body.append(f'<text x="{xx + (cw-4)/2:.1f}" y="{yy + 18}" text-anchor="middle" class="val" fill="{txt_col}">dM {dm:+.2f}</text>')
            body.append(f'<text x="{xx + (cw-4)/2:.1f}" y="{yy + 32}" text-anchor="middle" class="tick" fill="{txt_col}">flip {fl*100:.0f}%</text>')

    # Right panel: EvalMath --strict bounded_margin pilot effect vs 95/95 sham variation floor
    ex0, ey0, ew, eh = 540, 95, 410, 260
    body.append(f'<rect x="{ex0}" y="{ey0}" width="{ew}" height="{eh}" fill="#f9fafb" stroke="#d1d5db"/>')
    body.append(f'<text x="{ex0 + ew/2:.1f}" y="{ey0 - 10}" text-anchor="middle" class="axis-label">EvalMath --strict: Mean Effect vs 95/95 Variation Floor</text>')

    em_map = {e["contrast_name"]: e for e in stage4["evalmath_preflights"]}
    row_h = eh / len(PAIR_ORDER)
    max_x = 0.85
    for tick in [0.0, 0.2, 0.4, 0.6, 0.8]:
        xx = ex0 + (tick / max_x) * ew
        body.append(f'<line x1="{xx:.1f}" y1="{ey0}" x2="{xx:.1f}" y2="{ey0+eh}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        body.append(f'<text x="{xx:.1f}" y="{ey0+eh+15}" text-anchor="middle" class="tick">{tick:.1f}</text>')
    body.append(f'<text x="{ex0 + ew/2:.1f}" y="{ey0+eh+33}" text-anchor="middle" class="tick">Bounded Paired Effect tanh(dM/4) vs Sham 95/95 Floor</text>')

    for i, pkey in enumerate(PAIR_ORDER):
        src, tgt = pkey.split("->")
        em = em_map[f"transfer_{src}_to_{tgt}__bounded_margin"]
        cy = ey0 + (i + 0.5) * row_h
        eff = max(0.0, min(max_x, em["mean_pilot_effect"]))
        flr = max(0.0, min(max_x, em["mechanistic_variation_floor"]))
        gate = em["statistical_gate"]
        col = "#16a34a" if gate == "READY_FOR_REVIEW" else "#dc2626"
        body.append(f'<text x="{ex0 - 8}" y="{cy + 3.5:.1f}" text-anchor="end" class="tick" font-weight="700">{_esc(SHORT_PAIR[pkey])}</text>')
        # Pilot effect bar
        bw_e = (eff / max_x) * ew
        body.append(f'<rect x="{ex0}" y="{cy - 9:.1f}" width="{max(1.0, bw_e):.1f}" height="18" fill="{col}" opacity="0.85"/>')
        # 95/95 variation floor vertical marker
        xf = ex0 + (flr / max_x) * ew
        body.append(f'<line x1="{xf:.1f}" y1="{cy - 13:.1f}" x2="{xf:.1f}" y2="{cy + 13:.1f}" stroke="#111827" stroke-width="2.2"/>')
        lbl_x = ex0 + max(bw_e, (flr / max_x) * ew) + 6
        if lbl_x > ex0 + ew - 110:
            lbl_x = ex0 + 6
        body.append(f'<text x="{min(lbl_x, ex0 + ew - 125):.1f}" y="{cy + 3.5:.1f}" class="val">{em["mean_pilot_effect"]:+.2f} | flr {flr:.2f} ({gate[:5]})</text>')

    _write_svg(PLOTS_DIR / "fig3_domain_breakdown_and_evalmath.svg", W, H, body)


def main() -> None:
    stage2 = json.loads((RECEIPTS_DIR / "stage2_observational_alignment.json").read_text(encoding="utf-8"))
    stage4 = json.loads((RECEIPTS_DIR / "stage4_causal_stats_and_evalmath.json").read_text(encoding="utf-8"))
    make_fig1(stage2)
    make_fig2(stage4)
    make_fig3(stage4)
    print("Generated 3 deterministic SVG plots under plots/.")


if __name__ == "__main__":
    main()
