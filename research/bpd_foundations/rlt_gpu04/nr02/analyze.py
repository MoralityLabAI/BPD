"""BPD-NR02 analysis, causal decomposition, and SVG plot generator.

Zero external plotting dependencies (pure Python + NumPy -> clean SVG + JSON + Markdown).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .gym import FAMILIES, SCALES, SCALE_TAGS, file_sha256

STAGES = ("L0", "H1", "L1", "L1_edit", "H2", "L2")


def _stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return dict(n=0, mean=None, std=None, min=None, p25=None, median=None, p75=None, max=None)
    arr = np.asarray(vals, dtype=np.float64)
    return dict(
        n=int(arr.size),
        mean=float(arr.mean()),
        std=float(arr.std(ddof=0)),
        min=float(arr.min()),
        p25=float(np.quantile(arr, 0.25)),
        median=float(np.median(arr)),
        p75=float(np.quantile(arr, 0.75)),
        max=float(arr.max()),
    )


def summarize_run(run_dir: Path) -> dict[str, Any]:
    receipt = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
    displacement = json.loads((run_dir / "displacement.json").read_text(encoding="utf-8"))
    fits_dir = run_dir / "fits"
    fits = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(fits_dir.glob("*.json"))]
    by_id = {f["fit_id"]: f for f in fits}

    # Phase 1 summary
    p1_groups: dict[str, list[dict[str, Any]]] = {}
    for f in fits:
        if f["phase"] == 1:
            p1_groups.setdefault(f["condition"], []).append(f)

    ref_a_rec = p1_groups.get("coherent_A", [None])[0]
    ref_primary = float(ref_a_rec["post_refit"]["primary"]) if ref_a_rec else 0.0
    ref_sel = ref_a_rec["post_refit"]["selected_fixed"] if ref_a_rec else "grid4"

    phase1_summary: dict[str, Any] = {}
    for cond, recs in sorted(p1_groups.items()):
        lens_hashes = sorted({r["frozen_lens_sha256"] for r in recs})
        primaries = [r["post_refit"]["primary"] * 100.0 for r in recs]
        sels = [r["post_refit"]["selected_fixed"] for r in recs]
        adap_rev2 = [r["post_refit"]["arms"]["adaptive"]["rev2"] for r in recs]
        g0_rev2 = [r["post_refit"]["arms"]["grid0"]["rev2"] for r in recs]
        g4_rev2 = [r["post_refit"]["arms"]["grid4"]["rev2"] for r in recs]
        shuf_rev2 = [r["post_refit"]["arms"]["shuffle"]["rev2"] for r in recs]
        sel_rev2 = [r["post_refit"]["arms"][r["post_refit"]["selected_fixed"]]["rev2"] for r in recs]
        pre_primaries = [
            r["pre_refit"]["primary"] * 100.0 for r in recs if r.get("pre_refit") is not None
        ]
        pre_sels = [r["pre_refit"]["selected_fixed"] for r in recs if r.get("pre_refit") is not None]
        phase1_summary[cond] = dict(
            n_reps=len(recs),
            synthetic_diagnostic=bool(recs[0]["synthetic_diagnostic"]),
            exact_repeat_frozen_lens=len(lens_hashes) == 1,
            frozen_lens_sha256s=lens_hashes,
            selected_fixed=sels,
            primary_pp=_stats(primaries),
            pre_refit_primary_pp=_stats(pre_primaries),
            pre_refit_selected_fixed=pre_sels,
            adaptive_rev2=adap_rev2,
            selected_rev2=sel_rev2,
            grid0_rev2=g0_rev2,
            grid4_rev2=g4_rev2,
            shuffle_rev2=shuf_rev2,
            fixed_grid4_delta_pp=_stats([r["post_refit"]["fixed_grid4_delta"] * 100.0 for r in recs]),
            fixed_grid0_delta_pp=_stats([r["post_refit"]["fixed_grid0_delta"] * 100.0 for r in recs]),
            max_geometry_error=max(
                max(a["certificate"]["geometry"] for a in r["post_refit"]["arms"].values()) for r in recs
            ),
        )

    # Phase 2 perturbation landscape
    landscape: dict[str, dict[str, Any]] = {}
    transitions: dict[str, dict[str, Any]] = {}

    for family in FAMILIES:
        fam_rows: dict[str, Any] = {}
        first_pre_flip = None
        first_post_flip = None
        first_sel_switch = None
        first_10pp_swing = None

        for scale in SCALES:
            stag = SCALE_TAGS[scale]
            recs = [
                f
                for f in fits
                if f["phase"] == 2
                and f.get("perturbation", {}).get("family") == family
                and abs(float(f["perturbation"]["scale"]) - scale) < 1e-9
            ]
            if not recs:
                continue
            meas = [r for r in recs if r["perturbation"]["direction"] == "measured"]
            rands = [r for r in recs if r["perturbation"]["direction"] != "measured"]

            def _extract_group(group: list[dict[str, Any]]) -> dict[str, Any]:
                if not group:
                    return {}
                post_prim = [r["post_refit"]["primary"] * 100.0 for r in group]
                pre_prim = [r["pre_refit"]["primary"] * 100.0 for r in group if r.get("pre_refit")]
                post_sel = [r["post_refit"]["selected_fixed"] for r in group]
                pre_sel = [r["pre_refit"]["selected_fixed"] for r in group if r.get("pre_refit")]
                realized_l2 = [r["perturbation"]["realized_l2"] for r in group]
                realized_max = [r["perturbation"]["realized_max_abs"] for r in group]

                # Decomposition components (in pp relative to coherent A)
                # 1. Recurrent forward sensitivity: pre_refit fixed-grid4 delta minus ref_primary
                rec_fwd_pp = [
                    (r["pre_refit"]["fixed_grid4_delta"] - ref_primary) * 100.0
                    for r in group
                    if r.get("pre_refit")
                ]
                # 2. Optimizer-induced divergence on fixed grid4: post fixed_grid4 minus pre fixed_grid4
                opt_div_pp = [
                    (r["post_refit"]["fixed_grid4_delta"] - r["pre_refit"]["fixed_grid4_delta"]) * 100.0
                    for r in group
                    if r.get("pre_refit")
                ]
                # 3. Baseline-selection amplification: post primary minus post fixed_grid4
                sel_amp_pp = [
                    (r["post_refit"]["primary"] - r["post_refit"]["fixed_grid4_delta"]) * 100.0
                    for r in group
                ]

                pre_flips = [
                    r["pre_refit"]["held_logit_diagnostics"]["adaptive"]["flips_total"]
                    for r in group
                    if r.get("pre_refit")
                ]
                post_flips = [
                    r["post_refit"]["held_logit_diagnostics"]["adaptive"]["flips_total"]
                    for r in group
                ]
                post_g0_flips = [
                    r["post_refit"]["held_logit_diagnostics"]["grid0"]["flips_total"]
                    for r in group
                ]
                pre_logit_l2 = [
                    r["pre_refit"]["held_logit_diagnostics"]["adaptive"]["logit_l2_diff"]
                    for r in group
                    if r.get("pre_refit")
                ]
                post_logit_l2 = [
                    r["post_refit"]["held_logit_diagnostics"]["adaptive"]["logit_l2_diff"]
                    for r in group
                ]
                lens_l2 = [r["param_divergence"].get("frozen_lens_l2", 0.0) for r in group]
                adap_param_l2 = [r["param_divergence"].get("adaptive_params_l2", 0.0) for r in group]

                # Stage amplification ratios (pre_refit & post_refit)
                pre_stage_amp = {
                    st: _stats(
                        [
                            r["amplification"]["pre_refit"]["adaptive_state_l2_per_l2"][st]
                            for r in group
                            if "pre_refit" in r.get("amplification", {})
                        ]
                    )
                    for st in STAGES
                }
                post_stage_amp = {
                    st: _stats(
                        [
                            r["amplification"]["post_refit"]["adaptive_state_l2_per_l2"][st]
                            for r in group
                            if "post_refit" in r.get("amplification", {})
                        ]
                    )
                    for st in STAGES
                }
                pre_logit_amp = _stats(
                    [
                        r["amplification"]["pre_refit"]["adaptive_logit_l2_per_l2"]
                        for r in group
                        if "pre_refit" in r.get("amplification", {})
                    ]
                )
                post_logit_amp = _stats(
                    [
                        r["amplification"]["post_refit"]["adaptive_logit_l2_per_l2"]
                        for r in group
                        if "post_refit" in r.get("amplification", {})
                    ]
                )
                lens_amp = _stats(
                    [
                        r["amplification"]["post_refit"]["frozen_lens_l2_per_l2"]
                        for r in group
                        if "post_refit" in r.get("amplification", {})
                    ]
                )

                return dict(
                    n=len(group),
                    realized_l2=_stats(realized_l2),
                    realized_max_abs=_stats(realized_max),
                    pre_primary_pp=_stats(pre_prim),
                    post_primary_pp=_stats(post_prim),
                    fixed_grid4_delta_pp=_stats([r["post_refit"]["fixed_grid4_delta"] * 100.0 for r in group]),
                    fixed_grid0_delta_pp=_stats([r["post_refit"]["fixed_grid0_delta"] * 100.0 for r in group]),
                    shuffle_delta_pp=_stats([r["post_refit"]["shuffle_delta"] * 100.0 for r in group]),
                    adaptive_rev2=_stats([float(r["post_refit"]["arms"]["adaptive"]["rev2"]) for r in group]),
                    grid0_rev2=_stats([float(r["post_refit"]["arms"]["grid0"]["rev2"]) for r in group]),
                    grid4_rev2=_stats([float(r["post_refit"]["arms"]["grid4"]["rev2"]) for r in group]),
                    selected_counts={k: post_sel.count(k) for k in sorted(set(post_sel))},
                    pre_selected_counts={k: pre_sel.count(k) for k in sorted(set(pre_sel))},
                    selection_switch_rate=float(sum(s != ref_sel for s in post_sel) / len(post_sel)),
                    pre_selection_switch_rate=float(sum(s != ref_sel for s in pre_sel) / len(pre_sel)) if pre_sel else 0.0,
                    pre_adaptive_flips=_stats([float(x) for x in pre_flips]),
                    post_adaptive_flips=_stats([float(x) for x in post_flips]),
                    post_grid0_flips=_stats([float(x) for x in post_g0_flips]),
                    pre_adaptive_logit_l2=_stats(pre_logit_l2),
                    post_adaptive_logit_l2=_stats(post_logit_l2),
                    frozen_lens_l2=_stats(lens_l2),
                    adaptive_params_l2=_stats(adap_param_l2),
                    decomposition_pp=dict(
                        recurrent_forward=_stats(rec_fwd_pp),
                        optimizer_induced=_stats(opt_div_pp),
                        baseline_selection=_stats(sel_amp_pp),
                    ),
                    amplification=dict(
                        pre_stage_l2_per_l2=pre_stage_amp,
                        post_stage_l2_per_l2=post_stage_amp,
                        pre_logit_l2_per_l2=pre_logit_amp,
                        post_logit_l2_per_l2=post_logit_amp,
                        frozen_lens_l2_per_l2=lens_amp,
                    ),
                )

            m_sum = _extract_group(meas)
            r_sum = _extract_group(rands)
            fam_rows[stag] = dict(scale=scale, measured=m_sum, random=r_sum)

            # Behavioral transition detection
            any_pre_flip = any(
                r["pre_refit"]["held_logit_diagnostics"]["adaptive"]["flips_total"] > 0
                for r in recs
                if r.get("pre_refit")
            )
            any_post_flip = any(
                r["post_refit"]["held_logit_diagnostics"]["adaptive"]["flips_total"] > 0 for r in recs
            )
            any_sel_switch = any(r["post_refit"]["selected_fixed"] != ref_sel for r in recs)
            any_10pp = any(abs(r["post_refit"]["primary"] - ref_primary) * 100.0 >= 10.0 for r in recs)
            mean_l2 = float(np.mean([r["perturbation"]["realized_l2"] for r in recs]))
            if any_pre_flip and first_pre_flip is None:
                first_pre_flip = dict(scale=scale, realized_l2=mean_l2)
            if any_post_flip and first_post_flip is None:
                first_post_flip = dict(scale=scale, realized_l2=mean_l2)
            if any_sel_switch and first_sel_switch is None:
                first_sel_switch = dict(scale=scale, realized_l2=mean_l2)
            if any_10pp and first_10pp_swing is None:
                first_10pp_swing = dict(scale=scale, realized_l2=mean_l2)

        landscape[family] = fam_rows
        transitions[family] = dict(
            first_pre_refit_argmax_flip=first_pre_flip,
            first_post_refit_argmax_flip=first_post_flip,
            first_selection_transition=first_sel_switch,
            first_10pp_primary_swing=first_10pp_swing,
        )

    return dict(
        experiment_id="BPD-NR02",
        scope=receipt["scope"],
        root_seed=receipt["root_seed"],
        device=receipt["device"],
        gpu=receipt["gpu"],
        completed_fits=len(fits),
        total_fits=receipt["total_fits"],
        displacement=displacement,
        reference_coherent_A=dict(
            primary_pp=ref_primary * 100.0,
            selected_fixed=ref_sel,
            frozen_lens_sha256=ref_a_rec["frozen_lens_sha256"] if ref_a_rec else None,
        ),
        phase1_controls=phase1_summary,
        phase2_landscape=landscape,
        behavioral_transitions=transitions,
    )


def _svg_header(w: int, h: int, title: str, subtitle: str = "") -> list[str]:
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<style>',
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #1e293b; }',
        '  .title { font-size: 16px; font-weight: 700; }',
        '  .subtitle { font-size: 11px; fill: #475569; }',
        '  .axis-label { font-size: 11px; font-weight: 600; fill: #334155; }',
        '  .tick { font-size: 10px; fill: #475569; }',
        '  .legend { font-size: 10px; fill: #334155; }',
        '  .panel-title { font-size: 13px; font-weight: 600; fill: #0f172a; }',
        '</style>',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="24" y="28" class="title">{title}</text>',
    ]
    if subtitle:
        out.append(f'<text x="24" y="45" class="subtitle">{subtitle}</text>')
    return out


def plot_phase1_controls(summary: dict[str, Any], out_path: Path) -> None:
    p1 = summary["phase1_controls"]
    order = [
        ("coherent_A", "Coherent A\n(5080 ref)"),
        ("crossed_B_teacher_A_prefix", "Crossed B_w + A_px\n(synthetic)"),
        ("crossed_A_teacher_B_prefix", "Crossed A_w + B_px\n(synthetic)"),
        ("coherent_B", "Coherent B\n(3050 ref)"),
    ]
    present = [(k, lbl) for k, lbl in order if k in p1]
    w, h = 860, 420
    lines = _svg_header(
        w,
        h,
        "BPD-NR02 Phase 1: Shared-Checkpoint Controls on RTX 3050 (Root 1262410)",
        "Primary contrast (adaptive - selected static, pp) and arm scores across 3 repeats per condition",
    )
    x0, y0, pw, ph = 80, 75, 730, 260
    ymin, ymax = -60.0, 20.0

    def sy(v: float) -> float:
        return y0 + ph * (ymax - v) / (ymax - ymin)

    # Grid & zero line
    for tv in (-60, -40, -20, 0, 20):
        yy = sy(tv)
        stroke = "#94a3b8" if tv == 0 else "#e2e8f0"
        sw = "1.5" if tv == 0 else "1"
        lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
        lines.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:+d} pp</text>')

    # Historical reference lines
    for val, col, lbl in [(4.6875, "#2563eb", "Hist. 5080 (+4.69 pp)"), (-46.09375, "#dc2626", "Hist. 3050 (-46.09 pp)")]:
        yy = sy(val)
        lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{col}" stroke-dasharray="5,4" stroke-width="1.2"/>')
        lines.append(f'<text x="{x0+pw-4}" y="{yy-4:.1f}" text-anchor="end" class="tick" fill="{col}">{lbl}</text>')

    colors = {"coherent_A": "#2563eb", "coherent_B": "#dc2626", "crossed_A_teacher_B_prefix": "#d97706", "crossed_B_teacher_A_prefix": "#7c3aed"}
    n = max(1, len(present))
    step = pw / n
    for i, (k, lbl) in enumerate(present):
        cx = x0 + step * (i + 0.5)
        val = p1[k]["primary_pp"]["mean"]
        pre_val = p1[k]["pre_refit_primary_pp"]["mean"]
        col = colors.get(k, "#0f766e")
        bw = 56
        y_zero = sy(0.0)
        y_val = sy(val)
        top = min(y_zero, y_val)
        bh = abs(y_val - y_zero)
        lines.append(f'<rect x="{cx-bw/2:.1f}" y="{top:.1f}" width="{bw}" height="{max(bh, 2):.1f}" fill="{col}" opacity="0.85" rx="3"/>')
        lines.append(f'<text x="{cx:.1f}" y="{(y_val - 6 if val >= 0 else y_val + 14):.1f}" text-anchor="middle" class="axis-label">{val:+.2f} pp</text>')
        sel_s = p1[k]["selected_fixed"][0]
        adap = p1[k]["adaptive_rev2"][0]
        g0 = p1[k]["grid0_rev2"][0]
        g4 = p1[k]["grid4_rev2"][0]
        lines.append(f'<text x="{cx:.1f}" y="{y0+ph+18}" text-anchor="middle" class="axis-label">{lbl.splitlines()[0]}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{y0+ph+32}" text-anchor="middle" class="tick">{lbl.splitlines()[1]}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{y0+ph+48}" text-anchor="middle" class="tick">sel={sel_s} | ad={adap} g0={g0} g4={g4}</text>')
        if pre_val is not None:
            py = sy(pre_val)
            lines.append(f'<circle cx="{cx:.1f}" cy="{py:.1f}" r="5" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>')
            lines.append(f'<text x="{cx+10:.1f}" y="{py+3:.1f}" class="tick">pre: {pre_val:+.2f}</text>')

    lines.append(f'<text x="20" y="{y0+ph/2:.1f}" transform="rotate(-90 20 {y0+ph/2:.1f})" text-anchor="middle" class="axis-label">Primary contrast (pp)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_perturbation_response(summary: dict[str, Any], out_path: Path) -> None:
    w, h = 920, 460
    lines = _svg_header(
        w,
        h,
        "BPD-NR02 Phase 2: Perturbation-Response Curves (Measured Delta vs 8 Norm-Matched Random Directions)",
        "Post-refit primary contrast (pp) across 0.25x to 4.0x observed ||B - A||_2; circles = pre-refit frozen A lens",
    )
    ymin, ymax = -60.0, 20.0
    panels = [
        ("teacher_weights", "Teacher Parameters Perturbed (A prefix fixed)", 75),
        ("prefix_states", "Prefix H/L States Perturbed (A teacher fixed)", 505),
    ]
    pw, ph, y0 = 380, 290, 85

    def sx(idx: int, x0: float) -> float:
        return x0 + pw * (idx / max(1, len(SCALES) - 1))

    def sy(v: float) -> float:
        return y0 + ph * (ymax - v) / (ymax - ymin)

    for fam, title, x0 in panels:
        fam_data = summary["phase2_landscape"].get(fam, {})
        lines.append(f'<text x="{x0+pw/2:.1f}" y="{y0-14}" text-anchor="middle" class="panel-title">{title}</text>')
        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        for tv in (-60, -40, -20, 0, 20):
            yy = sy(tv)
            lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{"#94a3b8" if tv==0 else "#e2e8f0"}"/>')
            if x0 < 200:
                lines.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:+d}</text>')

        for i, sc in enumerate(SCALES):
            xx = sx(i, x0)
            lines.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="#e2e8f0"/>')
            lines.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{sc:g}x</text>')

        # Random min-max band & median
        band_top, band_bot, r_med_pts, m_post_pts, m_pre_pts = [], [], [], [], []
        for i, sc in enumerate(SCALES):
            row = fam_data.get(SCALE_TAGS[sc])
            if not row:
                continue
            xx = sx(i, x0)
            rm = row["random"].get("post_primary_pp", {})
            if rm.get("n", 0) > 0:
                band_top.append(f"{xx:.1f},{sy(rm['max']):.1f}")
                band_bot.append(f"{xx:.1f},{sy(rm['min']):.1f}")
                r_med_pts.append(f"{xx:.1f},{sy(rm['median']):.1f}")
            mm = row["measured"].get("post_primary_pp", {})
            if mm.get("n", 0) > 0:
                m_post_pts.append((xx, sy(mm["mean"]), mm["mean"]))
            mp = row["measured"].get("pre_primary_pp", {})
            if mp.get("n", 0) > 0:
                m_pre_pts.append((xx, sy(mp["mean"])))

        if band_top and band_bot:
            poly = " ".join(band_top + list(reversed(band_bot)))
            lines.append(f'<polygon points="{poly}" fill="#94a3b8" opacity="0.25"/>')
        if r_med_pts:
            lines.append(f'<polyline fill="none" stroke="#475569" stroke-width="2" stroke-dasharray="4,3" points="{" ".join(r_med_pts)}"/>')
        if m_pre_pts:
            pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in m_pre_pts)
            lines.append(f'<polyline fill="none" stroke="#0284c7" stroke-width="1.8" points="{pts}"/>')
            for x, y in m_pre_pts:
                lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#ffffff" stroke="#0284c7" stroke-width="1.8"/>')
        if m_post_pts:
            pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in m_post_pts)
            lines.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.4" points="{pts}"/>')
            for x, y, _ in m_post_pts:
                lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#dc2626"/>')

        lines.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+36}" text-anchor="middle" class="axis-label">Perturbation scale (multiples of ||B - A||_2)</text>')

    lines.append(f'<text x="22" y="{y0+ph/2:.1f}" transform="rotate(-90 22 {y0+ph/2:.1f})" text-anchor="middle" class="axis-label">Primary contrast (pp)</text>')
    # Legend
    ly = h - 22
    lines.append(f'<line x1="80" y1="{ly}" x2="105" y2="{ly}" stroke="#dc2626" stroke-width="2.4"/>')
    lines.append(f'<text x="112" y="{ly+4}" class="legend">Measured B-A (post-refit)</text>')
    lines.append(f'<line x1="280" y1="{ly}" x2="305" y2="{ly}" stroke="#0284c7" stroke-width="1.8"/>')
    lines.append(f'<text x="312" y="{ly+4}" class="legend">Measured B-A (pre-refit frozen A lens)</text>')
    lines.append(f'<line x1="535" y1="{ly}" x2="560" y2="{ly}" stroke="#475569" stroke-width="2" stroke-dasharray="4,3"/>')
    lines.append(f'<text x="567" y="{ly+4}" class="legend">8 Random directions (median + min-max band)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_amplification_decomposition(summary: dict[str, Any], out_path: Path) -> None:
    w, h = 920, 440
    lines = _svg_header(
        w,
        h,
        "BPD-NR02 Phase 3: Mechanism Decomposition (Measured Direction B - A)",
        "Separating recurrent forward sensitivity, optimizer-induced divergence, and static baseline-selection amplification (pp)",
    )
    panels = [
        ("teacher_weights", "Teacher Parameters (measured B - A)", 75),
        ("prefix_states", "Prefix H/L States (measured B - A)", 505),
    ]
    pw, ph, y0 = 380, 270, 85
    ymin, ymax = -60.0, 25.0

    def sy(v: float) -> float:
        return y0 + ph * (ymax - v) / (ymax - ymin)

    comp_colors = [
        ("recurrent_forward", "#0284c7", "Recurrent forward (frozen A lens)"),
        ("optimizer_induced", "#7c3aed", "Optimizer-induced (fixed grid4)"),
        ("baseline_selection", "#dc2626", "Baseline selection switch"),
    ]

    for fam, title, x0 in panels:
        fam_data = summary["phase2_landscape"].get(fam, {})
        lines.append(f'<text x="{x0+pw/2:.1f}" y="{y0-14}" text-anchor="middle" class="panel-title">{title}</text>')
        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        for tv in (-60, -40, -20, 0, 20):
            yy = sy(tv)
            lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{"#94a3b8" if tv==0 else "#e2e8f0"}"/>')
            if x0 < 200:
                lines.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:+d}</text>')

        group_w = pw / len(SCALES)
        bw = 16
        for i, sc in enumerate(SCALES):
            cx = x0 + group_w * (i + 0.5)
            lines.append(f'<text x="{cx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{sc:g}x</text>')
            row = fam_data.get(SCALE_TAGS[sc])
            if not row or not row["measured"]:
                continue
            dec = row["measured"]["decomposition_pp"]
            for j, (ckey, col, _) in enumerate(comp_colors):
                val = dec[ckey]["mean"]
                if val is None:
                    continue
                bx = cx + (j - 1) * (bw + 3) - bw / 2
                y_zero = sy(0.0)
                y_val = sy(val)
                lines.append(
                    f'<rect x="{bx:.1f}" y="{min(y_zero, y_val):.1f}" width="{bw}" height="{max(abs(y_val-y_zero), 1.5):.1f}" fill="{col}" opacity="0.88" rx="2"/>'
                )
        lines.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+36}" text-anchor="middle" class="axis-label">Perturbation scale</text>')

    lines.append(f'<text x="22" y="{y0+ph/2:.1f}" transform="rotate(-90 22 {y0+ph/2:.1f})" text-anchor="middle" class="axis-label">Contribution to primary swing (pp)</text>')
    ly = h - 22
    lx = 80
    for _, col, lbl in comp_colors:
        lines.append(f'<rect x="{lx}" y="{ly-9}" width="12" height="12" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{lx+18}" y="{ly+1}" class="legend">{lbl}</text>')
        lx += 265
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_stage_amplification(summary: dict[str, Any], out_path: Path) -> None:
    w, h = 920, 440
    lines = _svg_header(
        w,
        h,
        "BPD-NR02 Phase 3: Stage-by-Stage Amplification Ratio (||Delta_out||_2 / ||Delta_in||_2 at 1.0x Scale)",
        "Log10 empirical gain from input perturbation through recurrent states (L0 -> H1 -> L1 -> L1_edit -> H2 -> L2 -> Logits -> Lens)",
    )
    stage_labels = ["L0", "H1", "L1", "L1_edit", "H2", "L2", "Logits", "Lens"]
    panels = [
        ("teacher_weights", "Teacher Parameters (1.0x)", 75),
        ("prefix_states", "Prefix H/L States (1.0x)", 505),
    ]
    pw, ph, y0 = 380, 270, 85
    log_min, log_max = -1.0, 8.0

    def sy(val: float) -> float:
        lv = math.log10(max(val, 10**log_min))
        lv = min(max(lv, log_min), log_max)
        return y0 + ph * (log_max - lv) / (log_max - log_min)

    for fam, title, x0 in panels:
        row = summary["phase2_landscape"].get(fam, {}).get("1p00")
        lines.append(f'<text x="{x0+pw/2:.1f}" y="{y0-14}" text-anchor="middle" class="panel-title">{title}</text>')
        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        for pwr in range(-1, 9):
            yy = y0 + ph * (log_max - pwr) / (log_max - log_min)
            lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{"#94a3b8" if pwr==0 else "#e2e8f0"}"/>')
            if x0 < 200:
                lines.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">1e{pwr}</text>')

        for i, sl in enumerate(stage_labels):
            xx = x0 + pw * (i / (len(stage_labels) - 1))
            lines.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{sl}</text>')

        if row and row["measured"]:
            amp = row["measured"]["amplification"]
            pre_pts, post_pts = [], []
            for i, sl in enumerate(stage_labels):
                xx = x0 + pw * (i / (len(stage_labels) - 1))
                if sl in STAGES:
                    pv = amp["pre_stage_l2_per_l2"][sl]["mean"]
                    qv = amp["post_stage_l2_per_l2"][sl]["mean"]
                    if pv is not None:
                        pre_pts.append((xx, sy(pv)))
                    if qv is not None:
                        post_pts.append((xx, sy(qv)))
                elif sl == "Logits":
                    pv = amp["pre_logit_l2_per_l2"]["mean"]
                    qv = amp["post_logit_l2_per_l2"]["mean"]
                    if pv is not None:
                        pre_pts.append((xx, sy(pv)))
                    if qv is not None:
                        post_pts.append((xx, sy(qv)))
                elif sl == "Lens":
                    qv = amp["frozen_lens_l2_per_l2"]["mean"]
                    if qv is not None:
                        post_pts.append((xx, sy(qv)))
            if pre_pts:
                lines.append(f'<polyline fill="none" stroke="#0284c7" stroke-width="2.2" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in pre_pts)}"/>')
                for x, y in pre_pts:
                    lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#ffffff" stroke="#0284c7" stroke-width="2"/>')
            if post_pts:
                lines.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.4" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in post_pts)}"/>')
                for x, y in post_pts:
                    lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#dc2626"/>')

    lines.append(f'<text x="22" y="{y0+ph/2:.1f}" transform="rotate(-90 22 {y0+ph/2:.1f})" text-anchor="middle" class="axis-label">Amplification ratio (log10)</text>')
    ly = h - 22
    lines.append(f'<line x1="80" y1="{ly}" x2="105" y2="{ly}" stroke="#0284c7" stroke-width="2.2"/>')
    lines.append(f'<text x="112" y="{ly+4}" class="legend">Pre-refit (frozen A lens — recurrent forward sensitivity)</text>')
    lines.append(f'<line x1="460" y1="{ly}" x2="485" y2="{ly}" stroke="#dc2626" stroke-width="2.4"/>')
    lines.append(f'<text x="492" y="{ly+4}" class="legend">Post-refit (after 96-step direction + allocator optimization)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_optimizer_bifurcation(fits_by_id: dict[str, Any], out_path: Path) -> None:
    """Plot step-by-step direction-lens divergence and cost separation across steps 0..95."""
    w, h = 920, 440
    lines = _svg_header(
        w,
        h,
        "BPD-NR02 Phase 3: AdamW Direction-Lens Trajectory Bifurcation (Steps 0 to 95)",
        "Left: log10 ||theta_lens(t) - theta_A(t)||_2 at checkpoints; Right: direction loss difference cost(t) - cost_A(t)",
    )
    ref_a = fits_by_id.get("p1_coherent_A_rep0") or fits_by_id.get("smoke_coherent_A")
    if ref_a is None:
        lines.append("</svg>")
        out_path.write_text("\n".join(lines), encoding="utf-8")
        return
    series_specs = [
        ("p1_coherent_B_rep0", "Coherent B (3050 ref)", "#dc2626", "2.4", ""),
        ("p1_crossed_B_teacher_A_prefix_rep0", "Crossed B_w + A_px", "#9333ea", "2.0", "5,3"),
        ("p1_crossed_A_teacher_B_prefix_rep0", "Crossed A_w + B_px", "#d97706", "2.0", ""),
        ("p2_teacher_weights_s0p50_measured", "Teacher 0.5x meas", "#e11d48", "1.6", "2,2"),
        ("p2_teacher_weights_s1p00_rand1", "Teacher 1.0x rand1", "#0284c7", "1.6", "4,2"),
        ("p2_prefix_states_s1p00_rand5", "Prefix 1.0x rand5", "#059669", "1.6", "4,2"),
    ]
    present = [(fid, lbl, col, sw, dash) for fid, lbl, col, sw, dash in series_specs if fid in fits_by_id]

    pw, ph, y0 = 380, 270, 85
    # Left panel: log10 ||theta - theta_A||_2 vs step
    x0 = 75
    steps_ck = [0, 1, 2, 4, 8, 16, 32, 64, 95]
    log_min, log_max = -8.0, 0.5
    lines.append(f'<text x="{x0+pw/2:.1f}" y="{y0-14}" text-anchor="middle" class="panel-title">Parameter Distance ||theta(t) - theta_A(t)||_2</text>')
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    for pwr in (-8, -6, -4, -2, 0):
        yy = y0 + ph * (log_max - pwr) / (log_max - log_min)
        lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">1e{pwr}</text>')
    for s in (0, 16, 32, 48, 64, 80, 95):
        xx = x0 + pw * (s / 95.0)
        lines.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{s}</text>')
    # Highlight bifurcation zone 44..64
    bx1 = x0 + pw * (44.0 / 95.0)
    bx2 = x0 + pw * (64.0 / 95.0)
    lines.append(f'<rect x="{bx1:.1f}" y="{y0}" width="{bx2-bx1:.1f}" height="{ph}" fill="#fef3c7" opacity="0.45"/>')
    lines.append(f'<text x="{(bx1+bx2)/2:.1f}" y="{y0+14}" text-anchor="middle" class="tick" fill="#92400e">bifurcation</text>')

    for fid, _, col, sw, dash in present:
        dmap = fits_by_id[fid].get("param_divergence", {}).get("direction_step_l2_vs_ref", {})
        pts = []
        for s in steps_ck:
            if str(s) in dmap:
                lv = max(log_min, min(log_max, math.log10(max(dmap[str(s)], 10**log_min))))
                pts.append(f"{x0 + pw*(s/95.0):.1f},{y0 + ph*(log_max-lv)/(log_max-log_min):.1f}")
        if pts:
            da = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{da} points="{" ".join(pts)}"/>')
    lines.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+36}" text-anchor="middle" class="axis-label">AdamW direction-lens step</text>')
    lines.append(f'<text x="20" y="{y0+ph/2:.1f}" transform="rotate(-90 20 {y0+ph/2:.1f})" text-anchor="middle" class="axis-label">Param L2 distance (log10)</text>')

    # Right panel: cost(t) - cost_A(t) across all 96 steps
    x1 = 505
    cmin, cmax = -5.0, 1.0
    lines.append(f'<text x="{x1+pw/2:.1f}" y="{y0-14}" text-anchor="middle" class="panel-title">Direction Training Loss Delta: cost(t) - cost_A(t)</text>')
    lines.append(f'<rect x="{x1}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    for tv in (-5, -4, -3, -2, -1, 0, 1):
        yy = y0 + ph * (cmax - tv) / (cmax - cmin)
        lines.append(f'<line x1="{x1}" y1="{yy:.1f}" x2="{x1+pw}" y2="{yy:.1f}" stroke="{"#94a3b8" if tv==0 else "#e2e8f0"}"/>')
        lines.append(f'<text x="{x1-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tv:+d}</text>')
    for s in (0, 16, 32, 48, 64, 80, 95):
        xx = x1 + pw * (s / 95.0)
        lines.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" class="tick">{s}</text>')

    traj_a = ref_a["direction_trajectory"]
    n_steps = len(traj_a)
    for fid, _, col, sw, dash in present:
        traj = fits_by_id[fid]["direction_trajectory"]
        pts = []
        for s in range(min(n_steps, len(traj))):
            dv = max(cmin, min(cmax, traj[s]["cost"] - traj_a[s]["cost"]))
            xx = x1 + pw * (s / max(1, n_steps - 1))
            yy = y0 + ph * (cmax - dv) / (cmax - cmin)
            pts.append(f"{xx:.1f},{yy:.1f}")
        if pts:
            da = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{da} points="{" ".join(pts)}"/>')
    lines.append(f'<text x="{x1+pw/2:.1f}" y="{y0+ph+36}" text-anchor="middle" class="axis-label">AdamW direction-lens step</text>')

    # Legend
    ly = h - 22
    lx = 36
    for _, lbl, col, sw, dash in present:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" stroke="{col}" stroke-width="{sw}"{da}/>')
        lines.append(f'<text x="{lx+22}" y="{ly+4}" class="legend">{lbl}</text>')
        lx += 146
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_all_fits_table(fits: list[dict[str, Any]], out_results: Path) -> None:
    """Write a compact sanitized CSV & JSON summary of all fits (no large raw arrays)."""
    rows = []
    for f in fits:
        post = f["post_refit"]
        pre = f.get("pre_refit")
        pert = f.get("perturbation") or {}
        pdiv = f.get("param_divergence") or {}
        dck = pdiv.get("direction_step_l2_vs_ref") or {}
        amp_pre = (f.get("amplification") or {}).get("pre_refit") or {}
        amp_post = (f.get("amplification") or {}).get("post_refit") or {}
        max_geom = max(a["certificate"]["geometry"] for a in post["arms"].values())
        max_c0 = max(a["certificate"]["chord0_err"] for a in post["arms"].values())
        max_c1 = max(a["certificate"]["chord1_err"] for a in post["arms"].values())
        rows.append(
            dict(
                fit_id=f["fit_id"],
                phase=f["phase"],
                condition=f["condition"],
                synthetic_diagnostic=f["synthetic_diagnostic"],
                family=pert.get("family"),
                scale=pert.get("scale"),
                direction=pert.get("direction"),
                realized_l2=pert.get("realized_l2"),
                realized_max_abs=pert.get("realized_max_abs"),
                cosine_to_measured=pert.get("cosine_to_measured"),
                frozen_lens_sha256=f["frozen_lens_sha256"],
                elapsed_seconds=round(f["elapsed_seconds"], 4),
                pre_selected=pre["selected_fixed"] if pre else None,
                pre_primary_pp=round(pre["primary"] * 100.0, 4) if pre else None,
                pre_adap_flips=pre["held_logit_diagnostics"]["adaptive"]["flips_total"] if pre else None,
                pre_adap_logit_l2=pre["held_logit_diagnostics"]["adaptive"]["logit_l2_diff"] if pre else None,
                post_selected=post["selected_fixed"],
                post_primary_pp=round(post["primary"] * 100.0, 4),
                post_fixed_grid4_pp=round(post["fixed_grid4_delta"] * 100.0, 4),
                post_fixed_grid0_pp=round(post["fixed_grid0_delta"] * 100.0, 4),
                post_shuffle_delta_pp=round(post["shuffle_delta"] * 100.0, 4),
                train_grid0_joint=post["train_selection"]["candidates"]["grid0"]["joint"],
                train_grid4_joint=post["train_selection"]["candidates"]["grid4"]["joint"],
                held_adaptive_rev2=post["arms"]["adaptive"]["rev2"],
                held_shuffle_rev2=post["arms"]["shuffle"]["rev2"],
                held_grid0_rev2=post["arms"]["grid0"]["rev2"],
                held_grid1_rev2=post["arms"]["grid1"]["rev2"],
                held_grid2_rev2=post["arms"]["grid2"]["rev2"],
                held_grid3_rev2=post["arms"]["grid3"]["rev2"],
                held_grid4_rev2=post["arms"]["grid4"]["rev2"],
                held_constant_rev2=post["arms"]["constant"]["rev2"],
                held_wrong_target_rev2=post["arms"]["wrong_target"]["rev2"],
                held_clean_rev2=post["arms"]["clean"]["rev2"],
                dir_step32_l2=dck.get("32"),
                dir_step64_l2=dck.get("64"),
                frozen_lens_l2=pdiv.get("frozen_lens_l2"),
                constant_params_l2=pdiv.get("constant_params_l2"),
                adaptive_params_l2=pdiv.get("adaptive_params_l2"),
                post_adap_flips=post["held_logit_diagnostics"]["adaptive"].get("flips_total"),
                post_g0_flips=post["held_logit_diagnostics"]["grid0"].get("flips_total"),
                post_g4_flips=post["held_logit_diagnostics"]["grid4"].get("flips_total"),
                post_adap_logit_l2=post["held_logit_diagnostics"]["adaptive"].get("logit_l2_diff"),
                pre_logit_amp=amp_pre.get("adaptive_logit_l2_per_l2"),
                post_logit_amp=amp_post.get("adaptive_logit_l2_per_l2"),
                post_lens_amp=amp_post.get("frozen_lens_l2_per_l2"),
                max_geometry_err=max_geom,
                max_chord0_err=max_c0,
                max_chord1_err=max_c1,
            )
        )
    (out_results / "all_fits_table.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    if rows:
        cols = list(rows[0].keys())
        csv_lines = [",".join(cols)]
        for r in rows:
            csv_lines.append(",".join("" if r[c] is None else str(r[c]) for c in cols))
        (out_results / "all_fits_table.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")


def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    d_tw = summary["displacement"]["teacher_weights"]
    d_px = summary["displacement"]["prefix_states"]
    lines = [
        "# BPD-NR02: Numerical Perturbation Amplification Results (Root 1262410)",
        "",
        f"- **Scope**: `{summary['scope']}` (exposed root `{summary['root_seed']}` engineering diagnostic only).",
        f"- **Device**: `{summary['device']}` (`{summary['gpu']}`), completed `{summary['completed_fits']}/{summary['total_fits']}` fits.",
        "- **Confirmation status**: **SEALED**. Original GPU04 scientific verdict (`PILOT_EFFECT_BELOW_FLOOR`, BLOCKED) remains unchanged.",
        "",
        "## Observed Displacement Delta = B - A",
        "",
        f"- **Teacher weights** (`6/11` active tensors): `||Delta||_2 = {d_tw['total_l2']:.6e}`, `max_abs = {d_tw['total_max_abs']:.6e}`, relative `L2 = {d_tw['rel_total_l2']:.6e}`.",
        f"- **Prefix H/L states** (`4/4` active tensors): `||Delta||_2 = {d_px['total_l2']:.6e}`, `max_abs = {d_px['total_max_abs']:.6e}`, relative `L2 = {d_px['rel_total_l2']:.6e}`.",
        "",
        "## Phase 1: Shared-Checkpoint GPU Controls (12 fits)",
        "",
        "| Condition | Synthetic? | Repeats Exact? | Selected Static | Adaptive | Grid0 | Grid4 | Primary (pp) | Pre-refit Primary (pp) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cond, info in summary["phase1_controls"].items():
        pre_s = f"{info['pre_refit_primary_pp']['mean']:+.4f}" if info["pre_refit_primary_pp"]["mean"] is not None else "ref"
        lines.append(
            f"| `{cond}` | {info['synthetic_diagnostic']} | {info['exact_repeat_frozen_lens']} | "
            f"`{info['selected_fixed'][0]}` | {info['adaptive_rev2'][0]}/128 | "
            f"{info['grid0_rev2'][0]}/128 | {info['grid4_rev2'][0]}/128 | "
            f"{info['primary_pp']['mean']:+.4f} | {pre_s} |"
        )

    lines += ["", "## Phase 2 & 3: Perturbation Landscape and Decomposition", ""]
    for fam in FAMILIES:
        lines.append(f"### Family: `{fam}`")
        lines.append("")
        lines.append("| Scale | Realized L2 | Meas Pre Primary (pp) | Meas Post Primary (pp) | Meas Sel | Rand Post Median (pp) | Rand Sel Switch % | Rec Fwd (pp) | Opt Div (pp) | Sel Amp (pp) |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for sc in SCALES:
            row = summary["phase2_landscape"].get(fam, {}).get(SCALE_TAGS[sc])
            if not row:
                continue
            m = row["measured"]
            r = row["random"]
            l2 = m["realized_l2"]["mean"] if m else r["realized_l2"]["mean"]
            mp_pre = f"{m['pre_primary_pp']['mean']:+.2f}" if m and m["pre_primary_pp"]["mean"] is not None else "n/a"
            mp_post = f"{m['post_primary_pp']['mean']:+.2f}" if m and m["post_primary_pp"]["mean"] is not None else "n/a"
            msel = next(iter(m["selected_counts"])) if m and m.get("selected_counts") else "n/a"
            rp_med = f"{r['post_primary_pp']['median']:+.2f}" if r and r["post_primary_pp"]["median"] is not None else "n/a"
            rsw = f"{r['selection_switch_rate']*100:.1f}%" if r and "selection_switch_rate" in r else "n/a"
            dec = m["decomposition_pp"] if m else None
            rf = f"{dec['recurrent_forward']['mean']:+.2f}" if dec and dec["recurrent_forward"]["mean"] is not None else "n/a"
            od = f"{dec['optimizer_induced']['mean']:+.2f}" if dec and dec["optimizer_induced"]["mean"] is not None else "n/a"
            sa = f"{dec['baseline_selection']['mean']:+.2f}" if dec and dec["baseline_selection"]["mean"] is not None else "n/a"
            lines.append(f"| {sc:g}x | {l2:.3e} | {mp_pre} | {mp_post} | `{msel}` | {rp_med} | {rsw} | {rf} | {od} | {sa} |")
        tr = summary["behavioral_transitions"].get(fam, {})
        lines.append("")
        lines.append(f"- Transitions (`{fam}`): `{json.dumps(tr)}`")
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path, help="Completed NR02 run directory containing receipt.json and fits/")
    p.add_argument("--out-results", type=Path, required=True, help="Output directory for SUMMARY.json and RESULTS.md")
    p.add_argument("--out-plots", type=Path, required=True, help="Output directory for SVG plots")
    args = p.parse_args()

    args.out_results.mkdir(parents=True, exist_ok=True)
    args.out_plots.mkdir(parents=True, exist_ok=True)

    fits = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((args.run_dir / "fits").glob("*.json"))]
    fits_by_id = {f["fit_id"]: f for f in fits}

    summary = summarize_run(args.run_dir)
    (args.out_results / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_all_fits_table(fits, args.out_results)
    write_markdown_report(summary, args.out_results / "RESULTS.md")

    plot_phase1_controls(summary, args.out_plots / "phase1_controls.svg")
    plot_perturbation_response(summary, args.out_plots / "perturbation_response_curves.svg")
    plot_amplification_decomposition(summary, args.out_plots / "amplification_decomposition.svg")
    plot_stage_amplification(summary, args.out_plots / "stage_amplification_ratios.svg")
    plot_optimizer_bifurcation(fits_by_id, args.out_plots / "optimizer_bifurcation_trajectory.svg")

    manifest = {
        "experiment_id": "BPD-NR02",
        "files": {
            str(p.relative_to(args.out_results.parent)): dict(bytes=p.stat().st_size, sha256=file_sha256(p))
            for p in sorted([*args.out_results.glob("*"), *args.out_plots.glob("*.svg")])
            if p.is_file()
        },
    }
    (args.out_results / "ANALYSIS_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote NR02 analysis to {args.out_results} and plots to {args.out_plots}", flush=True)


if __name__ == "__main__":
    main()
