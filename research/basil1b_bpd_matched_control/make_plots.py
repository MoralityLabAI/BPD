"""Pure-stdlib SVG figure generator for the Basil-1B Baseline Audit & Matched-Control BPD experiment.

Generates three publication-grade SVG figures under `research/basil1b_bpd_matched_control/plots/`:
  1. `fig1_part1_retention_audit.svg`    : Part 1 Base vs. CodaGuard frozen BF16 accuracy, unfinished rate & rep rate.
  2. `fig2_part2_testA_patching_vs_b4.svg`: Part 2 Test A core-boundary patching (BPD vs. B4 shams & random source + clean corruption).
  3. `fig3_part2_testB_visit_protection.svg`: Part 2 Test B matched-control visit protection (Retention KL drift vs. Adaptation gain).
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

BUNDLE_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = BUNDLE_DIR / "receipts"
PLOTS_DIR = BUNDLE_DIR / "plots"


def _esc(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _save_svg(path: Path, svg: str) -> None:
    ET.fromstring(svg)  # Validate well-formed XML before saving!
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")


def plot_part1_retention_audit() -> Path | None:
    p = RECEIPTS_DIR / "part1_comparison_summary.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    pc = d["paired_comparison"]
    benches = ["gsm8k", "math500", "humaneval", "mbpp"]
    labels = ["GSM8K", "MATH-500", "HumanEval", "MBPP"]
    pub_refs = {"gsm8k": 71.6, "math500": 47.6, "humaneval": 42.7, "mbpp": 37.0}
    n_per = int(pc["gsm8k"]["n"])

    W, H = 960, 440
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="32" y="34" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">'
        'Part 1: Frozen BF16 Retention &amp; Corpus-Harm Audit (Base vs. CodaGuard-1400tps)</text>',
        f'<text x="32" y="54" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="12">'
        f'Stratified deterministic slice (N={n_per}/benchmark = {4*n_per} tasks/model), '
        f'BF16 no-quantization, fixed deterministic gated_of decoder</text>',
    ]

    # Left panel: Exact accuracy (%) vs Published H200 reference markers
    px, py, pw, ph = 56, 90, 440, 270
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#1e293b" stroke="#334155"/>')
    parts.append(f'<text x="{px+12}" y="{py+22}" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600">Verified Exact Accuracy (%)</text>')

    y0, y1 = py + ph - 36, py + 44
    for pct in (0, 25, 50, 75, 100):
        yy = y0 - (pct / 100.0) * (y0 - y1)
        parts.append(f'<line x1="{px+38}" y1="{yy:.1f}" x2="{px+pw-16}" y2="{yy:.1f}" stroke="#334155" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{px+32}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="10">{pct}</text>')

    gw = (pw - 64) / 4.0
    bw = 26.0
    for i, (bk, lbl) in enumerate(zip(benches, labels)):
        pb = pc[bk]
        v_base = float(pb["base_acc_pct"])
        v_post = float(pb["post_acc_pct"])
        v_ref = pub_refs[bk]
        cx = px + 46 + i * gw + gw * 0.5

        for val, dx, col in ((v_base, -bw - 3, "#38bdf8"), (v_post, 3, "#f97316")):
            bh = (val / 100.0) * (y0 - y1)
            by = y0 - bh
            parts.append(f'<rect x="{cx+dx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(bh,1):.1f}" rx="3" fill="{col}"/>')
            parts.append(f'<text x="{cx+dx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="10">{val:.1f}</text>')

        # Published base ref tick
        yr = y0 - (v_ref / 100.0) * (y0 - y1)
        parts.append(f'<line x1="{cx-bw-6:.1f}" y1="{yr:.1f}" x2="{cx+bw+6:.1f}" y2="{yr:.1f}" stroke="#eab308" stroke-width="2" stroke-dasharray="4,2"/>')
        parts.append(f'<text x="{cx:.1f}" y="{y0+18:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="11">{lbl}</text>')

    # Right panel: Unfinished rate & 4-gram repetition rate (%)
    rx, ry, rw, rh = 520, 90, 408, 270
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#1e293b" stroke="#334155"/>')
    parts.append(f'<text x="{rx+12}" y="{ry+22}" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600">Unfinished-Answer &amp; 4-Gram Rep Rates (%)</text>')

    max_harm = max(
        25.0,
        max(
            max(
                float(pc[bk]["base_unfinished_pct"]),
                float(pc[bk]["post_unfinished_pct"]),
                float(pc[bk]["base_ngram4_rep_pct"]),
                float(pc[bk]["post_ngram4_rep_pct"]),
            )
            for bk in benches
        ) * 1.2,
    )
    gw2 = (rw - 64) / 4.0
    bw2 = 16.0
    for pct_frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y0 - pct_frac * (y0 - y1)
        parts.append(f'<line x1="{rx+38}" y1="{yy:.1f}" x2="{rx+rw-14}" y2="{yy:.1f}" stroke="#334155" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{rx+32}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="10">{max_harm*pct_frac:.0f}</text>')

    for i, (bk, lbl) in enumerate(zip(benches, labels)):
        pb = pc[bk]
        vals = [
            (float(pb["base_unfinished_pct"]), -2 * bw2 - 3, "#38bdf8"),
            (float(pb["post_unfinished_pct"]), -bw2 - 1, "#f97316"),
            (float(pb["base_ngram4_rep_pct"]), 1, "#818cf8"),
            (float(pb["post_ngram4_rep_pct"]), bw2 + 3, "#fb7185"),
        ]
        cx = rx + 46 + i * gw2 + gw2 * 0.5
        for val, dx, col in vals:
            bh = (val / max_harm) * (y0 - y1)
            by = y0 - bh
            parts.append(f'<rect x="{cx+dx:.1f}" y="{by:.1f}" width="{bw2:.1f}" height="{max(bh,1):.1f}" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{y0+18:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="11">{lbl}</text>')

    # Legend bar
    ly = 392
    leg = [
        ("#38bdf8", "Base (Rhine-AI/basil-1b)"),
        ("#f97316", "CodaGuard-1400tps (Coda-only +11.3% Fro)"),
        ("#eab308", "Published Base Ref (dashed)"),
        ("#818cf8", "Base 4-gram Rep"),
        ("#fb7185", "CodaGuard 4-gram Rep"),
    ]
    lx = 56
    for col, text in leg:
        parts.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+17}" y="{ly}" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="11">{_esc(text)}</text>')
        lx += 16 + len(text) * 6.3 + 16
    parts.append("</svg>")

    out = PLOTS_DIR / "fig1_part1_retention_audit.svg"
    _save_svg(out, "\n".join(parts))
    return out


def plot_part2_testA() -> Path | None:
    p = RECEIPTS_DIR / "part2_testA_core_patching_receipt.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    arms = [
        ("corrupted_noop", "Corrupted\nNo-Op", "#64748b"),
        ("bpd_selected_patch", "BPD Patch\n(rank-16)", "#22c55e"),
        ("b4_sham_1", "B4 Sham 1\n(orth)", "#f59e0b"),
        ("b4_sham_2", "B4 Sham 2\n(orth)", "#fbbf24"),
        ("b4_sign_reversed", "BPD\nSign-Rev", "#ef4444"),
        ("random_source_control", "Random\nSource", "#a855f7"),
    ]
    W, H = 960, 450
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="32" y="34" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">'
        'Part 2 Test A: Core-Boundary Causal Patching vs. Frobenius-Matched B4 Shams (N=64 Roots)</text>',
        f'<text x="32" y="54" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="12">'
        f'Native Basil-1B BF16, CPU-offloaded activations, visits={d["fit_selected_visits"]}, '
        f'rank k={d["rank_k"]}, peak VRAM={d["peak_vram_allocated_mib"]:.0f} MiB</text>',
    ]

    # Left: Exact correct-cell accuracy (%) & recovery (pp)
    px, py, pw, ph = 48, 86, 460, 290
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#1e293b" stroke="#334155"/>')
    parts.append(f'<text x="{px+12}" y="{py+22}" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600">Target-Cell Exact Accuracy (%) Across 64 Roots</text>')
    y0, y1 = py + ph - 46, py + 44
    for pct in (0, 25, 50, 75, 100):
        yy = y0 - (pct / 100.0) * (y0 - y1)
        parts.append(f'<line x1="{px+38}" y1="{yy:.1f}" x2="{px+pw-14}" y2="{yy:.1f}" stroke="#334155" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{px+32}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="10">{pct}</text>')

    arms_d = d["arm_summary_64_roots"]
    gw = (pw - 56) / len(arms)
    bw = 42.0
    for i, (ak, lbl, col) in enumerate(arms):
        s = arms_d[ak]
        val = float(s["clean_cell_acc_pct"])
        cx = px + 44 + i * gw + gw * 0.5
        bh = (val / 100.0) * (y0 - y1)
        by = y0 - bh
        parts.append(f'<rect x="{cx-bw/2:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(bh,1):.1f}" rx="4" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{by-6:.1f}" text-anchor="middle" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="10" font-weight="600">{val:.1f}%</text>')
        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{y0+16+li*13:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="10">{_esc(line)}</text>')

    # Right: Log-prob margin gain & induced clean corruption
    rx, ry, rw, rh = 526, 86, 396, 290
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#1e293b" stroke="#334155"/>')
    parts.append(f'<text x="{rx+12}" y="{ry+22}" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600">Mean Log-Prob Margin Gain (Clean vs. Corr)</text>')

    m_vals = [float(arms_d[ak]["mean_margin_gain"]) for ak, _, _ in arms[1:]]
    m_abs = max(0.30, max(abs(v) for v in m_vals) * 1.25)
    ymid = (y0 + y1) * 0.5
    parts.append(f'<line x1="{rx+44}" y1="{ymid:.1f}" x2="{rx+rw-14}" y2="{ymid:.1f}" stroke="#64748b" stroke-width="1.5"/>')
    for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
        yy = ymid - frac * (y0 - y1) * 0.45
        parts.append(f'<text x="{rx+38}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="10">{frac*m_abs:+.2f}</text>')

    gw2 = (rw - 60) / len(arms[1:])
    bw2 = 40.0
    for i, (ak, lbl, col) in enumerate(arms[1:]):
        s = arms_d[ak]
        mv = float(s["mean_margin_gain"])
        cx = rx + 48 + i * gw2 + gw2 * 0.5
        bh = (abs(mv) / m_abs) * (y0 - y1) * 0.45
        by = (ymid - bh) if mv >= 0 else ymid
        parts.append(f'<rect x="{cx-bw2/2:.1f}" y="{by:.1f}" width="{bw2:.1f}" height="{max(bh,1):.1f}" rx="4" fill="{col}"/>')
        ty = (by - 5) if mv >= 0 else (by + bh + 12)
        parts.append(f'<text x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="10" font-weight="600">{mv:+.3f}</text>')
        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{y0+16+li*13:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="10">{_esc(line)}</text>')

    # Footer receipt line
    em = d.get("evalmath_strict_preflight", {})
    v_cell = em.get("cell_recovery", {}).get("verdict", "N/A")
    v_mrg = em.get("margin_prob", {}).get("verdict", "N/A")
    bpd_corr = float(arms_d["bpd_selected_patch"]["induced_clean_corruption_pp"])
    b4_corr = float(arms_d["b4_sham_1"]["induced_clean_corruption_pp"])
    parts.append(
        f'<text x="48" y="418" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="11">'
        f'EvalMath strict preflight (bc45006d, Holm=2): cell_recovery={_esc(v_cell)} | margin_prob={_esc(v_mrg)} | '
        f'Clean-run induced corruption: BPD={bpd_corr:.2f}pp vs B4={b4_corr:.2f}pp</text>'
    )
    parts.append("</svg>")
    out = PLOTS_DIR / "fig2_part2_testA_patching_vs_b4.svg"
    _save_svg(out, "\n".join(parts))
    return out


def plot_part2_testB() -> Path | None:
    p = RECEIPTS_DIR / "part2_testB_visit_protection_receipt.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    arms = [
        ("bpd_visit_kl", "BPD Visits\n+ KL", "#22c55e"),
        ("random_all_visit_kl", "Random-All\n+ KL", "#f59e0b"),
        ("uniform_all_visit_kl", "Uniform-All\n+ KL", "#38bdf8"),
        ("unprotected_baseline", "Unprotected\nLoRA", "#ef4444"),
    ]
    W, H = 960, 440
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="32" y="34" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">'
        'Part 2 Test B: Matched-Control Visit Protection on Native Basil-1B (4 Arms x 3 Seeds)</text>',
        f'<text x="32" y="54" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="12">'
        f'Offline top-64+tail KL cache (0 dual-model VRAM), rank-4 core LoRA, CPU-offloaded Adam, '
        f'peak train VRAM={d["overall_peak_train_alloc_mib"]:.0f} MiB</text>',
    ]

    # Left: Held-out Retention KL Drift (lower is better!)
    px, py, pw, ph = 48, 86, 420, 280
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#1e293b" stroke="#334155"/>')
    parts.append(f'<text x="{px+12}" y="{py+22}" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600">Held-Out Retention KL Drift (Lower = Better Retention)</text>')
    y0, y1 = py + ph - 46, py + 44
    max_kl = max(0.05, max(float(d["arm_summary"][ak]["mean_ret_kl_drift"]) for ak, _, _ in arms) * 1.25)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y0 - frac * (y0 - y1)
        parts.append(f'<line x1="{px+48}" y1="{yy:.1f}" x2="{px+pw-14}" y2="{yy:.1f}" stroke="#334155" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{px+42}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="10">{max_kl*frac:.3f}</text>')

    gw = (pw - 64) / len(arms)
    bw = 48.0
    for i, (ak, lbl, col) in enumerate(arms):
        val = float(d["arm_summary"][ak]["mean_ret_kl_drift"])
        cx = px + 52 + i * gw + gw * 0.5
        bh = (val / max_kl) * (y0 - y1)
        by = y0 - bh
        parts.append(f'<rect x="{cx-bw/2:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(bh,1):.1f}" rx="4" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{by-6:.1f}" text-anchor="middle" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="10" font-weight="600">{val:.4f}</text>')
        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{y0+16+li*13:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="10">{_esc(line)}</text>')

    # Right: Retention vs Adaptation Token Accuracy (%)
    rx, ry, rw, rh = 492, 86, 428, 280
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#1e293b" stroke="#334155"/>')
    parts.append(f'<text x="{rx+12}" y="{ry+22}" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600">Held-Out Token Accuracy (%): Retention vs. Adaptation</text>')
    for pct in (0, 25, 50, 75, 100):
        yy = y0 - (pct / 100.0) * (y0 - y1)
        parts.append(f'<line x1="{rx+40}" y1="{yy:.1f}" x2="{rx+rw-14}" y2="{yy:.1f}" stroke="#334155" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{rx+34}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="10">{pct}</text>')

    gw2 = (rw - 56) / len(arms)
    bw2 = 24.0
    for i, (ak, lbl, col) in enumerate(arms):
        s = d["arm_summary"][ak]
        vr = float(s["mean_ret_tok_acc_pct"])
        va = float(s["mean_adapt_tok_acc_pct"])
        cx = rx + 46 + i * gw2 + gw2 * 0.5
        for val, dx, c2 in ((vr, -bw2 - 2, "#38bdf8"), (va, 2, "#22c55e")):
            bh = (val / 100.0) * (y0 - y1)
            by = y0 - bh
            parts.append(f'<rect x="{cx+dx:.1f}" y="{by:.1f}" width="{bw2:.1f}" height="{max(bh,1):.1f}" rx="3" fill="{c2}"/>')
            parts.append(f'<text x="{cx+dx+bw2/2:.1f}" y="{by-5:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="9">{val:.1f}</text>')
        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{y0+16+li*13:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="10">{_esc(line)}</text>')

    pc = d["paired_contrasts"]["primary_bpd_vs_random_all_visit_kl"]
    parts.append(
        f'<text x="48" y="408" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="11">'
        f'Primary contrast (BPD vs. Random-All + matched KL): delta_KL={pc["delta_ret_kl_drift_lower_is_better"]:+.5f} '
        f'({pc["seeds_lower_kl_drift"]}/{pc["n_seeds"]} seeds lower drift) | '
        f'delta_combined_tok={pc["delta_combined_tok_pp"]:+.2f} pp | delta_combined_exact={pc["delta_combined_exact_pp"]:+.2f} pp</text>'
    )
    parts.append("</svg>")
    out = PLOTS_DIR / "fig3_part2_testB_visit_protection.svg"
    _save_svg(out, "\n".join(parts))
    return out


def main() -> None:
    made = []
    for fn in (plot_part1_retention_audit, plot_part2_testA, plot_part2_testB):
        out = fn()
        if out is not None:
            made.append(str(out.name))
    print("PLOTS_GENERATED:", made)


if __name__ == "__main__":
    main()
