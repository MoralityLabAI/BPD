"""Publication-grade pure-stdlib SVG figure generator for BPD-TRIAD-CL-01."""
from __future__ import annotations

import json
import xml.sax.saxutils as sax
from pathlib import Path
from typing import Any

BUNDLE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BUNDLE_DIR / "results"
PLOTS_DIR = BUNDLE_DIR / "plots"


def _esc(s: str) -> str:
    return sax.escape(str(s))


def _svg_wrap(w: int, h: int, body: list[str], title: str) -> str:
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'  <title>{_esc(title)}</title>\n'
        f'  <style>\n'
        f'    .bg {{ fill: #0d1117; }}\n'
        f'    .panel {{ fill: #161b22; stroke: #30363d; stroke-width: 1.2; rx: 8; }}\n'
        f'    .title {{ fill: #f0f6fc; font-family: "Segoe UI", Arial, sans-serif; font-size: 16px; font-weight: 700; }}\n'
        f'    .subtitle {{ fill: #8b949e; font-family: "Segoe UI", Arial, sans-serif; font-size: 11.5px; }}\n'
        f'    .label {{ fill: #c9d1d9; font-family: "Segoe UI", Arial, sans-serif; font-size: 11px; }}\n'
        f'    .val {{ fill: #f0f6fc; font-family: Consolas, monospace; font-size: 10.5px; font-weight: 600; }}\n'
        f'    .grid {{ stroke: #21262d; stroke-width: 1; }}\n'
        f'    .axis {{ stroke: #484f58; stroke-width: 1.2; }}\n'
        f'  </style>\n'
        f'  <rect class="bg" x="0" y="0" width="{w}" height="{h}"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def build_fig1_cpu_64root() -> Path:
    rec = json.loads((RESULTS_DIR / "track1_cpu_64root_receipt.json").read_text(encoding="utf-8"))
    arms = rec["arm_summary"]
    ordered = [
        ("dose_matched_sham_0", "Dose-Matched Sham", "#6e7681"),
        ("frozen_stage1", "Frozen Stage-1 Base", "#8b949e"),
        ("triadic_wrong_state_gate", "Wrong-State Gate (ctrl)", "#da3633"),
        ("naive_seq_direct", "Naive Seq Direct", "#f85149"),
        ("triadic_stale_gate_eval", "Stale Gate g(h0) Eval", "#d29922"),
        ("triadic_fixed_gate", "Fixed Gate m=0.5", "#e3b341"),
        ("noisy_ungated_teacher", "Noisy Ungated Teacher", "#f0883e"),
        ("triadic_stale_gate_train", "Stale Gate g(h0) Train", "#db6d28"),
        ("anchored_latent_naive", "Anchored Latent Naive", "#58a6ff"),
        ("triadic_live_weight_kccl", "Weight-Space KCCL", "#388bfd"),
        ("triadic_live_kccl", "Triadic Live + Latent KCCL", "#3fb950"),
    ]
    w, h = 920, 500
    body = [
        f'  <text class="title" x="24" y="34">BPD-TRIAD-CL-01 Track 1: 64 Independent Roots — Triadic Gate + Pulled-Back Latent KCCL</text>',
        f'  <text class="subtitle" x="24" y="54">3-Stage Sequential Continual Learning (Zero Replay) | EvalMath bc45006d: Primary +31.74 pp &gt; 24.31 pp Floor &amp; Gate-Matched +16.12 pp &gt; 12.50 pp Floor (SEAL_FRESH_CONFIRMATION)</text>',
        f'  <rect class="panel" x="20" y="68" width="880" height="412" rx="8"/>',
    ]
    x0, y0, pw = 230, 108, 560
    row_h = 31
    # Grid lines 0..100%
    for pct in (0, 20, 40, 60, 80, 100):
        gx = x0 + (pct / 100.0) * pw
        body.append(f'  <line class="grid" x1="{gx:.1f}" y1="{y0 - 12}" x2="{gx:.1f}" y2="{y0 + len(ordered)*row_h}"/>')
        body.append(f'  <text class="subtitle" x="{gx:.1f}" y="{y0 + len(ordered)*row_h + 18}" text-anchor="middle">{pct}%</text>')

    for i, (k, label, col) in enumerate(ordered):
        if k not in arms:
            continue
        ry = y0 + i * row_h
        m_val = float(arms[k]["mean_all_pct"])
        s1_val = float(arms[k]["s1_ret_pct"])
        bw = (m_val / 100.0) * pw
        s1_x = x0 + (s1_val / 100.0) * pw
        body.append(f'  <text class="label" x="{x0 - 10}" y="{ry + 16}" text-anchor="end">{_esc(label)}</text>')
        body.append(f'  <rect x="{x0}" y="{ry + 3}" width="{bw:.1f}" height="18" rx="3" fill="{col}" opacity="0.88"/>')
        # Diamond marker for Stage-1 retention!
        body.append(f'  <polygon points="{s1_x:.1f},{ry+4} {s1_x+6:.1f},{ry+12} {s1_x:.1f},{ry+20} {s1_x-6:.1f},{ry+12}" fill="#f0f6fc" stroke="#0d1117" stroke-width="1"/>')
        body.append(f'  <text class="val" x="{x0 + pw + 12}" y="{ry + 16}">{m_val:5.1f}% (S1:{s1_val:4.1f}%)</text>')

    # Legend
    body.append(f'  <rect x="230" y="79" width="12" height="10" rx="2" fill="#3fb950"/>')
    body.append(f'  <text class="subtitle" x="247" y="88">Bar = 3-Stage Mean Accuracy (S1+S2+S3)</text>')
    body.append(f'  <polygon points="495,79 501,84 495,89 489,84" fill="#f0f6fc"/>')
    body.append(f'  <text class="subtitle" x="508" y="88">Diamond = Stage-1 Retention (after S2 &amp; S3)</text>')

    out = PLOTS_DIR / "fig1_cpu_64root_triadic_kccl.svg"
    out.write_text(_svg_wrap(w, h, body, "Track 1 64-Root Triadic KCCL Continual Learning"), encoding="utf-8")
    return out


def build_fig2_teacher_harvest() -> Path | None:
    p = RESULTS_DIR / "track2_teacher_dialogue_receipt.json"
    if not p.exists():
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    pe = rec["per_eval"]
    doms = [
        ("storyworld_hidden_state", "Stage 1: Storyworld\n(think=True)"),
        ("algorithmic_fsm_nothink", "Stage 2: FSM\n(think=False)"),
        ("boolean_world_repair", "Stage 3: Disjoint Bool\n(minimal-flip)"),
        ("lean_proof_step", "Stage 4: Live Lean 4\n(lean.exe in-the-loop)"),
    ]
    w, h = 860, 420
    body = [
        f'  <text class="title" x="24" y="34">BPD-TRIAD-CL-01 Track 2: Live Verifier-Gated Inkling-2-Mini Teacher Dialogue ($0.00 Free Tier)</text>',
        f'  <text class="subtitle" x="24" y="54">Total: {rec["final_verified_accept"]}/{rec["total_items"]} verified ({rec["final_verified_rate_pct"]:.1f}%) | Turn-1 Accept: {rec["turn1_accept"]} | Turn-2 Repaired: {rec["turn2_repaired"]}/{rec["turn2_attempted"]} | Ungated Control Clean Rate: {rec["ungated_control_verified_rate_pct"]:.1f}%</text>',
        f'  <rect class="panel" x="20" y="68" width="820" height="332" rx="8"/>',
    ]
    base_y, chart_h = 330, 210
    for pct in (0, 25, 50, 75, 100):
        gy = base_y - (pct / 100.0) * chart_h
        body.append(f'  <line class="grid" x1="75" y1="{gy:.1f}" x2="810" y2="{gy:.1f}"/>')
        body.append(f'  <text class="subtitle" x="66" y="{gy + 4:.1f}" text-anchor="end">{pct}%</text>')

    slot_w = 175
    for i, (k, lbl) in enumerate(doms):
        if k not in pe:
            continue
        d = pe[k]
        n = max(1, d["n_items"])
        t1_h = (d["turn1_accept"] / n) * chart_h
        t2_h = (d["turn2_repaired"] / n) * chart_h
        rej_h = (d["rejected"] / n) * chart_h
        bx = 115 + i * slot_w
        bw = 74
        # Stacked Turn-1 Accept (green), Turn-2 Repaired (blue), Rejected (red)
        body.append(f'  <rect x="{bx}" y="{base_y - t1_h:.1f}" width="{bw}" height="{t1_h:.1f}" fill="#3fb950"/>')
        if t2_h > 0:
            body.append(f'  <rect x="{bx}" y="{base_y - t1_h - t2_h:.1f}" width="{bw}" height="{t2_h:.1f}" fill="#58a6ff"/>')
        if rej_h > 0:
            body.append(f'  <rect x="{bx}" y="{base_y - t1_h - t2_h - rej_h:.1f}" width="{bw}" height="{rej_h:.1f}" fill="#f85149"/>')
        body.append(
            f'  <text class="val" x="{bx + bw/2:.1f}" y="{base_y - chart_h - 10:.1f}" text-anchor="middle">'
            f'{d["final_verified_accept"]}/{n} ({d["final_verified_rate_pct"]:.0f}%)</text>'
        )
        lines = lbl.split("\n")
        for li, ltxt in enumerate(lines):
            body.append(f'  <text class="label" x="{bx + bw/2:.1f}" y="{base_y + 18 + li*15}" text-anchor="middle">{_esc(ltxt)}</text>')

    # Legend
    leg = [("#3fb950", "Turn-1 Verifier Accept"), ("#58a6ff", "Turn-2 Verifier-Feedback Repaired"), ("#f85149", "Rejected")]
    lx = 110
    for col, txt in leg:
        body.append(f'  <rect x="{lx}" y="84" width="12" height="12" rx="2" fill="{col}"/>')
        body.append(f'  <text class="subtitle" x="{lx + 18}" y="94">{_esc(txt)}</text>')
        lx += 235

    out = PLOTS_DIR / "fig2_teacher_dialogue_harvest.svg"
    out.write_text(_svg_wrap(w, h, body, "Track 2 Inkling-2-Mini Verifier-Gated Teacher Dialogue"), encoding="utf-8")
    return out


def _heat_color(val: float) -> str:
    # Map cosine [-1, 1] cleanly onto deep blue -> slate -> emerald
    v = max(-1.0, min(1.0, val))
    if v >= 0:
        r = int(22 + (63 - 22) * v)
        g = int(40 + (185 - 40) * v)
        b = int(55 + (80 - 55) * v)
    else:
        a = -v
        r = int(22 + (218 - 22) * a)
        g = int(40 + (54 - 40) * a)
        b = int(55 + (51 - 55) * a)
    return f"rgb({r},{g},{b})"


def build_fig3_native_loop_gram_and_cl() -> Path | None:
    gram_p = RESULTS_DIR / "track3_bridge_and_loop_gram.json"
    if not gram_p.exists():
        return None
    gram_rec = json.loads(gram_p.read_text(encoding="utf-8"))
    lg = gram_rec["nan_theta03_basil_loop_gram"]
    cos_4x4 = lg["loop_4x4_cosine"]

    eval_files = [
        ("frozen_base", "Frozen Basil-1B", "#8b949e"),
        ("dose_matched_random_sham", "Random Theta Sham", "#6e7681"),
        ("seq_direct_adamw", "Seq Direct AdamW", "#f85149"),
        ("seq_theta_naive", "Seq Theta Naive", "#58a6ff"),
        ("seq_kccl_theta_triadic_ungated", "KCCL+Theta+Triad (Ungated)", "#f0883e"),
        ("seq_kccl_theta_triadic_teacher", "KCCL+Theta+Triad (Teacher)", "#3fb950"),
    ]
    loaded_evals = []
    for key, label, col in eval_files:
        ep = RESULTS_DIR / f"track3_eval_{key}.json"
        if ep.exists():
            loaded_evals.append((key, label, col, json.loads(ep.read_text(encoding="utf-8"))))

    w, h = 980, 460
    body = [
        f'  <text class="title" x="24" y="34">Track 3 Native Rhine-AI/basil-1b (1.0B, C5^4): 4-Loop Gradient Gram &amp; Sequential Continual Learning</text>',
        f'  <text class="subtitle" x="24" y="54">NAN-THETA-03 Tied Sum Rel-Err = {lg["exact_tied_sum_rel_err"]:.2e} | Optimal Loop Rank Allocation (r=16): {lg["nan_theta03_opt_loop_ranks_r16"]} | Zero Replay across S1-&gt;S2-&gt;S3</text>',
        f'  <rect class="panel" x="20" y="68" width="350" height="372" rx="8"/>',
        f'  <rect class="panel" x="386" y="68" width="574" height="372" rx="8"/>',
        f'  <text class="label" x="195" y="94" text-anchor="middle" font-weight="700">Basil-1B layers.6.attn_out 4x4 Loop Cosine</text>',
        f'  <text class="label" x="673" y="94" text-anchor="middle" font-weight="700">Held-Out 3-Stage CL Mean vs Untouched Guardrails</text>',
    ]
    # Left panel: 4x4 heatmap
    hx0, hy0, cell = 82, 120, 62
    for i in range(4):
        body.append(f'  <text class="label" x="{hx0 + i*cell + cell/2:.1f}" y="{hy0 - 8}" text-anchor="middle">L{i}</text>')
        body.append(f'  <text class="label" x="{hx0 - 12}" y="{hy0 + i*cell + cell/2 + 4:.1f}" text-anchor="end">L{i}</text>')
        for j in range(4):
            v = float(cos_4x4[i][j])
            body.append(f'  <rect x="{hx0 + j*cell}" y="{hy0 + i*cell}" width="{cell-3}" height="{cell-3}" rx="4" fill="{_heat_color(v)}"/>')
            body.append(f'  <text class="val" x="{hx0 + j*cell + cell/2 - 1:.1f}" y="{hy0 + i*cell + cell/2 + 4:.1f}" text-anchor="middle">{v:.2f}</text>')
    body.append(f'  <text class="subtitle" x="195" y="395" text-anchor="middle">Mean off-diag |cos| = {lg["mean_offdiag_loop_cos"]:.3f} (distinct per-loop roles!)</text>')
    body.append(f'  <text class="subtitle" x="195" y="415" text-anchor="middle">Zero-anchor loss diff = {gram_rec["zero_anchor_loss_diff"]:.1e} | Max VRAM = {gram_rec["hardware_telemetry"]["max_vram_mib"]:.0f} MiB</text>')

    # Right panel: horizontal bars for CL Mean + Guardrail Mean
    bx0, by0, bpw = 585, 122, 275
    step_y = 48
    for pct in (0, 25, 50, 75, 100):
        gx = bx0 + (pct / 100.0) * bpw
        body.append(f'  <line class="grid" x1="{gx:.1f}" y1="{by0 - 8}" x2="{gx:.1f}" y2="{by0 + max(1, len(loaded_evals))*step_y}"/>')
        body.append(f'  <text class="subtitle" x="{gx:.1f}" y="{by0 + max(1, len(loaded_evals))*step_y + 14}" text-anchor="middle">{pct}%</text>')

    for idx, (key, label, col, ev) in enumerate(loaded_evals):
        ry = by0 + idx * step_y
        cl_m = float(ev["cl_mean_pct"])
        gd_m = float(ev["guardrail_mean_pct"]) if ev.get("guardrail_mean_pct") is not None else 0.0
        body.append(f'  <text class="label" x="{bx0 - 8}" y="{ry + 16}" text-anchor="end">{_esc(label)}</text>')
        body.append(f'  <rect x="{bx0}" y="{ry + 2}" width="{(cl_m/100.0)*bpw:.1f}" height="14" rx="3" fill="{col}"/>')
        body.append(f'  <rect x="{bx0}" y="{ry + 19}" width="{(gd_m/100.0)*bpw:.1f}" height="11" rx="2" fill="#a371f7" opacity="0.82"/>')
        body.append(f'  <text class="val" x="{bx0 + bpw + 8}" y="{ry + 13}">CL {cl_m:4.1f}%</text>')
        body.append(f'  <text class="subtitle" x="{bx0 + bpw + 8}" y="{ry + 28}">Gd {gd_m:4.1f}%</text>')

    body.append(f'  <rect x="420" y="418" width="12" height="10" rx="2" fill="#3fb950"/>')
    body.append(f'  <text class="subtitle" x="438" y="427">Top bar = Held-Out 3-Stage CL Mean (S1+S2+S3)</text>')
    body.append(f'  <rect x="705" y="418" width="12" height="10" rx="2" fill="#a371f7"/>')
    body.append(f'  <text class="subtitle" x="723" y="427">Bottom bar = Untouched Guardrails</text>')

    out = PLOTS_DIR / "fig3_native_basil_loop_gram_and_cl.svg"
    out.write_text(_svg_wrap(w, h, body, "Native Basil-1B Loop Gram and Sequential CL"), encoding="utf-8")
    return out


def build_fig4_triadic_gate_ablation() -> Path | None:
    modes = [
        ("live", "Live Gate g(h_t)", "#3fb950"),
        ("stale", "Stale Gate g(h_0)", "#d29922"),
        ("fixed", "Fixed Gate m=0.5", "#58a6ff"),
        ("wrong_state", "Wrong-State Gate", "#f85149"),
        ("off", "Triadic Off (Theta Only)", "#a371f7"),
    ]
    rows = []
    for m, lbl, col in modes:
        ep = RESULTS_DIR / (
            "track3_eval_seq_kccl_theta_triadic_teacher.json"
            if m == "live"
            else f"track3_gate_ablation_{m}.json"
        )
        if ep.exists():
            rows.append((m, lbl, col, json.loads(ep.read_text(encoding="utf-8"))))
    if not rows:
        return None

    w, h = 900, 400
    body = [
        f'  <text class="title" x="24" y="34">Track 3 Native Basil-1B: Exact Same-Checkpoint Triadic Gate Causal Ablation (NAN-THETA-01)</text>',
        f'  <text class="subtitle" x="24" y="54">Identical trained weights &amp; realized Theta rel_frob — changing ONLY the online inter-loop gate routing mode during live PyTorchBlockEngine decoding</text>',
        f'  <rect class="panel" x="20" y="68" width="860" height="312" rx="8"/>',
    ]
    x0, y0, pw = 220, 108, 490
    step_y = 48
    for pct in (0, 25, 50, 75, 100):
        gx = x0 + (pct / 100.0) * pw
        body.append(f'  <line class="grid" x1="{gx:.1f}" y1="{y0 - 8}" x2="{gx:.1f}" y2="{y0 + len(rows)*step_y}"/>')
        body.append(f'  <text class="subtitle" x="{gx:.1f}" y="{y0 + len(rows)*step_y + 18}" text-anchor="middle">{pct}%</text>')

    for i, (m, lbl, col, ev) in enumerate(rows):
        ry = y0 + i * step_y
        cl = float(ev["cl_mean_pct"])
        s1 = float(ev["evals"]["s1_test_storyworld_think"]["accuracy_pct"])
        s2 = float(ev["evals"]["s2_test_fsm_nothink"]["accuracy_pct"])
        s3 = float(ev["evals"]["s3_gdev_bool_repair_think"]["accuracy_pct"])
        body.append(f'  <text class="label" x="{x0 - 12}" y="{ry + 18}" text-anchor="end">{_esc(lbl)}</text>')
        body.append(f'  <rect x="{x0}" y="{ry + 4}" width="{(cl/100.0)*pw:.1f}" height="22" rx="4" fill="{col}"/>')
        body.append(f'  <text class="val" x="{x0 + pw + 12}" y="{ry + 19}">{cl:4.1f}%  (S1:{s1:4.0f} S2:{s2:4.0f} S3:{s3:4.0f})</text>')

    out = PLOTS_DIR / "fig4_triadic_gate_and_guardrails.svg"
    out.write_text(_svg_wrap(w, h, body, "Native Basil-1B Triadic Gate Causal Ablation"), encoding="utf-8")
    return out


def build_fig3_real_theta200m_and_frontier() -> Path | None:
    t15_p = RESULTS_DIR / "track15_real_theta200m_cpu_receipt.json"
    fr_p = RESULTS_DIR / "track1_frontier_and_tgb02_receipt.json"
    if not t15_p.exists() or not fr_p.exists():
        return None
    t15 = json.loads(t15_p.read_text(encoding="utf-8"))
    fr = json.loads(fr_p.read_text(encoding="utf-8"))

    w, h = 980, 480
    body = [
        f'  <text class="title" x="24" y="34">Track 1.5 Real Frozen Theta-200M (216M, FP32 CPU) &amp; Track 1.2 TGB-02 / KCCL Frontier</text>',
        f'  <text class="subtitle" x="24" y="54">Real Theta-200M SHA de0709c8: zero-anchor err = 0.0, VJP FD err = {t15["root0_exact_audit"]["real_theta_vjp_fd_rel_err"]:.4f} | KCCL-Aligned TGB-02 beats Commuting Diag by +5.25 pp (27/32 roots)</text>',
        f'  <rect class="panel" x="20" y="68" width="465" height="392" rx="8"/>',
        f'  <rect class="panel" x="500" y="68" width="460" height="392" rx="8"/>',
        f'  <text class="label" x="252" y="94" text-anchor="middle" font-weight="700">Real Frozen Theta-200M: 8-Root Sequential CL (Zero Replay)</text>',
        f'  <text class="label" x="730" y="94" text-anchor="middle" font-weight="700">Rank-52 Subspace Geometry (32 Roots) &amp; KCCL Lambda Curve</text>',
    ]

    # Left panel: Real Theta-200M 6 arms
    t15_arms = [
        ("theta200m_dose_matched_sham", "Bisection Sham (rf=1.50)", "#6e7681"),
        ("frozen_stage1", "Frozen Stage-1 Base", "#8b949e"),
        ("theta200m_wrong_state_gate", "Wrong-State Gate", "#da3633"),
        ("theta200m_stale_gate_eval", "Stale Gate g(h0)", "#d29922"),
        ("theta200m_naive", "Theta-200M Naive", "#58a6ff"),
        ("theta200m_triadic_live_kccl", "Theta-200M Live+KCCL", "#3fb950"),
    ]
    lx0, ly0, lpw = 195, 122, 215
    lstep = 48
    for pct in (0, 25, 50, 75, 100):
        gx = lx0 + (pct / 100.0) * lpw
        body.append(f'  <line class="grid" x1="{gx:.1f}" y1="{ly0 - 8}" x2="{gx:.1f}" y2="{ly0 + len(t15_arms)*lstep}"/>')
        body.append(f'  <text class="subtitle" x="{gx:.1f}" y="{ly0 + len(t15_arms)*lstep + 14}" text-anchor="middle">{pct}%</text>')
    for i, (k, lbl, col) in enumerate(t15_arms):
        ry = ly0 + i * lstep
        d = t15["arm_summary"][k]
        m = float(d["mean_all_pct"])
        s1 = float(d["s1_ret_pct"])
        body.append(f'  <text class="label" x="{lx0 - 8}" y="{ry + 17}" text-anchor="end">{_esc(lbl)}</text>')
        body.append(f'  <rect x="{lx0}" y="{ry + 4}" width="{(m/100.0)*lpw:.1f}" height="20" rx="3" fill="{col}"/>')
        s1x = lx0 + (s1 / 100.0) * lpw
        body.append(f'  <polygon points="{s1x:.1f},{ry+6} {s1x+5:.1f},{ry+14} {s1x:.1f},{ry+22} {s1x-5:.1f},{ry+14}" fill="#f0f6fc"/>')
        body.append(f'  <text class="val" x="{lx0 + lpw + 8}" y="{ry + 18}">{m:4.1f}%</text>')
    body.append(f'  <text class="subtitle" x="252" y="444" text-anchor="middle">8/8 roots positive vs Stale (+14.3 pp), Wrong-State (+20.5 pp), Sham (+23.7 pp)</text>')

    # Right top panel: TGB-02 Rank-52 Subspace comparison (5 bars)
    tgb_arms = [
        ("tgb02_unaligned_static_r52", "TGB-02 Unaligned Static", "#f85149"),
        ("commuting_diag_mask_r52", "Commuting Diag Mask", "#d29922"),
        ("tgb02_stage_switched_noncomm_r52", "TGB-02 Stage-Switched", "#f0883e"),
        ("commuting_disjoint_blocks_r52", "Commuting Disjoint Blks", "#58a6ff"),
        ("tgb02_kccl_aligned_noncomm_r52", "TGB-02 KCCL-Aligned", "#3fb950"),
    ]
    rx0, ry0, rpw = 678, 114, 210
    rstep = 30
    for i, (k, lbl, col) in enumerate(tgb_arms):
        ry = ry0 + i * rstep
        d = fr["tgb02_subspace_ablation"]["arms"][k]
        m = float(d["mean_all_pct"])
        body.append(f'  <text class="label" x="{rx0 - 8}" y="{ry + 14}" text-anchor="end">{_esc(lbl)}</text>')
        body.append(f'  <rect x="{rx0}" y="{ry + 2}" width="{(m/100.0)*rpw:.1f}" height="16" rx="3" fill="{col}"/>')
        body.append(f'  <text class="val" x="{rx0 + rpw + 8}" y="{ry + 14}">{m:4.1f}%</text>')

    # Right bottom panel: KCCL lambda Pareto curve (24 roots)
    body.append(f'  <text class="label" x="730" y="290" text-anchor="middle" font-weight="700">Pulled-Back Latent KCCL Lambda Frontier (24 Roots)</text>')
    lam_rows = fr["kccl_lambda_frontier"]
    cx0, cy0, cw, ch = 555, 308, 365, 112
    body.append(f'  <line class="axis" x1="{cx0}" y1="{cy0 + ch}" x2="{cx0 + cw}" y2="{cy0 + ch}"/>')
    body.append(f'  <line class="axis" x1="{cx0}" y1="{cy0}" x2="{cx0}" y2="{cy0 + ch}"/>')
    pts_mean = []
    pts_s1 = []
    for idx, row in enumerate(lam_rows):
        px = cx0 + (idx / max(1, len(lam_rows) - 1)) * cw
        py_m = cy0 + ch - ((row["mean_all_pct"] - 70.0) / 30.0) * ch
        py_s1 = cy0 + ch - ((row["s1_ret_pct"] - 70.0) / 30.0) * ch
        pts_mean.append(f"{px:.1f},{py_m:.1f}")
        pts_s1.append(f"{px:.1f},{py_s1:.1f}")
        body.append(f'  <text class="subtitle" x="{px:.1f}" y="{cy0 + ch + 16}" text-anchor="middle">{row["kccl_lam"]}</text>')
        body.append(f'  <circle cx="{px:.1f}" cy="{py_m:.1f}" r="4" fill="#3fb950"/>')
        body.append(f'  <text class="val" x="{px:.1f}" y="{py_m - 8:.1f}" text-anchor="middle">{row["mean_all_pct"]:.1f}%</text>')
        body.append(f'  <circle cx="{px:.1f}" cy="{py_s1:.1f}" r="3.5" fill="#58a6ff"/>')
    body.append(f'  <polyline fill="none" stroke="#3fb950" stroke-width="2.2" points="{" ".join(pts_mean)}"/>')
    body.append(f'  <polyline fill="none" stroke="#58a6ff" stroke-width="1.8" stroke-dasharray="4,3" points="{" ".join(pts_s1)}"/>')
    body.append(f'  <text class="subtitle" x="730" y="450" text-anchor="middle">Green solid = 3-Stage Mean (peak 80.6% at lam=0.30) | Blue dashed = S1 Retention (96.2-97.9%)</text>')

    out = PLOTS_DIR / "fig3_real_theta200m_and_frontier.svg"
    out.write_text(_svg_wrap(w, h, body, "Real Frozen Theta-200M Witness and TGB-02 KCCL Frontier"), encoding="utf-8")
    return out


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    built = []
    for fn in (
        build_fig1_cpu_64root,
        build_fig2_teacher_harvest,
        build_fig3_real_theta200m_and_frontier,
        build_fig3_native_loop_gram_and_cl,
        build_fig4_triadic_gate_ablation,
    ):
        res = fn()
        if res is not None:
            built.append(str(res))
    print("Generated SVG plots:", json.dumps(built, indent=2))


if __name__ == "__main__":
    main()
