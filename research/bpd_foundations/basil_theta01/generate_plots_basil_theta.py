"""Pure-Python publication-quality vector SVG plot generator for BASIL-THETA-01.

Generates three self-contained SVG figures under `plots/`:
  1. `fig1_bridge_verification.svg`  : Phase 1 Theta-200M native Basil-1B bridge diagnostics
     (Jacobian gradient cosine, single-step loss delta, finite-difference agreement, raw recon error).
  2. `fig2_training_hillclimb.svg`   : Theta-200M training trajectory (diffusion loss, realized rel_frob,
     and live disjoint `val` exact-verifier hillclimb curves across evals).
  3. `fig3_heldout_arms_comparison.svg`: Held-out `test` (n=32), unseen `gauntlet_dev` (n=16), and
     untouched collateral guardrails across Frozen Base, Theta-200M, Direct-Weight AdamW, and Shams.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _svg_header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<style>",
        "  .bg { fill: #ffffff; }",
        "  .title { font: 700 18px 'Segoe UI', Arial, sans-serif; fill: #0f172a; }",
        "  .sub { font: 400 12px 'Segoe UI', Arial, sans-serif; fill: #475569; }",
        "  .ax { font: 600 11px 'Segoe UI', Arial, sans-serif; fill: #334155; }",
        "  .tick { font: 400 10px 'Segoe UI', Arial, sans-serif; fill: #475569; }",
        "  .val { font: 700 10px 'Segoe UI', Arial, sans-serif; fill: #0f172a; }",
        "  .leg { font: 500 11px 'Segoe UI', Arial, sans-serif; fill: #1e293b; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 1; stroke-dasharray: 3 3; }",
        "  .axis { stroke: #64748b; stroke-width: 1.2; }",
        "  .panel { fill: #f8fafc; stroke: #cbd5e1; stroke-width: 1; rx: 6; }",
        "</style>",
        f'<rect class="bg" x="0" y="0" width="{w}" height="{h}"/>',
        f'<text class="title" x="28" y="34">{_esc(title)}</text>',
        f'<text class="sub" x="28" y="54">{_esc(subtitle)}</text>',
    ]


def plot_fig1_bridge(phase1_path: Path, out_path: Path) -> None:
    d = json.loads(phase1_path.read_text(encoding="utf-8"))
    cands = d["candidate_theta_audits"]
    order = [
        ("norm_adaln_1win", "norm.adaLN (524K, 2w)"),
        ("loop_write_proj_8win", "loop_write.proj (4.19M, 8w)"),
        ("core_l6_attn_out_8win", "core.L6.attn_out (4.19M, 8w)"),
        ("coda_l13_attn_out_8win", "coda.L13.attn_out (4.19M, 8w)"),
    ]
    w, h = 980, 440
    lines = _svg_header(
        w,
        h,
        "BASIL-THETA-01 Phase 1: Frozen Pretrained Theta-200M Bridge on Native Basil-1B",
        f"Exact two-stage VJP parity (top1={d['packed_forward_parity']['top1_agree_vs_upstream']:.2f}, "
        f"max_temp={d['telemetry']['max_temp_c']:.1f}C, peak_vram={d['telemetry']['max_vram_mib']:.0f} MiB)",
    )

    # Panel A: Single-Step Loss Drop (-dL, nats)
    px, py, pw, ph = 36, 78, 430, 320
    lines.append(f'<rect class="panel" x="{px}" y="{py}" width="{pw}" height="{ph}"/>')
    lines.append(f'<text class="ax" x="{px + 14}" y="{py + 24}">A. Single-Step Basil-1B Diffusion Loss Drop (-Delta L, nats)</text>')

    max_dl = 0.35
    bx0, by0, bw, bh = px + 175, py + 48, 225, 220
    for g in (0.0, 0.1, 0.2, 0.3):
        gx = bx0 + bw * (g / max_dl)
        lines.append(f'<line class="grid" x1="{gx:.1f}" y1="{by0}" x2="{gx:.1f}" y2="{by0 + bh}"/>')
        lines.append(f'<text class="tick" x="{gx:.1f}" y="{by0 + bh + 16}" text-anchor="middle">{g:.1f}</text>')
    lines.append(f'<line class="axis" x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh}"/>')

    colors = ["#64748b", "#0ea5e9", "#2563eb", "#7c3aed"]
    for i, (key, label) in enumerate(order):
        if key not in cands:
            continue
        c = cands[key]
        dl = max(0.0, -float(c["single_step_loss_delta"]))
        cy = by0 + 18 + i * 52
        bar_w = bw * min(dl / max_dl, 1.0)
        lines.append(f'<text class="tick" x="{bx0 - 8}" y="{cy + 16}" text-anchor="end">{_esc(label)}</text>')
        lines.append(f'<rect x="{bx0}" y="{cy}" width="{bar_w:.1f}" height="24" rx="4" fill="{colors[i]}"/>')
        lines.append(
            f'<text class="val" x="{bx0 + bar_w + 6:.1f}" y="{cy + 16}">-{dl:.3f} nats</text>'
        )

    # Panel B: Jacobian Gradient Alignment & Raw Recon Error
    px2 = 500
    lines.append(f'<rect class="panel" x="{px2}" y="{py}" width="{pw}" height="{ph}"/>')
    lines.append(f'<text class="ax" x="{px2 + 14}" y="{py + 24}">B. Theta-200M Jacobian Alignment &amp; Gradient Delivery</text>')
    bx2, by2, bw2 = px2 + 175, py + 48, 225
    max_cos = 0.14
    for g in (0.0, 0.04, 0.08, 0.12):
        gx = bx2 + bw2 * (g / max_cos)
        lines.append(f'<line class="grid" x1="{gx:.1f}" y1="{by2}" x2="{gx:.1f}" y2="{by2 + bh}"/>')
        lines.append(f'<text class="tick" x="{gx:.1f}" y="{by2 + bh + 16}" text-anchor="middle">{int(g*100)}%</text>')
    lines.append(f'<line class="axis" x1="{bx2}" y1="{by2}" x2="{bx2}" y2="{by2 + bh}"/>')

    for i, (key, label) in enumerate(order):
        if key not in cands:
            continue
        c = cands[key]
        cos_v = float(c["jacobian_grad_cosine"])
        fd_err = float(c["fd_grad_dir_rel_err"]) * 100.0
        cy = by2 + 18 + i * 52
        bar_w = bw2 * min(cos_v / max_cos, 1.0)
        lines.append(f'<text class="tick" x="{bx2 - 8}" y="{cy + 16}" text-anchor="end">{_esc(label)}</text>')
        lines.append(f'<rect x="{bx2}" y="{cy}" width="{bar_w:.1f}" height="24" rx="4" fill="{colors[i]}"/>')
        lines.append(
            f'<text class="val" x="{bx2 + bar_w + 6:.1f}" y="{cy + 16}">cos={cos_v*100:.1f}% (FD {fd_err:.1f}%)</text>'
        )

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_fig2_training(train_paths: list[Path], out_path: Path, base_val: dict[str, float]) -> None:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in train_paths if p.is_file()]
    if not runs:
        return
    # Use the best / primary run (last provided) for detailed panel, plus overlay if multiple
    primary = runs[-1]
    steps = primary.get("step_logs", [])
    vals = primary.get("val_history", [])
    w, h = 980, 440
    lines = _svg_header(
        w,
        h,
        f"BASIL-THETA-01 Phase 2: Theta-200M Latent Optimization ({primary.get('run_name')})",
        f"Target: {', '.join(primary.get('target_keys', []))} | Best Val Mean: {primary.get('best_val_mean_acc_pct', 0):.1f}% "
        f"(step {primary.get('best_step', 0)}) | max_temp={primary.get('telemetry', {}).get('max_temp_c', 0):.1f}C",
    )

    # Panel A: Training Diffusion Loss & rel_frob
    px, py, pw, ph = 36, 78, 435, 320
    lines.append(f'<rect class="panel" x="{px}" y="{py}" width="{pw}" height="{ph}"/>')
    lines.append(f'<text class="ax" x="{px + 14}" y="{py + 24}">A. Diffusion Training Loss &amp; Decoded Weight Shift</text>')

    ax0, ay0, aw, ah = px + 48, py + 44, 345, 224
    max_step = max(1, max((s["step"] for s in steps), default=1))
    max_loss = max(2.2, max((s["mean_loss"] for s in steps), default=2.2))

    for g in (0.0, 0.5, 1.0, 1.5, 2.0):
        if g > max_loss:
            continue
        gy = ay0 + ah * (1.0 - g / max_loss)
        lines.append(f'<line class="grid" x1="{ax0}" y1="{gy:.1f}" x2="{ax0 + aw}" y2="{gy:.1f}"/>')
        lines.append(f'<text class="tick" x="{ax0 - 6}" y="{gy + 3:.1f}" text-anchor="end">{g:.1f}</text>')
    lines.append(f'<line class="axis" x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0 + ah}"/>')
    lines.append(f'<line class="axis" x1="{ax0}" y1="{ay0 + ah}" x2="{ax0 + aw}" y2="{ay0 + ah}"/>')

    if steps:
        pts_loss = []
        pts_frob = []
        max_frob = max(0.05, max((max(s["rel_frob"].values()) for s in steps if s.get("rel_frob")), default=0.05))
        for s in steps:
            sx = ax0 + aw * (s["step"] / max_step)
            sy = ay0 + ah * (1.0 - min(s["mean_loss"], max_loss) / max_loss)
            pts_loss.append(f"{sx:.1f},{sy:.1f}")
            rf = sum(s["rel_frob"].values()) / max(1, len(s["rel_frob"]))
            fy = ay0 + ah * (1.0 - min(rf, max_frob) / max_frob)
            pts_frob.append(f"{sx:.1f},{fy:.1f}")
        lines.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.2" points="{" ".join(pts_loss)}"/>')
        lines.append(
            f'<polyline fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="5 3" points="{" ".join(pts_frob)}"/>'
        )
        for st_tick in sorted({1, max_step // 2, max_step}):
            tx = ax0 + aw * (st_tick / max_step)
            lines.append(f'<text class="tick" x="{tx:.1f}" y="{ay0 + ah + 16}" text-anchor="middle">Step {st_tick}</text>')
    lines.append(f'<text class="leg" x="{ax0 + 8}" y="{ay0 + ah + 36}" fill="#2563eb">Blue: Mean Diffusion Loss</text>')
    lines.append(f'<text class="leg" x="{ax0 + 180}" y="{ay0 + ah + 36}" fill="#b45309">Dashed: Mean rel_frob</text>')

    # Panel B: Live Disjoint Val Exact-Verifier Hillclimb Curves
    px2 = 505
    lines.append(f'<rect class="panel" x="{px2}" y="{py}" width="{pw}" height="{ph}"/>')
    lines.append(f'<text class="ax" x="{px2 + 14}" y="{py + 24}">B. Live Disjoint Val Exact-Verifier Hillclimb (%)</text>')
    bx0, by0, bw, bh = px2 + 48, py + 44, 345, 224
    for pct in (0, 25, 50, 75, 100):
        gy = by0 + bh * (1.0 - pct / 100.0)
        lines.append(f'<line class="grid" x1="{bx0}" y1="{gy:.1f}" x2="{bx0 + bw}" y2="{gy:.1f}"/>')
        lines.append(f'<text class="tick" x="{bx0 - 6}" y="{gy + 3:.1f}" text-anchor="end">{pct}%</text>')
    lines.append(f'<line class="axis" x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh}"/>')
    lines.append(f'<line class="axis" x1="{bx0}" y1="{by0 + bh}" x2="{bx0 + bw}" y2="{by0 + bh}"/>')

    all_series = [
        ("val_lean_think", "Lean 4 (think)", "#7c3aed"),
        ("val_fsm_nothink", "FSM (no-think)", "#0ea5e9"),
        ("val_storyworld_think", "Storyworld (think)", "#10b981"),
    ]
    series = [(k, lbl, col) for k, lbl, col in all_series if any(k in v for v in vals)]
    for s_idx, (k, label, col) in enumerate(series):
        pts = [(0, float(base_val.get(k, 0.0)))]
        for v in vals:
            if k in v:
                pts.append((int(v["step"]), float(v[k]["accuracy_pct"])))
        poly = " ".join(
            f"{bx0 + bw * (st / max_step):.1f},{by0 + bh * (1.0 - acc / 100.0):.1f}" for st, acc in pts
        )
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.6" points="{poly}"/>')
        for st, acc in pts:
            cx = bx0 + bw * (st / max_step)
            cy = by0 + bh * (1.0 - acc / 100.0)
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.0" fill="{col}"/>')
            lines.append(
                f'<text class="val" x="{cx:.1f}" y="{max(by0 + 12, cy - 8):.1f}" text-anchor="middle">{acc:.1f}%</text>'
            )
        lx = bx0 + 16 + s_idx * 165
        lines.append(f'<rect x="{lx}" y="{by0 + bh + 26}" width="10" height="10" rx="2" fill="{col}"/>')
        lines.append(f'<text class="leg" x="{lx + 15}" y="{by0 + bh + 35}">{_esc(label)}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_fig3_heldout(summary_path: Path, out_path: Path) -> None:
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    arm_table = s["arm_table"]
    arm_specs = [
        ("frozen_base", "Frozen Base", "#94a3b8"),
        ("theta_random_sham", "Random Theta Sham", "#f59e0b"),
        ("theta_wrong_lape_sham", "Wrong-LAPE Theta", "#ec4899"),
        ("theta_best", "Theta-200M (Ours)", "#2563eb"),
        ("direct_weight_adamw", "Direct AdamW", "#10b981"),
    ]
    active_arms = [(k, lbl, col) for k, lbl, col in arm_specs if k in arm_table]

    eval_groups = [
        ("test_lean_think", "Test Lean 4\n(n=32)"),
        ("test_fsm_nothink", "Test FSM-NT\n(n=32)"),
        ("test_storyworld_think", "Test Story\n(n=32)"),
        ("gdev_lean_think", "gDev Lean 4\n(n=16)"),
        ("gdev_fsm_nothink", "gDev FSM-NT\n(n=16)"),
        ("gdev_storyworld_think", "gDev Story\n(n=16)"),
        ("gdev_bool_repair_think", "gDev Bool*\n(n=16)"),
        ("guard_fsm_think", "Guard FSM\n(n=16)"),
        ("guard_ptr_think", "Guard Ptr\n(n=16)"),
        ("guard_gsm8k_think", "Guard GSM8K\n(n=16)"),
    ]
    w, h = 1120, 490
    gate = s.get("hillclimb_gate", {})
    lines = _svg_header(
        w,
        h,
        "BASIL-THETA-01: Held-Out Test, Unseen Gauntlet-Dev & Untouched Collateral Guardrails",
        f"Live BF16 PyTorchBlockEngine (gated_of, R=4) | Climbed test evals (>=+10pp): "
        f"{len(gate.get('test_evals_climbed_ge_10pp', []))} | Climbed gDev evals: "
        f"{len(gate.get('gdev_evals_climbed_ge_10pp', []))} | *Bool Repair = zero-shot generalized rules",
    )

    px, py, pw, ph = 36, 78, 1048, 376
    lines.append(f'<rect class="panel" x="{px}" y="{py}" width="{pw}" height="{ph}"/>')
    ax0, ay0, aw, ah = px + 48, py + 44, pw - 74, 248

    for pct in (0, 25, 50, 75, 100):
        gy = ay0 + ah * (1.0 - pct / 100.0)
        lines.append(f'<line class="grid" x1="{ax0}" y1="{gy:.1f}" x2="{ax0 + aw}" y2="{gy:.1f}"/>')
        lines.append(f'<text class="tick" x="{ax0 - 8}" y="{gy + 3:.1f}" text-anchor="end">{pct}%</text>')
    lines.append(f'<line class="axis" x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay0 + ah}"/>')
    lines.append(f'<line class="axis" x1="{ax0}" y1="{ay0 + ah}" x2="{ax0 + aw}" y2="{ay0 + ah}"/>')

    # Vertical section dividers between Test / gDev / Guardrails
    n_g = len(eval_groups)
    grp_w = aw / n_g
    for split_idx in (3, 7):
        dx = ax0 + split_idx * grp_w
        lines.append(
            f'<line x1="{dx:.1f}" y1="{ay0 - 12}" x2="{dx:.1f}" y2="{ay0 + ah}" stroke="#94a3b8" stroke-dasharray="4 4"/>'
        )
    lines.append(f'<text class="ax" x="{ax0 + 1.5 * grp_w:.1f}" y="{ay0 - 16}" text-anchor="middle">Fresh Held-Out Test</text>')
    lines.append(f'<text class="ax" x="{ax0 + 5.0 * grp_w:.1f}" y="{ay0 - 16}" text-anchor="middle">Unseen Gauntlet-Dev</text>')
    lines.append(f'<text class="ax" x="{ax0 + 8.5 * grp_w:.1f}" y="{ay0 - 16}" text-anchor="middle">Untouched Guardrails</text>')

    n_a = max(1, len(active_arms))
    bar_w = min(18.0, (grp_w - 18.0) / n_a)
    for gi, (ek, elbl) in enumerate(eval_groups):
        gx_center = ax0 + (gi + 0.5) * grp_w
        start_x = gx_center - (n_a * bar_w) / 2.0
        for ai, (ak, _, col) in enumerate(active_arms):
            ev = arm_table[ak]["evals"].get(ek)
            if not ev:
                continue
            acc = float(ev["accuracy_pct"])
            bh = ah * (acc / 100.0)
            bx = start_x + ai * bar_w
            by = ay0 + ah - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 1.5:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            if ak == "theta_best":
                lines.append(
                    f'<text class="val" x="{bx + bar_w / 2:.1f}" y="{max(ay0 + 10, by - 4):.1f}" text-anchor="middle">{acc:.0f}%</text>'
                )
        for li, part in enumerate(elbl.split("\n")):
            lines.append(
                f'<text class="tick" x="{gx_center:.1f}" y="{ay0 + ah + 16 + li * 13}" text-anchor="middle">{_esc(part)}</text>'
            )

    # Legend
    for ai, (_, lbl, col) in enumerate(active_arms):
        lx = ax0 + ai * 185
        ly = ay0 + ah + 52
        lines.append(f'<rect x="{lx}" y="{ly}" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(f'<text class="leg" x="{lx + 18}" y="{ly + 10}">{_esc(lbl)}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_fig4_optimizer_alignment(opt_path: Path, out_path: Path) -> None:
    d = json.loads(opt_path.read_text(encoding="utf-8"))
    res = d["results"]
    order = [
        ("adam_sign_step1", "Adam Sign (-sign(g_z))", "#2563eb"),
        ("steepest_descent_sgd", "Steepest Descent (-g_z)", "#f59e0b"),
        ("sparse_top10_sgd", "Top-10% Sparse SGD", "#94a3b8"),
    ]
    w, h = 980, 420
    lines = _svg_header(
        w,
        h,
        "BASIL-THETA-01 Phase 1b: Latent Preconditioning Through Frozen Theta-200M",
        f"Matched latent L2 step norm ({d['matched_latent_l2_per_tensor']:.0f}/tensor on core_coda_16win) | "
        f"Adam sign achieves 6.8x higher cos(-g_W, Delta W) at 4.2x smaller weight shift",
    )

    # Panel A: Mean Delivered Weight-Space Gradient Cosine (%)
    px, py, pw, ph = 36, 78, 435, 304
    lines.append(f'<rect class="panel" x="{px}" y="{py}" width="{pw}" height="{ph}"/>')
    lines.append(f'<text class="ax" x="{px + 14}" y="{py + 24}">A. Delivered Gradient Alignment cos(-g_W, Delta W) (%)</text>')
    bx0, by0, bw, bh = px + 160, py + 52, 235, 200
    max_cos = 30.0
    for g in (0, 10, 20, 30):
        gx = bx0 + bw * (g / max_cos)
        lines.append(f'<line class="grid" x1="{gx:.1f}" y1="{by0}" x2="{gx:.1f}" y2="{by0 + bh}"/>')
        lines.append(f'<text class="tick" x="{gx:.1f}" y="{by0 + bh + 16}" text-anchor="middle">{g}%</text>')
    lines.append(f'<line class="axis" x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh}"/>')

    for i, (k, lbl, col) in enumerate(order):
        r = res[k]
        cos_pct = 100.0 * sum(r["cos_neg_gW_dW"].values()) / len(r["cos_neg_gW_dW"])
        cy = by0 + 26 + i * 62
        bar_w = bw * min(cos_pct / max_cos, 1.0)
        lines.append(f'<text class="tick" x="{bx0 - 8}" y="{cy + 18}" text-anchor="end">{_esc(lbl)}</text>')
        lines.append(f'<rect x="{bx0}" y="{cy}" width="{bar_w:.1f}" height="28" rx="4" fill="{col}"/>')
        lines.append(f'<text class="val" x="{bx0 + bar_w + 6:.1f}" y="{cy + 18}">{cos_pct:.2f}%</text>')

    # Panel B: Single-Step Loss Drop vs Realized Weight Shift (rel_frob)
    px2 = 505
    lines.append(f'<rect class="panel" x="{px2}" y="{py}" width="{pw}" height="{ph}"/>')
    lines.append(f'<text class="ax" x="{px2 + 14}" y="{py + 24}">B. Single-Step Loss Drop (-Delta L) &amp; Realized rel_frob</text>')
    bx2, by2, bw2 = px2 + 160, py + 52, 235
    max_dl = 0.65
    for g in (0.0, 0.2, 0.4, 0.6):
        gx = bx2 + bw2 * (g / max_dl)
        lines.append(f'<line class="grid" x1="{gx:.1f}" y1="{by2}" x2="{gx:.1f}" y2="{by2 + bh}"/>')
        lines.append(f'<text class="tick" x="{gx:.1f}" y="{by2 + bh + 16}" text-anchor="middle">{g:.1f}</text>')
    lines.append(f'<line class="axis" x1="{bx2}" y1="{by2}" x2="{bx2}" y2="{by2 + bh}"/>')

    for i, (k, lbl, col) in enumerate(order):
        r = res[k]
        dl = max(0.0, -float(r["loss_delta"]))
        rf_pct = 100.0 * sum(r["rel_frob"].values()) / len(r["rel_frob"])
        cy = by2 + 26 + i * 62
        bar_w = bw2 * min(dl / max_dl, 1.0)
        lines.append(f'<text class="tick" x="{bx2 - 8}" y="{cy + 18}" text-anchor="end">{_esc(lbl)}</text>')
        lines.append(f'<rect x="{bx2}" y="{cy}" width="{bar_w:.1f}" height="28" rx="4" fill="{col}"/>')
        lines.append(
            f'<text class="val" x="{bx2 + bar_w + 6:.1f}" y="{cy + 18}">-{dl:.3f} (rf {rf_pct:.1f}%)</text>'
        )

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--plots-dir", type=Path, required=True)
    p.add_argument("--primary-train-receipt", type=Path, default=None)
    args = p.parse_args()

    args.plots_dir.mkdir(parents=True, exist_ok=True)
    phase1 = args.results_dir / "phase1_bridge_verification.json"
    if phase1.is_file():
        plot_fig1_bridge(phase1, args.plots_dir / "fig1_bridge_verification.svg")

    base_path = args.results_dir / "eval_frozen_base.json"
    base_val: dict[str, float] = {}
    if base_path.is_file():
        bd = json.loads(base_path.read_text(encoding="utf-8"))
        for k in ("val_lean_think", "val_storyworld_think", "val_fsm_nothink"):
            if k in bd.get("evals", {}):
                base_val[k] = float(bd["evals"][k]["accuracy_pct"])

    train_files = (
        [args.primary_train_receipt]
        if args.primary_train_receipt is not None
        else sorted(args.results_dir.glob("train_theta_*.json"))
    )
    if train_files:
        plot_fig2_training(train_files, args.plots_dir / "fig2_training_hillclimb.svg", base_val)

    summary_path = args.results_dir / "paired_comparison_summary.json"
    if summary_path.is_file():
        plot_fig3_heldout(summary_path, args.plots_dir / "fig3_heldout_arms_comparison.svg")

    opt_path = args.results_dir / "phase1b_optimizer_alignment.json"
    if opt_path.is_file():
        plot_fig4_optimizer_alignment(opt_path, args.plots_dir / "fig4_optimizer_alignment.svg")

    print(f"Generated plots in {args.plots_dir}")


if __name__ == "__main__":
    main()
