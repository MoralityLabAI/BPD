#!/usr/bin/env python3
"""Emit PREREGISTRATION.md locking all frozen stopping heads, weights SHA-256s, and fresh cohort manifest BEFORE test."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    manifest = json.loads((ROOT / "receipts" / "fresh_cohort_manifest.json").read_text(encoding="utf-8"))
    f_q1 = json.loads((ROOT / "frozen_heads" / "frozen_30m_q1_ord_typed.json").read_text(encoding="utf-8"))
    f_q2 = json.loads((ROOT / "frozen_heads" / "frozen_30m_q2_ord_typed.json").read_text(encoding="utf-8"))

    lines = [
        "# BD-EXIT-03 Preregistration — Offline-JVP-Distilled Cheap Stopping Heads vs Margin-Only",
        "",
        "Committed and pushed **BEFORE** executing a single forward pass on the fresh held-out `BD-EXIT-03` test cohort.",
        "",
        "## 1. Pinned Upstream Lineage & Design",
        "- **Upstream architectural positive banked in LSA:** [`LoopedTransformers` PR #519](https://github.com/MoralityLabAI/LoopedTransformers/pull/519) (`7dd71e22`) banking [BPD #492](https://github.com/MoralityLabAI/BPD/pull/492) (`087f6005`): typed `A->B->M->C` scheduling beats prefix truncation by `+23.75 pp` at `36v` on both Q1 and Q2; online JVP early exit is retired.",
        "- **Frozen checkpoints (zero base-weight modification):** `AlephFunk/qwen-gimme-02-30m-checkpoints @ 051b3bacec69efaff875b9889216bba679101d5b` (`30m_q1_ord`, `30m_q2_ord`), BF16 verbatim `#487` runner (`runner_487_orig.py`), `typed` schedule ONLY.",
        "- **Zero online JVP:** No finite-difference JVP, no `forward_ad`, no prefix-cache capture, no stage recomputation at inference time. Offline JVP (`jvp6` features & frozen `#492` `jvp6_model`) is used strictly during `train`-split fitting.",
        "- **Training / Calibration splits (disjoint from test):** `train` (`96` roots = `192` plays, 4-fold root-grouped CV for regularization), `cal` (`72` roots = `144` plays, 1-parameter scalar threshold `tau` calibration). `#492`'s entire exposed band (`2027900001..2027999999`) is blocked by `SealedReserveFirewall`.",
        f"- **Fresh disjoint held-out test cohort:** `{manifest['n_roots']}` fresh roots (`{manifest['n_plays']}` matched counterfactual plays, `{manifest['roots_per_family']}` roots/family across 6 balanced families), seed band `{manifest['firewall']['seed_min']}..{manifest['firewall']['seed_max']}`, `sealed_reads = {manifest['firewall']['sealed_reads']}`, cohort SHA-256 `{manifest['sha256']}`.",
        "",
        "## 2. Frozen Stopping-Head Bundles (SHA-256 Locked)",
        "",
        "| Arm | Bundle SHA-256 | Weights `.npz` SHA-256 | Weights Size | `cal` Full 44v Acc |",
        "|---|---|---|---:|---:|",
        f"| `30m_q1_ord` | `{f_q1['bundle_sha256']}` | `{f_q1['weights_npz_sha256']}` | `{f_q1['weights_npz_bytes']/1e6:.2f} MB` | `{f_q1['cal_full_acc']*100:.1f}%` |",
        f"| `30m_q2_ord` | `{f_q2['bundle_sha256']}` | `{f_q2['weights_npz_sha256']}` | `{f_q2['weights_npz_bytes']/1e6:.2f} MB` | `{f_q2['cal_full_acc']*100:.1f}%` |",
        "",
        "## 3. Controllers & Matched Wall-Time Operating Points",
        "All 8 adaptive controllers run on GPU with pre-allocated weights, `torch.inference_mode()`, zero intermediate non-decision syncs, and rotating per-play order paired with `full_44v`:",
        "1. `tuned_margin` — exact `#492` margin-only baseline (5 causal tuned-lens features, shared L2-logistic).",
        "2. `tuned_margin_ps` — stronger per-step margin-only baseline (5 causal tuned-lens features, per-step CV L2-logistic).",
        "3. `h0_prompt_ctrl` — static prompt-only shortcut control (step-0 `h_0` linear head).",
        "4. `jvp_surr_only` — pure offline JVP surrogate (`[h_s, dh_s, traj]` -> centered CV Ridge `jvp6_hat` -> frozen `#492` teacher gate; 0% direct label in student).",
        "5. `lin_jvp_distill` — cheap per-step linear stopping head (`2052 -> 1`) distilled from `0.5*y_match + 0.5*p_jvp_teacher`.",
        "6. `lin_direct_match` — matched linear NO-JVP ablation (`2052 -> 1`, trained only on `y_match = 1[pred_s == pred_full]`).",
        "7. `mlp_jvp_mt` — cheap 32-hidden multi-task MLP (`2052 -> 32 -> 1`, aux 6-dim `jvp6` regression head dropped at inference) distilled from `jvp6 + p_jvp + y_match`.",
        "8. `mlp_direct_match` — matched 32-hidden MLP NO-JVP ablation (trained only on `y_match`).",
        "",
        "### Frozen 1-Parameter Thresholds (`cal` metrics)",
    ]

    for arm, fb in (("30m_q1_ord", f_q1), ("30m_q2_ord", f_q2)):
        lines.extend([
            "",
            f"#### `{arm}` `typed` (`cal` full 44v = `{fb['cal_full_acc']*100:.1f}%`)",
            "| Controller | `matched_25pct` `tau` | `cal` V | `cal` Acc (Δ) | `cal` BothCF | `ni_2pp` `tau` | `cal` V (Sav%) | `cal` Acc (Δ / WF) |",
            "|---|---:|---:|---|---:|---:|---|---|",
        ])
        for cname, ops in fb["operating_points"].items():
            m25 = ops["matched_25pct"]
            ni = ops["ni_2pp"]
            c25 = m25["cal_metrics"]
            cni = ni["cal_metrics"]
            lines.append(
                f"| `{cname}` | `{m25['tau']:.4f}` | {c25['mean_eff_visits']:.2f} | "
                f"{c25['acc']*100:.1f}% ({c25['delta_acc']*100:+.1f} pp) | {c25['both_cf_rate']*100:.1f}% | "
                f"`{ni['tau']:.4f}` | {cni['mean_eff_visits']:.2f} ({cni['visit_savings_frac']*100:.1f}%) | "
                f"{cni['acc']*100:.1f}% ({cni['delta_acc']*100:+.1f} / {cni['worst_fam_delta']*100:+.1f} pp) |"
            )

    lines.extend([
        "",
        "## 4. Primary Endpoints & Original Deployment Gate",
        "- **Matched wall-time comparison (`matched_25pct`):** Direct paired `ΔAcc (learned_head - margin)` against both `tuned_margin` and `tuned_margin_ps` with 2,000-rep root-cluster bootstrap 95% CI, exact McNemar `p`, and realized warm wall-clock parity (`ms`).",
        "- **JVP-teacher attribution ablation:** Direct paired `ΔAcc` of `lin_jvp_distill - lin_direct_match` and `mlp_jvp_mt - mlp_direct_match` at matched capacity and wall time, plus comparison against `h0_prompt_ctrl` (static prompt shortcut) and `BothCF%` (counterfactual pair preservation).",
        "- **Deployment promotion gate (unchanged from `#492`):** A controller replaces `full_44v` ONLY IF on the fresh held-out test cohort it achieves ALL of:",
        "  1. Warm wall-clock savings `>= 20.0%` vs paired `full_44v`,",
        "  2. Exact accuracy loss `<= 2.0 pp` (`delta_acc >= -0.02`),",
        "  3. Paired 2,000-rep root-cluster bootstrap 95% CI lower bound `>= -2.0 pp`,",
        "  4. Worst-family accuracy regression `>= -5.0 pp` across all 6 families,",
        "  5. Non-trivial early-exit rate in `[5%, 95%]`.",
        "  Otherwise the deployment baseline remains **`KEEP_FULL_44V`**.",
    ])

    out_p = ROOT / "PREREGISTRATION.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[Prereg] Wrote {out_p} ({out_p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
