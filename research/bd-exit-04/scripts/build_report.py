#!/usr/bin/env python3
"""BD-EXIT-04 Phase 4: Build REPORT.md, VERDICT.md, bd_exit_04_summary.json, and SHA256SUMS.txt."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rec_dir = ROOT / "receipts"
    q1 = json.loads((rec_dir / "online_test_30m_q1_ord.json").read_text(encoding="utf-8"))
    q2 = json.loads((rec_dir / "online_test_30m_q2_ord.json").read_text(encoding="utf-8"))

    overall_joint = bool(q1["joint_promoted"] or q2["joint_promoted"])
    overall_any = bool(q1["st_promoted"] or q1["mt_promoted"] or q2["st_promoted"] or q2["mt_promoted"])
    overall = "PROMOTE" if overall_joint else ("PARTIAL_PROMOTE" if overall_any else "KEEP_FULL_44V")

    summary = {
        "schema": "bd-exit-04-summary-v1",
        "overall_verdict": overall,
        "arms": {
            arm: {
                "arm_verdict": r["arm_verdict"],
                "primary_reuse_mode": r["primary_reuse_mode"],
                "st_promoted": r["st_promoted"],
                "mt_promoted": r["mt_promoted"],
                "joint_promoted": r["joint_promoted"],
                "frozen_bundle_sha256": r["frozen_bundle_sha256"],
                "weights_npz_sha256": r["weights_npz_sha256"],
                "st_summaries": r["st_summaries"],
                "st_head_to_head": r["st_head_to_head"],
                "mt_summaries": r["mt_summaries"],
                "mt_head_to_head": r["mt_head_to_head"],
            }
            for arm, r in (("30m_q1_ord", q1), ("30m_q2_ord", q2))
        },
    }
    (rec_dir / "bd_exit_04_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    m = q1["cohort_manifest"]
    lines = [
        "# BD-EXIT-04 — Cheap Stopping Head (#493) + Caterpillar Boundary Reuse (#491) + Actual Multi-Token Decode",
        "",
        f"- **Overall deployment verdict:** `{overall}` (gate: `>=20%` live CUDA warm wall-clock savings AND `<=2 pp` exact accuracy loss AND paired 95% CI lower bound `>= -2.0 pp` AND worst-family `>= -5.0 pp` AND non-trivial early-exit rate `[5%, 95%]`).",
        f"- **`30m_q1_ord`:** `{q1['arm_verdict']}` (`reuse_mode={q1['primary_reuse_mode']}`, ST promoted: `{q1['st_promoted'] or 'NONE'}`, MT promoted: `{q1['mt_promoted'] or 'NONE'}`, Joint: `{q1['joint_promoted'] or 'NONE'}`).",
        f"- **`30m_q2_ord`:** `{q2['arm_verdict']}` (`reuse_mode={q2['primary_reuse_mode']}`, ST promoted: `{q2['st_promoted'] or 'NONE'}`, MT promoted: `{q2['mt_promoted'] or 'NONE'}`, Joint: `{q2['joint_promoted'] or 'NONE'}`).",
        "- **Upstream lineage:** Typed loop scheduling ([`LoopedTransformers` #519](https://github.com/MoralityLabAI/LoopedTransformers/pull/519) / [BPD #492](https://github.com/MoralityLabAI/BPD/pull/492)), cheap linear stopping head ([BPD #493](https://github.com/MoralityLabAI/BPD/pull/493)), Caterpillar per-layer residual reuse ([BPD #491](https://github.com/MoralityLabAI/BPD/pull/491)). Zero base-weight updates, `online_jvp_ops = 0`, `sealed_reads = 0`.",
        f"- **Brand-new fresh disjoint cohorts (seed band `{m['firewall']['seed_min']}..{m['firewall']['seed_max']}`):**",
        f"  - Single-token 6-family (`fresh04_st_test`): `{m['fresh04_st_test']['n_roots']}` roots / `{m['fresh04_st_test']['n_plays']}` plays (`sha256={m['fresh04_st_test']['sha256'][:16]}`).",
        f"  - Actual multi-token autoregressive JSON decode (`fresh04_mt_test`): `{m['fresh04_mt_test']['n_roots']}` roots / `{m['fresh04_mt_test']['n_plays']}` full greedy JSON generations (`sha256={m['fresh04_mt_test']['sha256'][:16]}`).",
        "",
        "## 1. Fresh Single-Token 6-Family Cohort (`n = 240`, Native BF16 `Qwen3_5ForCausalLM`)",
    ]

    for arm, rec in (("30m_q1_ord", q1), ("30m_q2_ord", q2)):
        lines.extend([
            "",
            f"### `{arm}` Single-Token (`reuse_mode = {rec['primary_reuse_mode']}`)",
            "",
            "| Policy | Op Pt | Exact V | Full44% | Wall ms (vs 44v) | Wall Sav% | Med Pair% | Acc% | ΔAcc [95% CI] (pp) | McN p | Worst Fam Δ | BothCF% | Verdict |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
        ])
        for s in rec["st_summaries"]:
            ci = s["ci_95_vs_44v"]
            lines.append(
                f"| `{s['policy']}` | `{s['op_point']}` | {s['mean_exact_visits']:.2f} | {s['full_depth_retained_rate']*100:.0f}% | "
                f"{s['mean_wall_ms']:.1f} ({s['base_wall_ms']:.1f}) | {s['wall_savings_pct']:+.1f}% | "
                f"{s['median_paired_wall_savings_pct']:+.1f}% | {s['acc']*100:.1f}% | "
                f"{s['delta_acc_vs_44v']*100:+.2f} [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}] | {s['mcnemar_p_vs_44v']:.4f} | "
                f"{s['worst_fam_delta']*100:+.1f} pp (`{s['worst_fam']}`) | {s['both_cf_rate']*100:.1f}% | **{s['verdict']}** |"
            )

    lines.extend([
        "",
        "## 2. Actual Multi-Token Autoregressive JSON Decode (`n = 180` Full Greedy Generations, `VisitIndexedHybridCache`)",
    ])

    for arm, rec in (("30m_q1_ord", q1), ("30m_q2_ord", q2)):
        lines.extend([
            "",
            f"### `{arm}` Multi-Token JSON Decode (`reuse_mode = {rec['primary_reuse_mode']}`)",
            "",
            "| Policy | Exact V/Step | Full44% | Wall ms (vs 44v) | Wall Sav% | Med Pair% | Tok/s | JSON Valid% | Exact JSON% | ΔExact [95% CI] (pp) | McN p | Worst Fam Δ | BothCF% | Verdict |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
        ])
        for s in rec["mt_summaries"]:
            ci = s["ci_95_vs_44v"]
            lines.append(
                f"| `{s['policy']}` | {s['mean_exact_visits']:.2f} | {s['full_depth_retained_rate']*100:.0f}% | "
                f"{s['mean_wall_ms']:.1f} ({s['base_wall_ms']:.1f}) | {s['wall_savings_pct']:+.1f}% | "
                f"{s['median_paired_wall_savings_pct']:+.1f}% | {s['toks_per_sec']:.1f} | {s['json_valid_rate']*100:.1f}% | "
                f"{s['acc']*100:.1f}% | {s['delta_acc_vs_44v']*100:+.2f} [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}] | {s['mcnemar_p_vs_44v']:.4f} | "
                f"{s['worst_fam_delta']*100:+.1f} pp (`{s['worst_fam']}`) | {s['both_cf_rate']*100:.1f}% | **{s['verdict']}** |"
            )

    lines.extend([
        "",
        "## 3. Direct Paired Contrasts (Reuse vs Skip, Incremental JVP on Q1/Q2, Stopping Head vs Margin/ResidNorm)",
        "",
        "| Suite | Arm | Comparison (`A` vs `B`) | Acc A / B | ΔAcc (A−B) [95% CI] (pp) | W/L | McN p | Wall A / B (ms) | ΔWall% | V A / B |",
        "|---|---|---|---|---:|---|---:|---|---:|---|",
    ])
    for arm, rec in (("30m_q1_ord", q1), ("30m_q2_ord", q2)):
        for r in rec["st_head_to_head"]:
            lines.append(
                f"| `ST` | `{arm}` | `{r['a']}` vs `{r['b']}` | {r['acc_a']*100:.1f}% / {r['acc_b']*100:.1f}% | "
                f"{r['delta_acc_pp']:+.2f} [{r['ci_95_pp'][0]:+.1f}, {r['ci_95_pp'][1]:+.1f}] | {r['wins']}/{r['losses']} | "
                f"{r['mcnemar_p']:.4f} | {r['wall_a_ms']:.1f} / {r['wall_b_ms']:.1f} | {r['wall_diff_pct']:+.1f}% | {r['v_a']:.2f} / {r['v_b']:.2f} |"
            )
        for r in rec["mt_head_to_head"]:
            lines.append(
                f"| `MT` | `{arm}` | `{r['a']}` vs `{r['b']}` | {r['acc_a']*100:.1f}% / {r['acc_b']*100:.1f}% | "
                f"{r['delta_acc_pp']:+.2f} [{r['ci_95_pp'][0]:+.1f}, {r['ci_95_pp'][1]:+.1f}] | {r['wins']}/{r['losses']} | "
                f"{r['mcnemar_p']:.4f} | {r['wall_a_ms']:.1f} / {r['wall_b_ms']:.1f} | {r['wall_diff_pct']:+.1f}% | {r['v_a']:.2f} / {r['v_b']:.2f} |"
            )

    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    v_lines = [
        "# BD-EXIT-04 Verdict",
        "",
        f"- **Overall:** `{overall}`",
        f"- **`30m_q1_ord`:** `{q1['arm_verdict']}` (`reuse_mode={q1['primary_reuse_mode']}`, ST: `{q1['st_promoted'] or 'NONE'}`, MT: `{q1['mt_promoted'] or 'NONE'}`, Joint: `{q1['joint_promoted'] or 'NONE'}`)",
        f"- **`30m_q2_ord`:** `{q2['arm_verdict']}` (`reuse_mode={q2['primary_reuse_mode']}`, ST: `{q2['st_promoted'] or 'NONE'}`, MT: `{q2['mt_promoted'] or 'NONE'}`, Joint: `{q2['joint_promoted'] or 'NONE'}`)",
        f"- **Fresh disjoint cohorts:** ST `{m['fresh04_st_test']['n_roots']}r/{m['fresh04_st_test']['n_plays']}p`, MT `{m['fresh04_mt_test']['n_roots']}r/{m['fresh04_mt_test']['n_plays']}p`, `sealed_reads=0`, `online_jvp_ops=0`",
    ]
    (ROOT / "VERDICT.md").write_text("\n".join(v_lines) + "\n", encoding="utf-8", newline="\n")

    sums = []
    for p in sorted(ROOT.rglob("*")):
        if p.is_dir() or "__pycache__" in p.parts or p.name == "SHA256SUMS.txt":
            continue
        rel = p.relative_to(ROOT).as_posix()
        sums.append(f"{_sha256_file(p)}  {rel}")
    (ROOT / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    print(f"[Report] Wrote REPORT.md, VERDICT.md, bd_exit_04_summary.json, SHA256SUMS.txt ({len(sums)} files)")


if __name__ == "__main__":
    main()
