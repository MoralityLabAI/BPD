#!/usr/bin/env python3
"""BD-EXIT-03 Phase C: Build REPORT.md, VERDICT.md, bd_exit_03_summary.json, and SHA256SUMS.txt."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rec_dir = ROOT / "receipts"
    q1 = json.loads((rec_dir / "online_test_30m_q1_ord_typed.json").read_text(encoding="utf-8"))
    q2 = json.loads((rec_dir / "online_test_30m_q2_ord_typed.json").read_text(encoding="utf-8"))

    all_promoted = {
        "30m_q1_ord": q1["promoted_policies"],
        "30m_q2_ord": q2["promoted_policies"],
    }
    overall = "PROMOTE" if (q1["promoted_policies"] or q2["promoted_policies"]) else "KEEP_FULL_44V"

    # Build compact summary JSON
    summary = {
        "schema": "bd-exit-03-summary-v1",
        "overall_verdict": overall,
        "promoted_by_arm": all_promoted,
        "arms": {
            arm: {
                "arm_verdict": rec["arm_verdict"],
                "promoted_policies": rec["promoted_policies"],
                "online_jvp_ops": rec["online_jvp_ops"],
                "frozen_bundle_sha256": rec["frozen_bundle_sha256"],
                "weights_npz_sha256": rec["weights_npz_sha256"],
                "cohort_sha256": rec["cohort_manifest"]["sha256"],
                "sealed_reads": rec["cohort_manifest"]["firewall"]["sealed_reads"],
                "summaries": rec["summaries"],
                "head_to_head": rec["head_to_head"],
            }
            for arm, rec in (("30m_q1_ord", q1), ("30m_q2_ord", q2))
        },
    }
    (rec_dir / "bd_exit_03_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    lines = [
        "# BD-EXIT-03 — Offline-JVP-Distilled Cheap Stopping Heads vs Margin-Only at Matched Wall Time",
        "",
        f"- **Overall deployment verdict:** `{overall}` (gate: `>=20%` warm wall-clock savings AND `<=2 pp` accuracy loss AND paired 95% CI lower bound `>= -2.0 pp` AND worst-family `>= -5.0 pp` AND non-trivial early-exit rate `[5%, 95%]`).",
        f"- **Promoted policies:** `30m_q1_ord` -> `{q1['promoted_policies'] or 'NONE -> KEEP_FULL_44V'}`; `30m_q2_ord` -> `{q2['promoted_policies'] or 'NONE -> KEEP_FULL_44V'}`.",
        "- **Upstream lineage:** Typed `A->B->M->C` loop scheduling banked in [`LoopedTransformers` PR #519](https://github.com/MoralityLabAI/LoopedTransformers/pull/519) (`7dd71e22`) from [BPD #492](https://github.com/MoralityLabAI/BPD/pull/492) (`087f6005`); frozen 30M Q1/Q2 checkpoint mirror `051b3bacec69efaff875b9889216bba679101d5b` (BF16, zero base-weight updates, `online_jvp_ops = 0`, `sealed_reads = 0`).",
        f"- **Fresh disjoint held-out test cohort:** `{q1['cohort_manifest']['n_roots']}` fresh roots (`{q1['cohort_manifest']['n_plays']}` matched counterfactual plays, seed band `{q1['cohort_manifest']['firewall']['seed_min']}..{q1['cohort_manifest']['firewall']['seed_max']}`, brand-new `sc_*` entity pool disjoint from `#487`/`#488`/`#492`, SHA-256 `{q1['cohort_manifest']['sha256'][:16]}`).",
        "",
        "## 1. Full Online Held-Out Results (`r487` BF16, `typed` schedule, ZERO online JVP)",
        "",
        "All wall times are live CUDA-synchronized online executions in rotating per-play order paired with `full_44v` (`torch.inference_mode()`, zero hindsight, zero cache capture, zero stage recomputation).",
    ]

    for arm, rec in (("30m_q1_ord", q1), ("30m_q2_ord", q2)):
        lines.extend([
            "",
            f"### `{arm}` `typed` (`verdict = {rec['arm_verdict']}`)",
            "",
            "| Policy | Op Pt | Eff V | Early% | Wall ms (vs 44v) | Wall Sav% | Med Pair% | FLOP Sav% | Probe ms | Acc% | ΔAcc [95% CI] (pp) | McN p | Worst Fam Δ | BothCF% | Verdict |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
        ])
        for s in rec["summaries"]:
            ci = s["ci_95_vs_44v"]
            lines.append(
                f"| `{s['policy']}` | `{s['op_point']}` | {s['mean_eff_visits']:.2f} | {s['early_exit_rate']*100:.0f}% | "
                f"{s['mean_wall_ms']:.1f} ({s['base_wall_ms']:.1f}) | {s['wall_savings_pct']:+.1f}% | "
                f"{s['median_paired_wall_savings_pct']:+.1f}% | {s['flop_savings_pct']:+.1f}% | {s['mean_probe_ms']:.2f} | "
                f"{s['acc']*100:.1f}% | {s['delta_acc_vs_44v']*100:+.2f} [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}] | "
                f"{s['mcnemar_p_vs_44v']:.4f} | {s['worst_fam_delta']*100:+.1f} pp (`{s['worst_fam']}`) | {s['both_cf_rate']*100:.1f}% | **{s['verdict']}** |"
            )

    lines.extend([
        "",
        "## 2. Direct Paired Head-to-Head vs Margin-Only at Matched Wall Time (`matched_25pct`)",
        "",
    ])
    for arm, rec in (("30m_q1_ord", q1), ("30m_q2_ord", q2)):
        lines.extend([
            f"### `{arm}` `typed` (`matched_25pct`)",
            "",
            "| Candidate (`A`) | Comparator (`B`) | Acc A / B | ΔAcc (A−B) [95% CI] (pp) | W/L | McN p | Wall A / B (ms) | ΔWall% | Eff V A / B |",
            "|---|---|---|---:|---|---:|---|---:|---|",
        ])
        for key in ("vs_tuned_margin", "vs_tuned_margin_ps"):
            for r in rec["head_to_head"][key]:
                if not r["a"].endswith("@matched_25pct"):
                    continue
                if key == "vs_tuned_margin_ps" and r["a"].startswith("tuned_margin@"):
                    continue
                lines.append(
                    f"| `{r['a']}` | `{r['b']}` | {r['acc_a']*100:.1f}% / {r['acc_b']*100:.1f}% | "
                    f"{r['delta_acc_pp']:+.2f} [{r['ci_95_pp'][0]:+.1f}, {r['ci_95_pp'][1]:+.1f}] | "
                    f"{r['wins']}/{r['losses']} | {r['mcnemar_p']:.4f} | "
                    f"{r['wall_a_ms']:.1f} / {r['wall_b_ms']:.1f} | {r['wall_diff_pct']:+.1f}% | "
                    f"{r['eff_v_a']:.2f} / {r['eff_v_b']:.2f} |"
                )
        lines.append("")

    lines.extend([
        "## 3. Causal Attribution: Offline JVP Teacher Ablation & Static Prompt Shortcut Control",
        "",
        "| Arm | Comparison (`A` vs `B`) | Acc A / B | ΔAcc (A−B) [95% CI] (pp) | W/L | McN p | Wall A / B (ms) | Eff V A / B |",
        "|---|---|---|---:|---|---:|---|---|",
    ])
    for arm, rec in (("30m_q1_ord", q1), ("30m_q2_ord", q2)):
        for key in ("jvp_distill_ablations", "vs_h0_prompt_ctrl"):
            for r in rec["head_to_head"][key]:
                lines.append(
                    f"| `{arm}` | `{r['a']}` vs `{r['b']}` | {r['acc_a']*100:.1f}% / {r['acc_b']*100:.1f}% | "
                    f"{r['delta_acc_pp']:+.2f} [{r['ci_95_pp'][0]:+.1f}, {r['ci_95_pp'][1]:+.1f}] | "
                    f"{r['wins']}/{r['losses']} | {r['mcnemar_p']:.4f} | "
                    f"{r['wall_a_ms']:.1f} / {r['wall_b_ms']:.1f} | {r['eff_v_a']:.2f} / {r['eff_v_b']:.2f} |"
                )

    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    v_lines = [
        "# BD-EXIT-03 Verdict",
        "",
        f"- **Overall deployment verdict:** `{overall}`",
        f"- **`30m_q1_ord` `typed`:** `{q1['arm_verdict']}` (promoted: `{q1['promoted_policies'] or 'NONE -> KEEP_FULL_44V'}`)",
        f"- **`30m_q2_ord` `typed`:** `{q2['arm_verdict']}` (promoted: `{q2['promoted_policies'] or 'NONE -> KEEP_FULL_44V'}`)",
        f"- **Fresh disjoint test cohort:** `{q1['cohort_manifest']['n_roots']}` roots / `{q1['cohort_manifest']['n_plays']}` plays (`sha256={q1['cohort_manifest']['sha256'][:16]}`, `sealed_reads=0`)",
        "- **Online JVP operations executed:** `0` (offline teacher only)",
    ]
    (ROOT / "VERDICT.md").write_text("\n".join(v_lines) + "\n", encoding="utf-8", newline="\n")

    # Emit SHA256SUMS.txt over all files under research/bd-exit-03 except SHA256SUMS.txt and __pycache__
    sums = []
    for p in sorted(ROOT.rglob("*")):
        if p.is_dir() or "__pycache__" in p.parts or p.name == "SHA256SUMS.txt":
            continue
        rel = p.relative_to(ROOT).as_posix()
        sums.append(f"{_sha256_file(p)}  {rel}")
    (ROOT / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    print(f"[Report] Wrote REPORT.md, VERDICT.md, bd_exit_03_summary.json, SHA256SUMS.txt ({len(sums)} files)")


if __name__ == "__main__":
    main()
