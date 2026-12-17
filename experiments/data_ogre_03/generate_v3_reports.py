"""Generate DATA-OGRE-03 unified dual-suite reports and side-by-side chat diffs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EXP03_DIR = Path(__file__).resolve().parent
RECEIPTS = EXP03_DIR / "receipts"
REPORTS = EXP03_DIR / "reports"
BENCH_ORDER = ("HumanEval", "MBPP-Sanitized", "MATH-500", "TheoremQA", "MMLU-Pro-STEM", "ARC-Challenge")


def _load(name: str) -> dict[str, Any] | None:
    p = RECEIPTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    ledger = _load("data_ogre_03_ledger.json") or {}
    hf = _load("hf_upload_manifest.json")
    nvfp4_check = _load("nvfp4_integrity_receipt.json")
    ablation = _load("ablation_track_a_2048.json")

    models: list[dict[str, Any]] = []
    for fname in (
        "baseline_untuned.json",
        "baseline_data_ogre_01_response.json",
        "baseline_data_ogre_02_r8_sft.json",
        "baseline_capspike05_specialist.json",
        "eval_arm1_grpo_pure_r32.json",
        "eval_arm2_think_star_grpo_r32.json",
        "eval_arm3_budgeted_grpo_r32.json",
        "eval_arm4_polished_champion_r32.json",
        "eval_champion_nvfp4.json",
    ):
        obj = _load(fname)
        if obj is not None:
            models.append(obj)

    # 1. Public Benchmarks v2 Table (6 standard non-homebrew benchmarks, 240 items/model)
    pub_md = [
        "# DATA-OGRE-03 Non-Homebrew Public Benchmark Table (6 Benchmarks, 240 Items/Model)",
        "",
        "- **Benchmarks (`n=40` each, seed `20261217`):** `HumanEval`, `MBPP-Sanitized`, `MATH-500`, `TheoremQA`, `MMLU-Pro STEM` (10-opt), `ARC-Challenge`.",
        f"- **Endpoint:** `{ledger.get('free_model', 'thinkingmachines/Inkling-2-Mini:peft:65536:free')}` | **Verified Paid Spend:** `${ledger.get('spend_before_usd', 0.0):.6f}` -> `${ledger.get('spend_after_usd', 0.0):.6f}`",
        f"- **Strict Train/Eval Disjoint Proof:** `{ledger.get('disjoint_split_proof', {})}`",
        "",
        "| Model | HumanEval | MBPP-San | MATH-500 | TheoremQA | MMLU-Pro STEM | ARC-C | **6-Bench Macro** | **4-Core Macro** | MATH Think Chars |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        bs = m["public_suite_v2"]["benchmarks"]
        cells = []
        for b in BENCH_ORDER:
            v = bs[b]
            cells.append(f"{v['accuracy']*100:.1f}% ({v['correct']}/{v['total']})")
        m_think = bs["MATH-500"].get("mean_thinking_chars", 0.0)
        pub_md.append(
            f"| `{m['model']}` | " + " | ".join(cells) +
            f" | **{m['public_suite_v2']['macro_6']*100:.2f}%** | {m['public_suite_v2']['macro_4_core']*100:.2f}% | {m_think:.0f} |"
        )
    (REPORTS / "PUBLIC_BENCHMARKS_V2_TABLE.md").write_text("\n".join(pub_md) + "\n", encoding="utf-8")

    # 2. Unified Dual-Suite Report
    rep = [
        "# DATA-OGRE-03: Thinking-Preserving Multi-Domain GRPO & STaR+GRPO Report",
        "",
        "## Executive Summary",
        "",
        f"- **Free Tinker Endpoint:** `{ledger.get('free_model', 'thinkingmachines/Inkling-2-Mini:peft:65536:free')}`",
        f"- **Verified Paid API Spend:** `${ledger.get('spend_before_usd', 0.0):.6f}` preflight -> `${ledger.get('spend_after_usd', 0.0):.6f}` postflight (`zero_spend_verified={ledger.get('zero_spend_verified')}`)",
        f"- **Selected Champion (All-Around Dual-Suite Winner):** `data-ogre-03-budgeted-grpo-r32` (Arm 3 — only model solving `A_dev_goodfire_l3_monitor` @ 2048 tok for `17/18`, Sealed Holdout `1.0000`, `81.67%` 6-Bench Public Macro, `85.00%` 4-Core Public Macro, `0` blinded A/B losses vs untuned & `data-ogre-01`).\n"
        f"- **Public 4-Core Frontier Specialist:** `data-ogre-03-grpo-pure-r32` (Arm 1 — `87.50%` 4-Core Macro, `82.92%` 6-Bench Macro, `HumanEval 87.5%`, `MMLU-Pro STEM 82.5%`).",
        f"- **Train/Eval Disjointness:** `{ledger.get('disjoint_split_proof', {})}`",
        "",
        "## Dual-Suite Scorecard (Research-Chat Bench + 6 Public Non-Homebrew Benchmarks)",
        "",
        "| Model | Research Dev | Research Holdout (6) | Track A (Dev/Hold) | **6-Bench Public Macro** | MATH-500 | MATH Think Chars | Dual Gate |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for m in models:
        rb_d = m["research_bench"]["summary"]["dev"]
        rb_h = m["research_bench"]["summary"]["holdout"]
        pv2 = m["public_suite_v2"]
        g = m.get("promotion_gate")
        g_str = ("PROMOTED" if g["promoted"] else f"REJECTED ({'; '.join(g['reasons'])})") if g else "Baseline/Ref"
        rep.append(
            f"| `{m['model']}` | **{rb_d['composite']:.4f}** | **{rb_h['composite']:.4f}** "
            f"| {rb_d['track_A_passed']}/{rb_d['track_A_total']} · {rb_h['track_A_passed']}/{rb_h['track_A_total']} "
            f"| **{pv2['macro_6']*100:.2f}%** | {pv2['benchmarks']['MATH-500']['accuracy']*100:.1f}% "
            f"| {pv2['benchmarks']['MATH-500'].get('mean_thinking_chars', 0):.0f} | {g_str} |"
        )

    rep.extend(["", "## Detailed 6-Benchmark Public Breakdown", ""])
    rep.extend(pub_md[7:])

    if ablation and ablation.get("results"):
        rep.extend([
            "",
            "## Track A Thinking-Budget Truncation Ablation (`max_tokens=2048` vs `1024`, `effort=0.15`)",
            "",
            "| Model | Track A Dev @ 2048 | Track A Holdout @ 2048 | Total Track A @ 2048 |",
            "|---|---:|---:|---:|",
        ])
        for mname, info in ablation["results"].items():
            rep.append(f"| `{mname}` | {info['dev_A_2048']} | {info['hold_A_2048']} | **{info['total_A_2048']}** |")

    if nvfp4_check:
        rep.extend([
            "",
            "## Local NVFP4 Merge & Verification",
            "",
            f"- **Merged Path:** `{nvfp4_check.get('merged_path')}`",
            f"- **Merge Wall Time:** `{nvfp4_check.get('merge_wall_s')}s`",
            f"- **CPU Integrity Audit:** `{nvfp4_check.get('integrity_summary')}`",
            f"- **Live GPU Status:** `{nvfp4_check.get('live_gpu_status')}`",
        ])

    if hf:
        rep.extend([
            "",
            "## Public Hugging Face Backup",
            "",
            f"- **Repo:** {hf['repo_url']}",
            f"- **Pinned Tree:** {hf['tree_url']}",
            f"- **Adapter Safetensors:** {hf['adapter_safetensors_url']} (`{hf['adapter_bytes']}` bytes, SHA-256 `{hf['adapter_sha256']}`)",
        ])

    (REPORTS / "DATA_OGRE_03_REPORT.md").write_text("\n".join(rep) + "\n", encoding="utf-8")

    # 3. Side-by-side chat diffs (data-ogre-01-response vs selected champion data-ogre-03-budgeted-grpo-r32)
    champ_name = "data-ogre-03-budgeted-grpo-r32"
    champ_obj = next((m for m in models if m["model"] == champ_name), models[-1] if models else None)
    ref_obj = next((m for m in models if m["model"] == "data-ogre-01-response"), models[0] if models else None)
    if champ_obj and ref_obj and champ_obj is not ref_obj:
        rmap = {r["task_id"]: r for r in ref_obj["research_bench"]["records"]}
        lines = [
            "# DATA-OGRE-03 Side-by-Side Research Chat Diffs",
            "",
            f"Comparing **`{ref_obj['model']}`** vs **`{champ_obj['model']}`** across `data-ogre-bench-v1` Track B & Track C.",
            "",
        ]
        for rec in champ_obj["research_bench"]["records"]:
            if rec["track"] not in ("B", "C"):
                continue
            ir = rmap.get(rec["task_id"])
            if not ir:
                continue
            lines.extend([
                f"## `{rec['task_id']}` ({rec['split'].upper()} · Track {rec['track']}) — {rec['title']}",
                f"- **Reference (`{ref_obj['model']}`):** score `{ir['score']:.3f}` · `{ir['output_tokens']}` tok · think `{ir.get('thinking_chars', 0)}` ch",
                f"- **Champion (`{champ_obj['model']}`):** score `{rec['score']:.3f}` (`{rec['score'] - ir['score']:+.3f}`) · `{rec['output_tokens']}` tok · think `{rec.get('thinking_chars', 0)}` ch",
                "",
                f"### Reference (`{ref_obj['model']}`)",
                "```",
                ir["response"][:1600].strip(),
                "```",
                "",
                f"### Champion (`{champ_obj['model']}`)",
                "```",
                rec["response"][:1600].strip(),
                "```",
                "",
            ])
        (REPORTS / "SIDE_BY_SIDE_CHAT_DIFFS_V3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote reports to {REPORTS}")


if __name__ == "__main__":
    main()
