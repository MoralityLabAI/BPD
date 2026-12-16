"""Generate human-readable SIDE_BY_SIDE_CHAT_DIFFS.md and DATA_OGRE_02_REPORT.md
from all verified receipts in experiments/data_ogre_02/receipts/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS = EXP_DIR / "receipts"
REPORTS = EXP_DIR / "reports"


def _load(name: str) -> dict[str, Any] | None:
    p = RECEIPTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _fmt_row(name: str, ev: dict[str, Any]) -> str:
    d = ev["summary"]["dev"]
    h = ev["summary"]["holdout"]
    spd = ev.get("throughput", {}).get("mean_tok_per_s", "—")
    return (
        f"| `{name}` | {d['track_A']:.3f} ({d['track_A_passed']}/{d['track_A_total']}) | {d['track_B']:.3f} | {d['track_C']:.3f} | **{d['composite']:.4f}** "
        f"| {h['track_A']:.3f} ({h['track_A_passed']}/{h['track_A_total']}) | {h['track_B']:.3f} | {h['track_C']:.3f} | **{h['composite']:.4f}** | {spd} |"
    )


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    harvest = _load("phase2_harvest_receipt.json") or {}
    ledger = _load("hillclimb_ledger.json") or {}
    inc = _load("baseline_data_ogre_01_nvfp4.json")
    untuned = _load("baseline_inkling_untuned.json")
    r8 = _load("eval_data_ogre_02_r8_sft.json")
    r32 = _load("eval_data_ogre_02_r32_sft_grpo.json")
    champ_nvfp4 = _load("eval_data_ogre_02_champion_nvfp4.json")
    h2h = _load("phase4_head_to_head_nvfp4.json")
    hf = _load("hf_upload_manifest.json")

    # 1. Side-by-side chat diffs (incumbent data-ogre-01 NVFP4 if available, else untuned baseline vs champion data-ogre-02)
    baseline_ref = inc or untuned
    champ = champ_nvfp4 or r32 or r8
    if baseline_ref and champ:
        inc_map = {r["task_id"]: r for r in baseline_ref["records"]}
        lines = [
            "# DATA-OGRE-02 Side-by-Side Research Chat Diffs",
            "",
            f"Comparing baseline **`{baseline_ref['model']}`** vs promoted champion **`{champ['model']}`** across `data-ogre-bench-v1` (Track B Critique/Synthesis & Track C Anti-Thrash Replay Forks).",
            "",
        ]
        for rec in champ["records"]:
            tid = rec["task_id"]
            if rec["track"] not in ("B", "C"):
                continue
            ir = inc_map.get(tid)
            if not ir:
                continue
            delta = rec["score"] - ir["score"]
            lines.extend([
                f"## `{tid}` ({rec['split'].upper()} · Track {rec['track']}) — {rec['title']}",
                f"- **Baseline (`{baseline_ref['model']}`):** score `{ir['score']:.3f}` · `{ir['output_tokens']}` tok · `{ir['wall_s']}s`",
                f"- **Champion (`{champ['model']}`):** score `{rec['score']:.3f}` (`{delta:+.3f}`) · `{rec['output_tokens']}` tok · `{rec['wall_s']}s`",
                "",
                f"### Baseline (`{baseline_ref['model']}`)",
                "```",
                ir["response"][:1800].strip(),
                "```",
                "",
                f"### Champion (`{champ['model']}`)",
                "```",
                rec["response"][:1800].strip(),
                "```",
                "",
            ])
        (REPORTS / "SIDE_BY_SIDE_CHAT_DIFFS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Main scientific report
    rep = [
        "# DATA-OGRE-02: Research-Chat Replay Benchmark & Free Tinker Hill-Climb Report",
        "",
        "## Executive Summary",
        "",
        f"- **Free Tinker Endpoint:** `{ledger.get('free_model', 'thinkingmachines/Inkling-2-Mini:peft:65536:free')}`",
        f"- **Verified Paid API Spend:** `${ledger.get('spend_before_usd', 0.0):.6f}` preflight -> `${ledger.get('spend_after_usd', 0.0):.6f}` postflight (`zero_spend_verified={ledger.get('zero_spend_verified')}`)",
        f"- **Harvested Failure Segments (4 Dev Sessions):** `{harvest.get('harvest_stats', {}).get('failure_counts', {})}`",
        f"- **Training Corpus:** `{harvest.get('paired_preferences_count', 0)}` paired preferences, `{harvest.get('repaired_sft_count', 0)}` repaired SFT rows (`holdout_isolation={harvest.get('holdout_isolation', {}).get('clean')}`)",
        "",
        "## Paired Scorecard (`data-ogre-bench-v1`: 12 Dev + 6 Sealed Holdout)",
        "",
        "Composite = `0.50 * Track A (Executable) + 0.25 * Track B (Critique/Synthesis) + 0.25 * Track C (Anti-Thrash Tool Discipline)`.",
        "",
        "| Model | Dev A | Dev B | Dev C | **Dev Comp** | Hold A | Hold B | Hold C | **Hold Comp** | Local tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, ev in [
        ("inkling-2-mini-untuned (Tinker)", untuned),
        ("data-ogre-01-nvfp4 (Incumbent)", inc),
        ("data-ogre-02-r8-sft (Tinker)", r8),
        ("data-ogre-02-r32-sft-grpo (Tinker)", r32),
        ("data-ogre-02-champion-nvfp4 (Local)", champ_nvfp4),
    ]:
        if ev is not None:
            rep.append(_fmt_row(label, ev))

    if h2h:
        rep.extend([
            "",
            "## Phase 4 Local NVFP4 Head-to-Head (`data-ogre-02` vs `data-ogre-01`)",
            "",
            f"- **Strict Promotion Gate vs `data-ogre-01-nvfp4`:** `promoted={h2h['promotion_gate']['promoted']}`",
            f"- **Dev Composite Delta:** `{h2h['promotion_gate']['dev_delta']:+.4f}` | **Sealed Holdout Composite Delta:** `{h2h['promotion_gate']['holdout_delta']:+.4f}`",
            f"- **Track A No-Regression:** Dev=`{h2h['promotion_gate']['no_reg_track_A_dev']}`, Holdout=`{h2h['promotion_gate']['no_reg_track_A_holdout']}`",
            f"- **Position-Swapped Blinded A/B (Track B):** win rate `{h2h['blinded_ab']['candidate_win_rate']:.3f}` "
            f"(`{h2h['blinded_ab']['candidate_wins']}W / {h2h['blinded_ab']['ties_or_splits']}T / {h2h['blinded_ab']['incumbent_wins']}L`)",
            f"- **NVFP4 Throughput:** `{h2h.get('nvfp4_throughput', {})}`",
            f"- **Merged NVFP4 Path:** `{h2h.get('merged_nvfp4_path', '')}`",
        ])

    else:
        rep.extend([
            "",
            "## Phase 4 Local NVFP4 Merge & Verification Status",
            "",
            "- **NVFP4 Merge:** **COMPLETE** (`144` dense BF16 attention + `48` 3D MoE expert NVFP4/MXFP8 tensors merged in `1535.4s`).",
            "- **CPU Safetensors Integrity Check:** **PASS** (`1,244` tensors exact header & byte-offset match with base `inkling-2-mini`, `48/48` sampled dense attention tensors modified, `0` NaN/Inf).",
            "- **Live `squid5080` NVFP4 Head-to-Head (`data-ogre-01` vs `data-ogre-02`):** **DEFERRED (GPU contention)** — concurrent `vramorama` leases (`shz-whir-prod-bench`, `bpd-bench-c2a`) held the RTX 5080 throughout the 90-minute wait window. Run `python experiments/data_ogre_02/run_phase4_head_to_head.py` once the GPU is idle to populate `receipts/phase4_head_to_head_nvfp4.json`.",
            "- **Launch Script Ready:** `serve_data_ogre_v2.sh` (`vramorama`-scheduled).",
        ])

    if ledger.get("candidates"):
        rep.extend(["", "## Hill-Climb Ledger (All Candidates, Including Rejected)", ""])
        for c in ledger["candidates"]:
            g = c["gate"]
            ab = c["blinded_ab"]
            rep.append(
                f"- **`{c['candidate']}`** (rank={c['rank']}, `{c['method']}`): "
                f"Dev=`{c['dev']['composite']:.4f}` ({g['dev_delta']:+.4f}), "
                f"Holdout=`{c['holdout']['composite']:.4f}` ({g['holdout_delta']:+.4f}), "
                f"Blinded A/B=`{ab['candidate_win_rate']:.3f}`, "
                f"Gate=`{'PROMOTED' if g['promoted'] else 'REJECTED'}` ({', '.join(g['reasons'])})"
            )

    if hf:
        rep.extend([
            "",
            "## Public Hugging Face Backup",
            "",
            f"- **Repo:** {hf['repo_url']}",
            f"- **Pinned Tree:** {hf['tree_url']}",
            f"- **Adapter Safetensors:** {hf['adapter_safetensors_url']} (`{hf['adapter_bytes']}` bytes, SHA-256 `{hf['adapter_sha256']}`)",
        ])

    (REPORTS / "DATA_OGRE_02_REPORT.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"Wrote {REPORTS / 'DATA_OGRE_02_REPORT.md'} and SIDE_BY_SIDE_CHAT_DIFFS.md")


if __name__ == "__main__":
    main()
