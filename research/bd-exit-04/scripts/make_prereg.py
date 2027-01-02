#!/usr/bin/env python3
"""Emit BD-EXIT-04 PREREGISTRATION.md BEFORE touching fresh04_st_test or fresh04_mt_test."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    manifest = json.loads((ROOT / "receipts" / "fresh04_cohort_manifest.json").read_text(encoding="utf-8"))
    f_q1 = json.loads((ROOT / "frozen_heads" / "frozen_30m_q1_ord.json").read_text(encoding="utf-8"))
    f_q2 = json.loads((ROOT / "frozen_heads" / "frozen_30m_q2_ord.json").read_text(encoding="utf-8"))

    lines = [
        "# BD-EXIT-04 Preregistration — Cheap Stopping Head (#493) + Caterpillar Boundary Reuse (#491) + Multi-Token Decode",
        "",
        "Committed and pushed **BEFORE** executing a single forward pass on `fresh04_st_test` or `fresh04_mt_test`.",
        "",
        "## 1. Pinned Upstream Lineage & Mechanism",
        "- **Upstream components combined:**",
        "  - Typed `A->B->M->C` loop scheduling banked in [`LoopedTransformers` #519](https://github.com/MoralityLabAI/LoopedTransformers/pull/519) (`7dd71e22`) from [BPD #492](https://github.com/MoralityLabAI/BPD/pull/492) (`087f6005`).",
        "  - Cheap hidden-state stopping head (`[h_k, dh_k, traj_k]`, zero online JVP) from [BPD #493](https://github.com/MoralityLabAI/BPD/pull/493) (`86228c57`).",
        "  - Per-layer Caterpillar cached residual reuse (`h += alpha_v * cached_delta[phys]`) from [BPD #491](https://github.com/MoralityLabAI/BPD/pull/491) (`2bf1f2d1`).",
        "- **Selective extra visits & `M4_1`-protected multi-token decode:** Difficult cases run to full `44v` exact depth. Single-token uses the full typed reuse ladder (`24v..44v` on Q1; `28v..44v` on Q2). Multi-token autoregressive JSON decode uses the `M4_1`-protected ladder (`32v/36v/40v/44v`, preserving final memory readout `M4_1` `v32..35` exact while reusing `A4_1..A4_3` and selectively `B4_1`) with matched `\\n\\n`-position prefill stopping heads trained strictly on `mt_train` (`48r/96p`) and calibrated on `mt_cal` (`36r/72p`).",
        "- **Checkpoints (zero base-weight modification):** `AlephFunk/qwen-gimme-02-30m-checkpoints @ 051b3bacec69efaff875b9889216bba679101d5b` (`30m_q1_ord`, `30m_q2_ord`), native `Qwen3_5ForCausalLM` BF16 runner (`0.00e+00` hook parity) with `VisitIndexedHybridCache`.",
        "- **Fresh disjoint held-out cohorts (`sealed_reads = 0`, all prior bands `#487`/`#488`/`#491`/`#492`/`#493` forbidden):**",
        f"  - `fresh04_st_test`: `{manifest['fresh04_st_test']['n_roots']}` brand-new roots (`{manifest['fresh04_st_test']['n_plays']}` plays, 6 balanced families, brand-new `sc_*` entity pool), SHA-256 `{manifest['fresh04_st_test']['sha256']}`.",
        f"  - `fresh04_mt_test`: `{manifest['fresh04_mt_test']['n_roots']}` brand-new roots (`{manifest['fresh04_mt_test']['n_plays']}` unforced full multi-token JSON greedy generations across `mt_kv_recall`, `mt_kv_early_prior`, `mt_logic_dep`), SHA-256 `{manifest['fresh04_mt_test']['sha256']}`.",
        f"  - Seed band: `{manifest['firewall']['seed_min']}..{manifest['firewall']['seed_max']}`.",
        "",
        "## 2. Frozen Stopping+Reuse Bundles (SHA-256 Locked)",
        "",
        "| Arm | ST / MT Reuse Mode | Bundle SHA-256 | Weights `.npz` SHA-256 | Size | ST `cal` 44v | MT `cal` 44v Exact JSON |",
        "|---|---|---|---|---:|---:|---:|",
        f"| `30m_q1_ord` | `{f_q1['st_reuse_mode']}` / `{f_q1['mt_reuse_mode']}` | `{f_q1['bundle_sha256']}` | `{f_q1['weights_npz_sha256']}` | `{f_q1['weights_npz_bytes']/1e6:.2f} MB` | `{f_q1['st_cal_full_acc']*100:.1f}%` | `{f_q1['mt_cal_full_exact']*100:.1f}%` |",
        f"| `30m_q2_ord` | `{f_q2['st_reuse_mode']}` / `{f_q2['mt_reuse_mode']}` | `{f_q2['bundle_sha256']}` | `{f_q2['weights_npz_sha256']}` | `{f_q2['weights_npz_bytes']/1e6:.2f} MB` | `{f_q2['st_cal_full_acc']*100:.1f}%` | `{f_q2['mt_cal_full_exact']*100:.1f}%` |",
        "",
        "## 3. Frozen 1-Parameter Thresholds (`st_cal` & `mt_cal` previews)",
    ]

    for arm, fb in (("30m_q1_ord", f_q1), ("30m_q2_ord", f_q2)):
        lines.extend([
            "",
            f"### `{arm}` (`st={fb['st_reuse_mode']}`, `mt={fb['mt_reuse_mode']}`)",
            "| Controller | ST `gate_ni_2pp` `tau` | ST `cal` V (Sav%) | ST `cal` Acc (Δ/WF) | ST `@25%` `tau` (Acc) | MT `mt_gate` `tau` | MT `cal` V (Sav%) | MT `cal` Exact (Δ/WF) |",
            "|---|---:|---|---|---|---:|---|---|",
        ])
        for cname in fb["st_operating_points"]:
            sg = fb["st_operating_points"][cname]["gate_ni_2pp"]
            sm = fb["st_operating_points"][cname]["matched_25pct"]
            g = sg["cal_metrics"]
            m = sm["cal_metrics"]
            if cname in fb["mt_operating_points"]:
                mg = fb["mt_operating_points"][cname]["mt_gate_ni_2pp"]
                mc = mg["mt_cal_metrics"]
                m15 = fb["mt_operating_points"][cname]["mt_matched_15pct"]
                m15c = m15["mt_cal_metrics"]
                mt_cols = f"`{mg['tau']:.4f}` (`@15%: {m15['tau']:.4f}`) | {mc['mean_exact_visits']:.2f} ({mc['visit_savings_frac']*100:.1f}%) | {mc['acc']*100:.1f}% ({mc['delta_acc']*100:+.1f}/{mc['worst_fam_delta']*100:+.1f}; `@15%`: {m15c['acc']*100:.1f}%)"
            else:
                mt_cols = "— | — | —"
            lines.append(
                f"| `{cname}` | `{sg['tau']:.4f}` | {g['mean_exact_visits']:.2f} ({g['visit_savings_frac']*100:.1f}%) | "
                f"{g['acc']*100:.1f}% ({g['delta_acc']*100:+.1f}/{g['worst_fam_delta']*100:+.1f}) | "
                f"`{sm['tau']:.4f}` ({m['acc']*100:.1f}%) | {mt_cols} |"
            )

    lines.extend([
        "",
        "## 4. Exact Same Latency / Accuracy Deployment Promotion Gate (Both Single-Token & Multi-Token)",
        "A controller promotes over `full_44v` ONLY IF on the fresh held-out cohort it satisfies ALL of:",
        "1. Live CUDA-synchronized warm wall-clock savings `>= 20.0%` vs paired `full_44v`,",
        "2. Exact accuracy loss `<= 2.0 pp` (`delta >= -0.02`; full all-field exact JSON match on multi-token decode!),",
        "3. Paired 2,000-rep root-cluster bootstrap 95% CI lower bound `>= -2.0 pp`,",
        "4. Worst-family regression `>= -5.0 pp`,",
        "5. Non-trivial early-exit rate in `[5%, 95%]`.",
        "Otherwise the deployment baseline remains **`KEEP_FULL_44V`**.",
    ])

    out_p = ROOT / "PREREGISTRATION.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[Prereg] Wrote {out_p} ({out_p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
