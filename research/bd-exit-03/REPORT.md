# BD-EXIT-03 — Offline-JVP-Distilled Cheap Stopping Heads vs Margin-Only at Matched Wall Time

- **Overall deployment verdict:** `KEEP_FULL_44V` (gate: `>=20%` warm wall-clock savings AND `<=2 pp` accuracy loss AND paired 95% CI lower bound `>= -2.0 pp` AND worst-family `>= -5.0 pp` AND non-trivial early-exit rate `[5%, 95%]`).
- **Promoted policies:** `30m_q1_ord` -> `NONE -> KEEP_FULL_44V`; `30m_q2_ord` -> `NONE -> KEEP_FULL_44V`.
- **Upstream lineage:** Typed `A->B->M->C` loop scheduling banked in [`LoopedTransformers` PR #519](https://github.com/MoralityLabAI/LoopedTransformers/pull/519) (`7dd71e22`) from [BPD #492](https://github.com/MoralityLabAI/BPD/pull/492) (`087f6005`); frozen 30M Q1/Q2 checkpoint mirror `051b3bacec69efaff875b9889216bba679101d5b` (BF16, zero base-weight updates, `online_jvp_ops = 0`, `sealed_reads = 0`).
- **Fresh disjoint held-out test cohort:** `120` fresh roots (`240` matched counterfactual plays, seed band `2028010001..2028060020`, brand-new `sc_*` entity pool disjoint from `#487`/`#488`/`#492`, SHA-256 `e5c1ba5fb8bd1e45`).

## 1. Full Online Held-Out Results (`r487` BF16, `typed` schedule, ZERO online JVP)

All wall times are live CUDA-synchronized online executions in rotating per-play order paired with `full_44v` (`torch.inference_mode()`, zero hindsight, zero cache capture, zero stage recomputation).

### `30m_q1_ord` `typed` (`verdict = KEEP_FULL_44V`)

| Policy | Op Pt | Eff V | Early% | Wall ms (vs 44v) | Wall Sav% | Med Pair% | FLOP Sav% | Probe ms | Acc% | ΔAcc [95% CI] (pp) | McN p | Worst Fam Δ | BothCF% | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `full_44v` | `full` | 44.00 | 0% | 854.2 (854.2) | +0.0% | +0.0% | +0.0% | 0.00 | 88.3% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_recall`) | 78.3% | **BASELINE** |
| `fixed_typed_28v` | `fixed` | 28.00 | 100% | 528.5 (854.2) | +38.1% | +36.5% | +36.4% | 0.00 | 50.8% | -37.50 [-43.3, -31.2] | 0.0000 | -55.0 pp (`gimme_kv_early_prior`) | 11.7% | **KEEP_FULL_44V** |
| `fixed_typed_32v` | `fixed` | 32.00 | 100% | 609.2 (854.2) | +28.7% | +28.3% | +27.3% | 0.00 | 63.7% | -24.58 [-30.8, -17.9] | 0.0000 | -45.0 pp (`gimme_kv_early_prior`) | 31.7% | **KEEP_FULL_44V** |
| `fixed_typed_36v` | `fixed` | 36.00 | 100% | 673.1 (854.2) | +21.2% | +20.8% | +18.2% | 0.00 | 75.4% | -12.92 [-18.3, -7.9] | 0.0000 | -25.0 pp (`sc_kv_late_overwrite`) | 50.8% | **KEEP_FULL_44V** |
| `tuned_margin@matched_25pct` | `matched_25pct` | 32.68 | 96% | 670.0 (854.2) | +21.6% | +24.9% | +26.8% | 25.05 | 65.8% | -22.50 [-28.7, -16.2] | 0.0000 | -40.0 pp (`gimme_kv_early_prior`) | 36.7% | **KEEP_FULL_44V** |
| `tuned_margin_ps@matched_25pct` | `matched_25pct` | 33.08 | 100% | 648.0 (854.2) | +24.1% | +22.5% | +24.5% | 18.33 | 68.3% | -20.00 [-26.2, -14.2] | 0.0000 | -35.0 pp (`gimme_logic_dep`) | 40.0% | **KEEP_FULL_44V** |
| `h0_prompt_ctrl@matched_25pct` | `matched_25pct` | 33.40 | 100% | 660.5 (854.2) | +22.7% | +24.8% | +23.9% | 9.86 | 77.9% | -10.42 [-15.0, -5.8] | 0.0000 | -15.0 pp (`sc_kv_double_flip`) | 59.2% | **KEEP_FULL_44V** |
| `jvp_surr_only@matched_25pct` | `matched_25pct` | 33.08 | 100% | 673.3 (854.2) | +21.2% | +24.4% | +23.8% | 18.42 | 72.9% | -15.42 [-20.8, -10.4] | 0.0000 | -25.0 pp (`sc_kv_late_overwrite`) | 45.8% | **KEEP_FULL_44V** |
| `lin_jvp_distill@matched_25pct` | `matched_25pct` | 33.00 | 100% | 652.4 (854.2) | +23.6% | +24.1% | +24.4% | 14.84 | 83.3% | -5.00 [-9.2, -0.8] | 0.0357 | -7.5 pp (`gimme_kv_recall`) | 66.7% | **KEEP_FULL_44V** |
| `lin_direct_match@matched_25pct` | `matched_25pct` | 33.22 | 100% | 665.2 (854.2) | +22.1% | +22.2% | +24.4% | 15.07 | 80.4% | -7.92 [-12.5, -3.3] | 0.0009 | -10.0 pp (`gimme_kv_recall`) | 63.3% | **KEEP_FULL_44V** |
| `mlp_jvp_mt@matched_25pct` | `matched_25pct` | 32.73 | 99% | 657.2 (854.2) | +23.1% | +22.4% | +25.2% | 16.29 | 80.0% | -8.33 [-12.9, -4.2] | 0.0005 | -17.5 pp (`sc_kv_late_overwrite`) | 60.0% | **KEEP_FULL_44V** |
| `mlp_direct_match@matched_25pct` | `matched_25pct` | 33.27 | 99% | 652.1 (854.2) | +23.7% | +24.9% | +24.5% | 16.89 | 80.0% | -8.33 [-12.9, -3.8] | 0.0008 | -22.5 pp (`gimme_kv_recall`) | 61.7% | **KEEP_FULL_44V** |
| `tuned_margin@ni_2pp` | `ni_2pp` | 38.82 | 74% | 777.7 (854.2) | +9.0% | +9.1% | +11.9% | 24.32 | 80.8% | -7.50 [-11.7, -3.3] | 0.0014 | -15.0 pp (`sc_kv_late_overwrite`) | 65.0% | **KEEP_FULL_44V** |
| `tuned_margin_ps@ni_2pp` | `ni_2pp` | 38.60 | 84% | 791.0 (854.2) | +7.4% | +7.0% | +13.0% | 26.63 | 86.2% | -2.08 [-5.0, +0.8] | 0.2668 | -7.5 pp (`gimme_logic_dep`) | 75.0% | **KEEP_FULL_44V** |
| `h0_prompt_ctrl@ni_2pp` | `ni_2pp` | 39.52 | 83% | 801.1 (854.2) | +6.2% | +5.9% | +12.0% | 14.61 | 84.6% | -3.75 [-7.5, +0.4] | 0.1078 | -7.5 pp (`gimme_kv_recall`) | 70.8% | **KEEP_FULL_44V** |
| `jvp_surr_only@ni_2pp` | `ni_2pp` | 39.50 | 83% | 798.7 (854.2) | +6.5% | +5.5% | +11.7% | 25.57 | 85.0% | -3.33 [-7.1, +0.4] | 0.1516 | -7.5 pp (`gimme_kv_recall`) | 71.7% | **KEEP_FULL_44V** |
| `lin_jvp_distill@ni_2pp` | `ni_2pp` | 39.60 | 81% | 792.5 (854.2) | +7.2% | +6.5% | +11.3% | 22.25 | 84.6% | -3.75 [-6.2, -1.7] | 0.0039 | -7.5 pp (`sc_kv_late_overwrite`) | 70.8% | **KEEP_FULL_44V** |
| `lin_direct_match@ni_2pp` | `ni_2pp` | 39.25 | 78% | 796.1 (854.2) | +6.8% | +4.9% | +11.8% | 21.62 | 85.0% | -3.33 [-5.8, -1.2] | 0.0078 | -7.5 pp (`sc_kv_late_overwrite`) | 71.7% | **KEEP_FULL_44V** |
| `mlp_jvp_mt@ni_2pp` | `ni_2pp` | 37.78 | 90% | 751.9 (854.2) | +12.0% | +10.3% | +15.1% | 23.33 | 85.4% | -2.92 [-6.7, +0.4] | 0.1892 | -7.5 pp (`gimme_kv_recall`) | 72.5% | **KEEP_FULL_44V** |
| `mlp_direct_match@ni_2pp` | `ni_2pp` | 33.60 | 98% | 663.8 (854.2) | +22.3% | +20.8% | +23.9% | 17.49 | 80.0% | -8.33 [-12.9, -3.8] | 0.0008 | -22.5 pp (`gimme_kv_recall`) | 61.7% | **KEEP_FULL_44V** |

### `30m_q2_ord` `typed` (`verdict = KEEP_FULL_44V`)

| Policy | Op Pt | Eff V | Early% | Wall ms (vs 44v) | Wall Sav% | Med Pair% | FLOP Sav% | Probe ms | Acc% | ΔAcc [95% CI] (pp) | McN p | Worst Fam Δ | BothCF% | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `full_44v` | `full` | 44.00 | 0% | 507.7 (507.7) | +0.0% | +0.0% | +0.0% | 0.00 | 86.2% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_recall`) | 75.0% | **BASELINE** |
| `fixed_typed_28v` | `fixed` | 28.00 | 100% | 333.7 (507.7) | +34.3% | +36.2% | +36.4% | 0.00 | 71.2% | -15.00 [-20.8, -9.2] | 0.0000 | -20.0 pp (`gimme_logic_dep`) | 43.3% | **KEEP_FULL_44V** |
| `fixed_typed_36v` | `fixed` | 36.00 | 100% | 423.3 (507.7) | +16.6% | +18.1% | +18.2% | 0.00 | 67.9% | -18.33 [-23.8, -12.9] | 0.0000 | -40.0 pp (`sc_kv_late_overwrite`) | 39.2% | **KEEP_FULL_44V** |
| `fixed_typed_40v` | `fixed` | 40.00 | 100% | 470.2 (507.7) | +7.4% | +7.0% | +9.1% | 0.00 | 80.0% | -6.25 [-10.0, -2.1] | 0.0041 | -22.5 pp (`sc_lineage_override`) | 61.7% | **KEEP_FULL_44V** |
| `tuned_margin@matched_25pct` | `matched_25pct` | 31.77 | 77% | 397.6 (507.7) | +21.7% | +26.1% | +29.6% | 20.90 | 73.8% | -12.50 [-17.9, -7.1] | 0.0000 | -22.5 pp (`gimme_logic_dep`) | 50.0% | **KEEP_FULL_44V** |
| `tuned_margin_ps@matched_25pct` | `matched_25pct` | 32.68 | 79% | 406.9 (507.7) | +19.8% | +23.5% | +24.4% | 22.14 | 72.1% | -14.17 [-20.0, -8.8] | 0.0000 | -42.5 pp (`gimme_logic_dep`) | 49.2% | **KEEP_FULL_44V** |
| `h0_prompt_ctrl@matched_25pct` | `matched_25pct` | 32.98 | 81% | 400.6 (507.7) | +21.1% | +21.5% | +29.4% | 15.90 | 78.3% | -7.92 [-11.7, -4.6] | 0.0000 | -20.0 pp (`gimme_kv_early_prior`) | 58.3% | **KEEP_FULL_44V** |
| `jvp_surr_only@matched_25pct` | `matched_25pct` | 32.80 | 100% | 403.9 (507.7) | +20.4% | +20.1% | +29.5% | 18.94 | 74.6% | -11.67 [-16.7, -6.2] | 0.0000 | -22.5 pp (`sc_lineage_override`) | 50.8% | **KEEP_FULL_44V** |
| `lin_jvp_distill@matched_25pct` | `matched_25pct` | 32.88 | 86% | 400.2 (507.7) | +21.2% | +24.8% | +28.4% | 18.81 | 83.8% | -2.50 [-5.8, +0.4] | 0.1796 | -10.0 pp (`gimme_kv_recall`) | 67.5% | **KEEP_FULL_44V** |
| `lin_direct_match@matched_25pct` | `matched_25pct` | 32.68 | 85% | 406.1 (507.7) | +20.0% | +20.6% | +28.6% | 18.55 | 83.3% | -2.92 [-6.2, +0.4] | 0.1435 | -10.0 pp (`gimme_kv_recall`) | 66.7% | **KEEP_FULL_44V** |
| `mlp_jvp_mt@matched_25pct` | `matched_25pct` | 32.70 | 85% | 406.2 (507.7) | +20.0% | +21.7% | +29.1% | 19.59 | 83.3% | -2.92 [-6.2, +0.0] | 0.1185 | -10.0 pp (`gimme_kv_recall`) | 66.7% | **KEEP_FULL_44V** |
| `mlp_direct_match@matched_25pct` | `matched_25pct` | 33.07 | 79% | 409.4 (507.7) | +19.4% | +20.9% | +26.9% | 20.07 | 83.8% | -2.50 [-5.8, +0.4] | 0.1796 | -7.5 pp (`gimme_kv_recall`) | 67.5% | **KEEP_FULL_44V** |
| `tuned_margin@ni_2pp` | `ni_2pp` | 40.68 | 35% | 503.8 (507.7) | +0.8% | +0.4% | +7.0% | 26.68 | 84.6% | -1.67 [-3.3, -0.4] | 0.1250 | -5.0 pp (`gimme_logic_dep`) | 71.7% | **KEEP_FULL_44V** |
| `tuned_margin_ps@ni_2pp` | `ni_2pp` | 40.87 | 30% | 502.1 (507.7) | +1.1% | +0.1% | +6.5% | 27.00 | 85.4% | -0.83 [-2.1, +0.0] | 0.5000 | -2.5 pp (`gimme_logic_dep`) | 73.3% | **KEEP_FULL_44V** |
| `h0_prompt_ctrl@ni_2pp` | `ni_2pp` | 36.50 | 72% | 430.7 (507.7) | +15.2% | +13.5% | +22.3% | 16.11 | 81.7% | -4.58 [-7.5, -2.1] | 0.0034 | -12.5 pp (`gimme_kv_recall`) | 65.8% | **KEEP_FULL_44V** |
| `jvp_surr_only@ni_2pp` | `ni_2pp` | 38.87 | 41% | 494.9 (507.7) | +2.5% | +7.0% | +16.6% | 24.09 | 82.5% | -3.75 [-6.7, -1.2] | 0.0117 | -10.0 pp (`gimme_kv_recall`) | 67.5% | **KEEP_FULL_44V** |
| `lin_jvp_distill@ni_2pp` | `ni_2pp` | 32.40 | 88% | 417.8 (507.7) | +17.7% | +26.7% | +29.6% | 35.74 | 82.5% | -3.75 [-7.1, -0.4] | 0.0490 | -12.5 pp (`gimme_kv_recall`) | 65.0% | **KEEP_FULL_44V** |
| `lin_direct_match@ni_2pp` | `ni_2pp` | 32.68 | 85% | 409.9 (507.7) | +19.3% | +23.2% | +28.6% | 21.57 | 83.3% | -2.92 [-6.2, +0.4] | 0.1435 | -10.0 pp (`gimme_kv_recall`) | 66.7% | **KEEP_FULL_44V** |
| `mlp_jvp_mt@ni_2pp` | `ni_2pp` | 36.12 | 79% | 440.1 (507.7) | +13.3% | +12.7% | +21.9% | 22.73 | 84.6% | -1.67 [-4.2, +0.4] | 0.2891 | -7.5 pp (`gimme_kv_recall`) | 70.8% | **KEEP_FULL_44V** |
| `mlp_direct_match@ni_2pp` | `ni_2pp` | 31.48 | 84% | 378.4 (507.7) | +25.5% | +28.4% | +30.2% | 18.12 | 82.9% | -3.33 [-6.7, +0.0] | 0.0768 | -7.5 pp (`gimme_kv_recall`) | 65.8% | **KEEP_FULL_44V** |

## 2. Direct Paired Head-to-Head vs Margin-Only at Matched Wall Time (`matched_25pct`)

### `30m_q1_ord` `typed` (`matched_25pct`)

| Candidate (`A`) | Comparator (`B`) | Acc A / B | ΔAcc (A−B) [95% CI] (pp) | W/L | McN p | Wall A / B (ms) | ΔWall% | Eff V A / B |
|---|---|---|---:|---|---:|---|---:|---|
| `tuned_margin_ps@matched_25pct` | `tuned_margin@matched_25pct` | 68.3% / 65.8% | +2.50 [-2.9, +8.3] | 23/17 | 0.4296 | 648.0 / 670.0 | -3.3% | 33.08 / 32.68 |
| `h0_prompt_ctrl@matched_25pct` | `tuned_margin@matched_25pct` | 77.9% / 65.8% | +12.08 [+5.8, +17.9] | 42/13 | 0.0001 | 660.5 / 670.0 | -1.4% | 33.40 / 32.68 |
| `jvp_surr_only@matched_25pct` | `tuned_margin@matched_25pct` | 72.9% / 65.8% | +7.08 [+2.5, +11.7] | 25/8 | 0.0046 | 673.3 / 670.0 | +0.5% | 33.08 / 32.68 |
| `lin_jvp_distill@matched_25pct` | `tuned_margin@matched_25pct` | 83.3% / 65.8% | +17.50 [+12.1, +22.9] | 50/8 | 0.0000 | 652.4 / 670.0 | -2.6% | 33.00 / 32.68 |
| `lin_direct_match@matched_25pct` | `tuned_margin@matched_25pct` | 80.4% / 65.8% | +14.58 [+8.8, +20.4] | 47/12 | 0.0000 | 665.2 / 670.0 | -0.7% | 33.22 / 32.68 |
| `mlp_jvp_mt@matched_25pct` | `tuned_margin@matched_25pct` | 80.0% / 65.8% | +14.17 [+8.8, +19.6] | 48/14 | 0.0000 | 657.2 / 670.0 | -1.9% | 32.73 / 32.68 |
| `mlp_direct_match@matched_25pct` | `tuned_margin@matched_25pct` | 80.0% / 65.8% | +14.17 [+9.2, +19.2] | 43/9 | 0.0000 | 652.1 / 670.0 | -2.7% | 33.27 / 32.68 |
| `h0_prompt_ctrl@matched_25pct` | `tuned_margin_ps@matched_25pct` | 77.9% / 68.3% | +9.58 [+5.0, +14.6] | 31/8 | 0.0003 | 660.5 / 648.0 | +1.9% | 33.40 / 33.08 |
| `jvp_surr_only@matched_25pct` | `tuned_margin_ps@matched_25pct` | 72.9% / 68.3% | +4.58 [+1.2, +8.3] | 15/4 | 0.0192 | 673.3 / 648.0 | +3.9% | 33.08 / 33.08 |
| `lin_jvp_distill@matched_25pct` | `tuned_margin_ps@matched_25pct` | 83.3% / 68.3% | +15.00 [+10.0, +20.4] | 42/6 | 0.0000 | 652.4 / 648.0 | +0.7% | 33.00 / 33.08 |
| `lin_direct_match@matched_25pct` | `tuned_margin_ps@matched_25pct` | 80.4% / 68.3% | +12.08 [+7.1, +17.1] | 37/8 | 0.0000 | 665.2 / 648.0 | +2.7% | 33.22 / 33.08 |
| `mlp_jvp_mt@matched_25pct` | `tuned_margin_ps@matched_25pct` | 80.0% / 68.3% | +11.67 [+6.2, +17.1] | 40/12 | 0.0001 | 657.2 / 648.0 | +1.4% | 32.73 / 33.08 |
| `mlp_direct_match@matched_25pct` | `tuned_margin_ps@matched_25pct` | 80.0% / 68.3% | +11.67 [+6.2, +17.5] | 41/13 | 0.0002 | 652.1 / 648.0 | +0.6% | 33.27 / 33.08 |

### `30m_q2_ord` `typed` (`matched_25pct`)

| Candidate (`A`) | Comparator (`B`) | Acc A / B | ΔAcc (A−B) [95% CI] (pp) | W/L | McN p | Wall A / B (ms) | ΔWall% | Eff V A / B |
|---|---|---|---:|---|---:|---|---:|---|
| `tuned_margin_ps@matched_25pct` | `tuned_margin@matched_25pct` | 72.1% / 73.8% | -1.67 [-6.7, +3.3] | 15/19 | 0.6076 | 406.9 / 397.6 | +2.4% | 32.68 / 31.77 |
| `h0_prompt_ctrl@matched_25pct` | `tuned_margin@matched_25pct` | 78.3% / 73.8% | +4.58 [-0.8, +10.0] | 27/16 | 0.1263 | 400.6 / 397.6 | +0.8% | 32.98 / 31.77 |
| `jvp_surr_only@matched_25pct` | `tuned_margin@matched_25pct` | 74.6% / 73.8% | +0.83 [-4.2, +5.8] | 19/17 | 0.8679 | 403.9 / 397.6 | +1.6% | 32.80 / 31.77 |
| `lin_jvp_distill@matched_25pct` | `tuned_margin@matched_25pct` | 83.8% / 73.8% | +10.00 [+4.6, +15.4] | 35/11 | 0.0005 | 400.2 / 397.6 | +0.7% | 32.88 / 31.77 |
| `lin_direct_match@matched_25pct` | `tuned_margin@matched_25pct` | 83.3% / 73.8% | +9.58 [+4.2, +15.4] | 35/12 | 0.0011 | 406.1 / 397.6 | +2.1% | 32.68 / 31.77 |
| `mlp_jvp_mt@matched_25pct` | `tuned_margin@matched_25pct` | 83.3% / 73.8% | +9.58 [+4.2, +15.0] | 35/12 | 0.0011 | 406.2 / 397.6 | +2.2% | 32.70 / 31.77 |
| `mlp_direct_match@matched_25pct` | `tuned_margin@matched_25pct` | 83.8% / 73.8% | +10.00 [+4.6, +15.4] | 36/12 | 0.0007 | 409.4 / 397.6 | +3.0% | 33.07 / 31.77 |
| `h0_prompt_ctrl@matched_25pct` | `tuned_margin_ps@matched_25pct` | 78.3% / 72.1% | +6.25 [+0.4, +12.5] | 34/19 | 0.0534 | 400.6 / 406.9 | -1.6% | 32.98 / 32.68 |
| `jvp_surr_only@matched_25pct` | `tuned_margin_ps@matched_25pct` | 74.6% / 72.1% | +2.50 [-2.9, +8.3] | 25/19 | 0.4514 | 403.9 / 406.9 | -0.8% | 32.80 / 32.68 |
| `lin_jvp_distill@matched_25pct` | `tuned_margin_ps@matched_25pct` | 83.8% / 72.1% | +11.67 [+6.2, +17.5] | 39/11 | 0.0001 | 400.2 / 406.9 | -1.7% | 32.88 / 32.68 |
| `lin_direct_match@matched_25pct` | `tuned_margin_ps@matched_25pct` | 83.3% / 72.1% | +11.25 [+5.8, +17.1] | 39/12 | 0.0002 | 406.1 / 406.9 | -0.2% | 32.68 / 32.68 |
| `mlp_jvp_mt@matched_25pct` | `tuned_margin_ps@matched_25pct` | 83.3% / 72.1% | +11.25 [+5.8, +17.1] | 39/12 | 0.0002 | 406.2 / 406.9 | -0.2% | 32.70 / 32.68 |
| `mlp_direct_match@matched_25pct` | `tuned_margin_ps@matched_25pct` | 83.8% / 72.1% | +11.67 [+6.2, +17.5] | 39/11 | 0.0001 | 409.4 / 406.9 | +0.6% | 33.07 / 32.68 |

## 3. Causal Attribution: Offline JVP Teacher Ablation & Static Prompt Shortcut Control

| Arm | Comparison (`A` vs `B`) | Acc A / B | ΔAcc (A−B) [95% CI] (pp) | W/L | McN p | Wall A / B (ms) | Eff V A / B |
|---|---|---|---:|---|---:|---|---|
| `30m_q1_ord` | `lin_jvp_distill@matched_25pct` vs `lin_direct_match@matched_25pct` | 83.3% / 80.4% | +2.92 [+0.4, +5.8] | 9/2 | 0.0654 | 652.4 / 665.2 | 33.00 / 33.22 |
| `30m_q1_ord` | `mlp_jvp_mt@matched_25pct` vs `mlp_direct_match@matched_25pct` | 80.0% / 80.0% | +0.00 [-2.9, +3.3] | 8/8 | 1.0000 | 657.2 / 652.1 | 32.73 / 33.27 |
| `30m_q1_ord` | `lin_jvp_distill@ni_2pp` vs `lin_direct_match@ni_2pp` | 84.6% / 85.0% | -0.42 [-1.2, +0.0] | 0/1 | 1.0000 | 792.5 / 796.1 | 39.60 / 39.25 |
| `30m_q1_ord` | `mlp_jvp_mt@ni_2pp` vs `mlp_direct_match@ni_2pp` | 85.4% / 80.0% | +5.42 [+2.1, +9.2] | 16/3 | 0.0044 | 751.9 / 663.8 | 37.78 / 33.60 |
| `30m_q1_ord` | `jvp_surr_only@matched_25pct` vs `h0_prompt_ctrl@matched_25pct` | 72.9% / 77.9% | -5.00 [-9.6, -0.8] | 11/23 | 0.0576 | 673.3 / 660.5 | 33.08 / 33.40 |
| `30m_q1_ord` | `lin_jvp_distill@matched_25pct` vs `h0_prompt_ctrl@matched_25pct` | 83.3% / 77.9% | +5.42 [+1.7, +9.6] | 18/5 | 0.0106 | 652.4 / 660.5 | 33.00 / 33.40 |
| `30m_q1_ord` | `mlp_jvp_mt@matched_25pct` vs `h0_prompt_ctrl@matched_25pct` | 80.0% / 77.9% | +2.08 [-2.1, +6.2] | 16/11 | 0.4421 | 657.2 / 660.5 | 32.73 / 33.40 |
| `30m_q1_ord` | `jvp_surr_only@ni_2pp` vs `h0_prompt_ctrl@ni_2pp` | 85.0% / 84.6% | +0.42 [+0.0, +1.2] | 1/0 | 1.0000 | 798.7 / 801.1 | 39.50 / 39.52 |
| `30m_q1_ord` | `lin_jvp_distill@ni_2pp` vs `h0_prompt_ctrl@ni_2pp` | 84.6% / 84.6% | +0.00 [-3.3, +2.9] | 8/8 | 1.0000 | 792.5 / 801.1 | 39.60 / 39.52 |
| `30m_q1_ord` | `mlp_jvp_mt@ni_2pp` vs `h0_prompt_ctrl@ni_2pp` | 85.4% / 84.6% | +0.83 [-1.7, +3.3] | 5/3 | 0.7266 | 751.9 / 801.1 | 37.78 / 39.52 |
| `30m_q2_ord` | `lin_jvp_distill@matched_25pct` vs `lin_direct_match@matched_25pct` | 83.8% / 83.3% | +0.42 [-0.8, +2.1] | 2/1 | 1.0000 | 400.2 / 406.1 | 32.88 / 32.68 |
| `30m_q2_ord` | `mlp_jvp_mt@matched_25pct` vs `mlp_direct_match@matched_25pct` | 83.3% / 83.8% | -0.42 [-2.1, +0.8] | 1/2 | 1.0000 | 406.2 / 409.4 | 32.70 / 33.07 |
| `30m_q2_ord` | `lin_jvp_distill@ni_2pp` vs `lin_direct_match@ni_2pp` | 82.5% / 83.3% | -0.83 [-2.1, +0.0] | 0/2 | 0.5000 | 417.8 / 409.9 | 32.40 / 32.68 |
| `30m_q2_ord` | `mlp_jvp_mt@ni_2pp` vs `mlp_direct_match@ni_2pp` | 84.6% / 82.9% | +1.67 [-0.4, +4.2] | 6/2 | 0.2891 | 440.1 / 378.4 | 36.12 / 31.48 |
| `30m_q2_ord` | `jvp_surr_only@matched_25pct` vs `h0_prompt_ctrl@matched_25pct` | 74.6% / 78.3% | -3.75 [-8.8, +0.8] | 12/21 | 0.1628 | 403.9 / 400.6 | 32.80 / 32.98 |
| `30m_q2_ord` | `lin_jvp_distill@matched_25pct` vs `h0_prompt_ctrl@matched_25pct` | 83.8% / 78.3% | +5.42 [+2.5, +8.8] | 15/2 | 0.0024 | 400.2 / 400.6 | 32.88 / 32.98 |
| `30m_q2_ord` | `mlp_jvp_mt@matched_25pct` vs `h0_prompt_ctrl@matched_25pct` | 83.3% / 78.3% | +5.00 [+2.1, +8.3] | 14/2 | 0.0042 | 406.2 / 400.6 | 32.70 / 32.98 |
| `30m_q2_ord` | `jvp_surr_only@ni_2pp` vs `h0_prompt_ctrl@ni_2pp` | 82.5% / 81.7% | +0.83 [-1.2, +2.9] | 4/2 | 0.6875 | 494.9 / 430.7 | 38.87 / 36.50 |
| `30m_q2_ord` | `lin_jvp_distill@ni_2pp` vs `h0_prompt_ctrl@ni_2pp` | 82.5% / 81.7% | +0.83 [-2.1, +3.8] | 7/5 | 0.7744 | 417.8 / 430.7 | 32.40 / 36.50 |
| `30m_q2_ord` | `mlp_jvp_mt@ni_2pp` vs `h0_prompt_ctrl@ni_2pp` | 84.6% / 81.7% | +2.92 [+0.8, +5.4] | 8/1 | 0.0391 | 440.1 / 430.7 | 36.12 / 36.50 |

## 4. Measurement Notes & Key Findings

- **Deployment gate remains `KEEP_FULL_44V`:** No controller cleared the original promotion gate (`>=20%` warm wall savings, `<=2 pp` accuracy loss, paired 95% CI lower bound `>= -2.0 pp`, worst-family `>= -5.0 pp`, non-trivial early-exit rate). Closest candidate on fresh roots is `lin_jvp_distill@matched_25pct` (`30m_q2_ord`: `+21.2%` wall savings, `83.8%` vs `86.2%`, `-2.50 pp`, CI `[-5.8, +0.4]`, worst-family `-10.0 pp`; `30m_q1_ord`: `+23.6%` wall savings, `83.3%` vs `88.3%`, `-5.00 pp`, CI `[-9.2, -0.8]`, worst-family `-7.5 pp`).
- **Large matched-wall-time wins over margin-only:** At `matched_25pct` (`~20–24%` real warm wall-clock savings, zero online JVP), `lin_jvp_distill` decisively beats both `#492`'s `tuned_margin` and stronger per-step `tuned_margin_ps` while running at matched or faster wall clock, and beats static `h0_prompt_ctrl` on both arms (confirming genuine dynamic mid-loop trajectory signal beyond static prompt routing).
- **Offline JVP teacher attribution:** On `30m_q1_ord` (where online JVP held `+7.08 pp` over margin in `#492`), pure offline `jvp_surr_only` recovers `+7.08 pp` over `tuned_margin` at `+21.2%` real wall savings (converting `#492`'s `-5.0%` to `-44.1%` slowdown into net speedup), and `lin_jvp_distill` adds `+2.92 pp` over matched `lin_direct_match` (`83.3%` vs `80.4%`). On `30m_q2_ord` (where online JVP did not beat margin in `#492`), `lin_jvp_distill` (`83.8%`) and `lin_direct_match` (`83.3%`) perform nearly identically (`+0.42 pp`), showing that Q2's `+10.00 pp` win over margin comes primarily from mid-loop hidden-state + self-match supervision.
- **Independent replication of LSA depth non-monotonicity:** On `30m_q2_ord` fresh roots, `fixed_typed_28v` (`71.2%`) again outperforms `fixed_typed_36v` (`67.9%`, `-3.33 pp`), replicating `#492` / `LoopedTransformers` PR #519.
- **Instrumentation caveat on `Probe ms`:** End-to-end `Wall ms` is strictly CUDA-synchronized before play start and after final argmax readout with zero artificial non-decision syncs. Because the GPU executes trunk blocks asynchronously until the decision-boundary `.item()` transfer, `Probe ms` absorbs async CUDA queue drain from the preceding trunk stage and is an upper bound on probe compute (`~2K–66K` MACs, `<0.1 ms` standalone). Notice `lin_jvp_distill@matched_25pct` achieves `+23.6%` (`Q1`) / `+21.2%` (`Q2`) realized wall savings on `~25%` visit reduction (`33.0v` / `32.9v`).
- **Shared-GPU hygiene:** Executed via VRAMorama lease (`1,536 MiB`, `--guard-power 60`, zero resets) with per-play rotating policy order paired against `full_44v`; base model weights verified bit-identical before and after execution.
