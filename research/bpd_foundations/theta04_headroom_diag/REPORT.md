# BPD-THETA-04 · Intervention Headroom Diagnostic

**Bottom line: do not launch another attribution tournament on the 64-board support split.** Across **11 cached converged THETA-03 roots** (`4` frontier + `7` dev post-hoc, zero retraining), **no site and no dose cleared `+10 pp` clean-safe transfer (`≤ 5.0 pp` clean gross corruption)**. Best clean-safe transfer peaked at **`+2.344 pp`** (`all_model@0.01`, `fit_d = +29.55 pp`), while **oracle capacity** (query → query ceiling, never transfer evidence) reached **`+28.91 to +34.38 pp`** out of **`35.51 pp`** total headroom to 100%, with **`≤ 0.28 pp`** clean corruption. Meanwhile, **zero-edit test-time recurrence depth `r = 8`** gained **`+6.179 pp` mean (`+6.25 pp` median)** at **`0.71 pp`** clean gross corruption — **2.6×–4.6×** higher than any tested weight edit.

- Branch: `research/bpd-theta04-headroom-diag` (branched cleanly from banked THETA-03 `b91d99a5e2cde0bc1d5471d572bb0efeeafb872b`; `theta03_circuit_local/` unmodified)
- Receipt SHA-256: `afcc839892eb98d6b67e71005f3d12157c39fba328f4f5441ea9c001507522e9`
- Diagnostic only (`diagnostic_only: true`, `sealed_cohorts_touched: false`, `confirmation_authorized: false`)
- Hardware: RTX 3050 via `vramorama` (lease `d549163b`), `79 °C` soft / `≤ 74 °C` resume / `84.5 °C` hard (`max_temp_c = 81.0 °C`, `max_vram_used_mib = 297.0 MiB`, `peak_tree_private_gb = 2.427 GB`, `min_host_avail_gb = 9.638 GiB`, `59` cooldowns / `1,658.076s`, `elapsed_s = 2,673.563s`). Run 1 thermal stop (`85.0 °C`, before per-site checks were added) preserved at [headroom_run1_thermal_stop_telemetry.jsonl](receipts/headroom_run1_thermal_stop_telemetry.jsonl).
- Scope: strictly isolated from `MoralityLabAI/BPD`'s pre-existing dependency/Dependabot alerts.

## Baseline & Test-Time Depth Reference (`n = 11`)

- Mean base query repair exact: **`0.64489`** (`headroom_to_100_rep_pp = 35.511 pp`).
- Support/query batch sizes: `64` adapt repair, `64` adapt clean, `128` query repair, `128` query clean.
- Unmodified `r = 8` (zero weight edits): **`+6.179 pp` mean (`+6.25 pp` median)**, **`0.71 pp`** clean gross corruption.

## Best Clean-Safe Transfer vs Oracle Capacity (`n = 11`, `≤ 5 pp` clean corr)

| Site | Params | Best clean-safe transfer | `fit_d` (64 boards) | Clean corr | Best clean-safe `ORACLE` | `ORACLE` corr |
|---|---:|---|---:|---:|---|---:|
| `inj_proj` | 2,304 | **`+1.349 pp`** (`@0.01`, 10 steps) | `+0.568 pp` | `0.142 pp` | **`+28.906 pp`** (`@0.20`) | `0.284 pp` |
| `attn_projs` | 9,216 | **`+1.989 pp`** (`@0.01`, 50 steps) | `+12.216 pp` | `0.426 pp` | **`+32.102 pp`** (`@0.10`) | `0.071 pp` |
| `mlp_all` | 13,824 | **`+1.634 pp`** (`@0.01`, 50 steps) | `+5.824 pp` | `0.497 pp` | **`+30.824 pp`** (`@0.20`) | `0.284 pp` |
| `all_core` | 25,440 | **`+1.989 pp`** (`@0.01`, 50 steps) | `+23.580 pp` | `1.420 pp` | **`+33.523 pp`** (`@0.20`) | `0.071 pp` |
| `all_model` | 26,740 | **`+2.344 pp`** (`@0.01`, 50 steps) | `+29.545 pp` | `1.918 pp` | **`+34.375 pp`** (`@0.10`) | `0.142 pp` |

Cohort split matches: `frontier` (`n = 4`) best clean-safe transfer = `attn_projs@0.03(50)` (`+3.516 pp`, `fit_d = +31.250 pp`, `corr = 2.344 pp`); `dev` (`n = 7` post-hoc) best = `all_model@0.01(50)` (`+1.897 pp`, `fit_d = +27.679 pp`, `corr = 1.562 pp`).

## Support-Transfer Dose Ladder (`n = 11`, 50 steps `ball_proj`)

Raising dose makes generalization **monotonically worse** while `fit_d` climbs steeply — classic 64-board memorization:

| Site | `@0.01` | `@0.03` | `@0.05` | `@0.10` | `@0.20` | `@0.40` | `unbounded` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `inj_proj` `q_d` (`fit_d`) | `+1.14` (`+4.12`) | `+1.28` (`+14.63`) | `-0.35` (`+22.87`) | `-2.34` (`+28.27`) | `-5.33` (`+29.97`) | `-11.72` (`+28.84`) | `-13.78` (`+28.84`) |
| `inj_proj` clean corr | `0.50` | `1.21` | `2.34` | `3.83` | `6.18` | `9.66` | `12.36` |
| `attn_projs` `q_d` (`fit_d`) | `+1.99` (`+12.22`) | `+1.92` (`+29.40`) | `+0.14` (`+30.40`) | `-3.41` (`+31.82`) | `-14.84` (`+36.79`) | `-31.11` (`+28.98`) | `-42.26` (`+31.11`) |
| `attn_projs` clean corr | `0.43` | `1.78` | `2.56` | `5.47` | `12.00` | `26.28` | `38.21` |
| `mlp_all` `q_d` (`fit_d`) | `+1.63` (`+5.82`) | `+1.28` (`+20.03`) | `+0.99` (`+27.56`) | `+1.06` (`+35.51`) | `-2.70` (`+36.51`) | `-8.52` (`+37.36`) | `-20.53` (`+36.51`) |
| `mlp_all` clean corr | `0.50` | `0.99` | `2.27` | `3.48` | `4.47` | `9.09` | `14.91` |
| `all_core` `q_d` (`fit_d`) | `+1.99` (`+23.58`) | `+1.21` (`+33.38`) | `-3.83` (`+29.83`) | `-12.36` (`+36.65`) | `-27.13` (`+29.83`) | `-50.92` (`+2.27`) | `-61.08` (`-28.41`) |
| `all_core` clean corr | `1.42` | `3.55` | `8.24` | `10.72` | `25.50` | `57.10` | `79.19` |
| `all_model` `q_d` (`fit_d`) | `+2.34` (`+29.55`) | `-1.71` (`+35.51`) | `-8.24` (`+31.68`) | `-20.53` (`+35.37`) | `-41.62` (`+29.83`) | `-62.07` (`-36.08`) | `-62.36` (`-33.38`) |
| `all_model` clean corr | `1.92` | `5.18` | `9.02` | `17.47` | `39.06` | `84.66` | `86.01` |

Note: `mlp_all@0.10` had `1/11` roots cross `+10 pp` clean-safe (mean `+1.06 pp`); every other configuration had `0/11`.

### 10-Step vs 50-Step Control (`n = 11`)

Not optimizer-bound:
- `inj_proj@0.01`: `10`-step `ray_rescale` `+1.35 pp` (`0.14 pp` corr) vs `50`-step `ball_proj` `+1.14 pp` (`0.50 pp` corr).
- `all_core@0.01`: `10`-step `ball_proj` `+1.78 pp` (`1.63 pp` corr) vs `50`-step `ball_proj` `+1.99 pp` (`1.42 pp` corr).

### Oracle Capacity Curve (`n = 11`, 50 steps, `ORACLE_CAPACITY_UPPER_BOUND_NOT_TRANSFER`)

| Site | `@0.01` (corr) | `@0.05` (corr) | `@0.10` (corr) | `@0.20` (corr) | `unbounded` (corr) |
|---|---:|---:|---:|---:|---:|
| `inj_proj` | `+5.11` (`0.21`) | `+17.05` (`0.50`) | `+25.00` (`0.21`) | `+28.91` (`0.28`) | `+27.06` (`1.28`) |
| `attn_projs` | `+10.72` (`0.07`) | `+29.12` (`0.07`) | `+32.10` (`0.07`) | `+29.40` (`0.57`) | `+30.75` (`0.85`) |
| `mlp_all` | `+5.54` (`0.00`) | `+23.30` (`0.07`) | `+30.54` (`0.00`) | `+30.82` (`0.28`) | `+30.04` (`0.71`) |
| `all_core` | `+22.37` (`0.00`) | `+31.18` (`0.35`) | `+32.81` (`0.00`) | `+33.52` (`0.07`) | `-35.16` (`42.54`) |
| `all_model` | `+25.85` (`0.14`) | `+29.05` (`0.99`) | `+34.38` (`0.14`) | `+30.75` (`0.92`) | `-36.58` (`47.16`) |

Unbounded `all_core` / `all_model` with unclipped `lr = 0.015` AdamW overshoots into instability (even oracle collapses to `-35.16 / -36.58 pp`), confirming that the bounded ball ladder (`0.01..0.20`) captures true site capacity.

## Diagnosis & Implications

Flags: `NO_SITE_REACHED_10PP_CLEAN_SAFE_TRANSFER`, `GENERALIZATION_OR_SUPPORT_SIZE_BOUND_ORACLE_GE_10PP`.

1. **Not site-capacity bound:** Even `inj_proj` alone reaches `+28.91 pp` (`81%` of remaining error) under oracle optimization at `0.20` with `0.28 pp` clean corruption.
2. **Partially dose-limited at `0.01` for single-tensor edits:** `ORACLE inj_proj@0.01` caps at `+5.11 pp` (`mlp_all@0.01` at `+5.54 pp`), though `attn_projs@0.01` (`+10.72 pp`), `all_core@0.01` (`+22.37 pp`), and `all_model@0.01` (`+25.85 pp`) already clear `+10 pp` in oracle capacity.
3. **Dominant bottleneck is support-set generalization (`64` boards):** Dense adaptation memorizes the 64 repair boards (`fit_d = +12 to +37 pp`) while query accuracy stalls at `+1.1 to +2.3 pp` and degrades rapidly past `0.03`.
4. **Next-step gate before any new attribution tournament:** Either (a) expand/regularize the adaptation support regime (e.g., more distinct boards, stronger clean/weight regularization, or true low-rank/donor-constrained transfer) and verify unconstrained transfer clears `+10 pp` clean-safe on a pilot first, or (b) pivot to **test-time depth / recurrence control**, where zero-edit `r = 8` already unlocks `+6.18 pp` clean-safe headroom.

## Files

- [run_headroom_diag.py](run_headroom_diag.py)
- [headroom_diag_receipt.json](receipts/headroom_diag_receipt.json)
- [headroom_telemetry.jsonl](receipts/headroom_telemetry.jsonl)
- [headroom_run1_thermal_stop_telemetry.jsonl](receipts/headroom_run1_thermal_stop_telemetry.jsonl)
