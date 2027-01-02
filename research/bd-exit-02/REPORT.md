# BD-EXIT-02 — Typed Schedule vs Native-Prefix Reconciliation

- **Overall verdict:** `KEEP_FULL_44V` (`>=20%` warm wall-clock savings AND `<=2 pp` accuracy loss AND paired 95% CI lower bound `>= -2.0 pp` AND worst-family `>= -5.0 pp` AND non-trivial early-exit rate `[5%, 95%]` for adaptive policies).
- **Frozen-policy preregistration commit:** `def2391ce51bd4107db38e936db33b616cd340ce` (policies locked & SHA-256 verified before touching held-out `test`).
- **Upstream pins:** `#487 @ 8641085c3c850d8402c48dc44a5883b71abe843e14a7`, `#488 @ 185f80c21aeda5d7dd7707b38324577a873ed820`, checkpoint mirror `051b3bacec69efaff875b9889216bba679101d5b` (BF16, zero extra training, `0` paid compute, `sealed_reads = 0`).
- **Cohort:** `96` train / `72` cal / `120` held-out test roots (`240` plays) across 6 balanced families bridging `#487` (`sc_*` binary) and `#488` (`gimme_*` JSON digits). Seed band `2027910001..2027960048`.
- **LSA Banking Decision:**
  - Typed scheduling (`A→B→M→C`) advantage over `native_prefix` (`→C8`): **BANK IN LSA** (`typed - prefix >= +2 pp` at matched depth).
  - JVP net wall-clock savings over strong `tuned_margin`: **DO NOT BANK (margin dominates or gate unmet)**.

## 1. Cross-Runner Full-Depth BF16 Parity (`runner_487_orig` vs `runner_488_orig`)

| Arm | Plays | Max \|Δlogit\| | Pred Match | `r487` Acc | `r488` Acc | `r487` 44v ms | `r488` 44v ms | `r487` FD6 ms | `r488` fwAD3 ms | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `30m_q2_ord` | 12 | `2.48e-05` | 100% | 75.0% | 75.0% | 529.5 | 685.3 | 24.3 | 459.6 | `PASS` |
| `30m_q1_ord` | 12 | `1.72e-05` | 100% | 91.7% | 91.7% | 449.1 | 677.0 | 16.0 | 811.0 | `PASS` |

Both verbatim runners agree to `~2e-5` BF16 logits (`100%` argmax match on all 6 families), confirming **runner numerics do NOT explain the `#487` vs `#488` divergence**. However, `#488`'s unbatched 3-direction eager `forward_ad` JVP is **19–51× slower** (`460–811 ms/stage`) than `#487`'s batched `[6, 1, H]` centered-FD probe (`16–24 ms/stage`).

## 2. Single Side-by-Side Online Held-Out Table

All timings are live CUDA-synchronized online executions (zero hindsight, rotating per-play order paired with `full_44v` in the same session). Every cache capture, stage recompute, JVP probe, tuned-lens probe, candidate `lm_head`, and host transfer is charged explicitly (`discarded_branches = 0`, `cand_coda_evals = 1` on all trunk-aligned ladders).

| Arm | Runner | Schedule | Policy | n | Eff V | Early% | JVP% | Recomp | Wall ms (vs 44v) | Wall Sav% | Med Pair% | FLOP Sav% | Acc% | ΔAcc [95% CI] (pp) | McN p | Worst Fam Δ | BothCF% | Probe/Rec/JVP ms | Verdict |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| `30m_q1_ord` | `r487` | `native_prefix` | `full_44v` | 240 | 44.00 | 0% | 0% | 0.00 | 650 (650) | +0.0% | +0.0% | +0.0% | 83.3% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 73.3% | 0.0/0.0/0.0 | **BASELINE** |
| `30m_q1_ord` | `r487` | `native_prefix` | `fixed_prefix_28v` | 240 | 28.00 | 100% | 0% | 0.00 | 419 (650) | +35.5% | +36.9% | +36.4% | 37.5% | -45.83 [-52.5, -38.8] | 0.0000 | -77.5 pp (`gimme_kv_recall`) | 0.0% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `native_prefix` | `fixed_prefix_32v` | 240 | 32.00 | 100% | 0% | 0.00 | 479 (650) | +26.3% | +26.4% | +27.3% | 47.5% | -35.83 [-42.1, -29.6] | 0.0000 | -52.5 pp (`gimme_kv_recall`) | 10.0% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `native_prefix` | `fixed_prefix_36v` | 240 | 36.00 | 100% | 0% | 0.00 | 532 (650) | +18.1% | +18.1% | +18.2% | 50.4% | -32.92 [-38.3, -27.1] | 0.0000 | -47.5 pp (`sc_kv_late_overwrite`) | 14.2% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `native_prefix` | `tuned_margin@save_12v` | 240 | 32.23 | 87% | 0% | 0.00 | 519 (650) | +20.2% | +20.7% | +27.6% | 48.8% | -34.58 [-40.4, -28.7] | 0.0000 | -52.5 pp (`gimme_kv_recall`) | 13.3% | 11.9/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `native_prefix` | `tuned_margin@ni_2pp` | 240 | 42.60 | 25% | 0% | 0.00 | 679 (650) | -4.5% | -4.5% | +2.9% | 83.8% | +0.42 [+0.0, +1.2] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 73.3% | 16.5/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `native_prefix` | `jvp_flux_6@save_12v` | 240 | 30.12 | 100% | 100% | 0.00 | 767 (650) | -17.9% | -21.4% | +30.8% | 48.8% | -34.58 [-40.8, -28.7] | 0.0000 | -52.5 pp (`gimme_kv_recall`) | 14.2% | 0.0/320.8/252.3 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `native_prefix` | `jvp_flux_6@ni_2pp` | 240 | 42.88 | 45% | 100% | 0.00 | 1091 (650) | -67.8% | -69.5% | +1.7% | 83.8% | +0.42 [-2.5, +3.8] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 72.5% | 0.0/484.1/375.7 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `native_prefix` | `margin_sel_jvp@save_12v` | 240 | 31.53 | 92% | 20% | 0.80 | 553 (650) | +14.9% | +16.5% | +29.1% | 44.6% | -38.75 [-44.6, -32.5] | 0.0000 | -62.5 pp (`gimme_kv_recall`) | 7.5% | 11.0/52.0/39.1 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `native_prefix` | `margin_sel_jvp@ni_2pp` | 240 | 43.86 | 54% | 9% | 0.61 | 745 (650) | -14.6% | -14.1% | +0.4% | 81.2% | -2.08 [-4.6, +0.0] | 0.1250 | -7.5 pp (`sc_lineage_override`) | 68.3% | 17.2/42.8/34.5 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `typed` | `full_44v` | 240 | 44.00 | 0% | 0% | 0.00 | 678 (678) | +0.0% | +0.0% | +0.0% | 83.3% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 73.3% | 0.0/0.0/0.0 | **BASELINE** |
| `30m_q1_ord` | `r487` | `typed` | `fixed_typed_28v` | 240 | 28.00 | 100% | 0% | 0.00 | 433 (678) | +36.1% | +37.0% | +36.4% | 50.0% | -33.33 [-39.6, -26.7] | 0.0000 | -55.0 pp (`gimme_kv_early_prior`) | 16.7% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `typed` | `fixed_typed_32v` | 240 | 32.00 | 100% | 0% | 0.00 | 487 (678) | +28.1% | +27.2% | +27.3% | 63.7% | -19.58 [-25.4, -12.9] | 0.0000 | -50.0 pp (`gimme_kv_early_prior`) | 31.7% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `typed` | `fixed_typed_36v` | 240 | 36.00 | 100% | 0% | 0.00 | 539 (678) | +20.4% | +21.2% | +18.2% | 74.2% | -9.17 [-14.6, -3.3] | 0.0032 | -25.0 pp (`sc_kv_double_flip`) | 53.3% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `typed` | `tuned_margin@save_12v` | 240 | 31.80 | 99% | 0% | 0.00 | 515 (678) | +24.1% | +25.9% | +28.3% | 64.6% | -18.75 [-25.4, -12.1] | 0.0000 | -40.0 pp (`gimme_kv_early_prior`) | 36.7% | 6.8/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `typed` | `tuned_margin@ni_2pp` | 240 | 38.88 | 77% | 0% | 0.00 | 645 (678) | +4.9% | +3.7% | +11.6% | 76.2% | -7.08 [-11.2, -3.3] | 0.0015 | -15.0 pp (`sc_kv_double_flip`) | 58.3% | 12.5/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `typed` | `jvp_flux_6@save_12v` | 240 | 32.93 | 100% | 100% | 0.00 | 711 (678) | -5.0% | -8.2% | +24.6% | 71.2% | -12.08 [-17.5, -5.8] | 0.0002 | -22.5 pp (`gimme_kv_early_prior`) | 48.3% | 0.0/223.4/175.8 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `typed` | `jvp_flux_6@ni_2pp` | 240 | 40.80 | 78% | 100% | 0.00 | 977 (678) | -44.1% | -44.6% | +7.7% | 83.3% | +0.00 [-3.8, +3.8] | 1.0000 | -7.5 pp (`sc_kv_double_flip`) | 72.5% | 0.0/359.6/278.1 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `typed` | `margin_sel_jvp@save_12v` | 240 | 33.44 | 100% | 55% | 1.18 | 604 (678) | +10.8% | +13.9% | +25.5% | 58.3% | -25.00 [-31.7, -18.3] | 0.0000 | -42.5 pp (`gimme_kv_early_prior`) | 26.7% | 6.4/83.5/67.9 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r487` | `typed` | `margin_sel_jvp@ni_2pp` | 240 | 40.14 | 95% | 14% | 0.62 | 707 (678) | -4.3% | -2.3% | +8.4% | 76.7% | -6.67 [-11.2, -2.1] | 0.0139 | -17.5 pp (`sc_kv_double_flip`) | 58.3% | 11.1/47.0/34.5 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `native_prefix` | `full_44v` | 240 | 44.00 | 0% | 0% | 0.00 | 507 (507) | +0.0% | +0.0% | +0.0% | 83.3% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 73.3% | 0.0/0.0/0.0 | **BASELINE** |
| `30m_q1_ord` | `r488` | `native_prefix` | `fixed_prefix_28v` | 240 | 28.00 | 100% | 0% | 0.00 | 318 (507) | +37.3% | +36.9% | +36.4% | 37.5% | -45.83 [-52.5, -38.8] | 0.0000 | -77.5 pp (`gimme_kv_recall`) | 0.0% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `native_prefix` | `fixed_prefix_32v` | 240 | 32.00 | 100% | 0% | 0.00 | 360 (507) | +28.9% | +29.0% | +27.3% | 47.5% | -35.83 [-42.1, -29.6] | 0.0000 | -52.5 pp (`gimme_kv_recall`) | 10.0% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `native_prefix` | `fixed_prefix_36v` | 240 | 36.00 | 100% | 0% | 0.00 | 423 (507) | +16.6% | +18.1% | +18.2% | 50.4% | -32.92 [-38.3, -27.1] | 0.0000 | -47.5 pp (`sc_kv_late_overwrite`) | 14.2% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `native_prefix` | `tuned_margin@save_12v` | 240 | 32.23 | 87% | 0% | 0.00 | 446 (507) | +11.9% | +13.3% | +27.6% | 48.8% | -34.58 [-40.4, -28.7] | 0.0000 | -52.5 pp (`gimme_kv_recall`) | 13.3% | 8.3/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `native_prefix` | `tuned_margin@ni_2pp` | 240 | 42.60 | 25% | 0% | 0.00 | 590 (507) | -16.4% | -16.1% | +2.9% | 83.8% | +0.42 [+0.0, +1.2] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 73.3% | 11.3/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `native_prefix` | `jvp_flux_6@save_12v` | 48 | 30.27 | 100% | 100% | 0.00 | 2398 (502) | -377.6% | -391.0% | +30.4% | 58.3% | -27.08 [-39.6, -14.6] | 0.0024 | -37.5 pp (`sc_kv_late_overwrite`) | 25.0% | 0.0/266.0/1964.8 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `native_prefix` | `jvp_flux_6@ni_2pp` | 48 | 42.77 | 48% | 100% | 0.00 | 3708 (502) | -638.5% | -643.8% | +1.9% | 83.3% | -2.08 [-8.3, +4.2] | 1.0000 | -12.5 pp (`gimme_logic_dep`) | 70.8% | 0.0/400.3/3104.1 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `native_prefix` | `margin_sel_jvp@save_12v` | 48 | 32.51 | 94% | 23% | 0.94 | 864 (502) | -72.0% | -53.3% | +27.5% | 43.8% | -41.67 [-56.2, -27.1] | 0.0000 | -75.0 pp (`gimme_kv_early_prior`) | 0.0% | 6.5/53.5/427.4 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `native_prefix` | `margin_sel_jvp@ni_2pp` | 48 | 43.30 | 54% | 7% | 0.48 | 818 (502) | -62.9% | -52.5% | +1.6% | 81.2% | -4.17 [-10.4, +0.0] | 0.5000 | -12.5 pp (`sc_kv_double_flip`) | 66.7% | 11.6/28.1/217.9 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `typed` | `full_44v` | 240 | 44.00 | 0% | 0% | 0.00 | 652 (652) | +0.0% | +0.0% | +0.0% | 83.3% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 73.3% | 0.0/0.0/0.0 | **BASELINE** |
| `30m_q1_ord` | `r488` | `typed` | `fixed_typed_28v` | 240 | 28.00 | 100% | 0% | 0.00 | 413 (652) | +36.7% | +38.2% | +36.4% | 50.0% | -33.33 [-39.6, -26.7] | 0.0000 | -55.0 pp (`gimme_kv_early_prior`) | 16.7% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `typed` | `fixed_typed_32v` | 240 | 32.00 | 100% | 0% | 0.00 | 469 (652) | +28.1% | +27.4% | +27.3% | 63.7% | -19.58 [-25.4, -12.9] | 0.0000 | -50.0 pp (`gimme_kv_early_prior`) | 31.7% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `typed` | `fixed_typed_36v` | 240 | 36.00 | 100% | 0% | 0.00 | 531 (652) | +18.5% | +18.5% | +18.2% | 74.2% | -9.17 [-14.6, -3.3] | 0.0032 | -25.0 pp (`sc_kv_double_flip`) | 53.3% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `typed` | `tuned_margin@save_12v` | 240 | 31.80 | 99% | 0% | 0.00 | 560 (652) | +14.2% | +16.4% | +28.3% | 64.6% | -18.75 [-25.4, -12.1] | 0.0000 | -40.0 pp (`gimme_kv_early_prior`) | 36.7% | 6.6/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `typed` | `tuned_margin@ni_2pp` | 240 | 38.88 | 77% | 0% | 0.00 | 690 (652) | -5.9% | -3.8% | +11.6% | 76.2% | -7.08 [-11.2, -3.3] | 0.0015 | -15.0 pp (`sc_kv_double_flip`) | 58.3% | 9.7/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `typed` | `jvp_flux_6@save_12v` | 48 | 33.14 | 100% | 100% | 0.00 | 2381 (718) | -231.8% | -251.8% | +23.9% | 70.8% | -14.58 [-27.1, -2.1] | 0.0923 | -37.5 pp (`gimme_kv_early_prior`) | 45.8% | 0.0/247.3/1760.4 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `typed` | `jvp_flux_6@ni_2pp` | 48 | 40.73 | 81% | 100% | 0.00 | 3478 (718) | -384.6% | -374.9% | +7.8% | 85.4% | +0.00 [-8.3, +8.3] | 1.0000 | -12.5 pp (`sc_kv_double_flip`) | 75.0% | 0.0/376.6/2699.4 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `typed` | `margin_sel_jvp@save_12v` | 48 | 33.96 | 100% | 57% | 1.25 | 1318 (718) | -83.6% | -70.7% | +23.6% | 58.3% | -27.08 [-41.7, -12.5] | 0.0044 | -50.0 pp (`gimme_kv_recall`) | 25.0% | 5.0/96.7/705.1 | **KEEP_FULL_44V** |
| `30m_q1_ord` | `r488` | `typed` | `margin_sel_jvp@ni_2pp` | 48 | 40.81 | 90% | 13% | 0.60 | 1121 (718) | -56.1% | -33.7% | +7.2% | 79.2% | -6.25 [-14.6, +2.1] | 0.3750 | -25.0 pp (`sc_kv_late_overwrite`) | 62.5% | 10.3/52.9/346.2 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `native_prefix` | `full_44v` | 240 | 44.00 | 0% | 0% | 0.00 | 685 (685) | +0.0% | +0.0% | +0.0% | 82.9% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 71.7% | 0.0/0.0/0.0 | **BASELINE** |
| `30m_q2_ord` | `r487` | `native_prefix` | `fixed_prefix_28v` | 240 | 28.00 | 100% | 0% | 0.00 | 444 (685) | +35.2% | +35.4% | +36.4% | 77.1% | -5.83 [-11.2, +0.0] | 0.0541 | -15.0 pp (`sc_kv_late_overwrite`) | 60.0% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `native_prefix` | `fixed_prefix_32v` | 240 | 32.00 | 100% | 0% | 0.00 | 504 (685) | +26.5% | +27.5% | +27.3% | 61.3% | -21.67 [-27.9, -15.8] | 0.0000 | -35.0 pp (`gimme_kv_early_prior`) | 30.0% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `native_prefix` | `fixed_prefix_36v` | 240 | 36.00 | 100% | 0% | 0.00 | 561 (685) | +18.1% | +18.1% | +18.2% | 45.8% | -37.08 [-43.8, -30.4] | 0.0000 | -72.5 pp (`gimme_kv_recall`) | 11.7% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `native_prefix` | `tuned_margin@save_12v` | 240 | 30.13 | 75% | 0% | 0.00 | 506 (685) | +26.1% | +30.1% | +32.5% | 64.2% | -18.75 [-25.8, -11.7] | 0.0000 | -42.5 pp (`sc_kv_late_overwrite`) | 45.0% | 11.4/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `native_prefix` | `tuned_margin@ni_2pp` | 240 | 43.93 | 0% | 0% | 0.00 | 733 (685) | -7.0% | -7.5% | +0.1% | 82.9% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 71.7% | 18.4/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `native_prefix` | `jvp_flux_6@save_12v` | 240 | 30.76 | 80% | 100% | 0.00 | 767 (685) | -12.0% | -6.9% | +32.0% | 67.1% | -15.83 [-21.2, -10.4] | 0.0000 | -30.0 pp (`gimme_kv_recall`) | 42.5% | 0.0/317.8/234.8 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `native_prefix` | `jvp_flux_6@ni_2pp` | 240 | 44.63 | 0% | 100% | 0.00 | 1178 (685) | -71.9% | -70.2% | -1.5% | 82.9% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 71.7% | 0.0/516.1/386.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `native_prefix` | `margin_sel_jvp@save_12v` | 240 | 30.82 | 97% | 55% | 1.63 | 600 (685) | +12.4% | +9.4% | +32.8% | 45.0% | -37.92 [-45.4, -30.4] | 0.0000 | -57.5 pp (`sc_kv_late_overwrite`) | 16.7% | 7.2/110.8/86.3 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `native_prefix` | `margin_sel_jvp@ni_2pp` | 240 | 49.38 | 0% | 19% | 1.31 | 926 (685) | -35.1% | -31.5% | -12.4% | 82.9% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 71.7% | 18.9/98.0/75.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `typed` | `full_44v` | 240 | 44.00 | 0% | 0% | 0.00 | 507 (507) | +0.0% | +0.0% | +0.0% | 82.9% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 71.7% | 0.0/0.0/0.0 | **BASELINE** |
| `30m_q2_ord` | `r487` | `typed` | `fixed_typed_28v` | 240 | 28.00 | 100% | 0% | 0.00 | 328 (507) | +35.4% | +36.0% | +36.4% | 77.1% | -5.83 [-11.2, +0.0] | 0.0541 | -15.0 pp (`sc_kv_late_overwrite`) | 60.0% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `typed` | `fixed_typed_36v` | 240 | 36.00 | 100% | 0% | 0.00 | 428 (507) | +15.5% | +17.4% | +18.2% | 69.6% | -13.33 [-18.8, -7.9] | 0.0000 | -25.0 pp (`sc_kv_late_overwrite`) | 44.2% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `typed` | `fixed_typed_40v` | 240 | 40.00 | 100% | 0% | 0.00 | 466 (507) | +8.0% | +9.1% | +9.1% | 75.8% | -7.08 [-11.2, -3.3] | 0.0009 | -25.0 pp (`sc_lineage_override`) | 57.5% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `typed` | `tuned_margin@save_12v` | 240 | 30.13 | 87% | 0% | 0.00 | 364 (507) | +28.1% | +32.2% | +32.2% | 77.1% | -5.83 [-11.2, +0.0] | 0.0595 | -12.5 pp (`gimme_kv_early_prior`) | 58.3% | 6.1/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `typed` | `tuned_margin@ni_2pp` | 240 | 39.33 | 47% | 0% | 0.00 | 461 (507) | +9.1% | +7.2% | +10.0% | 82.1% | -0.83 [-2.9, +1.2] | 0.6875 | -5.0 pp (`sc_kv_double_flip`) | 70.0% | 4.3/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `typed` | `jvp_flux_6@save_12v` | 240 | 32.15 | 100% | 100% | 0.00 | 481 (507) | +5.2% | +9.4% | +31.0% | 73.8% | -9.17 [-14.6, -4.2] | 0.0016 | -25.0 pp (`gimme_kv_early_prior`) | 53.3% | 0.0/117.2/82.7 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `typed` | `jvp_flux_6@ni_2pp` | 240 | 39.38 | 38% | 100% | 0.00 | 598 (507) | -18.1% | -18.9% | +15.5% | 80.4% | -2.50 [-4.6, -0.8] | 0.0312 | -5.0 pp (`sc_kv_late_overwrite`) | 66.7% | 0.0/146.7/104.9 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `typed` | `margin_sel_jvp@save_12v` | 240 | 30.44 | 91% | 23% | 0.41 | 385 (507) | +24.0% | +29.5% | +32.9% | 73.8% | -9.17 [-15.0, -2.9] | 0.0046 | -27.5 pp (`gimme_kv_early_prior`) | 51.7% | 2.5/22.8/16.5 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r487` | `typed` | `margin_sel_jvp@ni_2pp` | 240 | 42.86 | 42% | 14% | 0.40 | 526 (507) | -3.9% | -3.6% | +2.8% | 82.5% | -0.42 [-1.2, +0.0] | 1.0000 | -2.5 pp (`gimme_logic_dep`) | 70.8% | 4.0/22.7/15.3 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `native_prefix` | `full_44v` | 240 | 44.00 | 0% | 0% | 0.00 | 641 (641) | +0.0% | +0.0% | +0.0% | 82.9% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 71.7% | 0.0/0.0/0.0 | **BASELINE** |
| `30m_q2_ord` | `r488` | `native_prefix` | `fixed_prefix_28v` | 240 | 28.00 | 100% | 0% | 0.00 | 419 (641) | +34.6% | +34.5% | +36.4% | 77.1% | -5.83 [-11.2, +0.0] | 0.0541 | -15.0 pp (`sc_kv_late_overwrite`) | 60.0% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `native_prefix` | `fixed_prefix_32v` | 240 | 32.00 | 100% | 0% | 0.00 | 474 (641) | +26.1% | +28.1% | +27.3% | 61.3% | -21.67 [-27.9, -15.8] | 0.0000 | -35.0 pp (`gimme_kv_early_prior`) | 30.0% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `native_prefix` | `fixed_prefix_36v` | 240 | 36.00 | 100% | 0% | 0.00 | 528 (641) | +17.8% | +17.9% | +18.2% | 45.8% | -37.08 [-43.8, -30.4] | 0.0000 | -72.5 pp (`gimme_kv_recall`) | 11.7% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `native_prefix` | `tuned_margin@save_12v` | 240 | 30.13 | 75% | 0% | 0.00 | 519 (641) | +19.1% | +24.7% | +32.5% | 64.2% | -18.75 [-25.8, -11.7] | 0.0000 | -42.5 pp (`sc_kv_late_overwrite`) | 45.0% | 9.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `native_prefix` | `tuned_margin@ni_2pp` | 240 | 43.93 | 0% | 0% | 0.00 | 776 (641) | -20.9% | -16.9% | +0.1% | 82.9% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 71.7% | 15.8/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `native_prefix` | `jvp_flux_6@save_12v` | 48 | 30.10 | 83% | 100% | 0.00 | 2984 (628) | -375.4% | -358.5% | +33.7% | 70.8% | -14.58 [-29.2, -2.1] | 0.0654 | -37.5 pp (`gimme_kv_early_prior`) | 50.0% | 0.0/307.9/2461.5 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `native_prefix` | `jvp_flux_6@ni_2pp` | 48 | 44.69 | 0% | 100% | 0.00 | 4738 (628) | -654.9% | -690.6% | -1.6% | 85.4% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 75.0% | 0.0/497.8/3970.8 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `native_prefix` | `margin_sel_jvp@save_12v` | 48 | 31.67 | 96% | 54% | 1.69 | 1522 (628) | -142.6% | -162.5% | +30.4% | 52.1% | -33.33 [-50.0, -16.7] | 0.0004 | -62.5 pp (`sc_kv_late_overwrite`) | 25.0% | 8.6/115.4/976.2 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `native_prefix` | `margin_sel_jvp@ni_2pp` | 48 | 48.87 | 0% | 17% | 1.19 | 1628 (628) | -159.4% | -134.9% | -11.1% | 85.4% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 75.0% | 12.8/82.3/696.6 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `typed` | `full_44v` | 240 | 44.00 | 0% | 0% | 0.00 | 670 (670) | +0.0% | +0.0% | +0.0% | 82.9% | +0.00 [+0.0, +0.0] | 1.0000 | +0.0 pp (`gimme_kv_early_prior`) | 71.7% | 0.0/0.0/0.0 | **BASELINE** |
| `30m_q2_ord` | `r488` | `typed` | `fixed_typed_28v` | 240 | 28.00 | 100% | 0% | 0.00 | 440 (670) | +34.3% | +36.8% | +36.4% | 77.1% | -5.83 [-11.2, +0.0] | 0.0541 | -15.0 pp (`sc_kv_late_overwrite`) | 60.0% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `typed` | `fixed_typed_36v` | 240 | 36.00 | 100% | 0% | 0.00 | 570 (670) | +14.9% | +16.7% | +18.2% | 69.6% | -13.33 [-18.8, -7.9] | 0.0000 | -25.0 pp (`sc_kv_late_overwrite`) | 44.2% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `typed` | `fixed_typed_40v` | 240 | 40.00 | 100% | 0% | 0.00 | 635 (670) | +5.2% | +8.8% | +9.1% | 75.8% | -7.08 [-11.2, -3.3] | 0.0009 | -25.0 pp (`sc_lineage_override`) | 57.5% | 0.0/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `typed` | `tuned_margin@save_12v` | 240 | 30.13 | 87% | 0% | 0.00 | 553 (670) | +17.4% | +22.0% | +32.2% | 77.1% | -5.83 [-11.2, +0.0] | 0.0595 | -12.5 pp (`gimme_kv_early_prior`) | 58.3% | 8.1/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `typed` | `tuned_margin@ni_2pp` | 240 | 39.33 | 47% | 0% | 0.00 | 711 (670) | -6.1% | -4.2% | +10.0% | 82.1% | -0.83 [-2.9, +1.2] | 0.6875 | -5.0 pp (`sc_kv_double_flip`) | 70.0% | 7.1/0.0/0.0 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `typed` | `jvp_flux_6@save_12v` | 48 | 31.81 | 100% | 100% | 0.00 | 2036 (658) | -209.6% | -189.6% | +31.5% | 72.9% | -12.50 [-27.1, +2.1] | 0.1460 | -37.5 pp (`gimme_kv_early_prior`) | 54.2% | 0.0/164.7/1451.8 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `typed` | `jvp_flux_6@ni_2pp` | 48 | 39.61 | 35% | 100% | 0.00 | 2214 (658) | -236.5% | -227.7% | +14.7% | 81.2% | -4.17 [-10.4, +0.0] | 0.5000 | -12.5 pp (`gimme_kv_early_prior`) | 66.7% | 0.0/204.1/1494.9 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `typed` | `margin_sel_jvp@save_12v` | 48 | 31.54 | 88% | 22% | 0.42 | 847 (658) | -28.8% | -7.6% | +29.7% | 68.8% | -16.67 [-29.2, -4.2] | 0.0386 | -50.0 pp (`gimme_logic_dep`) | 45.8% | 4.6/36.4/247.7 | **KEEP_FULL_44V** |
| `30m_q2_ord` | `r488` | `typed` | `margin_sel_jvp@ni_2pp` | 48 | 42.70 | 44% | 12% | 0.35 | 1015 (658) | -54.2% | -32.0% | +2.5% | 83.3% | -2.08 [-6.2, +0.0] | 1.0000 | -12.5 pp (`gimme_logic_dep`) | 70.8% | 7.4/28.6/246.2 | **KEEP_FULL_44V** |

## 3. Attribution: Typed Scheduling vs JVP Flux (`r487`, full 240-play cohort)

### `30m_q2_ord` (`KEEP_FULL_44V`)

**Matched fixed depth (`typed` A→B→M→C vs `native_prefix` →C8):**

| Depth | `typed` Acc% | `prefix` Acc% | `typed - prefix` (pp) | `typed` Wall% | `prefix` Wall% | `typed` FLOP% | `prefix` FLOP% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `28v` | 77.1% | 77.1% | +0.00 | +35.4% | +35.2% | +36.4% | +36.4% |
| `36v` | 69.6% | 45.8% | +23.75 | +15.5% | +18.1% | +18.2% | +18.2% |

**Adaptive JVP vs `tuned_margin` (same schedule & operating point, online-charged):**

| Schedule | Op Pt | Margin Wall%/Acc% | JVP6 Wall%/Acc% | SelJVP Wall%/Acc% | JVP6-Margin (Wall pp / Acc pp) | SelJVP-Margin (Wall pp / Acc pp) |
|---|---|---|---|---|---|---|
| `typed` | `save_12v` | +28.1% / 77.1% | +5.2% / 73.8% | +24.0% / 73.8% | -23.0 / -3.33 | -4.2 / -3.33 |
| `typed` | `ni_2pp` | +9.1% / 82.1% | -18.1% / 80.4% | -3.9% / 82.5% | -27.1 / -1.67 | -12.9 / +0.42 |
| `native_prefix` | `save_12v` | +26.1% / 64.2% | -12.0% / 67.1% | +12.4% / 45.0% | -38.1 / +2.92 | -13.7 / -19.17 |
| `native_prefix` | `ni_2pp` | -7.0% / 82.9% | -71.9% / 82.9% | -35.1% / 82.9% | -64.8 / +0.00 | -28.1 / +0.00 |

### `30m_q1_ord` (`KEEP_FULL_44V`)

**Matched fixed depth (`typed` A→B→M→C vs `native_prefix` →C8):**

| Depth | `typed` Acc% | `prefix` Acc% | `typed - prefix` (pp) | `typed` Wall% | `prefix` Wall% | `typed` FLOP% | `prefix` FLOP% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `28v` | 50.0% | 37.5% | +12.50 | +36.1% | +35.5% | +36.4% | +36.4% |
| `32v` | 63.7% | 47.5% | +16.25 | +28.1% | +26.3% | +27.3% | +27.3% |
| `36v` | 74.2% | 50.4% | +23.75 | +20.4% | +18.1% | +18.2% | +18.2% |

**Adaptive JVP vs `tuned_margin` (same schedule & operating point, online-charged):**

| Schedule | Op Pt | Margin Wall%/Acc% | JVP6 Wall%/Acc% | SelJVP Wall%/Acc% | JVP6-Margin (Wall pp / Acc pp) | SelJVP-Margin (Wall pp / Acc pp) |
|---|---|---|---|---|---|---|
| `typed` | `save_12v` | +24.1% / 64.6% | -5.0% / 71.2% | +10.8% / 58.3% | -29.0 / +6.67 | -13.2 / -6.25 |
| `typed` | `ni_2pp` | +4.9% / 76.2% | -44.1% / 83.3% | -4.3% / 76.7% | -49.0 / +7.08 | -9.2 / +0.42 |
| `native_prefix` | `save_12v` | +20.2% / 48.8% | -17.9% / 48.8% | +14.9% / 44.6% | -38.1 / +0.00 | -5.3 / -4.17 |
| `native_prefix` | `ni_2pp` | -4.5% / 83.8% | -67.8% / 83.8% | -14.6% / 81.2% | -63.3 / +0.00 | -10.1 / -2.50 |

## 3b. Cross-Runner Held-Out Parity (`r487` vs `r488` on Identical `test` Plays)

| Arm | Schedule | Policy | n | `r487` Acc% | `r488` Acc% | Δ (pp) | `r487` Eff V | `r488` Eff V |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `30m_q1_ord` | `native_prefix` | `fixed_prefix_28v` | 240 | 37.5% | 37.5% | +0.00 | 28.00 | 28.00 |
| `30m_q1_ord` | `native_prefix` | `fixed_prefix_32v` | 240 | 47.5% | 47.5% | +0.00 | 32.00 | 32.00 |
| `30m_q1_ord` | `native_prefix` | `fixed_prefix_36v` | 240 | 50.4% | 50.4% | +0.00 | 36.00 | 36.00 |
| `30m_q1_ord` | `native_prefix` | `full_44v` | 240 | 83.3% | 83.3% | +0.00 | 44.00 | 44.00 |
| `30m_q1_ord` | `native_prefix` | `tuned_margin@ni_2pp` | 240 | 83.8% | 83.8% | +0.00 | 42.60 | 42.60 |
| `30m_q1_ord` | `native_prefix` | `tuned_margin@save_12v` | 240 | 48.8% | 48.8% | +0.00 | 32.23 | 32.23 |
| `30m_q1_ord` | `typed` | `fixed_typed_28v` | 240 | 50.0% | 50.0% | +0.00 | 28.00 | 28.00 |
| `30m_q1_ord` | `typed` | `fixed_typed_32v` | 240 | 63.7% | 63.7% | +0.00 | 32.00 | 32.00 |
| `30m_q1_ord` | `typed` | `fixed_typed_36v` | 240 | 74.2% | 74.2% | +0.00 | 36.00 | 36.00 |
| `30m_q1_ord` | `typed` | `full_44v` | 240 | 83.3% | 83.3% | +0.00 | 44.00 | 44.00 |
| `30m_q1_ord` | `typed` | `tuned_margin@ni_2pp` | 240 | 76.2% | 76.2% | +0.00 | 38.88 | 38.88 |
| `30m_q1_ord` | `typed` | `tuned_margin@save_12v` | 240 | 64.6% | 64.6% | +0.00 | 31.80 | 31.80 |
| `30m_q2_ord` | `native_prefix` | `fixed_prefix_28v` | 240 | 77.1% | 77.1% | +0.00 | 28.00 | 28.00 |
| `30m_q2_ord` | `native_prefix` | `fixed_prefix_32v` | 240 | 61.3% | 61.3% | +0.00 | 32.00 | 32.00 |
| `30m_q2_ord` | `native_prefix` | `fixed_prefix_36v` | 240 | 45.8% | 45.8% | +0.00 | 36.00 | 36.00 |
| `30m_q2_ord` | `native_prefix` | `full_44v` | 240 | 82.9% | 82.9% | +0.00 | 44.00 | 44.00 |
| `30m_q2_ord` | `native_prefix` | `tuned_margin@ni_2pp` | 240 | 82.9% | 82.9% | +0.00 | 43.93 | 43.93 |
| `30m_q2_ord` | `native_prefix` | `tuned_margin@save_12v` | 240 | 64.2% | 64.2% | +0.00 | 30.13 | 30.13 |
| `30m_q2_ord` | `typed` | `fixed_typed_28v` | 240 | 77.1% | 77.1% | +0.00 | 28.00 | 28.00 |
| `30m_q2_ord` | `typed` | `fixed_typed_36v` | 240 | 69.6% | 69.6% | +0.00 | 36.00 | 36.00 |
| `30m_q2_ord` | `typed` | `fixed_typed_40v` | 240 | 75.8% | 75.8% | +0.00 | 40.00 | 40.00 |
| `30m_q2_ord` | `typed` | `full_44v` | 240 | 82.9% | 82.9% | +0.00 | 44.00 | 44.00 |
| `30m_q2_ord` | `typed` | `tuned_margin@ni_2pp` | 240 | 82.1% | 82.1% | +0.00 | 39.33 | 39.33 |
| `30m_q2_ord` | `typed` | `tuned_margin@save_12v` | 240 | 77.1% | 77.1% | +0.00 | 30.13 | 30.13 |

## 4. Limitations & Caveats

- Shared-GPU contention was present via `vramorama` during timing; rotating per-play pairing with `full_44v` mitigates drift, and exact analytic `flop_savings_pct` provides a contention-free comparator alongside `wall_savings_pct` and `wall_savings_med_paired_pct`.
- On `jvp_flux_6`, the `Rec` component in `Probe/Rec/JVP ms` records the **full wall time of decision stages executed with `return_prefix_cache=True`** (stage compute + cache-split overhead combined), whereas on `margin_sel_jvp` it records **only the extra triggered 4-block recompute + cache capture**.
- On `r488`, adaptive rows ran under `torch.no_grad()` (required by `forward_ad`) while `full_44v` ran under `torch.inference_mode()`, adding ~`60–90 ms` eager autograd-metadata overhead on `r488` adaptive timings (`r487` used `torch.inference_mode()` for both baseline and adaptive rows, so `r487` comparisons are strictly apples-to-apples).
- **Important nuance on JVP accuracy vs net wall-clock savings:** On `30m_q1_ord` `typed` (`r487`, `n=240`), `jvp_flux_6` genuinely outperformed `tuned_margin` in **accuracy** by `+6.67 pp` (`71.2%` vs `64.6%` at `save_12v`) and `+7.08 pp` (`83.3%` vs `76.2%` at `ni_2pp`), confirming real false-convergence signal on `Q1` — yet still lost `-29.0 pp` / `-49.0 pp` in online wall clock (`-5.0%` / `-44.1%` vs `44v`). On `30m_q2_ord` `typed`, `jvp_flux_6` lost on both accuracy (`-1.67` to `-3.33 pp`) and wall clock (`-23.0` to `-27.1 pp`).
- On `r488`, unbatched 3-direction `forward_ad` JVP (`460–811 ms/stage`) was run on a deterministic stratified subset of held-out roots (`r488_jvp_roots_per_fam = 4`, `n=48`) while `full_44v`, fixed references, and `tuned_margin` ran on the full held-out cohort (`n=240`); exact `n` is reported on every row.
- Zero base-weight modification (`weights_sha256_before == weights_sha256_after`), zero paid compute, zero sealed-reserve access (`sealed_reads = 0`).
