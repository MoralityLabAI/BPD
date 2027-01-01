# BD-EXIT-01 (Native Gimme Schemas): Calibrated Adaptive Loop Depth & Astra 04–07 False-Convergence Audit

> [!IMPORTANT]
> **Isolation note:** Executed on branch `research/bd-exit-01-native-gimme` (disjoint worktree, fresh seed bands `2027810001..`, zero sealed-reserve access, zero weight edits) using the native Gimme chat/JSON task schemas where `30m_q2_ord` and `30m_q1_ord` are genuinely competent (`75%–100%`).

## Pinned Provenance & Anchors

- **Astra 04–07:** `MoralityLabAI/RSITopology@b2bc6bfff489c2cb32d8029b6f3cef705a17e407` (`resolution/PROOF.md`, `fixed/README.md`, `fixed/GAP.md`) — *long resolution trajectories can retain fixed flux, so never equate stationary geometry with correctness.*
- **Deli-overlay #483:** `MoralityLabAI/BPD@f3fb60c732d026f2c48dc4438ff23164279de7da`
- **Checkpoints:** `AlephFunk/qwen-gimme-02-30m-checkpoints@051b3bacec69efaff875b9889216bba679101d5b`
  - `30m_q2_ord`: weights SHA-256 `947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180` (`unchanged=True`), frozen policy SHA-256 `c894e6cdbf3805ca0a78bb5f1ca2c56b497e3344699e039a62e5ff399a35671e`
  - `30m_q1_ord`: weights SHA-256 `00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d` (`unchanged=True`), frozen policy SHA-256 `4102935878e29ffde8e60245c0c065cab3ca264a740f499708196f686d355951`
- **Disjoint cohorts (`sealed_reads = 0`):** `train=60` roots (`240` plays), `cal=30` roots (`120` plays), `test=60` roots (`240` plays); families: `kv_recall, kv_early_prior, logic_dependency` (excluded at-chance `logic_state_cf`: `18.8%` / `12.5%` vs `20%` chance).

## Executive Verdict Summary

| Checkpoint | Verdict | Anchor Budget (`cal`) | Realized Eff. Visits (Saved) | Acc vs Full (`44v`) | Δ vs Full `[95% CI]` | Worst Family Δ | AURC `full_all` vs `ord_conv` / `margin_scalar` / `full_no_jvp` | `low_disp` False-Conv AUROC (best JVP) |
|---|---|---:|---:|---:|---|---:|---|---:|
| `30m_q2_ord` | **`CONDITIONAL`** | `28.0v` | `27.73v` (`36.98%`) | `73.75%` vs `82.08%` | `-8.33%` `[-15.00%, -2.08%]` | `-12.50%` | `0.2982` vs `0.4065` / `0.4248` / `0.2984` | `0.5714` |
| `30m_q1_ord` | **`FAIL`** | `28.0v` | `27.61v` (`37.24%`) | `45.00%` vs `80.42%` | `-35.42%` `[-47.92%, -23.75%]` | `-57.50%` | `0.4803` vs `0.5145` / `0.5268` / `0.4784` | `0.6983` |

## 1. Exact Numerical Parity & Probe Compute Accounting (Phase 0)

| Checkpoint | WY vs Seq Max Abs Err | Prefix-Cache Max Abs Err | Analytic `forward_ad` JVP vs FD Rel Err | Sparse vs Full JVP Rel Err | MAC Sparse JVP / Stage | MAC `vocab_lens` / Exit | Eager Python Stage / JVP Wall (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `30m_q2_ord` | `1.34e-07` | `3.58e-07` | `6.64e-04` | `1.10e-06` | `0.0204v` | `0.0233v` | `143.0` / `197.3` |
| `30m_q1_ord` | `1.34e-07` | `2.38e-07` | `5.37e-04` | `5.29e-07` | `0.0204v` | `0.0233v` | `86.9` / `102.9` |

> **Bug caught & fixed during Phase 0:** The initial 6-step nilpotent WY squaring overflowed to `inf × 0 = NaN` on correlated keys (`beta ≈ 0.99`) in `kv_recall` / `kv_early_prior`, collapsing accuracy to `0.0%`. Replacing it with exact `torch.linalg.solve_triangular` (and exact analytic dual derivative `d(A^-1) = -A^-1 (dA) A^-1`) restored exact parity (`5.19e-06` even on correlated keys) and jumped `30m_q2_ord` competence to `87.5%–100.0%`.

> **Honest wall-clock caveat:** At the MAC level, causal sparse last-token JVP costs only `~0.02–0.05` visits per stage (`2/S × 4` visits). In our unfused Python eager-loop prototype, `forward_ad` dual-tensor dispatch runs in `~103–197 ms` vs `~87–143 ms` for a chunked full-sequence stage pass due to kernel-launch overhead. Equal-compute tables below use MAC-adjusted sparse effective visits (`mean_eff_visits_sparse`), and naive full-sequence JVP (`4.0v/stage`) is also recorded in every JSON receipt.

## 2. Results — `30m_q2_ord`

### 2.1 Untouched `test` Family Competence & Non-Monotone Depth Curves (`C8` Exit Acc)

| Family | `n_plays` (`n_roots`) | Both-CF Full | `16v` | `20v` | `24v` | `28v` | `32v` | `36v` | `40v` | `44v` | `EWFR` (`16..40v`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `kv_early_prior` | 80 (20) | 90.00% | 40.00% | 35.00% | 53.75% | 90.00% | 65.00% | 38.75% | 53.75% | 95.00% | `[44, 48, 33, 7, 25, 45, 33]` |
| `kv_recall` | 80 (20) | 75.00% | 12.50% | 12.50% | 47.50% | 82.50% | 53.75% | 15.00% | 48.75% | 87.50% | `[60, 60, 33, 4, 27, 58, 34]` |
| `logic_dependency` | 80 (20) | 60.00% | 32.50% | 40.00% | 42.50% | 66.25% | 66.25% | 40.00% | 53.75% | 63.75% | `[35, 35, 26, 10, 19, 35, 21]` |

### 2.2 Equal-Compute Risk-Coverage (`AURC`, Lower = Better) & Matched-Budget Curve Accuracy (`test`)

| Policy | `AURC` ↓ | Acc @ `24v` | Acc @ `28v` | Acc @ `32v` | Acc @ `36v` | Acc @ `40v` |
|---|---:|---:|---:|---:|---:|---:|
| `margin_only` | **`0.2791`** | 59.82% | 72.99% | 79.58% | 77.09% | 81.03% |
| `full_no_disp` | **`0.2804`** | 54.76% | 77.38% | 80.27% | 80.79% | 80.55% |
| `full_no_energy` | **`0.2872`** | 47.56% | 78.44% | 78.95% | 80.02% | 81.44% |
| `full_all_selfsup` | **`0.2922`** | 47.58% | 77.64% | 80.20% | 79.58% | 80.55% |
| `full_no_jvp_selfsup` | **`0.2937`** | 48.14% | 78.60% | 80.15% | 80.31% | 79.80% |
| `displacement_only` | **`0.2965`** | 47.92% | 79.53% | 79.64% | 81.25% | 81.25% |
| `full_no_depth` | **`0.2969`** | 48.03% | 75.55% | 79.17% | 78.78% | 82.18% |
| `full_all` | **`0.2982`** | 47.57% | 74.95% | 79.84% | 79.56% | 81.78% |
| `full_no_jvp` | **`0.2984`** | 46.63% | 78.28% | 80.65% | 79.28% | 80.84% |
| `geom_no_margin` | **`0.3004`** | 50.12% | 76.53% | 78.14% | 77.59% | 79.21% |
| `energy_only` | **`0.3121`** | 47.38% | 79.58% | 79.29% | 77.62% | 79.29% |
| `jvp_only` | **`0.3326`** | 47.83% | 61.11% | 68.65% | 78.02% | 81.87% |
| `energy_kin_scalar` | **`0.4005`** | 40.19% | 51.55% | 64.96% | 73.41% | 74.61% |
| `ord_conv_disp` | **`0.4065`** | 39.68% | 49.60% | 63.75% | 73.79% | 74.57% |
| `margin_scalar` | **`0.4248`** | 45.42% | 52.69% | 60.36% | 62.80% | 65.21% |
| `jvp_resid_scalar` | **`0.5784`** | 47.79% | 37.68% | 32.80% | 31.12% | 50.77% |

### 2.3 Strictly `cal`-Frozen Threshold Evaluations on Untouched `test`

#### Target Budget `24.0v` (Anchor `full_all` realized `25.03v` | Fixed-Mix: `56.06%` | Random 100-seed: `45.09% ± 2.44%`)

| Policy | Realized Eff. V | Saved % | Acc | Match Full | Both-CF | Worst Fam Δ | Early-Wrong (Full-Right) | Non-Trivial | Δ vs `full_all` / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `full_all` | `25.03` | 43.12% | **53.33%** | 61.25% | 16.67% | -38.75% | 112 (78) | `True` | vs `44v`: `[-37.92%, -20.00%]` |
| `full_all_selfsup` | `24.39` | 44.57% | **48.33%** | 55.83% | 11.67% | -41.25% | 124 (90) | `True` |  |
| `full_no_jvp` | `24.22` | 44.96% | **48.33%** | 55.00% | 11.67% | -41.25% | 124 (91) | `True` | `full-nojvp=5.00%` (p=0.004181) |
| `full_no_disp` | `24.57` | 44.15% | **57.92%** | 63.33% | 28.33% | -30.00% | 101 (70) | `True` |  |
| `full_no_energy` | `24.02` | 45.42% | **47.50%** | 53.75% | 11.67% | -41.25% | 126 (93) | `True` |  |
| `full_no_depth` | `24.98` | 43.23% | **52.08%** | 60.00% | 16.67% | -38.75% | 115 (81) | `True` |  |
| `margin_only` | `24.19` | 45.03% | **59.58%** | 65.00% | 36.67% | -28.75% | 97 (64) | `True` | `full-mo=-6.25%` (p=0.04438) |
| `margin_scalar` | `24.87` | 43.47% | **47.50%** | 53.75% | 18.33% | -41.25% | 126 (92) | `True` | `full-ms=5.83%` (p=0.02882) |
| `ord_conv_disp` | `24.70` | 43.86% | **39.17%** | 39.17% | 10.00% | -65.00% | 134 (119) | `True` | `full-ord=14.17%` (p=0.003374) |
| `jvp_only` | `24.05` | 45.34% | **47.92%** | 54.17% | 11.67% | -41.25% | 125 (92) | `True` |  |
| `jvp_resid_scalar` | `23.90` | 45.68% | **48.33%** | 53.75% | 13.33% | -41.25% | 124 (92) | `True` |  |
| `displacement_only` | `24.00` | 45.45% | **47.92%** | 54.17% | 11.67% | -41.25% | 125 (92) | `True` |  |
| `energy_only` | `24.00` | 45.45% | **47.92%** | 54.17% | 11.67% | -41.25% | 125 (92) | `True` |  |
| `geom_no_margin` | `24.90` | 43.40% | **51.67%** | 59.58% | 15.00% | -40.00% | 116 (82) | `True` |  |

#### Target Budget `28.0v` (Anchor `full_all` realized `27.73v` | Fixed-Mix: `77.45%` | Random 100-seed: `49.69% ± 2.84%`)

| Policy | Realized Eff. V | Saved % | Acc | Match Full | Both-CF | Worst Fam Δ | Early-Wrong (Full-Right) | Non-Trivial | Δ vs `full_all` / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `full_all` | `27.73` | 36.98% | **73.75%** | 81.67% | 53.33% | -12.50% | 62 (31) | `True` | vs `44v`: `[-15.00%, -2.08%]` |
| `full_all_selfsup` | `27.41` | 37.70% | **71.67%** | 79.58% | 50.00% | -13.75% | 68 (35) | `True` |  |
| `full_no_jvp` | `27.63` | 37.21% | **75.00%** | 81.67% | 55.00% | -11.25% | 60 (29) | `True` | `full-nojvp=-1.25%` (p=0.25) |
| `full_no_disp` | `27.97` | 36.44% | **77.50%** | 82.92% | 60.00% | -7.50% | 54 (25) | `True` |  |
| `full_no_energy` | `27.87` | 36.67% | **77.50%** | 85.42% | 60.00% | -5.00% | 54 (23) | `True` |  |
| `full_no_depth` | `27.88` | 36.63% | **74.58%** | 83.33% | 55.00% | -10.00% | 60 (29) | `True` |  |
| `margin_only` | `28.21` | 35.88% | **75.00%** | 80.00% | 51.67% | -11.25% | 60 (30) | `True` | `full-mo=-1.25%` (p=0.5078) |
| `margin_scalar` | `28.03` | 36.30% | **52.92%** | 57.50% | 25.00% | -40.00% | 107 (84) | `True` | `full-ms=20.83%` (p=1e-06) |
| `ord_conv_disp` | `28.70` | 34.77% | **52.50%** | 53.33% | 21.67% | -38.75% | 100 (87) | `True` | `full-ord=21.25%` (p=1e-06) |
| `jvp_only` | `27.94` | 36.50% | **61.25%** | 68.33% | 36.67% | -37.50% | 90 (62) | `True` |  |
| `jvp_resid_scalar` | `27.27` | 38.02% | **39.58%** | 43.75% | 3.33% | -60.00% | 145 (111) | `True` |  |
| `displacement_only` | `28.00` | 36.36% | **79.58%** | 85.00% | 66.67% | -5.00% | 49 (21) | `True` |  |
| `energy_only` | `28.00` | 36.36% | **79.58%** | 85.00% | 66.67% | -5.00% | 49 (21) | `True` |  |
| `geom_no_margin` | `27.96` | 36.46% | **75.83%** | 83.75% | 58.33% | -7.50% | 57 (27) | `True` |  |

#### Target Budget `32.0v` (Anchor `full_all` realized `33.02v` | Fixed-Mix: `53.93%` | Random 100-seed: `59.60% ± 3.09%`)

| Policy | Realized Eff. V | Saved % | Acc | Match Full | Both-CF | Worst Fam Δ | Early-Wrong (Full-Right) | Non-Trivial | Δ vs `full_all` / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `full_all` | `33.02` | 24.96% | **79.17%** | 91.25% | 68.33% | -5.00% | 36 (14) | `True` | vs `44v`: `[-7.92%, 2.08%]` |
| `full_all_selfsup` | `31.49` | 28.44% | **80.83%** | 91.25% | 73.33% | -5.00% | 36 (12) | `True` |  |
| `full_no_jvp` | `30.66` | 30.32% | **81.67%** | 91.25% | 73.33% | -5.00% | 38 (11) | `True` | `full-nojvp=-2.50%` (p=0.07031) |
| `full_no_disp` | `32.56` | 25.99% | **80.00%** | 90.42% | 71.67% | -5.00% | 37 (14) | `True` |  |
| `full_no_energy` | `33.07` | 24.84% | **78.33%** | 90.42% | 63.33% | -5.00% | 33 (16) | `True` |  |
| `full_no_depth` | `33.24` | 24.46% | **79.17%** | 92.08% | 68.33% | -5.00% | 33 (13) | `True` |  |
| `margin_only` | `31.17` | 29.17% | **80.00%** | 83.33% | 65.00% | -5.00% | 47 (22) | `True` | `full-mo=-0.83%` (p=0.8388) |
| `margin_scalar` | `31.98` | 27.31% | **60.42%** | 73.33% | 40.00% | -36.25% | 75 (56) | `True` | `full-ms=18.75%` (p=0) |
| `ord_conv_disp` | `32.30` | 26.59% | **65.00%** | 65.83% | 38.33% | -23.75% | 70 (57) | `True` | `full-ord=14.17%` (p=0.000149) |
| `jvp_only` | `33.11` | 24.74% | **70.83%** | 78.75% | 51.67% | -18.75% | 59 (38) | `True` |  |
| `jvp_resid_scalar` | `31.90` | 27.51% | **32.92%** | 36.25% | 3.33% | -72.50% | 161 (127) | `True` |  |
| `displacement_only` | `32.93` | 25.15% | **80.00%** | 92.92% | 68.33% | -5.00% | 20 (11) | `True` |  |
| `energy_only` | `32.80` | 25.45% | **79.17%** | 93.75% | 68.33% | -5.00% | 23 (11) | `True` |  |
| `geom_no_margin` | `32.36` | 26.45% | **77.92%** | 90.83% | 63.33% | -6.25% | 30 (16) | `True` |  |

#### Target Budget `36.0v` (Anchor `full_all` realized `36.74v` | Fixed-Mix: `35.09%` | Random 100-seed: `66.97% ± 2.78%`)

| Policy | Realized Eff. V | Saved % | Acc | Match Full | Both-CF | Worst Fam Δ | Early-Wrong (Full-Right) | Non-Trivial | Δ vs `full_all` / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `full_all` | `36.74` | 16.50% | **80.83%** | 95.42% | 71.67% | -3.75% | 21 (7) | `True` | vs `44v`: `[-5.00%, 2.50%]` |
| `full_all_selfsup` | `36.54` | 16.96% | **79.58%** | 95.00% | 70.00% | -5.00% | 18 (9) | `True` |  |
| `full_no_jvp` | `36.69` | 16.61% | **80.00%** | 95.42% | 71.67% | -5.00% | 22 (8) | `True` | `full-nojvp=0.83%` (p=0.6875) |
| `full_no_disp` | `36.67` | 16.66% | **79.58%** | 95.83% | 70.00% | -3.75% | 21 (8) | `True` |  |
| `full_no_energy` | `36.28` | 17.54% | **80.00%** | 92.92% | 70.00% | -2.50% | 21 (11) | `True` |  |
| `full_no_depth` | `36.18` | 17.77% | **78.75%** | 94.17% | 68.33% | -7.50% | 25 (11) | `True` |  |
| `margin_only` | `35.34` | 19.69% | **77.08%** | 87.50% | 61.67% | -6.25% | 39 (21) | `True` | `full-mo=3.75%` (p=0.1221) |
| `margin_scalar` | `36.26` | 17.59% | **62.92%** | 78.75% | 48.33% | -35.00% | 64 (47) | `True` | `full-ms=17.92%` (p=0) |
| `ord_conv_disp` | `35.50` | 19.32% | **73.75%** | 74.58% | 53.33% | -23.75% | 49 (36) | `True` | `full-ord=7.08%` (p=0.03634) |
| `jvp_only` | `37.70` | 14.31% | **80.83%** | 89.58% | 68.33% | -5.00% | 33 (14) | `True` |  |
| `jvp_resid_scalar` | `36.12` | 17.90% | **31.25%** | 26.67% | 3.33% | -72.50% | 165 (138) | `True` |  |
| `displacement_only` | `35.60` | 19.09% | **81.25%** | 96.67% | 73.33% | -2.50% | 12 (5) | `True` |  |
| `energy_only` | `34.93` | 20.61% | **77.50%** | 95.42% | 66.67% | -8.75% | 21 (11) | `True` |  |
| `geom_no_margin` | `37.65` | 14.43% | **78.33%** | 94.58% | 66.67% | -6.25% | 18 (11) | `True` |  |

### 2.4 Astra 04–07 False-Convergence Failure Audit (`test`, Exits `k ∈ 1..6`)

Train-frozen stationary quartiles: `disp_rel_q25 = 0.504458`, `energy_kinetic_q25 = 0.001272`, `energy_efficiency_q25 = 0.182847`.

| Subset | `n` | Wrong Rate | Flip-Later Rate | False-Conv Any (`wrong ∨ flip`) | Lost Full-Right Rate |
|---|---:|---:|---:|---:|---:|
| All exits `k=1..6` | 1440 | 49.72% | 49.10% | **56.32%** | 38.40% |
| Stationary `disp_rel <= q25` | 367 | 67.03% | 71.12% | **73.30%** | 56.95% |
| Stationary `energy_kinetic <= q25` | 358 | 66.76% | 71.23% | **73.46%** | 57.54% |
| Winding `energy_efficiency <= q25` | 346 | 60.41% | 60.12% | **63.30%** | 50.87% |
| `disp_rel <= q25` AND high margin | 184 | 57.61% | 65.76% | **69.02%** | 48.37% |

**False-convergence detection AUROC *conditioned on already looking stationary (`disp_rel <= q25`)*:**

| Signal (direction → higher = false convergence) | AUROC |
|---|---:|
| `policy_conf` | `0.5820` |
| `energy_flux_curl` | `0.5814` |
| `lens_cand_margin` | `0.5760` |
| `jvp_transport_resid` | `0.5714` |
| `jvp_readout_gain` | `0.4878` |
| `disp_rel` | `0.4696` |
| `energy_efficiency` | `0.4500` |
| `jvp_gain` | `0.4349` |

**Top standardized logistic weights in frozen `full_all` (`train`-only):** `energy_path_cum=-6.498`, `energy_efficiency=-5.731`, `energy_kinetic=+3.970`, `exit_depth_frac=+3.942`, `energy_state=-3.822`, `same_phys_cos=-2.607`, `disp_rel=-2.211`, `energy_norm_ratio=+1.957`, `has_prev_phys=+1.922`, `jvp_avail=-1.478`

## 3. Results — `30m_q1_ord`

### 3.1 Untouched `test` Family Competence & Non-Monotone Depth Curves (`C8` Exit Acc)

| Family | `n_plays` (`n_roots`) | Both-CF Full | `16v` | `20v` | `24v` | `28v` | `32v` | `36v` | `40v` | `44v` | `EWFR` (`16..40v`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `kv_early_prior` | 80 (20) | 90.00% | 32.50% | 42.50% | 38.75% | 33.75% | 55.00% | 71.25% | 97.50% | 96.25% | `[51, 43, 46, 50, 33, 20, 1]` |
| `kv_recall` | 80 (20) | 75.00% | 12.50% | 10.00% | 10.00% | 10.00% | 38.75% | 56.25% | 91.25% | 88.75% | `[61, 63, 63, 63, 40, 28, 0]` |
| `logic_dependency` | 80 (20) | 45.00% | 12.50% | 10.00% | 37.50% | 40.00% | 48.75% | 47.50% | 60.00% | 56.25% | `[37, 39, 32, 32, 30, 22, 2]` |

### 3.2 Equal-Compute Risk-Coverage (`AURC`, Lower = Better) & Matched-Budget Curve Accuracy (`test`)

| Policy | `AURC` ↓ | Acc @ `24v` | Acc @ `28v` | Acc @ `32v` | Acc @ `36v` | Acc @ `40v` |
|---|---:|---:|---:|---:|---:|---:|
| `jvp_resid_scalar` | **`0.4611`** | 28.75% | 42.57% | 57.56% | 69.98% | 75.57% |
| `displacement_only` | **`0.4688`** | 28.97% | 41.00% | 50.56% | 67.29% | 82.32% |
| `full_no_jvp` | **`0.4784`** | 33.33% | 44.72% | 46.08% | 57.07% | 78.78% |
| `full_no_energy` | **`0.4791`** | 34.61% | 44.73% | 46.54% | 57.26% | 77.22% |
| `margin_only` | **`0.4793`** | 37.92% | 44.06% | 49.43% | 58.70% | 66.62% |
| `full_all` | **`0.4803`** | 34.48% | 44.15% | 46.69% | 56.61% | 77.02% |
| `full_no_depth` | **`0.4825`** | 34.21% | 44.17% | 46.68% | 56.52% | 77.02% |
| `full_no_disp` | **`0.4857`** | 33.32% | 41.33% | 46.17% | 57.69% | 75.49% |
| `geom_no_margin` | **`0.4866`** | 33.68% | 42.17% | 46.62% | 56.49% | 77.91% |
| `full_no_jvp_selfsup` | **`0.4881`** | 34.07% | 37.28% | 45.21% | 55.67% | 82.09% |
| `energy_only` | **`0.4893`** | 33.75% | 37.64% | 44.61% | 57.08% | 82.32% |
| `full_all_selfsup` | **`0.4960`** | 33.13% | 37.12% | 43.06% | 58.16% | 82.25% |
| `ord_conv_disp` | **`0.5145`** | 28.87% | 36.96% | 48.57% | 58.57% | 69.30% |
| `energy_kin_scalar` | **`0.5148`** | 30.21% | 38.80% | 48.09% | 57.62% | 67.31% |
| `margin_scalar` | **`0.5268`** | 31.52% | 32.94% | 46.55% | 50.87% | 67.57% |
| `jvp_only` | **`0.5427`** | 18.16% | 28.57% | 42.75% | 57.94% | 80.52% |

### 3.3 Strictly `cal`-Frozen Threshold Evaluations on Untouched `test`

#### Target Budget `24.0v` (Anchor `full_all` realized `23.56v` | Fixed-Mix: `27.88%` | Random 100-seed: `30.80% ± 2.63%`)

| Policy | Realized Eff. V | Saved % | Acc | Match Full | Both-CF | Worst Fam Δ | Early-Wrong (Full-Right) | Non-Trivial | Δ vs `full_all` / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `full_all` | `23.56` | 46.45% | **33.75%** | 27.92% | 8.33% | -81.25% | 159 (137) | `True` | vs `44v`: `[-59.18%, -33.74%]` |
| `full_all_selfsup` | `21.67` | 50.75% | **26.25%** | 24.17% | 6.67% | -78.75% | 177 (143) | `True` |  |
| `full_no_jvp` | `23.90` | 45.68% | **33.75%** | 27.92% | 6.67% | -78.75% | 159 (136) | `True` | `full-nojvp=0.00%` (p=1) |
| `full_no_disp` | `23.85` | 45.80% | **32.92%** | 27.50% | 6.67% | -81.25% | 161 (138) | `True` |  |
| `full_no_energy` | `23.49` | 46.61% | **35.42%** | 29.17% | 10.00% | -77.50% | 155 (134) | `True` |  |
| `full_no_depth` | `23.88` | 45.73% | **33.75%** | 28.75% | 8.33% | -80.00% | 159 (136) | `True` |  |
| `margin_only` | `24.66` | 43.96% | **38.33%** | 35.83% | 6.67% | -58.75% | 148 (120) | `True` | `full-mo=-4.58%` (p=0.1352) |
| `margin_scalar` | `24.29` | 44.80% | **30.83%** | 27.50% | 0.00% | -76.25% | 166 (136) | `True` | `full-ms=2.92%` (p=0.324) |
| `ord_conv_disp` | `24.60` | 44.09% | **30.42%** | 41.67% | 6.67% | -78.75% | 144 (122) | `True` | `full-ord=3.33%` (p=0.3222) |
| `jvp_only` | `23.81` | 45.88% | **18.33%** | 21.25% | 1.67% | -78.75% | 196 (151) | `True` |  |
| `jvp_resid_scalar` | `23.95` | 45.57% | **29.17%** | 25.42% | 0.00% | -78.75% | 170 (140) | `True` |  |
| `displacement_only` | `22.50` | 48.86% | **27.08%** | 32.08% | 6.67% | -68.75% | 175 (130) | `True` |  |
| `energy_only` | `24.00` | 45.45% | **33.75%** | 28.33% | 6.67% | -78.75% | 159 (136) | `True` |  |
| `geom_no_margin` | `23.93` | 45.61% | **33.75%** | 32.50% | 5.00% | -81.25% | 159 (131) | `True` |  |

#### Target Budget `28.0v` (Anchor `full_all` realized `27.61v` | Fixed-Mix: `28.00%` | Random 100-seed: `40.02% ± 3.28%`)

| Policy | Realized Eff. V | Saved % | Acc | Match Full | Both-CF | Worst Fam Δ | Early-Wrong (Full-Right) | Non-Trivial | Δ vs `full_all` / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `full_all` | `27.61` | 37.24% | **45.00%** | 44.58% | 18.33% | -57.50% | 132 (105) | `True` | vs `44v`: `[-47.92%, -23.75%]` |
| `full_all_selfsup` | `28.47` | 35.29% | **38.33%** | 43.75% | 13.33% | -68.75% | 148 (114) | `True` |  |
| `full_no_jvp` | `27.07` | 38.47% | **42.92%** | 38.33% | 13.33% | -60.00% | 137 (114) | `True` | `full-nojvp=2.08%` (p=0.5682) |
| `full_no_disp` | `26.48` | 39.81% | **38.33%** | 34.58% | 11.67% | -70.00% | 148 (125) | `True` |  |
| `full_no_energy` | `26.82` | 39.05% | **40.42%** | 37.08% | 16.67% | -65.00% | 143 (119) | `True` |  |
| `full_no_depth` | `27.63` | 37.20% | **42.92%** | 44.58% | 16.67% | -58.75% | 137 (108) | `True` |  |
| `margin_only` | `27.51` | 37.48% | **44.17%** | 41.67% | 11.67% | -53.75% | 134 (106) | `True` | `full-mo=0.83%` (p=0.8974) |
| `margin_scalar` | `27.69` | 37.06% | **32.92%** | 29.58% | 6.67% | -75.00% | 161 (131) | `True` | `full-ms=12.08%` (p=0.000522) |
| `ord_conv_disp` | `27.40` | 37.73% | **34.17%** | 50.42% | 11.67% | -78.75% | 123 (111) | `True` | `full-ord=10.83%` (p=0.002548) |
| `jvp_only` | `28.07` | 36.20% | **29.58%** | 27.50% | 5.00% | -78.75% | 169 (139) | `True` |  |
| `jvp_resid_scalar` | `26.56` | 39.63% | **38.75%** | 36.67% | 8.33% | -55.00% | 143 (117) | `True` |  |
| `displacement_only` | `27.95` | 36.48% | **41.25%** | 42.50% | 11.67% | -50.00% | 141 (104) | `True` |  |
| `energy_only` | `26.23` | 40.38% | **34.58%** | 37.08% | 10.00% | -75.00% | 157 (125) | `True` |  |
| `geom_no_margin` | `29.55` | 32.84% | **43.75%** | 48.75% | 15.00% | -58.75% | 135 (102) | `True` |  |

#### Target Budget `32.0v` (Anchor `full_all` realized `30.43v` | Fixed-Mix: `39.83%` | Random 100-seed: `46.94% ± 3.34%`)

| Policy | Realized Eff. V | Saved % | Acc | Match Full | Both-CF | Worst Fam Δ | Early-Wrong (Full-Right) | Non-Trivial | Δ vs `full_all` / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `full_all` | `30.43` | 30.83% | **47.08%** | 52.92% | 16.67% | -55.00% | 127 (94) | `True` | vs `44v`: `[-44.58%, -22.50%]` |
| `full_all_selfsup` | `30.74` | 30.14% | **42.08%** | 50.00% | 18.33% | -58.75% | 139 (102) | `True` |  |
| `full_no_jvp` | `32.11` | 27.03% | **46.67%** | 46.25% | 16.67% | -50.00% | 128 (101) | `True` | `full-nojvp=0.42%` (p=1) |
| `full_no_disp` | `30.74` | 30.14% | **47.92%** | 49.58% | 18.33% | -52.50% | 125 (97) | `True` |  |
| `full_no_energy` | `29.77` | 32.33% | **47.92%** | 49.17% | 23.33% | -52.50% | 125 (98) | `True` |  |
| `full_no_depth` | `30.55` | 30.56% | **47.08%** | 52.50% | 16.67% | -55.00% | 127 (94) | `True` |  |
| `margin_only` | `31.79` | 27.75% | **48.75%** | 47.08% | 15.00% | -40.00% | 123 (95) | `True` | `full-mo=-1.67%` (p=0.7122) |
| `margin_scalar` | `31.54` | 28.33% | **45.83%** | 46.25% | 15.00% | -50.00% | 126 (99) | `True` | `full-ms=1.25%` (p=0.7608) |
| `ord_conv_disp` | `31.20` | 29.09% | **46.25%** | 63.33% | 26.67% | -63.75% | 92 (82) | `True` | `full-ord=0.83%` (p=0.9132) |
| `jvp_only` | `32.60` | 25.91% | **46.25%** | 47.92% | 21.67% | -52.50% | 129 (99) | `True` |  |
| `jvp_resid_scalar` | `31.08` | 29.35% | **53.33%** | 52.08% | 25.00% | -42.50% | 103 (82) | `True` |  |
| `displacement_only` | `32.08` | 27.08% | **52.08%** | 47.92% | 23.33% | -38.75% | 115 (92) | `True` |  |
| `energy_only` | `30.83` | 29.92% | **42.92%** | 47.08% | 16.67% | -60.00% | 137 (105) | `True` |  |
| `geom_no_margin` | `31.08` | 29.37% | **45.00%** | 50.00% | 16.67% | -57.50% | 132 (99) | `True` |  |

#### Target Budget `36.0v` (Anchor `full_all` realized `35.33v` | Fixed-Mix: `56.52%` | Random 100-seed: `59.61% ± 2.79%`)

| Policy | Realized Eff. V | Saved % | Acc | Match Full | Both-CF | Worst Fam Δ | Early-Wrong (Full-Right) | Non-Trivial | Δ vs `full_all` / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `full_all` | `35.33` | 19.70% | **52.50%** | 62.92% | 28.33% | -41.25% | 114 (76) | `True` | vs `44v`: `[-37.92%, -17.92%]` |
| `full_all_selfsup` | `34.91` | 20.66% | **50.83%** | 62.08% | 28.33% | -42.50% | 118 (79) | `True` |  |
| `full_no_jvp` | `36.20` | 17.72% | **58.33%** | 65.42% | 35.00% | -35.00% | 100 (67) | `True` | `full-nojvp=-5.83%` (p=0.04356) |
| `full_no_disp` | `35.57` | 19.17% | **56.67%** | 64.58% | 31.67% | -37.50% | 103 (69) | `True` |  |
| `full_no_energy` | `35.30` | 19.78% | **53.33%** | 61.25% | 28.33% | -42.50% | 112 (77) | `True` |  |
| `full_no_depth` | `35.40` | 19.55% | **52.08%** | 63.33% | 28.33% | -41.25% | 115 (76) | `True` |  |
| `margin_only` | `36.07` | 18.03% | **59.58%** | 59.58% | 31.67% | -32.50% | 90 (71) | `True` | `full-mo=-7.08%` (p=0.01862) |
| `margin_scalar` | `36.73` | 16.52% | **54.58%** | 70.00% | 30.00% | -43.75% | 77 (66) | `True` | `full-ms=-2.08%` (p=0.5114) |
| `ord_conv_disp` | `34.40` | 21.82% | **54.58%** | 72.50% | 35.00% | -48.75% | 70 (62) | `True` | `full-ord=-2.08%` (p=0.653) |
| `jvp_only` | `36.63` | 16.76% | **61.67%** | 65.83% | 41.67% | -33.75% | 92 (62) | `True` |  |
| `jvp_resid_scalar` | `33.35` | 24.22% | **60.83%** | 60.83% | 35.00% | -27.50% | 82 (64) | `True` |  |
| `displacement_only` | `36.00` | 18.18% | **66.25%** | 60.42% | 46.67% | -27.50% | 81 (62) | `True` |  |
| `energy_only` | `36.18` | 17.77% | **58.75%** | 62.92% | 36.67% | -32.50% | 99 (70) | `True` |  |
| `geom_no_margin` | `35.50` | 19.31% | **54.17%** | 66.25% | 30.00% | -38.75% | 110 (70) | `True` |  |

### 3.4 Astra 04–07 False-Convergence Failure Audit (`test`, Exits `k ∈ 1..6`)

Train-frozen stationary quartiles: `disp_rel_q25 = 0.376134`, `energy_kinetic_q25 = 0.000938`, `energy_efficiency_q25 = 0.273891`.

| Subset | `n` | Wrong Rate | Flip-Later Rate | False-Conv Any (`wrong ∨ flip`) | Lost Full-Right Rate |
|---|---:|---:|---:|---:|---:|
| All exits `k=1..6` | 1440 | 55.62% | 54.37% | **61.74%** | 42.15% |
| Stationary `disp_rel <= q25` | 361 | 62.33% | 59.83% | **63.43%** | 48.48% |
| Stationary `energy_kinetic <= q25` | 350 | 64.00% | 60.57% | **65.14%** | 49.43% |
| Winding `energy_efficiency <= q25` | 378 | 51.59% | 46.56% | **51.59%** | 43.12% |
| `disp_rel <= q25` AND high margin | 181 | 43.65% | 40.33% | **43.65%** | 37.02% |

**False-convergence detection AUROC *conditioned on already looking stationary (`disp_rel <= q25`)*:**

| Signal (direction → higher = false convergence) | AUROC |
|---|---:|
| `policy_conf` | `0.7969` |
| `lens_cand_margin` | `0.7843` |
| `jvp_transport_resid` | `0.6983` |
| `jvp_gain` | `0.6874` |
| `jvp_readout_gain` | `0.3526` |
| `disp_rel` | `0.3205` |
| `energy_flux_curl` | `0.2938` |
| `energy_efficiency` | `0.2215` |

**Top standardized logistic weights in frozen `full_all` (`train`-only):** `energy_efficiency=-6.939`, `disp_rel=-5.149`, `jvp_gain=-4.660`, `energy_state=+3.173`, `jvp_cos=-3.147`, `jvp_log_gain=+2.674`, `disp_ratio=+2.240`, `lens_cand_prob_max=-1.955`, `jvp_avail=-1.931`, `exit_depth_frac=+1.712`

## 4. Artifacts & Reproducibility

- `PREREGISTRATION.md` (committed prior to `cal`/`test` extraction)
- `receipts/phase0_parity_and_competence.json`
- `receipts/cohort_manifest.json`
- `frozen_policies/frozen_policy_{30m_q2_ord,30m_q1_ord}.json`
- `receipts/eval_receipt_{30m_q2_ord,30m_q1_ord}.json`
- `runs_data/trajectories_{30m_q2_ord,30m_q1_ord}.json.gz`
- `SHA256SUMS.txt`

## 5. Tests & Limitations

- `pytest`: `tests/test_bd_exit_native.py` (`5/5`) + `tests/test_runner_cpu.py` (`3/3`) = `8/8` passing.
- Single seed/checkpoint per recurrence topology (`30m_q2_ord` vs `30m_q1_ord`, no retraining); `240` test plays / `60` independent roots per arm.
- `logic_state_cf` was excluded per the competence gate (`18.8%` / `12.5%` vs `20%` chance).
- Unfused eager Python `forward_ad` JVP incurs kernel-launch overhead exceeding full-stage chunked forward; production deployment requires a fused sparse-tangent kernel.
