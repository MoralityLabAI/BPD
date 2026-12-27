# CENTIPEDE-BLC-BAE-01 — Trajectory-Space Interpretability Model for Nanbeige 4.3

**Master Verdict:** **`QUALIFIED_TRAJECTORY_SIGNAL_ABOVE_NULL / MIXED_OR_NULL_CHAINED_VS_INDEPENDENT_DELTA`**
- **Track:** BPD Independent Learned-Observer Track (`advisory_only = true`, `base_weight_updates = 0`, `paid_compute_usd = 0.0`, `new_architecture_training = false`)
- **Frozen Target Checkpoint:** `Nanbeige/Nanbeige4.3-3B @ 1839e48bbb22c1991b1b7ff53122a26d981fc82d` (`P_0 R_22^2 C_0 + InterLoopRMSNorm`, `D=3072`, `rope_theta=120,000,000`, `12/12` SHA-256 verified)
- **Pre-GPU Preregistration SHA-256:** `dba8328460543c19cf1e42489456dc91464330f9f63781ab65db9495d51c32f7`
- **Primary Reported Split:** `full` / **`confirm`** (`no_confirmation_refit = True`, all `15` prior sealed reserves strictly untouched)

---

## 1. Frozen Checkpoint Custody, Base Weight Hashes & Logits Parity

| Stage / Check | Result |
|---|---|
| 12-file HF `1839e48b` SHA-256 lock | `PASS (12/12 exact)` |
| Pilot (32/16) BF16 Extraction (`vramorama` `1fb65dcb`) | `sha_before == sha_after == f7dfdb90353ecc54...`, `stock_vs_6coda_max_logit_diff = 0.0`, `rope_err = 4.116e-08`, `peak_vram = 8083.55 MiB` |
| Full Train+Dev (500/100) BF16 Extraction (`vramorama` `1f4efb9c`) | `sha_before == sha_after == f7dfdb90353ecc54...`, `stock_vs_6coda_max_logit_diff = 0.0`, `rope_err = 4.116e-08`, `peak_vram = 8084.63 MiB` |
| Full Confirm (200) BF16 Extraction (`vramorama` `8fb38ba2`) | `sha_before == sha_after == f7dfdb90353ecc54...`, `stock_vs_6coda_max_logit_diff = 0.0`, `rope_err = 4.116e-08`, `peak_vram = 8083.85 MiB` |
| Matched-Budget `3072->128` Head Parity | Independent `117,582` vs Chained Causal `117,388` (`rel_diff = 0.00165`), wire `256 B/visit` (`1536 B` total) |

## 2. Six-Coda Geometry & Calibration Around Inter-Loop `NanbeigeRMSNorm`

| Visit | Physical Site | RMS | Centered RMS | Centered Kurtosis | Effective Rank |
|---|---|---:|---:|---:|---:|
| `p0_B07` | 6-coda hook | 1.2027 | 0.2872 | 0.578 | 2.99 |
| `p0_B14` | 6-coda hook | 3.2895 | 0.7273 | 1.392 | 3.60 |
| `p0_B22_norm` | 6-coda hook | 0.4938 | 0.1182 | 0.850 | 2.75 |
| `p1_B07` | 6-coda hook | 1.4849 | 0.3371 | 18.026 | 2.82 |
| `p1_B14` | 6-coda hook | 3.0968 | 0.5905 | 4.066 | 3.33 |
| `p1_B22_norm` | 6-coda hook | 3.8209 | 0.7570 | 47.510 | 3.78 |

- **Inter-Loop Normalization Dissection (`v=2` `p0_B22_pre → p0_B22_norm` → `v=5` `p1_B22_norm`):** `p0_B22_pre RMS = 57.551` → `p0_B22_norm RMS = 0.4938` (`116.54×` compression), `p1_B22_norm RMS = 3.8209` (`7.74×` cross-loop scale jump!).
- **Analytic `NanbeigeRMSNorm` Jacobian (`p0`):** weight anisotropy `max(w)/min(w) = 28.80×`, `C_AG = 1.2324`, `log_std = 1.0556`.
- **Cross-Pass Polar Transport (`B22_norm p0 → p1`):** rotation = `66.07°`, ambient centered cos = `0.0117`, `C_AG = 3.3857`; 6-visit equalized redundancy ratio = `5.740×`.

## 3. BLC Stagecraft Data, Inky API Oracle Qualification & Non-Circular Transition Labels

- **Inky API (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, text-only, `api_text_gives_activations = false`):** attempted `8` pilot roots -> HTTP OK `8`, **external oracle qualified `7/8` (`0.875`)**; Inky critique agreement with external oracle `6/8` (`0.750`, `16405` tokens).
- **Externally Verified BLC Transition Distribution (`confirm`, `tau_margin = 0.4303` locked on train, `n = 800` plays):** `RESOLUTION = 436`, `PRESERVATION = 178`, `REGRESSION = 0`, `UNKNOWN = 186`.
- **Non-Attribution Audit (Never inferring intermediate state from terminal correctness):** `terminal_ok_rate = 0.7675`, `pass0_unverified_when_terminal_ok = 0.5450`, `premature_convergence_rate = 0.1113`, `any_step_regression_rate = 0.8938`.
- **Live Explicit Intermediate Witness Queries (full confirm `O1`/`O2`):** `O1 verified acc = 0.6875` (raw `0.6875`), `O2 verified acc = 0.5625` (raw `0.5625`), `terminal_ok_but_o1_or_o2_failed = 0.2750`.

| Visit | Native Raw Sign Acc | `VERIFIED_OK` | `VERIFIED_WRONG` | `UNCERTAIN` | Mean `|margin|` |
|---|---:|---:|---:|---:|---:|
| `v0` (`p0_B07`) | 0.5000 | 0.5000 | 0.5000 | 0.0000 | 5.132 |
| `v1` (`p0_B14`) | 0.5000 | 0.5000 | 0.5000 | 0.0000 | 2.043 |
| `v2` (`p0_B22_norm`) | 0.4600 | 0.2225 | 0.1725 | 0.6050 | 0.280 |
| `v3` (`p1_B07`) | 0.5375 | 0.3137 | 0.2587 | 0.4275 | 1.768 |
| `v4` (`p1_B14`) | 0.5000 | 0.4925 | 0.4612 | 0.0462 | 2.011 |
| `v5` (`p1_B22_norm`) | 0.8325 | 0.7675 | 0.1150 | 0.1175 | 1.727 |

## 4. Representation Fidelity vs. Externally Verified Readout/Transition Prediction (`full` / `confirm`)

> **Strict Separation:** Unsupervised representation fidelity (`R²(H)`, `NMSE`, frozen `lm_head` binary `TV`) is reported separately from prediction of externally verified intermediate readouts & BLC transitions (`Pass-Trans Acc/F1`, `Term-OK AUROC/Brier`, `O3 Acc`, `Rewrite Inv`).

### 4.1 Representation Fidelity (Unsupervised Hidden-Space & Frozen `lm_head` Fidelity)

| Observer | Wire Bytes (Total / Visit) | Mean `R²(H)` | Pass-0 `R²` | Pass-1 `R²` | Mean `NMSE` | Mean `lm_head TV` | `v5` `lm_head TV` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pca_per_visit` | `1536 / 256 B` | 0.9892 | 0.9931 | 0.9853 | 0.0005 | 0.0061 | 0.0120 |
| `sae_per_visit` | `1536 / 256 B` | 0.9809 | 0.9860 | 0.9758 | 0.0009 | 0.0098 | 0.0206 |
| `bae_per_visit` | `1536 / 256 B` | 0.9249 | 0.9213 | 0.9285 | 0.0037 | 0.0184 | 0.0322 |
| `bae_coupled_512B` | `512 / 85.33 B` | 0.8077 | 0.8237 | 0.7917 | 0.0091 | 0.0555 | 0.2272 |
| `centipede_independent` | `1536 / 256 B` | 0.9151 | 0.9118 | 0.9184 | 0.0041 | 0.0183 | 0.0339 |
| `centipede_chained_causal` | `1536 / 256 B` | 0.9117 | 0.9045 | 0.9188 | 0.0043 | 0.0168 | 0.0281 |
| `centipede_chained_bidir` | `1536 / 256 B` | 0.9179 | 0.9146 | 0.9213 | 0.0040 | 0.0183 | 0.0341 |
| `centipede_uncalibrated` | `1536 / 256 B` | -0.0014 | -0.6080 | 0.6051 | 0.0540 | 0.0421 | 0.0563 |
| `ctrl_shuffled_visit` | `1536 / 256 B` | -0.0840 | -0.3114 | 0.1434 | 0.0544 | 0.0357 | 0.0307 |

### 4.2 Externally Verified Transition & Readout Prediction (Early `v2..v4` vs Terminal `v5`) & Cost Ledger

| Observer | Early `v2..v4` Pass-Trans Acc (`F1`) | `v2` (P0) / `v3` (P1B7) / `v4` (P1B14) Pass Acc | Early `v2..v4` Term AUROC (`Brier`) | Early `O3` (`RewInv`) | `v5` Pass Acc (`Term AUROC`) | Online Params | MFLOP | CPU ms/root |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `centipede_chained_causal` | 0.9425 (0.9414) | 0.941 / 0.946 / 0.940 | 0.9935 (0.0307) | 1.000 (1.000) | 0.9475 (0.9926) | `2,478,476` | 6.13 | 0.420 |
| `centipede_independent` | 0.9358 (0.9338) | 0.936 / 0.932 / 0.939 | 0.9932 (0.0314) | 0.999 (0.995) | 0.9500 (0.9948) | `2,478,670` | 6.13 | 0.436 |
| `centipede_chained_bidir` | 0.9467 (0.9454) | 0.946 / 0.946 / 0.948 | 0.9955 (0.0261) | 0.999 (0.997) | 0.9500 (0.9947) | `2,478,366` | 6.13 | 0.614 |
| `centipede_uncalibrated` | 0.9158 (0.9117) | 0.915 / 0.919 / 0.914 | 0.9866 (0.0377) | 0.993 (0.973) | 0.9237 (0.9882) | `2,478,476` | 6.13 | 0.553 |
| `bae_per_visit` | 0.8283 (0.8177) | 0.824 / 0.833 / 0.829 | 0.9276 (0.1048) | 0.912 (0.778) | 0.8800 (0.9537) | `2,369,352` | 4.74 | 0.503 |
| `sae_per_visit` | 0.9150 (0.9075) | 0.907 / 0.921 / 0.916 | 0.9811 (0.0439) | 0.984 (0.937) | 0.9150 (0.9800) | `9,477,192` | 18.95 | 1.647 |
| `pca_per_visit` | 0.9221 (0.9197) | 0.926 / 0.920 / 0.920 | 0.9821 (0.0459) | 0.998 (0.993) | 0.9175 (0.9817) | `2,368,584` | 4.74 | 0.882 |
| `linear_probe_per_visit` | 0.9271 (0.9249) | 0.925 / 0.927 / 0.929 | 0.9857 (0.0431) | 0.995 (0.980) | 0.9350 (0.9865) | `221,256` | 0.44 | 0.178 |
| `bae_coupled_512B` | N/A (v5 only) | N/A | N/A | N/A | 0.7987 (0.9015) | `4,721,932` | 9.44 | 0.655 |
| `terminal_only_probe` | N/A (v5 only) | N/A | N/A | N/A | 0.9463 (0.9942) | `411,916` | 0.82 | 0.044 |
| `output_conf_baseline` | N/A (v5 only) | N/A | N/A | N/A | 0.8475 (0.9403) | `72` | 0.00 | 0.002 |
| `ctrl_shuffled_visit` | 0.9058 (0.9002) | 0.902 / 0.906 / 0.909 | 0.9716 (0.0585) | 0.991 (0.963) | 0.9163 (0.9823) | `2,478,476` | 6.13 | 0.540 |
| `ctrl_shuffled_label` | 0.5775 (0.5124) | 0.574 / 0.588 / 0.571 | 0.5856 (0.1851) | 0.540 (0.302) | 0.5825 (0.5655) | `2,478,476` | 6.13 | 0.623 |

### 4.3 Dev (`100` roots) vs. Frozen Zero-Refit Confirm (`200` roots) Generalization Audit

- **Frozen Observer Weights Bundle SHA-256:** `131e62f27a9db06acdc37193a7a014d4ed9404ee66f8f7809c1a6b270b633d59` (`matches_dev_lock_sha256 = True`, `29,292,268` bytes)

| Observer | Dev Early `v2..v4` Pass Acc | Confirm Early `v2..v4` Pass Acc | Dev `v5` Pass Acc | Confirm `v5` Pass Acc | Dev Early `O3` | Confirm Early `O3` |
|---|---:|---:|---:|---:|---:|---:|
| `centipede_chained_causal` | 0.9133 | 0.9425 | 0.9250 | 0.9475 | 1.0000 | 1.0000 |
| `centipede_independent` | 0.9283 | 0.9358 | 0.9375 | 0.9500 | 0.9967 | 0.9988 |
| `centipede_chained_bidir` | 0.9350 | 0.9467 | 0.9350 | 0.9500 | 1.0000 | 0.9992 |
| `centipede_uncalibrated` | 0.9092 | 0.9158 | 0.9150 | 0.9237 | 0.9917 | 0.9934 |
| `bae_per_visit` | 0.8642 | 0.8283 | 0.8800 | 0.8800 | 0.9242 | 0.9121 |
| `sae_per_visit` | 0.9033 | 0.9150 | 0.9150 | 0.9150 | 0.9833 | 0.9838 |
| `pca_per_visit` | 0.9200 | 0.9221 | 0.9300 | 0.9175 | 1.0000 | 0.9983 |
| `linear_probe_per_visit` | 0.9150 | 0.9271 | 0.9525 | 0.9350 | 0.9967 | 0.9950 |
| `bae_coupled_512B` | — | — | 0.7900 | 0.7987 | — | — |
| `terminal_only_probe` | — | — | 0.9325 | 0.9463 | — | — |
| `output_conf_baseline` | — | — | 0.8750 | 0.8475 | — | — |
| `ctrl_shuffled_visit` | 0.9058 | 0.9058 | 0.9050 | 0.9163 | 0.9942 | 0.9908 |
| `ctrl_shuffled_label` | 0.5683 | 0.5775 | 0.5675 | 0.5825 | 0.5717 | 0.5400 |

## 5. Root-Level Confidence Intervals (`20,000` Bootstraps), EvalMath Preflight & MAM-02 Frontier (`confirm`)

| Paired Independent-Root Contrast (`A - B`) | Mean A | Mean B | Mean Diff | 95% Root Boot CI | W / L / T | Wilcoxon `p` | Holm `p` |
|---|---:|---:|---:|---|---:|---:|---:|
| `chained_bidir_v5_vs_terminal_only__pass_acc` | 0.9500 | 0.9463 | `+0.00375` | `[-0.00500, +0.01375]` | `9/6/185` | `0.438578` | **`1.0`** |
| `chained_v2_vs_indep_v2__p0exit_pass_acc` | 0.9413 | 0.9363 | `+0.00500` | `[-0.00500, +0.01500]` | `10/6/184` | `0.317311` | **`1.0`** |
| `chained_v3_vs_indep_v3__p1b07_pass_acc` | 0.9463 | 0.9325 | `+0.01375` | `[+0.00125, +0.02625]` | `19/8/173` | `0.034264` | **`0.376904`** |
| `chained_v4_early_vs_terminal_only_v5__pass_acc` | 0.9400 | 0.9463 | `-0.00625` | `[-0.01875, +0.00625]` | `11/16/173` | `0.335924` | **`1.0`** |
| `chained_v4_vs_indep_v4__p1b14_pass_acc` | 0.9400 | 0.9387 | `+0.00125` | `[-0.01125, +0.01375]` | `13/12/175` | `0.841481` | **`1.0`** |
| `chained_v5_vs_independent_v5__pass_acc` | 0.9475 | 0.9500 | `-0.00250` | `[-0.01250, +0.00750]` | `8/10/182` | `0.637352` | **`1.0`** |
| `chained_v5_vs_output_conf__1m_brier` | 0.9719 | 0.9164 | `+0.05545` | `[+0.04041, +0.07053]` | `173/27/0` | `3.8428e-16` | **`7.6856e-15`** |
| `chained_v5_vs_output_conf__pass_acc` | 0.9475 | 0.8475 | `+0.10000` | `[+0.07500, +0.12625]` | `76/14/110` | `3.9014e-11` | **`7.02252e-10`** |
| `chained_v5_vs_terminal_only__pass_acc` | 0.9475 | 0.9463 | `+0.00125` | `[-0.01000, +0.01250]` | `12/11/177` | `0.834827` | **`1.0`** |
| `chained_vs_bae_per_visit__early_pass_acc` | 0.9425 | 0.8283 | `+0.11417` | `[+0.09125, +0.13750]` | `111/13/76` | `1.15718e-15` | **`2.19864e-14`** |
| `chained_vs_independent__early_1m_brier` | 0.9693 | 0.9686 | `+0.00065` | `[-0.00655, +0.00762]` | `131/69/0` | `8.44567e-05` | **`0.00126685`** |
| `chained_vs_independent__early_o3_acc` | 1.0000 | 0.9988 | `+0.00125` | `[+0.00000, +0.00333]` | `2/0/198` | `0.5` | **`1.0`** |
| `chained_vs_independent__early_pass_acc` | 0.9425 | 0.9358 | `+0.00667` | `[-0.00208, +0.01583]` | `24/15/161` | `0.205216` | **`1.0`** |
| `chained_vs_independent__early_rew_inv` | 1.0000 | 0.9950 | `+0.00500` | `[+0.00000, +0.01333]` | `2/0/198` | `0.5` | **`1.0`** |
| `chained_vs_independent__early_step_acc` | 0.9692 | 0.9692 | `+0.00000` | `[-0.00333, +0.00333]` | `5/5/190` | `0.902344` | **`1.0`** |
| `chained_vs_linear_probe__early_pass_acc` | 0.9425 | 0.9271 | `+0.01542` | `[+0.00375, +0.02668]` | `39/16/145` | `0.0100565` | **`0.120678`** |
| `chained_vs_pca_per_visit__early_pass_acc` | 0.9425 | 0.9221 | `+0.02042` | `[+0.00958, +0.03167]` | `44/15/141` | `0.000850412` | **`0.0110554`** |
| `chained_vs_sae_per_visit__early_pass_acc` | 0.9425 | 0.9150 | `+0.02750` | `[+0.01542, +0.03958]` | `52/12/136` | `5.52555e-05` | **`0.000884088`** |
| `chained_vs_shuffled_label__early_pass_acc` | 0.9425 | 0.5775 | `+0.36500` | `[+0.33417, +0.39625]` | `181/3/16` | `1.15405e-31` | **`2.42351e-30`** |
| `chained_vs_shuffled_visit__early_pass_acc` | 0.9425 | 0.9058 | `+0.03667` | `[+0.02167, +0.05208]` | `47/11/142` | `9.90927e-06` | **`0.000168458`** |
| `chained_vs_uncalibrated__early_pass_acc` | 0.9425 | 0.9158 | `+0.02667` | `[+0.01292, +0.04042]` | `41/19/140` | `0.000128072` | **`0.00179301`** |

### 5.1 Frozen EvalMath Preflight (`dev` Split)

| Dev Contrast | Mean Diff | Verdict | Statistical Gate | Compute Allocation | Var Floor | ~Worlds (80% Power) |
|---|---:|---|---|---|---|---:|
| `chained_v5_vs_output_conf__pass_acc` | `+0.05000` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `REDESIGN_INTERVENTION` | `0.5000` | `None` |
| `chained_v5_vs_terminal_only__pass_acc` | `-0.00750` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `REDESIGN_INTERVENTION` | `0.5000` | `None` |
| `chained_vs_independent__early_pass_acc` | `-0.01500` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `REDESIGN_INTERVENTION` | `0.5000` | `None` |
| `chained_vs_sae__early_pass_acc` | `+0.01000` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `REDESIGN_INTERVENTION` | `0.5000` | `None` |
| `chained_vs_shuffled_label__early_pass_acc` | `+0.34500` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `REDESIGN_INTERVENTION` | `0.5000` | `None` |
| `chained_vs_shuffled_visit__early_pass_acc` | `+0.00750` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `REDESIGN_INTERVENTION` | `0.5000` | `None` |
| `chained_vs_uncalibrated__early_pass_acc` | `+0.00417` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `REDESIGN_INTERVENTION` | `0.5000` | `None` |

### 5.2 MAM-02 Simultaneous 3D Pareto Frontiers (`EvalMath #149 @ dc5a0d28`)

- **Early Online Detection Frontier (`v=2..4`: `(early_pass_trans_acc, early_1-Brier, -cpu_ms/root)`):**
  - Point Global Frontier: `['centipede_chained_causal', 'linear_probe_per_visit']`
  - **Certified Simultaneous Frontier:** `['centipede_chained_causal', 'centipede_independent', 'centipede_uncalibrated', 'linear_probe_per_visit']`
  - Rational Witness §7.2 Self-Check: `True`
- **Terminal / Full-Trajectory Frontier (`v=5`: `(v5_pass_trans_acc, v5_1-Brier, -cpu_ms/root)`):**
  - Point Global Frontier: `['centipede_chained_causal', 'centipede_independent', 'output_conf_baseline', 'terminal_only_probe']`
  - **Certified Simultaneous Frontier:** `['centipede_chained_bidir', 'centipede_chained_causal', 'centipede_independent', 'output_conf_baseline', 'terminal_only_probe']`

## 6. Inky NDIF Transfer Contract (Same Stagecraft Worlds, Frozen Shared Semantic Heads, Zero Confirm Refit)

- **Extraction Contract:** `thinkingmachines/inkling-2-mini` (`D=2304`, 6 matched recurrent visits `3 passes × [B1=L11, B2=L17]`), `api_text_gives_activations = false`, `local_gpu_vram_mib = 0`, `shared_head_frozen_verified = True`, `no_confirmation_refit_enforced = True`.
- **NDIF Already-Authorized Quota Telemetry:** before `{'minutes': 120, 'per_minutes': 60, 'remaining_minutes': 120}` → after `{'minutes': 120, 'per_minutes': 60, 'remaining_minutes': 120}`.

### 6.1 Inky Transfer — `dev` Split (`no confirmation refit`)

| Transfer Arm | Early `v2..v4` Pass-Trans Acc (`F1`) | Early Term AUROC (`Brier`) | Early `O3` Acc (`RewInv`) | `v5` Pass Acc (`Term AUROC`) | Mean `R²(H)` |
|---|---:|---:|---:|---:|---:|
| `inky_transfer_chained_frozen_head` | 0.8307 (0.8276) | 0.9546 (0.0935) | 0.979 (0.917) | 0.8516 (0.9756) | 0.7574 |
| `inky_transfer_independent_frozen_head` | 0.7786 (0.7736) | 0.9279 (0.1305) | 0.940 (0.812) | 0.8203 (0.9840) | 0.7447 |
| `inky_native_chained_ref` | 0.8307 (0.8268) | 0.9578 (0.0716) | 0.971 (0.896) | 0.8438 (0.9847) | 0.6033 |
| `inky_transfer_shuffled_visit_ctrl` | 0.6016 (0.6040) | 0.8447 (0.2335) | 0.810 (0.573) | 0.7734 (0.9571) | -0.0728 |
| `inky_transfer_shuffled_label_ctrl` | 0.4219 (0.4221) | 0.6034 (0.4057) | 0.635 (0.344) | 0.4609 (0.6076) | 0.6454 |

| Paired Root Transfer Contrast (`A - B`) | Mean Diff | 95% Boot CI | Wilcoxon `p` | Holm `p` |
|---|---:|---|---:|---:|
| `transfer_chained_vs_independent__early_pass_acc` | `+0.05208` | `[+0.01563, +0.09635]` | `0.00838905` | **`0.0167781`** |
| `transfer_chained_vs_inky_native__early_pass_acc` | `+0.00000` | `[-0.03906, +0.03906]` | `0.993164` | **`0.993164`** |
| `transfer_chained_vs_shuffled_label__early_o3_acc` | `+0.34375` | `[+0.26302, +0.42708]` | `3.58359e-06` | **`1.43344e-05`** |
| `transfer_chained_vs_shuffled_label__early_pass_acc` | `+0.40885` | `[+0.32031, +0.49479]` | `2.68172e-06` | **`1.34086e-05`** |
| `transfer_chained_vs_shuffled_visit__early_pass_acc` | `+0.22917` | `[+0.15365, +0.30469]` | `2.45828e-05` | **`7.37484e-05`** |

### 6.2 Inky Transfer — `confirm` Split (`no confirmation refit`)

| Transfer Arm | Early `v2..v4` Pass-Trans Acc (`F1`) | Early Term AUROC (`Brier`) | Early `O3` Acc (`RewInv`) | `v5` Pass Acc (`Term AUROC`) | Mean `R²(H)` |
|---|---:|---:|---:|---:|---:|
| `inky_transfer_chained_frozen_head` | 0.8368 (0.8240) | 0.9297 (0.1000) | 0.979 (0.917) | 0.8542 (0.9659) | 0.7653 |
| `inky_transfer_independent_frozen_head` | 0.8038 (0.7949) | 0.9117 (0.1192) | 0.953 (0.819) | 0.8125 (0.9464) | 0.7521 |
| `inky_native_chained_ref` | 0.8160 (0.8063) | 0.9310 (0.0902) | 0.967 (0.889) | 0.8490 (0.9660) | 0.6167 |
| `inky_transfer_shuffled_visit_ctrl` | 0.5886 (0.5877) | 0.7918 (0.2553) | 0.814 (0.542) | 0.7760 (0.9382) | -0.0369 |
| `inky_transfer_shuffled_label_ctrl` | 0.4010 (0.3996) | 0.5628 (0.4244) | 0.628 (0.278) | 0.4062 (0.5723) | 0.6550 |

| Paired Root Transfer Contrast (`A - B`) | Mean Diff | 95% Boot CI | Wilcoxon `p` | Holm `p` |
|---|---:|---|---:|---:|
| `transfer_chained_vs_independent__early_pass_acc` | `+0.03299` | `[+0.01389, +0.05208]` | `0.00635895` | **`0.0127179`** |
| `transfer_chained_vs_inky_native__early_pass_acc` | `+0.02083` | `[-0.00347, +0.04861]` | `0.101074` | **`0.101074`** |
| `transfer_chained_vs_shuffled_label__early_o3_acc` | `+0.35069` | `[+0.29340, +0.40799]` | `4.03622e-09` | **`2.01811e-08`** |
| `transfer_chained_vs_shuffled_label__early_pass_acc` | `+0.43576` | `[+0.35590, +0.51389]` | `1.11067e-08` | **`4.44268e-08`** |
| `transfer_chained_vs_shuffled_visit__early_pass_acc` | `+0.24826` | `[+0.18056, +0.31771]` | `4.25044e-07` | **`1.27513e-06`** |

## 7. Pilot (`32/16`) → Full (`500/100/200`) Qualification Progression & Artifacts

- **Pilot (`32 train / 16 dev`) Qualification Gate:** `PASSED = True` (`centipede_chained_causal` early pass-trans acc = `0.9062` vs `ctrl_shuffled_label` = `0.6614`).
- **Large Activation Cache (>100 MB) Hugging Face Dataset:** `https://huggingface.co/datasets/AlephFunk/centipede-blc-bae-01-nanbeige43-inky` (see `receipts/HF_ARTIFACTS_MANIFEST.json`).
- **Governance:** Base weights frozen (`0` updates), all observers advisory, zero paid compute, zero new architecture training, and all `15` historical sealed reserves strictly untouched.

## 8. Banked Negative Results & Scientific Scope

1. **In-Distribution Chained vs. Matched-Budget Independent Codas (`Nanbeige4.3-3B`, `500` train roots):** On `confirm` (`200` roots), `centipede_chained_causal` (`0.9425`) vs. `centipede_independent` (`0.9358`) yields `+0.67 pp` (`95% CI [-0.21, +1.58]`, `Holm p = 1.0`, null on accuracy; `131W/69L` on `1-Brier`, `Holm p = 0.00127`, mean diff `+0.00065`). On `dev` (`100` roots), `independent` (`0.9283`) slightly led `chained_causal` (`0.9133`). **Banked conclusion:** when a high-capacity single-model `3072 -> 128` adapter is trained in-distribution on `2,000` Nanbeige plays, single-visit representations already saturate linear transition predictability (`93.6–94.3%`), so causal chaining does not add a statistically significant accuracy gain over matched-budget independent codas.
2. **Terminal-Visit Chained vs. Terminal-Only Probe (`v5`):** At `v5` itself, `centipede_chained_causal` (`0.9475`) matches `terminal_only_probe` (`0.9463`, `+0.13 pp`, `Holm p = 1.0`). The verified advantage of Centipede is **early online detection** (`0.9413` at Pass-0 exit `v2` and `0.9463` at `v3`, 15–22 physical blocks ahead of `v5`) and **+10.00 pp (`Holm p = 7.02e-10`) over `output_conf_baseline` (`0.8475`)**, NOT higher ceiling accuracy at `v5`.
3. **Representation Fidelity vs. Verified Prediction Dissociation:** Unsupervised `pca_per_visit` (`R² = 0.9892`, `v5 TV = 0.0120`) and `sae_per_visit` (`R² = 0.9809`, `v5 TV = 0.0206`) strictly dominate `centipede_chained_causal` (`R² = 0.9117`, `v5 TV = 0.0281`) on hidden-space reconstruction, yet lose significantly to `centipede_chained_causal` on externally verified early transition prediction (`-2.04 pp`, `Holm p = 0.0111` for PCA; `-2.75 pp`, `Holm p = 0.000884` for SAE).
4. **Where Causal Chaining Wins (`Inkling-2-Mini` Cross-Architecture Frozen-Head Transfer):** Under cross-architecture transfer (`Nanbeige4.3-3B P_0 R_22^2 C_0 -> Inkling-2-Mini P_6 R_12^3 C_6`, 100% frozen shared semantic heads, `64` train roots of adapter alignment, zero confirm refit), `inky_transfer_chained_frozen_head` (`0.8368` confirm / `0.8307` dev) beats `inky_transfer_independent_frozen_head` (`0.8038` confirm / `0.7786` dev) on BOTH `dev` (`+5.21 pp`, `Holm p = 0.0168`) and zero-refit `confirm` (`+3.30 pp`, `Holm p = 0.0127`), matches/exceeds `inky_native_chained_ref` (`0.8160` confirm), and degrades `-24.83 pp` (`Holm p = 1.28e-6`) when visit order is shuffled.
5. **EvalMath Preflight Discretization Boundary:** Frozen `EvalMath preflight.py --report --strict` flags `BLOCKED (TARGET_BELOW_EFFECT_FLOOR, floor = 0.5000)` because discrete 4-play root-level null sham differences reach `0.50` at the 95%/95% single-root order-statistic upper bound (`n = 100`). This is preserved unmodified in `receipts/analysis_full.json` rather than relaxed.
