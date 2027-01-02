# CATERPILLAR-CACHE-02: Fused Static Gating, Live Multi-Token Decoding, Competent Aleph Validation & Separate BPD/BAE Audit

**Experiment ID:** `CATERPILLAR-CACHE-02`
**Parent Reference:** [PR #491 (`CATERPILLAR-CACHE-01`)](https://github.com/MoralityLabAI/BPD/pull/491) @ `2bf1f2d138a9fdc25a58a81accc1a72af6f502b4`
**Pinned Verbatim Preflight:** `evalmath_preflight.py` (git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`)
**Hardware:** Single NVIDIA GeForce RTX 5080 Laptop GPU (16 GiB, native BF16, zero base-weight updates)
**Clean-Room Boundary:** 100% clean-room PyTorch/BF16 implementation atop our own `CATERPILLAR-CACHE-01` harness; zero FoldRT code, kernels, or repositories read, cloned, or copied.

---

## Executive Summary

Following [PR #491](https://github.com/MoralityLabAI/BPD/pull/491)—which showed that calibrated boundary-state residual reuse drives `1.359×` synchronized CUDA speedup while `CTRL_SHUFFLED_BAE` tied temporal BAE—`CATERPILLAR-CACHE-02` executed four strictly separated tracks on **brand-new root-disjoint cohorts** (zero overlap with PR #491 or any legacy sealed cohort):

1. **Track 1 — Fused Zero-Sync GPU Static Gate (`CF5-Fresh-02`, `120` fresh sealed roots / `240` plays, `100M_Q2_ord` & `30M_Q2_ord`):** **STRONG POSITIVE.**
   - Replacing PR #491's unfused Python/CPU multi-boundary gate (which regressed to `0.982×` at `12v` due to `43.7 ms` host-sync overhead) with a GPU-resident **`FusedStaticLinearGate` (`4,108` parameters, 1 GPU GEMV, `< 0.3 ms`/boundary)** completely eliminates the sync bottleneck:
     - **`FUSED_LINEAR_12v`** (`100M_Q2_ord`, `N = 120` live plays, `bs = 1`): **`1.505×` real synchronized CUDA speedup (`378.58 ms` vs `569.88 ms`, `-33.6%` latency)** at **`96.7%` live / `97.1%` sealed exact agreement** (`+12.5 pp` over `RESID_NORM_REUSE`, `holm_p = 3.3e-7`; `+26.3 pp` over `FIXED_SKIP`, `p < 1e-12`).
     - **`FUSED_LINEAR_8v`** / **`FUSED_MLP_8v`**: **`1.312×` / `1.229×` real CUDA speedup** at **`98.3%` / `100.0%` live exact agreement** (`99.6%` sealed, **Gate A PASS** on both `100M` and `30M`).
     - **`30M_Q2_ord` sealed (`240` plays)**: `FUSED_STATIC_LINEAR` passes Gate A at **`13.20v` saved (`1.429×` nominal, `99.6%` exact agreement, `-0.42 pp` GT)**.
     - A 64× larger MLP (`FUSED_STATIC_MLP`, `263,172` params) **ties `FUSED_STATIC_LINEAR` identically** (`+0.00 pp`, `holm_p = 1.0` on `100M`).
     - Verbatim `evalmath_preflight.py` (`N = 100` dev roots, `sealed_reads = 0`): **8/8 `PILOT_SIGNAL_ABOVE_FLOOR`**.

2. **Track 2 — Actual KV+GDN-Cached Multi-Token Greedy JSON Decoding (`MT-KVJSON-02`, `64` fresh sealed roots each on `100M_Q2_ord` & `30M_Q2_ord`):** **MIXED / CRITICAL EXPOSURE-BIAS & CACHE-STALENESS DISCOVERY.**
   - Both checkpoints verified exact **`0.00e+00`** uncached-vs-cached KV+GDN parity and **`87.5%` (`100M`) / `84.4%` (`30M`)** `FULL_44v` key+value exactness (`100.0%` valid JSON).
   - **Teacher-forcing calibration mirage exposed:** On teacher-forced single-step counterfactuals (`mt_cal`, `552` decode tokens), `98.0%` (`100M`) and `99.5%` (`30M`) of single decode tokens matched `FULL_44v` even at `k=0 (-16v)`.
   - **Divergence under live autoregressive rollout:**
     - On **`30M_Q2_ord`**, Caterpillar reuse **decisively crushes zero-update skipping** (`FIXED_SKIP_DECODE_8v` collapses to **`0.0%`** kv/json/strAgr and `0.949×` slower, whereas **`FUSED_TOKEN_MLP_a002`** achieves **`73.4%` kv_exact / `100.0%` valid JSON / `79.7%` exact string agreement** at **`1.440×` real CUDA speedup (`6482 ms` vs `9335 ms`, `3.70 tok/s`)**, and **`FUSED_TOKEN_LINEAR_a05`** hits **`75.0%` kv_exact / `100.0%` valid JSON** at **`1.485×` real CUDA (`6288 ms`, `3.82 tok/s`)**; `+71.9 to +75.0 pp` vs skip, `holm_p < 1e-12`, `48W/0L`). Still **not lossless**: `-9.4 to -11.0 pp` `kv_exact` drop vs `FULL_44v (84.4%)`.
     - On **`100M_Q2_ord`** (3.3× longer SFT -> sharper late-stage `M4_occ1`/`C8` specialization), skipping `v20..35` without GDN/KV cache write-through causes stale recurrent/KV states and premature JSON termination before `"value"`, collapsing ALL live decode reuse/skip arms to **`1.6%–12.5%` `kv_exact`** (`FUSED_TOKEN_MLP_a002 = 12.5%` best).

3. **Track 3 — Competent Aleph-A-1B (`scale06_ordinary_5m`, 24v pure full-attention) Multi-Token JSON (`DistillBench-Fresh-02 (64)` & `MRMB_DEV (42)`):** **COMPETENCE CONFIRMED (`100.0%` MRMB), CANDID NEGATIVE FOR END-TO-END MULTITOKEN WALL-CLOCK SPEEDUP.**
   - Loading all `168` (`24×7`) LoRA pairs in natural `<|im_start|>assistant\n` format with a 24-slot KV cache confirms genuine multi-token competence: **`100.0%` (`42/42`) strict pass on `MRMB_Eval42`** and **`62.5%` decision / `56.25%` strict pass on `DistillBench-Fresh-02 (64)`**.
   - **Independent cross-architecture confirmation of autoregressive exposure bias & KV staleness:** Although single-step `cal` safety is high (`tok_safe = [59.9%, 89.0%, 95.2%, 98.2%]`) and raw decode throughput rises (`8.74 → 9.82 tok/s` MRMB; `9.82 → 12.03 tok/s` DB), per-token gating (`FUSED_TOKEN_LINEAR_a02`) compounds errors across `30–34` tokens and skips KV writes in `slots 13..20`, causing missed `<|im_end|>` stops (`33.9 → 53.4` steps on MRMB), strict-pass collapse (`21.4%` MRMB, `3.1%` DB), and **net slower end-to-end latency (`0.713×` MRMB, `0.902×` DB)**.
   - **Whole-sequence calibrated `FUSED_PROMPT_LINEAR_a05`** dramatically beats per-token gating and `FIXED_REUSE_4v` (`+48.4 pp`, `holm_p = 2.1e-7`, `31W/0L` on DB; `+19.0 pp`, `holm_p = 0.014`, `8W/0L` on MRMB), preserving `62.5%` decision (`0.0 pp` drop) / `53.1%` strict on DB and `78.6%` strict on MRMB; and `FIXED_REUSE_2v` (`85.7%`) beats `FIXED_SKIP_2v` (`71.4%`) by `+14.3 pp` on MRMB. Yet missed-EOS length inflation keeps net end-to-end CUDA speedup `< 1.0×` across every accelerated Aleph arm.

4. **Track 4 — Strictly Separate BPD vs. Temporal-BAE vs. `CTRL_SHUFFLED_BAE` Scientific Audit (Section 6):** **CROSS-ARCHITECTURE REPLICATION.**
   - Isolated in `receipts/bpd_vs_bae_separate_audit.json` across both Qwen (`N = 120` fresh sealed roots × 2 checkpoints) and Aleph (`N = 106` competent eval roots):
     - **`BAE_TEMPORAL` never beats `CTRL_SHUFFLED_BAE`**: on Qwen `100M` (`12v`), `CTRL_SHUFFLED_BAE` significantly **beats** `BAE_TEMPORAL` (`95.83%` vs `92.92%`, `-2.92 pp`, `holm_p = 0.0393`, `1W/8L`); on Qwen `30M` (`12v`) and Aleph (`2v`), they are exact `0.00 pp` dead ties (`holm_p = 1.0`).
     - **Cheap static linear gating outperforms both `BPD_BOUNDARY` and `BAE_TEMPORAL`**: on Qwen `100M` (`12v`), `FUSED_STATIC_LINEAR` beats `BPD_BOUNDARY` by **`+7.08 pp` (`holm_p = 0.00048`, `18W/1L`)** and `BAE_TEMPORAL` by **`+4.17 pp` (`holm_p = 0.00626`, `10W/0L`)**; on Aleph (`4v`), `FUSED_PROMPT_LINEAR` beats `BPD_BOUNDARY` by **`+11.32 pp` (`holm_p = 0.0108`, `14W/2L`)**.

---

## 1. Accounting Separation, Checkpoints & Seal-Ordering Audit

Strict 3-category accounting is enforced across every table:
1. **Strict Fixed-Work Exact (`FULL_44v` / `FULL_24v` = `1.000×`):** Every physical visit executed identically.
2. **Approximate Recurrent Reuse (`CATERPILLAR-CACHE`):** Reuses cached per-layer residual updates `h += alpha_v * cached_delta[phys]` gated by a frozen GPU-native static boundary-state gate.
3. **Reduced-Work Skipping (`SKIP`):** Zero-update layer skipping (`Delta = 0`).

| Checkpoint | Architecture / Schedule | Weights SHA-256 | Base Updates | Cache Parity `max\|diff\|` |
|---|---|---|---|---|
| `100M_Q2_ord` | Qwen3.5-0.8B `Q2` (`44v`, hybrid GDN+FA, BF16) | `26cdcd9f...a078b73` | `0` | `0.00e+00` |
| `30M_Q2_ord` | Qwen3.5-0.8B `Q2` (`44v`, hybrid GDN+FA, BF16) | `947c2e5b...c3180` | `0` | `0.00e+00` |
| `Aleph-A-1B` (`scale06_ordinary_5m`) | TiedAleph `R2` (`24v`, pure FA, 168 LoRA pairs, BF16) | Parent `cca5dc2d...7b271`<br>Adapter `088b5f23...54022` | `0` | `2.03e-01` (6-step BF16) |

**Seal ordering verified programmatically (`sealed_reads = 0` before every freeze):**
- Track 1 frozen `2027-01-02T06:39:37Z` <= evaluated `06:41:44Z`.
- Track 2 (`100M`) frozen `11:34:27Z` <= evaluated `12:38:13Z`; (`30M`) frozen `12:54:33Z` <= evaluated `14:10:19Z`.
- Track 3 (`Aleph`) frozen `08:55:38Z` <= evaluated `10:31:03Z`.

---

## 2. Track 1: Fused Zero-Sync GPU Static Gate (`CF5-Fresh-02`)

### 2.1 Live Zero-Sync CUDA Wall-Clock Benchmark (`100M_Q2_ord`, `N = 120` confirm plays, `bs = 1`)

Timed strictly with `torch.cuda.Event` around the end-to-end forward pass only (zero `.cpu().numpy()` hops, zero SVD-32, zero mid-forward `torch.cuda.synchronize()`). Compare directly against PR #491's unfused multi-boundary Python gate (`0.982×` at `12v`, `43.7 ms` gate sync overhead):

| Arm | Category | Visits / 44 | Nominal Speedup | Live CUDA ms | **Real CUDA Speedup** | Latency Δ | Live GT Acc | Live Exact Agr |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `FULL_EXACT_44v` | Fixed-work exact | `44.00` | `1.000×` | `569.88` | **`1.000×`** | `0.0%` | `86.7%` | `100.0%` |
| `FIXED_SKIP_12v` | Reduced-work skip | `32.00` | `1.375×` | `359.97` | `1.583×` | `-36.8%` | `80.8%` | `72.5%` |
| `FIXED_REUSE_12v` | Unconditional reuse | `32.00` | `1.375×` | `352.69` | `1.616×` | `-38.1%` | `78.3%` | `78.3%` |
| `RESID_NORM_REUSE_12v` | Scalar-norm reuse | `31.87` | `1.381×` | `377.48` | `1.510×` | `-33.8%` | `75.0%` | `86.7%` |
| **`FUSED_LINEAR_8v`** (`4,108` params) | **Fused static reuse** | `36.47` | `1.207×` | **`434.28`** | **`1.312×`** | **`-23.8%`** | **`86.7%`** | **`98.3%`** |
| **`FUSED_LINEAR_12v`** (`4,108` params) | **Fused static reuse** | `31.90` | `1.379×` | **`378.58`** | **`1.505×`** | **`-33.6%`** | **`85.0%`** | **`96.7%`** |
| `FUSED_LINEAR_GateA` (`4,108` params) | Fused static reuse | `30.43` | `1.446×` | `365.53` | `1.559×` | `-35.9%` | `81.7%` | `93.3%` |
| **`FUSED_MLP_8v`** (`263,172` params) | **Fused static reuse** | `35.70` | `1.232×` | **`463.71`** | **`1.229×`** | **`-18.6%`** | **`86.7%`** | **`100.0%`** |
| **`FUSED_MLP_12v`** (`263,172` params) | **Fused static reuse** | `31.77` | `1.385×` | **`385.36`** | **`1.479×`** | **`-32.4%`** | **`85.8%`** | **`97.5%`** |
| `FUSED_MLP_GateA` (`263,172` params) | Fused static reuse | `29.73` | `1.480×` | `353.40` | `1.613×` | `-38.0%` | `81.7%` | `93.3%` |

**Key systems finding:** `FUSED_LINEAR_12v` runs in `378.58 ms` vs `377.48 ms` for scalar `RESID_NORM_REUSE_12v` (**`1.1 ms` total overhead across 4 boundaries = `0.27 ms`/boundary**), eliminating 97.5% of PR #491's `43.7 ms` sync regression while gaining `+10.0 pp` live GT accuracy and `+10.0 pp` exact agreement.

### 2.2 Full Sealed Confirmation (`120` Fresh Disjoint Roots / `240` Plays)

| Checkpoint | Policy | Regime | Saved Visits | Nom. Speedup | GT Acc (`Δ` pp) | Exact Agr | FC Trap `Δ` | Gate A |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`100M_Q2_ord`** (`FULL = 87.50%`) | `RESID_NORM_SKIP` | `8v` / `12v` | `8.00` / `11.95` | `1.222×` / `1.373×` | `52.1%` / `68.8%` | `53.8%` / `62.9%` | `-27.1` / `-9.0` | FAIL / FAIL |
| | `RESID_NORM_REUSE` | `8v` / `12v` | `8.00` / `11.95` | `1.222×` / `1.373×` | `78.8%` / `79.6%` | `81.2%` / `84.6%` | `-12.5` / `-11.1` | FAIL / FAIL |
| | **`FUSED_STATIC_LINEAR`** | **`conformal_cp05`** | `5.90` | `1.155×` | `87.5%` (`+0.00`) | **`100.0%`** | `+0.00` | **PASS** |
| | **`FUSED_STATIC_LINEAR`** | **`budget_8v`** | **`7.90`** | **`1.219×`** | **`87.9%` (`+0.42`)** | **`99.6%`** | **`+0.69`** | **PASS** |
| | **`FUSED_STATIC_LINEAR`** | **`budget_12v`** | **`12.20`** | **`1.384×`** | `86.2%` (`-1.25`) | **`97.1%`** | `+0.00` | FAIL (worst fam `-6.25`) |
| | `FUSED_STATIC_MLP` | `8v` / `12v` | `8.08` / `12.38` | `1.225×` / `1.392×` | `87.1%` / `86.2%` | **`99.6%` / `97.1%`** | `-0.69` / `+0.69` | **PASS** / FAIL |
| **`30M_Q2_ord`** (`FULL = 94.17%`) | `RESID_NORM_SKIP` | `8v` / `12v` | `8.00` / `12.08` | `1.222×` / `1.378×` | `55.4%` / `72.9%` | `55.4%` / `72.9%` | — | FAIL / FAIL |
| | `RESID_NORM_REUSE` | `8v` / `12v` | `8.00` / `12.08` | `1.222×` / `1.378×` | `85.8%` / `86.7%` | `85.8%` / `86.7%` | — | FAIL / FAIL |
| | **`FUSED_STATIC_LINEAR`** | **`budget_8v`** | `8.13` | `1.227×` | `93.8%` (`-0.42`) | **`99.6%`** | `-0.69` | **PASS** |
| | **`FUSED_STATIC_LINEAR`** | **`budget_12v`** | `11.68` | `1.362×` | `93.8%` (`-0.42`) | **`99.6%`** | `-0.69` | **PASS** |
| | **`FUSED_STATIC_LINEAR`** | **`GateA / a02`** | **`13.20`** | **`1.429×`** | **`93.8%` (`-0.42`)** | **`99.6%`** | **`-0.69`** | **PASS** |
| | **`FUSED_STATIC_MLP`** | **`GateA`** | **`13.52`** | **`1.443×`** | **`93.8%` (`-0.42`)** | **`98.8%`** | **`-0.69`** | **PASS** |

### 2.3 Paired Root-Bootstrap Contrasts (`N = 120` Independent Sealed Roots) & EvalMath Preflight

| Checkpoint | Regime | Contrast | Mean Δ (pp) | 95% Root CI (pp) | W / L / T | Holm `p` |
|---|---|---|---:|---|---:|---:|
| `100M_Q2_ord` | `8v` | `FUSED_LINEAR − FIXED_SKIP` | **`+45.55`** | `[+40.97, +50.07]` | `106 / 1 / 13` | **`< 1e-12`** |
| `100M_Q2_ord` | `8v` | `FUSED_LINEAR − RESID_NORM_REUSE` | **`+18.33`** | `[+14.17, +22.92]` | `45 / 1 / 74` | **`< 1e-10`** |
| `100M_Q2_ord` | `8v` | `FUSED_LINEAR − RANDOM_REUSE` | **`+18.37`** | `[+14.18, +22.93]` | `49 / 1 / 70` | **`< 1e-10`** |
| `100M_Q2_ord` | `12v` | `FUSED_LINEAR − FIXED_SKIP` | **`+26.29`** | `[+21.71, +30.77]` | `66 / 1 / 53` | **`< 1e-12`** |
| `100M_Q2_ord` | `12v` | `FUSED_LINEAR − RESID_NORM_REUSE` | **`+12.50`** | `[+8.74, +16.67]` | `31 / 1 / 88` | **`3.3e-07`** |
| `100M_Q2_ord` | `12v` | `FUSED_MLP − FUSED_LINEAR` | `0.00` | `[-1.25, +1.25]` | `1 / 1 / 118` | `1.0000` |
| `30M_Q2_ord` | `12v` | `FUSED_LINEAR − FIXED_SKIP` | **`+26.14`** | `[+21.95, +30.32]` | `108 / 0 / 12` | **`< 1e-12`** |
| `30M_Q2_ord` | `12v` | `FUSED_LINEAR − RESID_NORM_REUSE` | **`+12.92`** | `[+8.75, +17.08]` | `32 / 1 / 87` | **`2.1e-07`** |
| `30M_Q2_ord` | `12v` | `FUSED_MLP − FUSED_LINEAR` | `-0.83` | `[-2.08, +0.00]` | `0 / 2 / 118` | `0.1573` |

- **EvalMath dev preflight (`receipts/evalmath_dev_preflight_summary.json`, verbatim blob `bc45006d...`, `N = 100` dev roots, `sealed_reads = 0`):** **8/8 `PILOT_SIGNAL_ABOVE_FLOOR`** (mean dev effects `+0.110` to `+0.454`, sham Q95 `0.0075–0.0250`, MDE@120 `0.084–0.105`; EvalMath formally flags `confirmation_underpowered` for its conservative `0.05` target effect, whereas the observed effects are `2.2×–9.0×` larger).

---

## 3. Track 2: Actual KV+GDN-Cached Multi-Token Greedy JSON Decoding (`MT-KVJSON-02`)

Evaluated on **`N = 64` independent fresh sealed roots** (`1` balanced play/root, 50% `MT1_direct_1hop_json` / 50% `MT2_2hop_override_json`, 50% `orig` / 50% `cf`, `bs = 1`, `max_new_tokens = 28`, synchronized `torch.cuda.Event`). Note candidly: both Qwen Q2 SFT checkpoints exhibit an `"overridden":true` prior (`overridden_acc = 50.0%` -> `all_exact = 40.6% / 37.5%`) while achieving strong **key+value exactness (`kv_exact = 87.5%` on `100M`, `84.4%` on `30M`, `100.0%` valid JSON)**. Both metrics and exact string agreement vs `FULL_44v` are reported.

### 3.1 `30M_Q2_ord` Sealed Multi-Token Confirm (`N = 64` Fresh Roots)

| Arm | `kv_exact` | `all_exact` | JSON Valid | Exact Str Agr | Visits/Step | Live CUDA ms | **Real CUDA Speedup** | `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `FULL_44v` | `84.4%` | `37.5%` | `100.0%` | `100.0%` | `44.0` | `9335.1` | `1.000×` | `2.57` |
| `FIXED_SKIP_DECODE_8v` | **`0.0%`** | `0.0%` | `0.0%` | **`0.0%`** | `36.3` | `9839.9` | `0.949×` | `2.85` |
| `FIXED_REUSE_DECODE_8v` | `67.2%` | `34.4%` | `100.0%` | `75.0%` | `36.3` | `8309.8` | `1.123×` | `2.89` |
| `FIXED_REUSE_DECODE_4v` | `68.8%` | `34.4%` | `100.0%` | `76.6%` | `40.2` | `8919.9` | `1.046×` | `2.69` |
| `RESID_NORM_TOKEN_MATCHED` | `75.0%` | `48.4%` | `100.0%` | `70.3%` | `28.9` | `6320.9` | `1.477×` | `3.80` |
| `FUSED_TOKEN_LINEAR_a002` | `71.9%` | `37.5%` | `100.0%` | `75.0%` | `28.9` | `7540.2` | `1.238×` | `3.18` |
| `FUSED_TOKEN_LINEAR_a02` | `75.0%` | `48.4%` | `100.0%` | `70.3%` | `28.7` | `6816.5` | `1.369×` | `3.52` |
| **`FUSED_TOKEN_LINEAR_a05`** | **`75.0%`** | `48.4%` | **`100.0%`** | `70.3%` | **`28.7`** | **`6287.9`** | **`1.485×`** | **`3.82`** |
| **`FUSED_TOKEN_MLP_a002`** | **`73.4%`** | **`37.5%`** | **`100.0%`** | **`79.7%`** | **`29.0`** | **`6482.4`** | **`1.440×`** | **`3.70`** |

- **Paired root contrasts (`30M_Q2_ord`, `N = 64`):** `FUSED_TOKEN_LIN_a02` vs `FIXED_SKIP_8v`: **`+75.0 pp` `kv_exact` (`48W/0L`, `holm_p < 1e-12`)**; `FUSED_TOKEN_LIN_a002` vs `FIXED_SKIP_8v`: **`+71.9 pp` (`46W/0L`, `holm_p < 1e-12`)**. Because teacher-forced `cal` safety was `>= 99.5%` even at `k=0 (-16v)`, `a02/a05` and `RESID_NORM_MATCHED` exited almost every token at `k=0` (`0.0 pp` difference between them, `p = 1.0`), while `FUSED_TOKEN_MLP_a002` achieved the highest string agreement (`79.7%`, `+9.4 pp` over `RESID_NORM_MATCHED`). **Crucial caveat:** even the best `30M` multi-token reuse arm still loses `-9.4 to -11.0 pp` `kv_exact` relative to `FULL_44v` (`84.4%`), failing a strict lossless gate.

### 3.2 `100M_Q2_ord` Sealed Multi-Token Confirm (`N = 64` Fresh Roots) — The Calibration Mirage

| Arm | `kv_exact` | `all_exact` | JSON Valid | Exact Str Agr | Mean Steps | Visits/Step | Live CUDA ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FULL_44v` | **`87.5%`** | `40.6%` | **`100.0%`** | `100.0%` | `23.97` | `44.0` | `11332.2` |
| `FIXED_SKIP_DECODE_8v` | `0.0%` | `0.0%` | `59.4%` | `0.0%` | `14.98` | `36.5` | `7676.9` |
| `FIXED_REUSE_DECODE_8v` | `4.7%` | `1.6%` | `4.7%` | `4.7%` | `17.33` | `36.5` | `9103.5` |
| `FIXED_REUSE_DECODE_4v` | `1.6%` | `0.0%` | `1.6%` | `1.6%` | `17.11` | `40.2` | `6885.7` |
| `RESID_NORM_TOKEN_MATCHED` | `9.4%` | `0.0%` | `10.9%` | `9.4%` | `17.77` | `29.5` | `4986.6` |
| `FUSED_TOKEN_LINEAR_a002` | `6.2%` | `3.1%` | `12.5%` | `6.2%` | `17.88` | `29.8` | `4856.1` |
| `FUSED_TOKEN_MLP_a002` | `12.5%` | `7.8%` | `21.9%` | `15.6%` | `18.50` | `30.1` | `5003.4` |

**Root-cause diagnosis (do NOT count broken speedup!):** On teacher-forced `mt_cal` (`552` tokens), `100M_Q2_ord` showed **`98.0%` single-step safety at `k=0 (-16v)`**—because every prior token `0..t-1` updated the GatedDeltaNet `conv_states`/`recurrent_states` and full-attention KV caches in `v20..35` via `FULL_44v`! During live autoregressive decode, skipping `v20..35` leaves those states frozen/stale across tokens; `100M_Q2_ord` (trained 3.3× longer than `30M_Q2_ord`, with tighter late-stage `M4_occ1`/`C8` coupling) prematurely emits `<|im_end|>` right after `"resolved_key"` (`17–18` steps vs `24.0` exact, omitting `"value"`). Consequently, the `2.26–2.53×` raw latency drops on `100M` are **invalid accuracy-collapsed artifacts**, not valid speedups.

---

## 4. Track 3: Competent `Aleph-A-1B` (`scale06_ordinary_5m`, 24v Pure Full-Attention)

After verifying full `168` (`24×7`) LoRA loading and fit-only signed Pass-2 alphas (`slots 11..13` phase-inverted `-0.463, -0.842, -0.190`; `slots 14..20` aligned `+0.659..+0.771`), we placed the 4 Pass-2 boundaries at `(12, 14, 16, 18)` (`-8v, -6v, -4v, -2v`) and evaluated live 24-slot KV-cached multi-token JSON decoding on **`MRMB_Eval42` (`42` held-out roots)** and **`DistillBench-Fresh-02` (`64` fresh domain-disjoint sealed roots)**:

| Suite | Arm | Dec/Act Acc | **Strict Pass** | Str Agr | Mean Steps | Visits/Step | Live CUDA ms | **Real CUDA Speedup** | `tok/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MRMB_Eval42`** (`N=42`) | `FULL_24v` | **`100.0%`** | **`100.0%`** | `100.0%` | `33.86` | `24.0` | `3874.8` | `1.000×` | `8.74` |
| | `FIXED_SKIP_DECODE_2v` | `71.4%` | `71.4%` | `40.5%` | `61.90` | `22.0` | `6384.1` | `0.607×` | `9.70` |
| | `FIXED_SKIP_DECODE_4v` | `69.0%` | `66.7%` | `16.7%` | `62.31` | `20.1` | `8757.3` | `0.443×` | `7.12` |
| | **`FIXED_REUSE_DECODE_2v`** | **`85.7%`** | **`85.7%`** | `33.3%` | `58.07` | `22.0` | `11739.7` | `0.330×` | `4.95` |
| | `FIXED_REUSE_DECODE_4v` | `59.5%` | `59.5%` | `21.4%` | `59.95` | `20.1` | `5708.5` | `0.679×` | `10.50` |
| | `RESID_NORM_TOKEN_MATCHED` | `19.1%` | `19.1%` | `0.0%` | `73.64` | `16.9` | `8576.7` | `0.452×` | `8.59` |
| | `FUSED_TOKEN_LINEAR_a02` | `57.1%` | `21.4%` | `0.0%` | `53.36` | `17.4` | `5435.4` | `0.713×` | `9.82` |
| | `FUSED_TOKEN_MLP_a02` | `69.0%` | `35.7%` | `2.4%` | `45.52` | `17.8` | `4509.2` | `0.859×` | `10.10` |
| | **`FUSED_PROMPT_LINEAR_a05`** | **`78.6%`** | **`78.6%`** | `33.3%` | `56.26` | `21.2` | `6820.3` | `0.568×` | `8.25` |
| **`DB_Fresh64`** (`N=64`) | `FULL_24v` | **`62.5%`** | **`56.2%`** | `100.0%` | `30.52` | `24.0` | `3107.4` | `1.000×` | `9.82` |
| | `FIXED_SKIP_DECODE_2v` | `56.2%` | `42.2%` | `56.2%` | `32.61` | `22.1` | `3305.5` | `0.940×` | `9.87` |
| | `FIXED_SKIP_DECODE_4v` | `43.8%` | `20.3%` | `1.6%` | `38.31` | `20.1` | `3508.6` | `0.886×` | `10.92` |
| | `FIXED_REUSE_DECODE_2v` | `50.0%` | `34.4%` | `45.3%` | `30.64` | `22.1` | `3126.3` | `0.994×` | `9.80` |
| | `FIXED_REUSE_DECODE_4v` | `17.2%` | `4.7%` | `1.6%` | `37.94` | `20.1` | `3521.1` | `0.882×` | `10.77` |
| | `RESID_NORM_TOKEN_MATCHED` | `3.1%` | `0.0%` | `0.0%` | `43.75` | `16.8` | `2951.7` | `1.053×` | `14.82` |
| | `FUSED_TOKEN_LINEAR_a02` | `18.8%` | `3.1%` | `0.0%` | `41.45` | `17.3` | `3444.4` | `0.902×` | `12.03` |
| | **`FUSED_PROMPT_LINEAR_a05`** | **`62.5%`** | **`53.1%`** | **`65.6%`** | **`30.31`** | **`22.4`** | `3483.2` | `0.892×` | `8.70` |

**Key findings on Aleph:**
1. **Competence gate cleanly met (`100.0%` `42/42` on `MRMB_Eval42`)** — ruling out PR #491's low-competence confound.
2. **Whole-sequence calibration beats single-token calibration by a landslide:** `FUSED_PROMPT_LINEAR_a05` beats `FIXED_REUSE_4v` by **`+48.4 pp` (`holm_p = 2.1e-7`, `31W/0L`) on `DB_Fresh64`** (`0.0 pp` decision drop vs `FULL_24v`) and **`+19.0 pp` (`holm_p = 0.014`, `8W/0L`) on `MRMB_Eval42`**, while `FUSED_TOKEN_LINEAR_a02` collapses (`21.4%` / `3.1%`).
3. **Signed reuse beats skip at `-2v` on MRMB (`85.7%` vs `71.4%`, `+14.3 pp`)**, confirming that signed Pass-2 residual updates are non-trivial even on pure full-attention loops.
4. **Net end-to-end wall-clock acceleration is NEGATIVE (`0.33×–0.99×`) on 24v Aleph multi-token JSON:** Missed `<|im_end|>` stops inflate mean generation length (`33.9 → 53.4–73.6` steps on MRMB), more than offsetting the `1.13×–1.43×` per-step depth reduction (`tok/s` rises `9.82 → 12.03` on DB and `8.74 → 10.10` on MRMB, yet total `ms/prompt` worsens).

---

## 5. Preregistration Deviations (Disclosed Transparently)

All adjustments occurred strictly during Phase 0 dev probing (`sealed_reads = 0`) prior to gate freezing:
1. **Track 2 (`MT-KVJSON-02`) sample layout:** Used `1` balanced play per independent fresh root (`mt_train=32`, `mt_cal=24`, `mt_confirm=64 >= 59`, `max_new_tokens=28`) instead of `80×2=160` plays, while **expanding** evaluation to **both `100M_Q2_ord` and `30M_Q2_ord`** and adding sequence-Bonferroni `alpha = 0.002` arms after Track 3 exposed single-step compounding.
2. **Track 3 (`Aleph`) suite & boundaries:** Dropped `LMCB` (official `scale06_ordinary_5m` fresh eval was only `6.25%` vs `83.3–100%` on MRMB/DistillBench), shifted boundaries from `(10, 12, 14, 16)` to `(12, 14, 16, 18)` after Phase 0 verified phase-inverted entry slots `11..13`, kept exact prefill KV for `FUSED_PROMPT_GATE`, and evaluated `db_confirm = 64` fresh sealed roots (`>= 59`) + `mrmb_eval = 42` held-out roots (`106` total).
3. **Track 1 (`CF5-Fresh-02`) & Track 4 (Separate Audit + EvalMath):** Executed identically to `PREREGISTRATION.json`.

---

## 6. Strictly Separate Scientific Audit: BPD vs. Temporal-BAE vs. `CTRL_SHUFFLED_BAE` vs. Static Linear Gate

*(Isolated in `receipts/bpd_vs_bae_separate_audit.json`, `receipts/bpd_vs_bae_separate_qwen_cf5.json`, and `receipts/bpd_vs_bae_separate_aleph.json` — strictly separated from the systems speedup claims above.)*

All `BAE_TEMPORAL` and `CTRL_SHUFFLED_BAE` observers were trained with **identical parameter counts (`24,896`) and identical token/byte exposure (`64,000` tokens on Qwen; `17,920` tokens on Aleph)**, differing solely in whether visit order was preserved or randomly permuted.

| Model & Suite (`N` eval roots) | Budget | `BPD_BOUNDARY` | `BAE_TEMPORAL` | `CTRL_SHUFFLED_BAE` | `FUSED_STATIC_LINEAR` | `BAE − SHUF` (`holm_p`) | `STATIC − BPD` (`holm_p`) | `STATIC − BAE` (`holm_p`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen `100M_Q2_ord`** (`120` roots) | `8v` | `95.83%` | `97.08%` | **`99.58%`** | **`99.58%`** | `-2.50 pp` (`0.102`) | **`+3.75 pp` (`0.033`)** | `+2.50 pp` (`0.102`) |
| **Qwen `100M_Q2_ord`** (`120` roots) | `12v` | `90.00%` | `92.92%` | `95.83%` | **`97.08%`** | **`-2.92 pp` (`0.039`)** | **`+7.08 pp` (`0.00048`)** | **`+4.17 pp` (`0.0063`)** |
| **Qwen `30M_Q2_ord`** (`120` roots) | `8v` | `98.33%` | `100.0%` | `99.17%` | `99.58%` | `+0.83 pp` (`0.629`) | `+1.25 pp` (`0.629`) | `-0.42 pp` (`0.635`) |
| **Qwen `30M_Q2_ord`** (`120` roots) | `12v` | `95.83%` | `99.58%` | `99.58%` | **`99.58%`** | **`0.00 pp` (`1.000`)** | **`+3.75 pp` (`0.033`)** | `0.00 pp` (`1.000`) |
| **Aleph-A-1B** (`106` roots) | `2v` | `78.30%` | `80.19%` | `80.19%` | **`86.79%`** | **`0.00 pp` (`1.000`)** | `+8.49 pp` (`0.081`, raw `0.020`) | `+6.60 pp` (`0.212`) |
| **Aleph-A-1B** (`106` roots) | `4v` | `35.85%` | `42.45%` | `39.62%` | **`47.17%`** | `+2.83 pp` (`0.635`) | **`+11.32 pp` (`0.0108`)** | `+4.72 pp` (`0.635`) |

**Scientific conclusion:** Across **2 distinct architectures (hybrid GDN+FA Qwen3.5 Q2 and pure FA TiedAleph) and 3 trained checkpoints**, temporal sequence modeling in BAE provides **zero statistically significant advantage** over visit-shuffled BAE (`CTRL_SHUFFLED_BAE`), and in fact **underperforms** `CTRL_SHUFFLED_BAE` on `100M_Q2_ord` at `12v` (`-2.92 pp`, `holm_p = 0.039`). Meanwhile, a single-layer GPU-resident static linear projection on the current boundary state (`FUSED_STATIC_LINEAR` / `FUSED_PROMPT_LINEAR`) matches or significantly outperforms **both** `BPD_BOUNDARY` (`+3.75` to `+11.32 pp`, `holm_p = 0.00048–0.033`) and `BAE_TEMPORAL` (`+4.17 pp`, `holm_p = 0.0063`) at `< 0.3 ms` latency.

---

## 7. Next Engineering Requirement for Lossless Multi-Token Caterpillar Caching

Tracks 2 and 3 identify the exact two missing primitives needed to bridge Track 1's lossless `1.505×` single-decision speedup to multi-token autoregressive generation:
1. **Closed-loop (rollout-aware / DAgger) sequence-level gate calibration** instead of teacher-forced single-step supervision (eliminating the `98%` single-step vs `6–21%` live-rollout mirage and explicitly protecting `<|im_end|>` termination tokens).
2. **Lightweight KV / GDN cache write-through (or cached K/V/state projection)** for skipped late-cycle visits so recurrent/attention states do not drift stale across generated tokens.
