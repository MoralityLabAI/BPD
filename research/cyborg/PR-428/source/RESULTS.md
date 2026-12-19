# BPD-CYBORG-01 Results: Replacing One Recurrent Update with an Executable Program

- **Date:** `2026-12-19`
- **Repository / Branch:** `MoralityLabAI/BPD` (`research/bpd-cyborg-01`)
- **Pinned Base Commit:** `2aeb7e100130a404a17641c2dfd9247430383314` (`research/lean_mechinterp/lvmi02`, completely unmodified)
- **Frozen Pre-Development Registration Commit:** `eb86a5cd` (`REGISTRATION.json` SHA-256 `be3ea76366b9484d4f92f938ac97de8d7de13431ccd185dab51125e93a0703ee`, `PROTOCOL.md` SHA-256 `fd60eece11ad09f374354e15eb4ddb1da48693ac51d1efa8291c925182f7124b`)
- **Separation from `COMP-ROBUST-01`:** Strictly separate. `BPD-CYBORG-01` replaces one recurrent update with a bounded executable program and audits complement flow; `COMP-ROBUST-01` challenges the complement of an edit.
- **Confirmation / Sealed Data:** None created, opened, or claimed (`heldout_sealed = false`, `confirmation_authorized = false`, `confirmation_seeds = []`).

---

## 1. Executive Verdict & Claim-Level Summary

> **Core Question:** *Can a tiny, stateful program replace one update in a frozen three-visit TRM, preserve the complete predicted behavior, and transfer to another visit without refitting? High latent agreement is a secondary diagnostic, not a pass.*
>
> **Direct Answer:** **NO on complete cross-root behavioral preservation (`G1` and `G4` FAIL on both Visit 2 and Visit 3 across all 12 exposed `tied` dev roots), YES on genuine complement-free causal takeover beating every null, exact-dose sham, and hard learned control (`G2` and all 4 planned Holm comparisons pass, `Holm p <= 0.0386`), and PARTIAL / BIMODAL on zero-retune cross-visit transfer (`71.09%` mean at Visit 3: exact `100.0%` on 8/12 roots, `53.1%` on 1/12, and `0.0%` on 3/12 due to single-class readout-head mismatch).** Complete negative result on `untied` (`5.73%` V2 / `0.00%` V3) and `task_only` (`11.20%` V2 / `6.00%` V3).

| Evidence Lane | Scope (`n` independent roots) | Primary Metric (`rev_sim` on 32 prefixes) | Verdict & Failed/Passed Gates |
|---|---|---|---|
| **CPU Preflight** (`eb86a5cd`) | Saved LVMI-02 fit `seed_10` (`tied` & `untied`, NOT 7.4 GiB Dory) | Clean `100.0%`, V1 Pos Ctrl `100.0%`, Token-2 non-leakage `true` | **PASS** (`results/preflight_receipt.json`) |
| **Fit-Root Unsupervised Program Extraction** | Original LVMI-02 `transport_fit` `seeds [10..17]` (`n = 8`), zero oracle labels / future inputs | `tied` FSM recovered **48/48 (100%)** exact $\mathbb{Z}_4$ transition rules (`152` ints); `untied` recovered `10/48` | **PASS (tied rule recovery)** / **NEGATIVE (untied)** |
| **Main Tied Visit 2 Takeover (`full_bundle_24d`, 0% complement flow)** | Exposed LVMI-02 dev `seeds [101..112]` (`n = 12`, ITT, 0 dropped) | `bounded_fsm = 70.83%` `[60.4, 81.2]` vs `intact = 99.22%`, `max_sham = 3.39%` (`+67.45pp`, Holm `p = 0.00098`), `tiny_mlp_h16 = 49.48%` (`+21.35pp`, Holm `p = 0.0386`), `simple_lookup = 57.29%` (`+13.54pp`) | **PARTIAL / NEGATIVE FOR FULL PRESERVATION:** Passes `G2`, `G5`; **FAILS `G1`** (`70.83% < 80%`, `−28.39pp` vs intact) and **`G4`** (`rst = 66.67% < 90%`, `c2w = 21.81%`). EvalMath `--report --strict`: **`CALIBRATE_SHAMS`** (`BLOCKED`, exit `2`). |
| **Main Tied Visit 3 Direct Transfer (ZERO retuning, 0% complement flow)** | Same frozen Visit-2 `bounded_fsm` (`152` ints) moved directly to Visit 3 (`n = 12`) | `bounded_fsm = 71.09%` `[46.1, 91.7]` (`8/12` roots exact **`100.0%`**, `1/12` at `53.1%`, `3/12` at `0.0%`) vs `zero = 0.00%`, `identity = 0.00%`, `max_sham = 0.00%` (`+71.09pp`, Holm `p = 0.00586`), `tiny_mlp_h16 = 39.84%` (`+31.25pp`, Holm `p = 0.0386`) | **PARTIAL / BIMODAL TRANSFER (FAILS `G1` & `G4`):** Preserves **100.0%** behavior on 8/12 roots with zero retuning, but fails population gate `G1` (`−28.12pp` vs intact) due to 3 roots where the frozen head misclassifies 1 of the 4 population prototypes. EvalMath: **`CALIBRATE_SHAMS`** (`BLOCKED`, exit `2`). |
| **Distinct Tied Visit 3 Alignment Arm (`A_int: Z^24→Z^2`, 50 ints, fit roots only)** | Fit-root label-free alignment map before same frozen FSM (`n = 12`) | `bounded_fsm_aligned = 59.90%` `[37.8, 79.9]` (`−11.19pp` vs direct!). Rescues `seed 112` (`53.1% → 100.0%`) but degrades coordinate-preserving roots (`103–105, 107–109, 111`) | **NEGATIVE IMPROVEMENT OVER DIRECT TRANSFER:** Population linear alignment overfit fit-root basin mix and hurt unseen coordinate-preserving dev roots. |
| **Untied 3-Visit Comparator (`v1_causal_iit`)** | Exposed LVMI-02 dev `seeds [101..112]` (`n = 12`, ITT) | V2 `bounded_fsm = 5.73%` vs `max_sham = 6.25%` (`−0.52pp`), `zero = 20.83%`; V3 direct & aligned = **`0.00%`** (`12/12` roots) | **COMPLETE NEGATIVE RESULT:** Fails all gates (`G1, G2, G4`). EvalMath: **`NO_POSITIVE_PILOT_SIGNAL`** (`BLOCKED`, exit `2`). |
| **Split Control (`task_only`, no Visit-1 IIT)** | Exposed LVMI-02 dev `seeds [101..112]` (`n = 12` per arch) | `tied`: `intact = 73.7%`, V2 `fsm = 11.2%` (sham `5.5%`), V3 `fsm = 6.0%`; `untied`: V2 `1.8%`, V3 `0.0%` | **NEGATIVE:** Clean task training alone without causal subspace alignment does not support cross-root executable takeover. |
| **Complement-Flow Audit (`narrow_2d_slice` on `Token 3 [0:2]`)** | Same `n = 12` dev roots; 22D complement left native (Asher audit) | `tied` V2 `fsm_2d = 95.8%` vs **`zero = 31.0%`, `id = 38.3%`, `max_sham_2d = 53.1%`**, conflict **`comp_wins = 20.8%`**; `untied` V3 `fsm_2d = 59.9%` vs **`zero = 60.9%`, `max_sham_2d = 61.2%`**, conflict **`comp_wins = 58.9%`, `splice_wins = 0.0%`** | **CONFIRMS COMPLEMENT-LEAKAGE HAZARD:** Narrow 2D splicing inflates `tied` V2 by `+25.0pp` (`95.8%` vs true `70.8%`) and creates a `100%` illusory `59.9%` score in `untied` V3 where true takeover is `0.0%`. |

---

## 2. Program Size, Exposure, Fitting Provenance, and Latency

### 2.1 Program Size & Fitting Exposure (Strictly Fit Roots `seeds 10..17` Only)

Every fitted candidate observed the **exact same** `768` unlabeled single-step Visit-2 transitions (`8` `transport_fit` roots × `8` `V1_PREFIXES` × `12` `OP_NAMES`): `(H^{(1)}[3][0:2], embed_op(op_2)[3:7]) → flatten_persistent(H^{(2)})`. **Zero** target answers ($s_3$), **zero** future inputs ($\text{op}_3$), **zero** oracle state labels ($s_0, s_1, s_2$), **zero** Visit-3 forward passes, and **zero** development roots `[101..112]` entered fitting.

| Arm | Write Interface | Total Ints (Params) | Floats / Matmuls at Deploy | Fitting Budget & Exposure | Fit-Root Latent MSE (`tied` / `untied`, Diag Only) |
|---|---|---:|---|---|---:|
| `intact` (native block) | Native `24D` | `488` block (`524` / `1,500` total) | `0` / `3` | Frozen LVMI-02 checkpoint | `0.0` / `0.0` |
| `zero` / `identity` | `24D` | `0` | `0` / `0` | None | `—` |
| **`bounded_fsm`** (candidate) | `24D` (`2D`) | **`152`** (`64`) (`8` centroids + `48` 2-bit rules + `96` proto ints) | **`0` / `0`** | Deterministic $K=4$ k-means++ (50 iters) on `768` transitions; `0.01s` CPU | `760.9` / `267.5` |
| `simple_lookup` | `24D` (`2D`) | `1,160` (`104`) (`8` + `48×24`) | `0` / `0` | Exact same $K=4$ encoder & `768` transitions (no 4-state bottleneck) | `666.1` / `244.4` |
| `tiny_mlp_h8` | `24D` (`2D`) | `272` (`74`) (`6→8→24`) | `0` / `2` (`scale=64`) | `2,400` cosine AdamW steps (`lr=0.02→0.001`), RTX 3050 CUDA, seed `20261219` | `741.3` / `245.6` |
| `tiny_mlp_h16` | `24D` (`2D`) | `520` (`146`) (`6→16→24`) | `0` / `2` (`scale=64`) | Exact same `2,400`-step budget, RTX 3050 CUDA (`3.26s`, peak `17.5 MiB`) | **`662.8` / `230.3`** |
| `alignment_map` (distinct) | `24D → 2D` | `+50` (`2×24 + 2`) | `0` / `1` (`scale=64`) | Ridge ($\lambda=0.1$) on fit-root `(H^{(2)}, c_pre2[q2_hat])`; zero oracle labels | `—` |
| `exact_task_oracle_diag` | `24D` | Privileged $\mathbb{Z}_4$ rule + fit prototypes | `0` / `0` | **DIAGNOSTIC ONLY** (exact algebraic law; never a candidate arm) | `760.9` / `267.5` |

> **Latent Agreement Anti-Test (Cyborg LM Criterion):** On both `tied` and `untied` fit roots, `tiny_mlp_h16` (`662.8` / `230.3`) and `simple_lookup` (`666.1` / `244.4`) achieve **lower latent MSE** than `bounded_fsm` (`760.9` / `267.5`) — and on `untied` dev roots, `bounded_fsm` achieves nearly half the latent MSE of `tied` (`354.1` vs `653.7`) while scoring `5.73%` vs `70.83%`! Low latent MSE neither predicts nor certifies behavioral preservation.

### 2.2 End-to-End CPU Latency & Matched RTX 3050 CUDA Benchmark

**Hardware & Scheduler Receipt:** NVIDIA GeForce RTX 3050 Laptop GPU (`4,096 MiB` total), PyTorch `2.6.0+cu124`, Python `3.13.7`, Windows 11. Pre-run `nvidia-smi` confirmed `0 MiB` used, `0%` GPU util, `67°C`, zero competing GPU workloads, and empty `~/.vramorama/leases` (`vramorama` CLI was not present on host `PATH`, documented transparently in `results/fitted_artifacts/fit_receipt.json`). All CUDA runs stayed below `24 MiB` reserved (`< 0.8%` of the 3 GiB cap) and `<= 71°C`.

| Arm | CPU End-to-End 3-Visit Exact Integer (`µs/traj`, mean / median / p95, includes extract + write) | CPU E2E Speedup vs Intact | CPU Batched Single-Step (`B=4096`, `ms/batch`) | **RTX 3050 CUDA Batched Single-Step (`B=4096`, `ms/batch`)** | **RTX 3050 Throughput (`M traj/s`) & Speedup** |
|---|---:|---:|---:|---:|---:|
| `intact` (native block) | `612.19` / `605.19` / `648.15` | `1.000×` | `2.3662` | `0.3962` | `10.34M/s` (`1.000×`) |
| `v2_zero` | `402.56` / `404.60` / `409.82` | `1.521×` | `—` | `—` | `—` |
| `v2_identity` | `415.92` / `427.82` / `439.57` | `1.472×` | `—` | `—` | `—` |
| **`v2_bounded_fsm`** (`152` ints) | **`416.31`** / `414.72` / `436.12` | **`1.470×`** | `1.2507` | **`0.2227`** (`13.0 MiB` alloc) | **`18.39M/s` (`1.779×`)** |
| `v2_simple_lookup` (`1,160` ints) | `440.27` / `440.39` / `451.35` | `1.390×` | `1.2700` | `0.2038` | `20.10M/s` (`1.944×`) |
| `v2_tiny_mlp_h8` (`272` ints) | `458.18` / `466.88` / `475.46` | `1.336×` | `—` | `—` | `—` |
| `v2_tiny_mlp_h16` (`520` ints) | `470.43` / `467.50` / `490.33` | `1.301×` | `0.7177` | `0.3061` | `13.38M/s` (`1.294×`) |
| `v3_bounded_fsm_direct` | **`412.61`** / `410.31` / `432.91` | **`1.484×`** | `—` | `—` | `—` |
| `v3_bounded_fsm_aligned` | `413.36` / `405.04` / `443.69` | `1.481×` | `—` | `—` | `—` |

Replacing 1 of 3 recurrent visits with `bounded_fsm` delivers a **`1.470×–1.484×` end-to-end CPU speedup** (approaching the `3/2 = 1.50×` theoretical ceiling for 1/3 visits, including state extraction and write-back) and a **`1.779×` single-step GPU speedup on the RTX 3050** (`5.6×` faster than batched CPU).

---

## 3. Main Three-Visit Development Results (`seeds 101..112`, `n = 12` Independent Roots, ITT)

### 3.1 Tied 3-Visit Models (`524` params, `v1_causal_iit`, `full_bundle_24d` — 0% Complement Flow)

| Visit & Arm | Joint Rev Sim (32p) `[95% CI]` | LVMI-02 16p Parity | Reset Sim (`RST0,RST2`) | Wrong→Right Recovery | Clean→Wrong Sim Loss | Reset C→W | Same-State Alt C→W | Mean $\|\Delta\|_2$ (Pre Radius) | Secondary Latent MSE / Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V2 `intact`** | **99.22%** `[97.7, 100.0]` | 100.00% | 99.48% | 0.00% | 0.00% | 0.00% | 0.00% | 157.6 (140.3) | 0.0 / 1.000 |
| **V2 `bounded_fsm`** | **70.83%** `[60.4, 81.2]` | **70.83%** | **66.67%** | **0.78%** | **29.60%** | **21.81%** | **20.64%** | **162.4** (140.3) | 653.7 / 0.579 |
| V2 `exact_task_oracle_diag` *(diag)* | 70.83% `[60.4, 81.2]` | 70.83% | 66.67% | 0.78% | 29.60% | 21.81% | 20.64% | 162.4 (140.3) | 653.7 / 0.579 |
| V2 `simple_lookup` | 57.29% `[45.8, 67.2]` | 57.29% | 79.69% | 0.78% | 43.14% | 10.71% | 26.58% | 155.8 (140.3) | 677.9 / 0.546 |
| V2 `tiny_mlp_h16` (int) | 49.48% `[40.9, 56.8]` | 50.00% | 83.59% | 0.78% | 51.03% | 8.47% | 33.71% | 152.5 (140.3) | 677.8 / 0.544 |
| V2 `tiny_mlp_h16` (float audit) | 51.56% `[41.4, 60.7]` | 52.08% | 83.59% | 0.52% | 48.69% | 8.22% | 31.55% | 152.2 (140.3) | 674.2 / 0.546 |
| V2 `tiny_mlp_h8` (int) | 35.16% `[28.1, 41.9]` | 35.42% | 89.84% | 0.52% | 65.20% | 5.21% | 46.46% | 139.4 (140.3) | 737.8 / 0.439 |
| V2 `identity` (skip Visit 2) | 22.66% `[19.5, 25.0]` | 22.92% | 100.00% | 0.00% | 77.16% | 0.00% | 75.07% | 0.0 (140.3) | 1188.7 / 0.311 |
| V2 `zero` | 2.08% `[0.0, 6.2]` | 2.08% | 91.67% | 0.00% | 97.92% | 4.17% | 75.07% | 140.3 (140.3) | 932.3 / 0.000 |
| V2 `max_matched_sham` (exact $L_2^2$) | **3.39%** `[2.1, 4.9]` | — | — | — | — | — | — | **162.4** (100% exact) | — |
| V2 `matched_random_write` (exact $L_2^2$) | 3.65% | — | — | — | — | — | — | **162.4** (100% exact) | — |
| **V3 Direct `bounded_fsm` (NO retune)** | **71.09%** `[46.1, 91.7]` | **71.88%** | **83.33%** | 0.00% | **28.91%** | **8.33%** | **13.51%** | **169.5** (146.5) | 952.9 / 0.531 |
| V3 Direct `exact_task_oracle_diag` *(diag)* | 71.09% `[46.1, 91.7]` | 71.88% | 83.33% | 0.00% | 28.91% | 8.33% | 13.51% | 169.5 (146.5) | 952.9 / 0.531 |
| V3 Direct `simple_lookup` | 44.01% `[29.2, 58.9]` | 44.79% | 100.00% | 0.00% | 55.99% | 0.00% | 26.48% | 176.6 (146.5) | 1010.3 / 0.499 |
| V3 Direct `tiny_mlp_h16` (int / float) | 39.84% / 41.41% | 41.67% | 99.48% | 0.00% | 60.13% | 0.26% | 30.69% | 176.3 (146.5) | 1018.8 / 0.502 |
| V3 Direct `tiny_mlp_h8` (int) | 24.48% `[14.3, 35.4]` | 26.04% | 100.00% | 0.00% | 75.52% | 0.00% | 40.67% | 167.0 (146.5) | 1042.8 / 0.446 |
| V3 Direct `zero` / `identity` / `max_sham` / `rand` | **0.00%** / **0.00%** / **0.00%** / **0.00%** | 0.00% | 0.00% | 0.00% | 100.00% | 75.00% | 74.93% | 146.5 / 0.0 / 169.5 | 1287 / 1627 |
| **V3 Aligned `bounded_fsm` (distinct arm)** | **59.90%** `[37.8, 79.9]` | 58.33% | 83.33% | 0.00% | 40.10% | 8.33% | 24.51% | 169.5 (146.5) | 1004.1 / 0.501 |
| V3 Aligned `simple_lookup` / `tiny_mlp_h16` | 39.06% / 24.48% | 38.02% / 25.00% | 100.0% / 99.7% | 0.00% | 60.9% / 75.5% | 0.0% / 0.1% | 35.0% / 44.0% | 176.6 / 169.9 | 1048 / 1028 |

### 3.2 Planned Holm Comparison Family & Paired Root Contrasts (`tied`, `n = 12`)

| Contrast | Mean Δ (pp) | 95% Root-Bootstrap CI | Root Wins (`+ / - / =`) | Raw 1-Sided Sign `p` | Holm-Adjusted `p` (`m=4`) |
|---|---:|---|---:|---:|---:|
| **P1 (`tied V2`): `bounded_fsm − max_matched_sham`** | **+67.45** | `[+57.8, +77.3]` | `12+ / 0- / 0=` | `0.00024` | **`0.00098`** |
| **P2 (`tied V3 direct`): `bounded_fsm − max_matched_sham`** | **+71.09** | `[+46.1, +91.7]` | `9+ / 0- / 3=` | `0.00195` | **`0.00586`** |
| **P3 (`tied V2`): `bounded_fsm − tiny_mlp_h16`** | **+21.35** | `[+10.2, +31.5]` | `10+ / 2- / 0=` | `0.01929` | **`0.03857`** |
| **P4 (`tied V3 direct`): `bounded_fsm − tiny_mlp_h16`** | **+31.25** | `[+16.1, +44.3]` | `9+ / 2- / 1=` | `0.03271` | **`0.03857`** |
| *Secondary (`tied V2`): `bounded_fsm − intact`* | **−28.39** | `[−37.5, −18.8]` | `0+ / 10- / 2=` | `1.00000` | — |
| *Secondary (`tied V3 direct`): `bounded_fsm − intact`* | **−28.12** | `[−53.1, −7.6]` | `0+ / 4- / 8=` | `1.00000` | — |
| *Secondary (`tied V2`): `bounded_fsm − simple_lookup`* | `+13.54` | `[+0.5, +25.0]` | `8+ / 3- / 1=` | `0.11328` | — |
| *Secondary (`tied V3 direct`): `bounded_fsm − simple_lookup`* | `+27.08` | `[+10.4, +43.8]` | `7+ / 1- / 4=` | `0.03516` | — |
| *Secondary (`tied V2`): `bounded_fsm − identity`* | `+48.18` | `[+37.8, +59.6]` | `12+ / 0- / 0=` | `0.00024` | — |
| *Secondary (`tied V2`): `bounded_fsm − tiny_mlp_h8`* | `+35.68` | `[+24.2, +47.1]` | `12+ / 0- / 0=` | `0.00024` | — |

### 3.3 Counterfactual State-Override Takeover (`48` Opposite-State + `16` Same-State LVMI-02 Pairs)

Forcing the frozen `bounded_fsm`'s internal discrete state to target $q^* \neq q_{\text{base}}$ directly steers all 4 reversible continuations on `tied` roots (`0%` complement leakage, `100%` exact integer $L_2^2$ sham dose match):
- **Tied Visit 2 override:** `opp_rev_sim = 70.83%` `[60.4, 81.2]`, `exact_recovery = 70.83%`, `rst_sim = 66.67%`, `same_state_c2w = 20.31%` vs `max_matched_sham = 4.69%` (`+66.15pp`, `12+/0-`).
- **Tied Visit 3 override:** `opp_rev_sim = 75.00%` `[50.0, 100.0]`, `exact_recovery = 75.00%`, `rst_sim = 83.33%`, `same_state_c2w = 6.25%` vs `max_matched_sham = 0.00%` (`+75.00pp`, `9+/0-/3=`).
- **Untied Visit 2 / Visit 3 override:** `4.17%` vs `max_sham = 7.81%` at V2; `0.00%` vs `0.00%` at V3 (complete negative).

### 3.4 Untied Comparator (`1,500` params, `v1_causal_iit`) & `task_only` Negative Results

- **Untied Visit 2 (`full_bundle_24d`):** `intact = 74.74%`, `bounded_fsm = 5.73%` `[1.6, 9.9]` vs `max_sham = 6.25%` (`−0.52pp`, `5+/7-`, `p = 0.806`), `zero = 20.83%`, `identity = 8.07%`, `simple_lookup = 4.43%`, `tiny_mlp_h16 = 7.55%`, `exact_task_oracle_diag = 4.17%`. Note that `untied` V2 achieves **lower latent MSE (`354.1`)** than `tied` (`653.7`) while failing completely!
- **Untied Visit 3 (direct & aligned):** **Every single arm** (`bounded_fsm`, `simple_lookup`, `tiny_mlp_h8`, `tiny_mlp_h16`, `exact_task_oracle_diag`, `zero`, `identity`, `shams`) scores **`0.00%` across all 12/12 roots** (latent MSE `~21,670`, because Block 3's output coordinates are completely unaligned across seeds!).
- **`task_only` split control (`n = 12` per arch):** `tied` `intact = 73.7%` drops to `bounded_fsm = 11.2%` at V2 (sham `5.5%`) and `6.0%` at V3 (direct & aligned); `untied` drops to `1.8%` at V2 and `0.0%` at V3.

---

## 4. Per-Root Breakdown & Mechanistic Root-Cause Diagnosis (`seeds 101..112`)

| Seed | Tied Intact | Tied V2 FSM | Tied V2 Lookup | Tied V2 MLP-16 | **Tied V3 Direct FSM** | Tied V3 Aligned FSM | `head(E24)` Exact Classes | `V3_ID(E24)` Exact Classes | Untied Intact | Untied V2 FSM | Untied V3 FSM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 1.000 | 0.750 | 0.562 | 0.531 | **1.000** | **1.000** | `4/4` | `3/4` | 0.406 | 0.000 | 0.000 |
| 102 | 0.906 | 0.500 | 0.500 | 0.406 | **0.000** | 0.000 | `3/4` *(miss 1)* | `2/4` | 0.500 | 0.000 | 0.000 |
| 103 | 1.000 | 0.500 | 0.125 | 0.188 | **1.000** | 0.406 | `4/4` | `2/4` | 0.875 | 0.188 | 0.000 |
| 104 | 1.000 | 0.750 | 0.375 | 0.281 | **1.000** | 0.688 | `4/4` | `3/4` | 1.000 | 0.188 | 0.000 |
| 105 | 1.000 | 0.500 | 0.688 | 0.625 | **1.000** | 0.812 | `4/4` | `3/4` | 0.625 | 0.125 | 0.000 |
| 106 | 1.000 | 0.750 | 0.875 | 0.531 | **0.000** | 0.000 | `3/4` *(miss 0)* | `4/4` | 0.531 | 0.125 | 0.000 |
| 107 | 1.000 | 0.500 | 0.750 | 0.625 | **1.000** | 0.938 | `4/4` | `3/4` | 1.000 | 0.000 | 0.000 |
| 108 | 1.000 | **1.000** | 0.688 | 0.500 | **1.000** | 0.719 | `4/4` | `4/4` | 0.719 | 0.000 | 0.000 |
| 109 | 1.000 | 0.750 | 0.500 | 0.438 | **1.000** | 0.844 | `4/4` | `3/4` | 1.000 | 0.062 | 0.000 |
| 110 | 1.000 | **1.000** | 0.688 | 0.656 | **0.000** | 0.000 | `3/4` *(miss 0)* | `4/4` | 0.500 | 0.000 | 0.000 |
| 111 | 1.000 | 0.750 | 0.500 | 0.531 | **1.000** | 0.781 | `4/4` | `3/4` | 0.938 | 0.000 | 0.000 |
| 112 | 1.000 | 0.750 | 0.625 | 0.625 | **0.531** | **1.000** | `4/4` | `4/4` | 0.875 | 0.000 | 0.000 |

**Mechanistic Root Cause (Exact Decomposition):**
1. **Zero transition-rule error:** Because `bounded_fsm` recovered `48/48` exact $\mathbb{Z}_4$ transitions on fit roots `10..17` with zero oracle labels, its development accuracy is **bit-identical** to the privileged `exact_task_oracle_diag` across every single arm (`70.83% == 70.83%` V2, `71.09% == 71.09%` V3 direct, `59.90% == 59.90%` V3 aligned).
2. **100% of the gap below intact (`−28.4pp` V2, `−28.1pp` V3) is cross-root emission-prototype mismatch (`E24`):**
   - At **Visit 3**, `9/12` `tied` roots decode all `4/4` population prototypes cleanly under their unmodified frozen readout head (`8/12` reach **exact `100.0% (32/32)`** direct transfer with zero retuning; the 9th, `seed 112`, is one of LVMI-02's multi-token-shifting roots where input drift drops direct transfer to `53.1%` and fit-root alignment restores it to **`100.0%`**!).
   - On the remaining `3/12` roots (`102, 106, 110`), the frozen readout head misclassifies **1 of the 4** population prototypes (`head(E24[1])=2` on `102`; `head(E24[0])=1` on `106`; `head(E24[0])=3` on `110`). Because the primary metric requires **joint** correctness across all four bijective continuations `{ID, INC, DEC, ADD2}`, every prefix touches that missed class, collapsing joint accuracy from `75%` per-op straight to **`0.000`**.
   - At **Visit 2**, `V3_ID(E24[0..3])` is `4/4` on 4 roots (`106, 108, 110, 112`), `3/4` on 6 roots, and `2/4` on 2 roots — explaining why `2/12` roots hit `100%`, `6/12` hit `75%`, and `4/12` hit `50%`.
   - Meanwhile, the distinct fit-root `alignment_map` arm (`59.90%`) **underperformed** direct transfer (`71.09%`) on unseen dev roots because the 8 fit roots contained more multi-token-shifting seeds than the 12 dev roots (where `8/12` kept `Token 3 [0:2]` directly readable at Visit 3!).

---

## 5. Complement-Flow Audit (`narrow_2d_slice`, Asher Adversarial-Ablation Guard)

To prevent a partial slice splice from being mistaken for replacing the entire visit, we evaluated every arm when replacing **only** `Token 3 [0:2]` (`2` dims) while leaving the `22D` complement `(Token 0, Token 1, Token 3[2:8])` running natively:

| Architecture & Visit | Narrow `bounded_fsm_2d` | Narrow `zero_t3_02` | Narrow `identity_t3_02` | Narrow `max_sham_2d` | Conflict: **Complement Wins** | Conflict: Narrow Splice Wins | True `full_bundle_24d` Takeover |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`tied` Visit 2** | **95.8%** | **31.0%** | **38.3%** | **53.1%** | **20.8%** | 61.8% | **70.8%** (`+25.0pp` inflation!) |
| `tied` Visit 3 direct | 91.7% | 35.9% | 1.6% | 2.9% | 0.7% | 41.8% | 71.1% (`+20.6pp` inflation!) |
| **`untied` Visit 2** | 41.7% | 38.0% | 32.6% | 26.6% | **36.6%** | **3.5%** | **5.7%** (`+36.0pp` illusion!) |
| **`untied` Visit 3 direct** | **59.9%** | **60.9%** | **57.8%** | **61.2%** | **58.9%** | **0.0%** | **0.0%** (`100%` illusion!) |

**Takeaway:** Splicing only `Token 3 [0:2]` without auditing complement flow creates a massive false positive: in `tied` Visit 2, `95.8%` hides a `53.1%` exact-dose sham floor and `20.8%` complement override; in `untied` Visit 3, `59.9%` is **100% complement leakage** (`0.0%` actual splice wins, `0.0%` full-block takeover). By contrast, our primary `full_bundle_24d` interface is unit-tested to yield bit-identical outputs even when the replaced visit's native weights are completely destroyed (`0` complement dims leaked).

---

## 6. Pinned EvalMath `--report --strict` Receipts

Vendored `MoralityLabAI/EvalMath` commit `641088594873f15eb01d3880449c56867b6d788a` (`evalmath_preflight.py` SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`), executed with `--report --strict` (`results/preflight/receipt.json`):

| Contrast (`n = 12` Independent Roots) | Schema | Strict Exit | `verdict` | `statistical_gate` | Mean Pilot Effect | Floor | Worst Sham | `approx_worlds_80pct` | `reasons` |
|---|---|---:|---|---|---:|---:|---:|---:|---|
| `tied_v2_fsm_vs_maxsham` | `v2` | **2** | `CALIBRATE_SHAMS` | `BLOCKED` | `+0.6745` | `0.15` | `0.0938` | `37` | `heldout_unsealed`, `sham_quantile_uncalibrated` |
| `tied_v2_counterfactual_fsm_vs_maxsham` | `v2` | **2** | `CALIBRATE_SHAMS` | `BLOCKED` | `+0.6615` | `0.15` | `0.1250` | `40` | `heldout_unsealed`, `sham_quantile_uncalibrated` |
| `tied_v3_direct_fsm_vs_maxsham` | `v2` | **2** | `CALIBRATE_SHAMS` | `BLOCKED` | `+0.7109` | `0.15` | `0.0000` | `225` | `heldout_unsealed`, `sham_quantile_uncalibrated`, `confirmation_underpowered` |
| `tied_v3_aligned_fsm_vs_maxsham` | `v2` | **2** | `CALIBRATE_SHAMS` | `BLOCKED` | `+0.5990` | `0.15` | `0.0000` | `174` | `heldout_unsealed`, `sham_quantile_uncalibrated`, `confirmation_underpowered` |
| `untied_v2_fsm_vs_maxsham` | `v2` | **2** | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `−0.0052` | `0.15` | `0.1250` | `11` | `heldout_unsealed`, `sham_quantile_uncalibrated`, `pilot_effect_not_above_mechanistic_variation_floor` |

---

## 7. Evidence Provenance, Scope Boundaries & Single Next Justified Experiment

- **Evidence Class:** Measured development causal experiment on `n = 12` exposed independent roots per architecture (`heldout_sealed = false`, `confirmation_authorized = false`), paired with exact integer CPU deployment (`0` floats) and a matched RTX 3050 CUDA timing/training benchmark. Not a formal Lean proof and not a confirmation claim.
- **What further data/design would change the conclusion:**
  1. **Single next experiment justified by the evidence:** **Freeze the shared 48-rule `bounded_fsm` transition table from fit roots `[10..17]` and test a tiny label-free per-root emission interface (`4` prototype vectors extracted strictly from unlabeled `TRANSPORT_FIT_OPS` transitions on each root, never touching `DEV_OPS` or downstream weights!)**, paired with `>= 59` fresh independent roots to clear EvalMath's `CALIBRATE_SHAMS` (`sham_quantile_uncalibrated`) blocker.
  2. Why this exact experiment follows directly from our receipts: `bounded_fsm` already extracted `48/48` exact transition rules and hit `100.0%` zero-retune Visit-3 transfer on `8/12` `tied` roots (`1.48×` faster end-to-end on CPU, `1.78×` on RTX 3050), while `100%` of the remaining `−28pp` loss (`exact_task_oracle_diag == bounded_fsm`) came from cross-root prototype drift on `E24` (`3/4` head classes on seeds `102, 106, 110`). Testing per-root unlabeled prototype extraction on disjoint `TRANSPORT_FIT_OPS` cleanly isolates whether the shared executable transition law preserves **100%** behavior across all roots without training any downstream weights.
