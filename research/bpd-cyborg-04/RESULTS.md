# BPD-CYBORG-04 Results: Sealed Confirmation Cohort (`n = 256`) for Unlabeled Per-Visit 24D I/O Interface Calibration

**Status:** Sealed confirmation evidence (`n = 256` **disjoint** independently initialized and trained tied 3-visit `v1_causal_iit` model roots, `seeds = [501..756]`, `heldout_sealed = true`, `confirmation_authorized = true`, full ITT, `0` roots dropped). Strictly disjoint from `LVMI-02` `transport_fit` (`[10..17]`), exposed `#428` (`[101..112]`), `#430` (`[301..364]`), `#431` (`[401..464]`), and the concurrent scale-up cohort (`[1001..2999]`). Kept strictly separate from untied 8D studies (`#427` / `#429`).

**Commit Chain & Frozen Lineage:**
- Base (`BPD-CYBORG-03`, `#431`): `027cdb3c6185498ea0b33b4b11b318d3e3804eec` (parents `#430` `95f0a13f99472a93e67cb017aed77359bc36e8f6`, `#428` `d02a4a3d86b925e88168e59e073092e4202b703d`).
- Commit 1 — Preregistration (`PROTOCOL.md`, `REGISTRATION.json`, `.gitattributes`, `.gitignore`): `ee89429c`
- Commit 2 — Frozen code, `6/6` hygiene tests, and pre-readout `EvalMath` planning receipt from `#431` dev `[401..464]`: `9119b5db`
- Reused `research/bpd-cyborg-03/interface_24d.py` SHA-256: `20f7cd8d5eed841a6e6d03240791a67ca4dc65e436476bc93dc1dc5f6625a46a`
- Frozen `#428` `tied_artifacts.json` file SHA-256: `448175396891866861938b526a6c58aad7571c75bb7931dad7c58bee50aec04b` (inner `bounded_fsm.artifact_sha256` = `b6b39ae062d851b2166162658f1844dc549071594b7452b77ae22532a91f6535`)
- Pinned `EvalMath@64108859` SHA-256: `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`
- `REGISTRATION.json` SHA-256: `5e16e0e5f016a529bc2e54fdcdf7c41867529b34eccab34fbfdec7131caa3d1e`
- `results/fresh_evaluation.json` SHA-256: `1da0b582e501e617c424f206b955feea940b107dcf48c79766144be14706b3b6`

---

## 1. Executive Verdict & Frozen Confirmation Gate Scorecard (`C1–C6`)

**Overall Preregistered Decision:** **`CONFIRMED_REUSABLE_ALGORITHM_WITH_MODEL_SPECIFIC_24D_IO_INTERFACE`** (**`C1–C5` ALL PASS**).

Every algorithm parameter from `#428` (`48` frozen transition rules + `8` Visit-1 2D centroids) and `#431` (`192` unlabeled per-root interface ints from `N_cal = 16` disjoint `TRANSPORT_FIT_OPS` prefixes, `0` `DEV_OPS`, `0` oracle labels, `0` readout-head queries) replicated cleanly on `n = 256` brand-new sealed confirmation roots with zero reruns and zero drops.

| Gate | Preregistered Requirement | Observed (`n = 256` Confirmation Roots `[501..756]`, Full ITT) | Status |
|---|---|---|---|
| **C1** | V2 `24d_io - shared >= +10 pp`; V3 `24d_io - shared >= +20 pp` AND `24d_io - cyborg02 >= +20 pp` (all Holm `p < 0.05`) | V2 vs shared: **`+20.65 pp`** (Holm `p = 3.36e-44`); V3 vs shared: **`+27.95 pp`** (Holm `p = 2.36e-21`); V3 vs `#430`: **`+36.74 pp`** (Holm `p = 1.41e-20`) | **PASS** |
| **C2** | Full-24D `rev_sim >= 90%`, `rst_sim >= 95%`, `rst_c2w <= 5%`, CF opp `rev_sim >= 90%`, CF `same_c2w <= 5%` at **both** V2 & V3 | V2: **`99.45% / 99.71% / 0.18%`**, CF **`99.71% / 0.06%`**; V3: **`95.37% / 100.00% / 0.00%`**, CF **`99.61% / 0.10%`** | **PASS** |
| **C3** | Rescues `>= 75%` of V3 `shared < 90%` failures to `>= 90%`; V3 exact-`0%` roots `<= 8/256` (`<= 3.125%`, exact `#431` rate; strict secondary `<= 5/256`) | Rescued **`140 / 159` (`88.05%`)** (`109/159` to `100%`); V3 exact-`0%` roots = **`1 / 256` (`0.39%`)** (unconverged `seed 581`; clears both `<= 8/256` and strict `<= 5/256`) | **PASS** |
| **C4** | Beats `max(swap_ops, row_shift)`, `max_permuted_proto`, and `max_matched_sham` by `>= +50 pp` at V2 & V3 (Holm `p < 0.001` vs wrong rules) | V2: **`+91.52 pp`** wrong (Holm `p = 5.18e-77`), `+99.33 pp` perm, `+94.08 pp` sham; V3: **`+95.37 pp`** wrong (Holm `p = 8.64e-77`), `+95.17 pp` perm, `+95.09 pp` sham | **PASS** |
| **C5** | CPU exact-integer amortized E2E speedup (incl. 48-block cal & 24D V3 encoder) `>= 1.25×` at `N = 1,000` at both V2 & V3 | V2: **`1.477×`** (break-even `55` traj); V3: **`1.381×`** (break-even `64` traj); Both V2+V3: **`2.587×`** (break-even `30` traj) | **PASS** |
| **C6** | Pinned `EvalMath@64108859 --report --strict` integrity (`heldout_sealed = true`, `confirm_units_planned = 256`, raw exit preserved) | Raw exit **`2`** (`pilot_from_development_only = false` truthfully triggers `development_pilot_unverified` — sole reason on `6/7` contrasts; `upper_sham_quantile = 0.03125` at V3) | **RAW EXIT `2` (Pilot-Only Schema)** |

---

## 2. Primary Confirmation Cohort (`n = 256`, `seeds = [501..756]`): Full ITT Tables

All `256` models were trained independently on an RTX 5080 in 4 strictly independent 64-seed chunks (`[501..564]`: `100.56s`, `[565..628]`: `132.81s`, `[629..692]`: `115.18s`, `[693..756]`: `93.81s`; sum `442.35s`) under a `vramorama` lease (`06635692`, queued cleanly behind `df10m-nanbeige43`), with **0-mismatch exact integer parity** verified against `lvmi02/model.py` before saving each chunk. Evaluation ran strictly post-training across all `256` roots (`111.12s`, 8 deterministic CPU integer workers, `empty_bucket_fallbacks_n16 = 0`). Total bundle size: **`6.92 MB`** (`314` files, `256` models = `2.10 MB`).

### 2.1 Visit 2 Full 24D Replacement (`full_bundle_24d`, `0%` Complement Leakage)

| Arm | `rev_sim` Mean [95% Boot CI] | `rst_sim` | `rst_c2w` | `same_c2w` | Roots `100%` | Roots `>=90%` | Roots `0%` | Mean `ΔL2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `intact` (native model) | `98.45%` `[97.47, 99.19]` | `99.58%` | `0.00%` | `0.00%` | `213/256` | `249/256` | `0/256` | `161.61` |
| `fsm_shared_proto` (`#428` baseline) | `78.80%` `[76.05, 81.52]` | `78.71%` | `14.10%` | `11.99%` | `110/256` | `110/256` | `1/256` | `157.97` |
| `fsm_cyborg02_v2_cal_n16` (`#430`) | `99.45%` `[98.61, 100.00]` | `99.71%` | `0.18%` | `0.30%` | `253/256` | `253/256` | `0/256` | `162.90` |
| **`fsm_cal_24d_io_n16` (primary)** | **`99.45%`** `[98.61, 100.00]` | **`99.71%`** | **`0.18%`** | **`0.30%`** | **`253/256`** | **`253/256`** | **`0/256`** | `162.90` |
| `fsm_cal_24d_io_n8` (sensitivity) | `99.19%` `[98.24, 99.90]` | `99.80%` | `0.14%` | `0.39%` | `251/256` | `251/256` | `0/256` | `165.45` |
| `fsm_cal_24d_io_n32` (sensitivity) | `99.51%` `[98.73, 100.00]` | `99.80%` | `0.08%` | `0.31%` | `253/256` | `253/256` | `0/256` | `160.22` |
| `fsm_wrong_rules_swap_ops_cal_n16` | `6.56%` `[5.16, 8.03]` | `100.00%` | `0.00%` | `74.99%` | `0/256` | `0/256` | `191/256` | `129.84` |
| `fsm_wrong_rules_row_shift_cal_n16` | `1.86%` `[1.33, 2.40]` | `100.00%` | `0.00%` | `95.16%` | `0/256` | `0/256` | `217/256` | `136.55` |
| `max_wrong_rules_cal` (per-root max) | `7.93%` `[6.56, 9.40]` | — | — | — | — | — | — | — |
| `max_permuted_proto` (4 state derang.) | `0.12%` `[0.00, 0.29]` | — | — | — | — | — | — | — |
| `max_matched_sham` (4 exact `L2²` shams) | `5.37%` `[4.94, 5.81]` | — | — | — | — | — | — | exact `L2²` |
| `matched_random_write` (exact `L2²`) | `3.27%` `[2.89, 3.66]` | — | — | — | — | — | — | exact `L2²` |
| `identity` / `zero` | `18.27%` / `6.54%` | `99.90%` / `98.05%` | `0.05%` / `1.17%` | `74.99%` / `74.95%` | `0/256` | `0/256` | `3/256` / `189/256` | `0.00` / `132.57` |

**Visit 2 Paired Contrasts (`n = 256`):**
- `cal_24d_io_n16 - shared`: **`+20.65 pp`** `[+18.04, +23.27]`, `146+/0-/110=`, raw `p = 1.12e-44`, Holm `p = 3.36e-44` (`143/146` `< 90%` rescued to `100%`, `0` degraded).
- `cal_24d_io_n16 - intact`: **`+1.00 pp`** `[+0.66, +1.40]`, `43+/0-/213=`, one-sided `p = 1.14e-13`.
- `cal_24d_io_n16 - max_wrong_rules`: **`+91.52 pp`** `[+89.86, +93.07]`, `256+/0-/0=`, raw `p = 8.64e-78`, Holm `p = 5.18e-77`.
- `cal_24d_io_n16 - max_permuted_proto`: **`+99.33 pp`** `[+98.32, +100.00]`, `256+/0-/0=`, `p = 8.64e-78`.
- `cal_24d_io_n16 - max_matched_sham`: **`+94.08 pp`** `[+93.10, +94.84]`, `256+/0-/0=`, `p = 8.64e-78` (`all_sham_doses_exactly_matched = true`).

### 2.2 Visit 3 Direct Full 24D Replacement & Simultaneous V2+V3 Replacement (`0%` Complement Leakage)

| Arm | `rev_sim` Mean [95% Boot CI] | `rst_sim` | `rst_c2w` | `same_c2w` | Roots `100%` | Roots `>=90%` | Roots `0%` | Mean `ΔL2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `intact` (native model) | `98.45%` `[97.47, 99.19]` | `99.58%` | `0.00%` | `0.00%` | `213/256` | `249/256` | `0/256` | `178.41` |
| `fsm_shared_proto` (`#428` baseline) | `67.42%` `[63.55, 71.18]` | `98.44%` | `0.79%` | `31.19%` | `76/256` | `97/256` | `8/256` | `165.58` |
| `fsm_cyborg02_v2_cal_n16` (`#430`) | `58.63%` `[53.55, 63.59]` | `75.39%` | `19.92%` | `31.96%` | `79/256` | `100/256` | `75/256` | `165.21` |
| **`fsm_cal_24d_io_n16` (primary)** | **`95.37%`** `[93.93, 96.64]` | **`100.00%`** | **`0.00%`** | **`4.21%`** | **`169/256`** | **`222/256`** | **`1/256`** | `183.55` |
| `fsm_cal_24d_io_n8` (sensitivity) | `93.62%` `[92.21, 94.90]` | `100.00%` | `0.00%` | `6.23%` | `131/256` | `204/256` | `0/256` | `188.21` |
| `fsm_cal_24d_io_n32` (sensitivity) | `96.70%` `[95.34, 97.86]` | `100.00%` | `0.00%` | `2.89%` | `193/256` | `234/256` | `1/256` | `181.20` |
| **`fsm_both_v2_v3_n16` (V2+V3)** | **`99.27%`** `[98.24, 100.00]` | **`100.00%`** | **`0.00%`** | **`0.37%`** | **`253/256`** | **`253/256`** | **`1/256`** | `165.29` |
| `fsm_wrong_rules_swap_ops_cal_n16` | `0.00%` `[0.00, 0.00]` | `7.03%` | `73.07%` | `75.15%` | `0/256` | `0/256` | `256/256` | `144.04` |
| `fsm_wrong_rules_row_shift_cal_n16` | `0.00%` `[0.00, 0.00]` | `0.00%` | `99.80%` | `80.57%` | `0/256` | `0/256` | `256/256` | `162.96` |
| `max_wrong_rules_cal` (per-root max) | `0.00%` `[0.00, 0.00]` | — | — | — | — | — | — | — |
| `max_permuted_proto` (4 state derang.) | `0.21%` `[0.04, 0.45]` | — | — | — | — | — | — | — |
| `max_matched_sham` (4 exact `L2²` shams) | `0.28%` `[0.05, 0.67]` | — | — | — | — | — | — | exact `L2²` |
| `matched_random_write` (exact `L2²`) | `0.11%` `[0.05, 0.18]` | — | — | — | — | — | — | exact `L2²` |
| `identity` / `zero` | `0.00%` / `0.00%` | `0.00%` / `0.00%` | `75.31%` / `77.36%` | `74.97%` / `75.02%` | `0/256` | `0/256` | `256/256` | `0.00` / `142.68` |

**Visit 3 Paired Contrasts (`n = 256`):**
- `cal_24d_io_n16 - shared`: **`+27.95 pp`** `[+23.96, +32.02]`, `169+/37-/50=`, raw `p = 1.18e-21`, Holm `p = 2.36e-21`.
- `cal_24d_io_n16 - cyborg02`: **`+36.74 pp`** `[+31.52, +42.09]`, `166+/38-/52=`, raw `p = 1.41e-20`, Holm `p = 1.41e-20` (`#430` replicated its exact Visit-3 collapse: `58.63%`, `75/256` exact zeros!).
- `cal_24d_io_n16 - intact`: **`-3.08 pp`** `[-4.22, -2.04]`, `17+/73-/166=` (two-sided `p = 1.95e-9`) — the modest Visit-3 direct gap reflects 24D nearest-centroid misses on noisy native `H_2` (disappears completely in `fsm_both_v2_v3_n16`: `99.27%` vs `98.45%` intact!).
- `cal_24d_io_n16 - max_wrong_rules`: **`+95.37 pp`** `[+93.93, +96.64]`, `255+/0-/1=`, raw `p = 1.73e-77`, Holm `p = 8.64e-77`.
- `cal_24d_io_n16 - max_permuted_proto`: **`+95.17 pp`** `[+93.60, +96.53]`, `255+/0-/1=`, `p = 1.73e-77`.
- `cal_24d_io_n16 - max_matched_sham`: **`+95.09 pp`** `[+93.60, +96.39]`, `255+/0-/1=`, raw `p = 1.73e-77`, Holm `p = 8.64e-77` (`all_sham_doses_exactly_matched = true`; tail outlier: `seed 692` had `1/4` shams hit `13/32 = 40.63%` while `cal_24d_io_n16 = 32/32`, second-worst `4/32`; `95%/95%` tolerance bound `upper_sham_quantile = 1/32 = 3.125%`).
- **Visit-3 Failure Rescue:** Rescued **`140 / 159` (`88.05%`)** of `shared < 90%` roots to `>= 90%` (`109/159` to `100%`). Of `8` `shared` exact-`0%` roots (`546, 631, 637, 661, 662, 724, 726, 736`), `4/8` reached `>= 90%` (`3/8` to `100%`). `37/256` roots had `cal16 < shared` at Visit 3 (mostly high-`shared` roots where a few noisy-`H_2` 24D nearest-centroid misses occurred).
- **Mechanistic Diagnostics (`n = 256`):**
  - Visit-2 input encode acc (frozen 2D): **`99.61%`**.
  - Visit-3 input encode acc: **`69.09%`** (frozen 2D) → **`95.72%`** (`169/256` exact `100%`) using `P_v2` as 24D centroids.
  - Readout-head `4/4` compatibility: **`179/256`** (`P_v2`, `#430`) vs `249/256` (`shared`) vs **`255/256`** (`P_v3` — every single converged root!).
  - Visit-3 `ID` `4/4` compatibility: `151/256` (`shared`) vs **`255/256`** (`P_v2`).

### 2.3 Counterfactual State-Override Takeover (`48` Opposite + `16` Same-State Pairs)

| Site & Arm (`n = 256` Confirmation Roots) | Opposite `rev_sim` [95% CI] | Opposite `rst_sim` | Same-State `c2w` | Max Exact-`L2²` Sham |
|---|---:|---:|---:|---:|
| Visit 2 `fsm_shared_proto` | `78.81%` `[76.07, 81.54]` | `78.71%` | `11.99%` | `5.54%` |
| **Visit 2 `fsm_cal_24d_io_n16`** | **`99.71%`** `[99.22, 100.00]` | **`99.71%`** | **`0.06%`** | `6.49%` |
| Visit 3 `fsm_shared_proto` | `97.27%` `[94.92, 99.22]` | `98.44%` | `1.01%` | `0.00%` |
| Visit 3 `fsm_cyborg02_v2_cal_n16` (`#430`) | `69.92%` `[64.06, 75.39]` | `75.39%` | `16.39%` | `0.76%` |
| **Visit 3 `fsm_cal_24d_io_n16`** | **`99.61%`** `[98.83, 100.00]` | **`100.00%`** | **`0.10%`** | `0.29%` |

### 2.4 Full Accounting of Visit-3 Roots Below `90%` (`34 / 256`, Full ITT)

- **`33 / 34`** achieve `head 4/4` on `P_v3` and **`31 / 34`** achieve **`100.0%` on `fsm_both_v2_v3_n16`**. For all `31` converged roots below `90%` at Visit 3, `v3_cal_24d_io_n16_rev_sim == v3_input_encode_acc_24d_cal_n16` identically — every Visit-3 error is a 24D nearest-centroid encoder miss on noisy native `H_2`, not a prototype or head error.
- Only `3 / 256` roots fail to reach `100%` on `fsm_both_v2_v3_n16` (all `3` are unconverged native models retained in full ITT):
  - **`seed 581` (sole exact-`0%` V3 root, `1/256`):** `intact = 81.25%`, `v2_cal = 87.50%`, `v3_cal = 0.00%` (`n32 = 0.00%`), `both_v2_v3 = 0.00%`, `head 3/4` on `P_v3` (the ONLY root without `head 4/4` in the entire cohort).
  - **`seed 631`:** `intact = 37.50%`, `v2_cal = 46.88%`, `v3_cal = 46.88%`, `both_v2_v3 = 62.50%`, `head 4/4` on `P_v3`.
  - **`seed 637` (also sole V2 `shared = 0%` root):** `intact = 18.75%`, `v2_cal = 25.00%`, `v3_cal = 40.63%`, `both_v2_v3 = 50.00%`, `head 4/4` on `P_v3`.
- Complete 34-row listing is stored in `results/ANALYSIS.json` under `v3_below_90_accounting`.

---

## 3. Exposed `BPD-CYBORG-01` (`#428`, `[101..112]`) Pipeline Sanity Check (Separate)

Bit-exact reproduction of `#428` passed (`V2 shared = 70.83%`, `V3 shared = 71.09%`; `V2 24d_io = 100.00%`, `V3 24d_io = 93.49%`, `both_v2_v3 = 100.00%`, `0/12` zeros), stored separately in `results/exposed_cyborg01_diagnostic.json`.

---

## 4. End-to-End Cost Benchmark INCLUDING 48-Block Calibration & 24D V3 Encoder (`C5` PASS)

### 4.1 CPU Exact-Integer Latency & Amortized Horizons
- **One-time unlabeled calibration (`3 × N_cal` block calls, `0` head calls):** `N_cal = 8`: `8.91 ms` | **`N_cal = 16`: `17.96 ms`** (`48` calls, median `17.24 ms`, p95 `20.00 ms`) | `N_cal = 32`: `31.51 ms`.
- **Steady-state exact-integer deploy (`192` 3-visit cases/pass):** `intact = 959.99 µs/traj` | `v2 = 632.13 µs/traj` (`1.519×`) | `v3 = 677.12 µs/traj` (`1.418×`, incl. 24D encoder) | **`both_v2_v3 = 353.09 µs/traj` (`2.719×`)**.

| Arm | Break-Even (Traj) | `N = 32` | `N = 100` | **`N = 1,000` (C5 Gate)** | `N = 10,000` |
|---|---:|---:|---:|---:|---:|
| `v2_fsm_cal_24d_io_n16` | `55` | `0.804×` | `1.183×` | **`1.477×`** | `1.514×` |
| `v3_fsm_cal_24d_io_n16` | `64` | `0.775×` | `1.121×` | **`1.381×`** | `1.414×` |
| `both_v2_v3_fsm_cal_24d_io_n16` | `30` | `1.050×` | `1.802×` | **`2.587×`** | `2.705×` |

### 4.2 RTX 5080 Batched `B = 4096` Benchmark (Caveat Recorded Verbatim)
- `one_time_cal_24d_io_n16_ms = 3.7232 ms`, `native_block_ms_per_batch = 0.3955 ms`, `fsm_24d_io_ms_per_batch = 0.4643 ms` → **`single_step_speedup_vs_native = 0.852×` (`break_even_batches_of_4096 = null`)**.
- **Honest note:** Unlike `#431` (`2.648×`), unfused PyTorch elementwise broadcasting in `_step_fsm_24d_io` (`torch.cat`, `(4096, 4, 24)` squared diffs, `argmin`, `stack`) was slower than the tiny cuBLAS native block on this run (and a concurrent lightweight smoke job, `bpd-cyborg-scale01-smoke`, held `261 MiB` on the RTX 5080 during the benchmark window). Exact-integer CPU deployment clears `C5` cleanly; a fused Triton/CUDA lookup kernel would be needed if targeting single-step GPU latency acceleration at `B = 4096`.

---

## 5. Pinned `EvalMath@64108859 --report --strict` Receipts (`C6`)

### 5.1 Confirmation Cohort Receipt (`results/preflight/receipt.json`, Raw Exit Code **`2`**)
Truthful inputs: `heldout_sealed = true`, `pilot_from_development_only = false`, `confirm_units_planned = 256`, `units_independent = true`. Because `evalmath_preflight.py@64108859` is strictly a development-pilot planner (lines 112, 172), it unconditionally emits `development_pilot_unverified` (`verdict = "AUDIT_PROVENANCE"`, `statistical_gate = "BLOCKED"`, `confirmation_authorized = false`, exit `2`). No input was falsified.

| Contrast | Mean Effect (`n = 256`) | Floor | Worst Sham / `q95,95` | 80% Power Worlds | Raw `reasons` | Raw Exit |
|---|---:|---:|---:|---:|---|---:|
| `v2_cal_24d_io_vs_max_wrong_rules` | `+91.52 pp` | `0.125` | `0.1875 / 0.125` | `7` | `["development_pilot_unverified"]` | `2` |
| `v2_cal_24d_io_vs_maxsham` | `+94.08 pp` | `0.125` | `0.1875 / 0.125` | `7` | `["development_pilot_unverified"]` | `2` |
| `v2_cal_24d_io_vs_shared` | `+20.65 pp` | `0.125` | `0.1875 / 0.125` | `null` | `["development_pilot_unverified", "target_below_mechanistic_variation_floor", "confirmation_underpowered"]` | `2` |
| `v3_cal_24d_io_vs_shared` | `+27.95 pp` | `0.100` | `0.40625 / 0.03125` | **`133`** | `["development_pilot_unverified"]` | `2` |
| `v3_cal_24d_io_vs_cyborg02` | `+36.74 pp` | `0.100` | `0.40625 / 0.03125` | **`233`** | `["development_pilot_unverified"]` | `2` |
| `v3_cal_24d_io_vs_max_wrong_rules` | `+95.37 pp` | `0.100` | `0.40625 / 0.03125` | `7` | `["development_pilot_unverified"]` | `2` |
| `v3_cal_24d_io_vs_maxsham` | `+95.09 pp` | `0.100` | `0.40625 / 0.03125` | `7` | `["development_pilot_unverified"]` | `2` |

### 5.2 Pre-Readout Planning Receipt from `#431` Development Pilot (`results/preflight_planning_from_cyborg03_dev/receipt.json`, Committed at `9119b5db`)
Running `EvalMath@64108859` on `#431` dev seeds `[401..464]` with `pilot_from_development_only = true`, `heldout_sealed = true`, `confirm_units_planned = 256` cleared **`6/7` contrasts to `READY_FOR_CONFIRMATION` (strict exit `0`, `reasons: []`)**: `v2_vs_max_wrong_rules` (`7`), `v2_vs_maxsham` (`7`), `v3_vs_shared` (`122`), `v3_vs_cyborg02` (`250`), `v3_vs_max_wrong_rules` (`7`), `v3_vs_maxsham` (`7`). Only `v2_vs_shared` remained `TARGET_BELOW_EFFECT_FLOOR` (exit `2`, because frozen `target_effect = 0.10 <= floor = 0.125`).
