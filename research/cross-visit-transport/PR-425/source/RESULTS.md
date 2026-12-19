# BPD-ROT-JEPA-01: Does a Causal Edit Survive a Change of Visit?

**Verdict: NEGATIVE — DROP THE SPECTRAL STORY.** On frozen FDN-07 unary `PureSudokuTRM` models (`14,082` parameters, CPU FP32, `H` bitwise untouched), a compact damped-rotation predictor (`rot`, $e^{-\gamma k} R(2\pi f k)$) achieved **32× lower latent MSE** than raw same-coordinate copy (`0.0384` vs. `1.2327`, cosine `+0.922`) at the primary visit pair (`3 -> 4`, gap `k = 1`), yet failed to deliver simultaneous causal behavior across the six reversible continuations (**`11 / 1,536 = 0.72%`**) and trailed the matched-budget real linear operator (`real`, **`12 / 1,536 = 0.78%`**) by **`-0.065 pp`** (95% root-bootstrap CI `[-0.98, +0.78] pp`, exact sign test `1+ / 1- / 10=`, two-sided `p = 1.0`). Pinned EvalMath `--report --strict` returned **exit `2`**, verdict **`NO_POSITIVE_PILOT_SIGNAL`**, statistical gate **`BLOCKED`**.

Even when starting from a high-potency FDN-07 L-only BPD edit (`bpd_l90`) whose rolled-forward full state flips `54.2%–69.0%` of prefixes, predicting the future latent difference $\delta^{(r+k)}$ to **`+0.986` cosine (`MSE = 0.0141`)** actively **degraded** causal behavior from **`51.69%` (`raw`) down to `6.45%` (`rot`) / `6.64%` (`real`) / `6.71%` (`oracle_delta_L`)**. The failure is structural, not an optimization shortfall: by target visit $r+k$, the rolled-forward edit has migrated into **joint $(H, L)$ state** ($\|\Delta H\|_2 = 2.94$, $\|\Delta L\|_2 = 3.79$ at `k=1`; $\|\Delta H\|_2 = 2.55 > \|\Delta L\|_2 = 2.46$ at `k=3`), while the pre-projector states (`H_null`, `L_state`) retain `88%–99%` linear separability that `lm_head` projection drops by `13.5–19.8 pp`.

---

## 1. Provenance, Registration, and Verification Summary

| Check | Scope / Details | Status / Exit |
|---|---|---|
| Starting commit | `MoralityLabAI/BPD@1c6ee94a5a8f8faade7f488fb8cbe68046910681` | Pinned |
| Protocol-first freeze | Commit `0c4a5d4bbe1a2d465ba0a5bbafa293b5dbfd6577` (`PROTOCOL.md`, `REGISTRATION.json`, vendored EvalMath) | Frozen prior to code/data |
| Source-freeze & smoke lock | Commit `ad3e75e80d3996deb2235c2e3d5df617178c2491` (8/8 unit tests + excluded smoke `1261399`) | Frozen prior to train/tune/dev |
| Unit tests (`test_rot_jepa01.py`) | 8/8 tests (`10.72s`, zero warnings; algebra, complex=2×2, step-0 match, $O(32)$ equivariance, feasibility-as-failure, synthetic rotation + wrong clock, stop-grad, EvalMath blob) | **PASS (exit `0`)** |
| Excluded engineering smoke | Seed `1261399` (`budgets 8/20/4`, `38.61s`, `112,640` endpoints audited, bit-exact speedup check `CE8F584F...`) | **AUDIT_PASS (exit `0`)** — excluded from stats |
| Full 24-root CPU development run | 8 train (`1261301..1261308`), 4 tune (`1261311..1261314`), 12 fresh dev (`1261321..1261332`); `1,304.72s` (`21.75 min`), Python `3.12.10`, PyTorch `2.15.0+cpu`, NumPy `2.5.4`, 1 CPU thread, deterministic | **PASS (exit `0`)** |
| Independent NumPy score audit | `audit.py` on `results/main`: `1,351,680` endpoints, `0` infeasible proposals, `max_l_only_cert_err = 1.4305e-6 <= 1e-4`, `max_l_only_h_diff = 0.0`, `pilot.json` reconciled, EvalMath blob `bc45006d...` verified | **AUDIT_PASS (exit `0`)** |
| Bit-exact same-host replay | `replay_verify.py` (`811.33s` / `13.52 min`): `24/24` weight SHA-256 exact match, `12/12` dev `raw-*.npz` SHA-256 exact match, tuning/`k=1`/`k=3` exact match | **EXACT_SAME_HOST_REPLAY_PASS (exit `0`)** |
| Pinned EvalMath `--report --strict` | `vendor/evalmath_preflight.py` (Git blob `bc45006d675378ab963aae42dd3270939e25e150`, SHA-256 `9b6ce098...`) | **BLOCKED — `NO_POSITIVE_PILOT_SIGNAL` (exit `2`)** |
| Hosted CI / GPU / QPU / Sealed | No GPU, QPU, paid APIs, merges, or sealed confirmation cohorts used (`heldout_sealed = false`, `confirmation_authorized = false`); hosted CI not yet executed | Skipped / Not applicable |

Total cumulative CPU time across unit tests, smoke, main study, and full 24-root replay: **`2,165.38s` (`36.09 min`)**, within the 45-minute CPU cap.

---

## 2. Parameter Matching and Tuning (Strictly on `TUNE_SEEDS = 1261311..1261314`)

All hyperparameter selection used only `TUNE_SEEDS` (`1261311..1261314`) before touching any `DEV_SEEDS` (`1261321..1261332`):

| Lane | Selected Rank / Blocks | `rot` Params | `real` Params | Param Mismatch (`real - rot`) | Selected `rot` (`lr`, `wd`) | Selected `real` (`lr`, `wd`) | Fit Budget |
|---|---:|---:|---:|---:|---|---|---|
| **Primary (`within_root`)** | `r = 8` (`b = 4`) | `1,032` | `1,088` | `+56` (`+5.4%` in favor of `real`) | `(0.03, 1e-4)` | `(0.03, 1e-2)` | `240` AdamW steps, 42 len `0..2` prefixes, `k in {1,2}` |
| Companion (`cross_raw`) | `r = 4` (`b = 2`) | `516` | `528` | `+12` (`+2.3%` in favor of `real`) | `(0.01, 1e-2)` | `(0.01, 1e-4)` | `240` AdamW steps, 8 `TRAIN_SEEDS` × 128 prefixes |
| Companion (`cross_equiv`) | $2\times 2 \otimes I_{32}$ | `2` | `4` | `+2` | `(0.03, 1e-4)` | `(0.01, 1e-2)` | `240` AdamW steps, 8 `TRAIN_SEEDS` × 128 prefixes |

Both `rot` and `real` started from bitwise identical `(U_0, V_0)` and identical step-0 operator `0.8 I_r`; `wrong_clock` used the exact `rot` architecture, parameter count, initialization, and optimizer budget fitted independently from scratch with swapped gap labels (`k = 1 <-> k = 2`).

---

## 3. Primary Visit Pair (`visit 3 -> 4`, `k = 1`, `X` Clock, `nearest_opp_l90`)

Independent statistical unit: `n = 12` fresh development model roots (`1261321..1261332`), `128` length-3 prefixes and `20` continuation words per root (`1,536` prefixes; `3,072` I/X endpoints; `21,504` reset endpoints; `1,351,680` audited endpoints across `k in {1, 3}`). Repeated prefixes and continuations are not additional independent roots.

### 3.1 Paired Contrasts and Registered Advancement Vetoes (`k = 1`)

| Contrast / Veto | Observed Value | 95% Root-Bootstrap CI | Root Sign (`+ / - / =`, 2-sided `p`) | Gate / Veto |
|---|---:|---:|---:|---|
| **Primary: `rot - real` (`rev_all`)** | **`-0.065 pp`** (`-0.000651`) | `[-0.98, +0.78] pp` | `1 / 1 / 10` (`p = 1.000`; prefix `4` gain / `5` loss) | **FAIL** (`< +10 pp`) |
| `rot - raw` (`rev_all`) | `+0.716 pp` | `[0.00, +1.82] pp` | `2 / 0 / 10` (`p = 0.500`) | Descriptive pass (`11 > 0`) |
| `rot - wrong_clock` (`rev_all`) | `+0.586 pp` | `[-0.13, +1.63] pp` | `2 / 1 / 9` (`p = 1.000`) | Descriptive pass (`11 > 2`) |
| `rot` vs. `shuffled` & `sham0..3` | `11` vs. `0` / max `2` | — | — | Descriptive pass |
| Reset drop vs. `clean` / gross corruption | `0.000 pp` / `0.000%` (`0 / 21,504`) | — | — | Pass (`<= 5 pp` / `<= 5%`) |
| Physical certificates (`L`-only arms) | Max err `1.43e-6`, `h_diff = 0.0`, `0` infeasible | — | — | Pass (`<= 1e-4`) |
| Companion `cross_raw`: `rot - real` | `+0.065 pp` | `[0.00, +0.20] pp` | `1 / 0 / 11` (`p = 1.000`) | Non-primary; null |
| Companion `cross_equiv`: `rot - real` | `-0.065 pp` | `[-0.20, 0.00] pp` | `0 / 1 / 11` (`p = 1.000`) | Non-primary; null |

### 3.2 Complete Arm Table at Primary Visit Pair (`k = 1`, `visit 3 -> 4`)

All L-only arms held `H` bitwise identical (`h_diff = 0.0`) and realized exact per-token chord `8.000` ($\sqrt{2}\sqrt{32}$). Unmatched swap diagnostics are labeled separately and are NOT primary comparators.

| Arm | All-6 Rev `/1536` | Rate (`95% CI`) | I/X `/3072` | Both I/X `/1536` | Reset `/21504` (Corrupted) | Full 20-Word `/1536` | Clean-Bit Rev Preserved `/1536` | Latent MSE | Latent Cos | Mean L Chord |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 0 | 0.00% | 15 | 1 | 21504 (0) | 0 | **1480** (96.4%) | — | — | 0.000 |
| `raw` | 0 | 0.00% | 170 | 0 | 21504 (0) | 0 | 1204 | 1.2327 | +0.074 | 8.000 |
| **`rot`** | **11** | **0.72%** `[0.00, 1.82]` | 489 | 55 | 21504 (0) | 11 | 761 | **0.0384** | **+0.922** | 8.000 |
| **`real`** | **12** | **0.78%** `[0.00, 2.08]` | 489 | 57 | 21504 (0) | 12 | 781 | **0.0338** | **+0.928** | 8.000 |
| `wrong_clock` | 2 | 0.13% | 96 | 3 | 21502 (2) | 2 | 1237 | 0.6028 | -0.217 | 8.000 |
| `shuffled` | 0 | 0.00% | 191 | 1 | 21504 (0) | 0 | 1109 | 0.5223 | -0.017 | 8.000 |
| `sham0..3` (range) | 1–2 | 0.07%–0.13% | 141–164 | 2–9 | 21501–21503 (1–3) | 1–2 | 1176–1199 | 1.251–1.264 | -0.002..+0.006 | 8.000 |
| `samebit_clean_ctrl` | 5 | 0.33% | 260 | 17 | 21489 (15) | 5 | **1064** (`-27.1 pp` vs. clean) | 1.5497 | -0.000 | 8.000 |
| `oracle_delta_L` (diag) | 13 | 0.85% | 404 | 34 | 21504 (0) | 13 | 821 | **0.0000** | **+1.000** | 8.000 |
| `cross_raw_rot` (comp) | 1 | 0.07% | 122 | 9 | 21504 (0) | 1 | 1209 | 0.5852 | -0.011 | 8.000 |
| `cross_raw_real` (comp) | 0 | 0.00% | 78 | 1 | 21504 (0) | 0 | 1290 | 0.4696 | -0.004 | 8.000 |
| `cross_raw_wrong_clock` | 0 | 0.00% | 133 | 19 | 21504 (0) | 0 | 1318 | 0.5168 | +0.001 | 8.000 |
| `cross_equiv_rot` (comp) | 0 | 0.00% | 148 | 0 | 21502 (2) | 0 | 1203 | 0.2756 | +0.083 | 8.000 |
| `cross_equiv_real` (comp) | 1 | 0.07% | 114 | 1 | 21495 (9) | 1 | 1234 | 0.2583 | +0.145 | 8.000 |
| `cross_equiv_wrong_clock` | 0 | 0.00% | 161 | 0 | 21503 (1) | 0 | 1200 | 0.2820 | +0.078 | 8.000 |
| *Unmatched:* `l_only_swap` | 1 | 0.07% | 68 | 3 | 21504 (0) | 1 | 1419 | — | — | 3.457 |
| *Unmatched:* `h_only_swap` | 7 | 0.46% | 245 | 36 | 21504 (0) | 7 | 1193 | — | — | 0.000 |
| *Unmatched:* `full_upstream_swap` | **164** | **10.68%** | 745 | 277 | 21504 (0) | 164 | 862 | — | — | 3.457 |
| *Unmatched:* `clean_opp_donor_HL` | **1348** | **87.76%** | 2930 | 1411 | 21504 (0) | 1348 | 0 | — | — | 4.550 |

**Clean-case corruption finding:** While reset words stayed `99.93%–100.00%` intact across all arms, applying `rot`'s transported direction from a *same-bit* no-flip donor (`samebit_clean_ctrl`) at the equal 90-degree L-chord degraded clean reversible correctness from `1,480/1,536 (96.35%)` to `1,064/1,536 (69.27%)` (`-27.1 pp`), with `15` reset corruptions and `5` false counterfactual flips (`29` false flips and `-33.6 pp` clean degradation at `k = 3`).

---

## 4. Secondary Unseen Longer Gap (`visit 3 -> 6`, `k = 3`, Excluded from Fitting & Tuning)

At unseen horizon `k = 3`, **neither `rot` nor `real` extrapolated cleanly**, and the independently fitted **`wrong_clock`** control **beat both** on both latent reconstruction and behavioral `rev_all`:

| Arm (`k = 3`) | All-6 Rev `/1536` | Rate | I/X `/3072` | Reset `/21504` (Corrupted) | Full `/1536` | Latent MSE | Latent Cos |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 8 | 0.52% | 75 | 21504 (0) | 8 | — | — |
| `raw` | 0 | 0.00% | 201 | 21498 (6) | 0 | 1.2606 | -0.055 |
| **`rot`** | **6** | **0.39%** | 275 | 21481 (23) | 6 | 0.3740 | -0.159 |
| **`real`** | **7** | **0.46%** | 334 | 21483 (21) | 7 | 0.6362 | -0.135 |
| **`wrong_clock`** | **34** | **2.21%** | 543 | 21502 (2) | 34 | **0.2143** | **+0.249** |
| `shuffled` | 3 | 0.20% | 184 | 21504 (0) | 3 | 0.3039 | -0.018 |
| `sham0..3` (range) | 10–13 | 0.65%–0.85% | 249–265 | 21504 (0) | 10–13 | 1.161–1.175 | -0.006..+0.003 |
| `samebit_clean_ctrl` | 29 | 1.89% | 461 | 21499 (5) | 29 | 0.5835 | +0.074 |
| `oracle_delta_L` (diag) | 44 | 2.86% | 768 | 21500 (4) | 44 | 0.0000 | +1.000 |
| `cross_raw_rot` / `real` / `wc` | 10 / 7 / 12 | 0.65% / 0.46% / 0.78% | 262 / 263 / 268 | 21504 (0) | 10 / 7 / 12 | 0.327 / 0.568 / 0.314 | -0.001 / -0.002 / -0.002 |
| `cross_equiv_rot` / `real` / `wc` | 0 / 17 / 0 | 0.00% / 1.11% / 0.00% | 132 / 151 / 185 | 21496–21500 | 0 / 17 / 0 | 0.165 / 0.165 / 0.165 | -0.031 / +0.025 / -0.047 |
| *Unmatched:* `l_only_swap` | 5 | 0.33% | 135 | 21504 (0) | 5 | — | — |
| *Unmatched:* `h_only_swap` | **98** | **6.38%** | 551 | 21504 (0) | 98 | — | — |
| *Unmatched:* `full_upstream_swap` | **303** | **19.73%** | 812 | 21504 (0) | 303 | — | — |
| *Unmatched:* `clean_opp_donor_HL` | **1184** | **77.08%** | 2751 | 21504 (0) | 1184 | — | — |

Paired `rot - real` at unseen `k = 3`: **`-0.065 pp`** (CI95 `[-0.39, +0.20] pp`, `1+ / 1- / 10=`, two-sided `p = 1.0`). Notice `rot` achieved lower latent MSE than `real` at `k = 3` (`0.3740` vs. `0.6362`), yet both had negative cosine to $\delta^{(6)}$ and failed the `wrong_clock` and `sham0..3` vetoes.

---

## 5. Full 20-Word Continuation Signature (Counts Out of `1,536` Prefixes)

| Word | `k=1` Clean | `k=1` Raw | `k=1` Rot | `k=1` Real | `k=1` WC | `k=1` SwapHL | `k=1` OppHL | `k=3` Rot | `k=3` Real | `k=3` WC | `k=3` SwapHL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `I` (rev) | 1 | 88 | 227 | 237 | 15 | 313 | 1519 | 114 | 125 | 314 | 400 |
| `X` (rev) | 14 | 82 | 262 | 252 | 81 | 432 | 1411 | 161 | 209 | 229 | 412 |
| `II` (rev) | 4 | 191 | 403 | 416 | 148 | 393 | 1456 | 239 | 160 | 424 | 459 |
| `IX` (rev) | 35 | 191 | 421 | 433 | 90 | 357 | 1392 | 159 | 143 | 400 | 422 |
| `XI` (rev) | 9 | 68 | 246 | 235 | 51 | 402 | 1411 | 141 | 186 | 151 | 445 |
| `XX` (rev) | 16 | 115 | 232 | 233 | 157 | 394 | 1409 | 324 | 327 | 214 | 408 |
| `ZX` (rst) | 1536 | 1536 | 1536 | 1536 | 1534 | 1536 | 1536 | 1513 | 1515 | 1534 | 1536 |
| Other 13 reset words (each) | 1536 | 1536 | 1536 | 1536 | 1536 | 1536 | 1536 | 1536 | 1536 | 1536 | 1536 |

All 13 remaining reset words (`Z, O, IZ, IO, XZ, XO, ZI, ZZ, ZO, OI, OX, OZ, OO`) scored `1,536 / 1,536` on every arm in this table at both `k = 1` and `k = 3`.

---

## 6. Per-Root Breakdown Across All 12 Independent Development Roots

| Dev Seed | `k=1` CleanGold | `k=1` Raw | `k=1` Rot | `k=1` Real | `k=1` WC | `k=1` OraL | `k=1` SwapHL | `k=1` OppHL | `k=1` `rot-real` | `k=1` Rot/Real MSE | `k=3` Rot/Real/WC | `k=3` SwapHL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1261321 | 128 | 0 | 0 | 0 | 0 | 0 | 0 | 128 | +0.0000 | 0.020 / 0.021 | 0 / 0 / 0 | 0 |
| 1261322 | 113 | 0 | 0 | 0 | 0 | 0 | 1 | 4 | +0.0000 | 0.036 / 0.033 | 0 / 0 / 0 | 0 |
| 1261323 | 128 | 0 | 0 | 0 | 0 | 0 | 23 | 128 | +0.0000 | 0.003 / 0.003 | 0 / 0 / 0 | 58 |
| 1261324 | 128 | 0 | 0 | 0 | 1 | 0 | 5 | 128 | +0.0000 | 0.059 / 0.051 | 2 / 1 / 0 | 18 |
| 1261325 | 128 | 0 | 0 | 0 | 0 | 0 | 24 | 128 | +0.0000 | 0.036 / 0.038 | 0 / 0 / 0 | 30 |
| 1261326 | 87 | 0 | 6 | 11 | 1 | 4 | 2 | 64 | -0.0391 | 0.029 / 0.033 | 4 / 6 / 6 | 4 |
| 1261327 | 128 | 0 | 0 | 0 | 0 | 0 | 0 | 128 | +0.0000 | 0.013 / 0.012 | 0 / 0 / 0 | 0 |
| 1261328 | 128 | 0 | 0 | 0 | 0 | 0 | 48 | 128 | +0.0000 | 0.093 / 0.058 | 0 / 0 / 0 | 34 |
| 1261329 | 128 | 0 | 0 | 0 | 0 | 0 | 29 | 128 | +0.0000 | 0.032 / 0.037 | 0 / 0 / 12 | 35 |
| 1261330 | 128 | 0 | 5 | 1 | 0 | 9 | 13 | 128 | +0.0312 | 0.032 / 0.031 | 0 / 0 / 16 | 86 |
| 1261331 | 128 | 0 | 0 | 0 | 0 | 0 | 19 | 128 | +0.0000 | 0.054 / 0.056 | 0 / 0 / 0 | 38 |
| 1261332 | 128 | 0 | 0 | 0 | 0 | 0 | 0 | 128 | +0.0000 | 0.053 / 0.034 | 0 / 0 / 0 | 0 |

---

## 7. Mechanistic Diagnostics: Missing State, Latent-vs-Forcing Divergence, and Pre-Projector Separability

### 7.1 Secondary Diagnostic Lanes (Reusing Primary Frozen Hyperparameters)

| Diagnostic Lane | Gap | `raw` `rev_all` | `rot` `rev_all` (MSE / cos) | `real` `rev_all` (MSE / cos) | `wc` `rev_all` | `oracle_delta_L` | `h_only_swap` | `full_upstream_swap` | `clean_opp_donor_HL` | `rot - real` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `idle_I / nearest_opp_l90` | `k=1` | 0.85% | 0.20% (`0.026` / `+0.945`) | 0.20% (`0.022` / `+0.954`) | 0.33% | 0.33% | 0.59% | 15.62% | 93.03% | `0.00 pp` |
| `idle_I / nearest_opp_l90` | `k=3` | 1.24% | 0.52% (`0.117` / `+0.555`) | 0.72% (`0.079` / `+0.648`) | 0.26% | 0.52% | — | 29.95% | 83.33% | `-0.20 pp` |
| `clock_X / bpd_l90` | `k=1` | 0.00% | 0.85% (`0.019` / `+0.978`) | 0.78% (`0.021` / `+0.977`) | 0.00% | 0.52% | 8.59% | **54.23%** | 87.76% | `+0.07 pp` |
| `clock_X / bpd_l90` | `k=3` | 0.00% | 0.00% (`1.294` / `-0.451`) | 0.00% (`1.362` / `-0.601`) | **9.24%** | 3.26% | — | **59.24%** | 77.08% | `0.00 pp` |
| `idle_I / bpd_l90` | `k=1` | **51.69%** | 6.45% (`0.014` / `+0.986`) | 6.64% (`0.015` / `+0.986`) | 1.04% | 6.71% | 5.53% | **57.36%** | 93.03% | `-0.20 pp` |
| `idle_I / bpd_l90` | `k=3` | **53.71%** | 0.39% (`0.197` / `+0.814`) | 0.33% (`0.175` / `+0.882`) | 4.49% | 0.91% | — | **69.01%** | 83.33% | `+0.07 pp` |

**Three mechanistic conclusions established directly by the diagnostics:**
1. **Latent reconstruction $\neq$ causal forcing:** On `idle_I / bpd_l90`, the visit-$r$ edit is causally potent (`full_upstream_swap = 57.4%–69.0%`, `raw = 51.7%–53.7%`). Both `rot` and `real` predict $\delta^{(r+1)}$ with **`+0.986` cosine (`MSE = 0.014`)** — **75× lower MSE than `raw` (`1.060`)** — yet collapse `rev_all` from **`51.69%` to `6.45%` / `6.64%`**, matching `oracle_delta_L` (`6.71%`). The future L-state difference $\delta^{(r+k)}$ is the post-relaxation equilibrium L-shift accompanying an already-flipped $H$, NOT the L-only forcing direction needed to override an untouched clean $H^{(r+k)}$.
2. **Missing upstream state lives in joint $(H, L)$:** On `clock_X / bpd_l90`, `full_upstream_swap` succeeds on `54.2%–59.2%` while `oracle_delta_L` (`H` untouched) gets `0.52%–3.26%`. On the primary `nearest_opp_l90` lane, `l_only_swap = 0.07%–0.33%`, `h_only_swap = 0.46%–6.38%`, `full_upstream_swap = 10.68%–19.73%`, and `clean_opp_donor_HL = 87.76%–77.08%`.
3. **Cross-root raw basis non-identifiability:** Independent `PureSudokuTRM` initializations obey exact $S_{32} \ltimes \{\pm 1\}^{32}$ channel gauge symmetry; accordingly `cross_raw_rot` and `cross_raw_real` dropped from `+0.37` cosine on `TRAIN_SEEDS` to `-0.011 / -0.004` on `DEV_SEEDS` (`0–1 / 1,536` `rev_all`).

### 7.2 Pre-Projector BPD State Diagnostic (Observational Only — No SADL Bridge Added)

Mean leave-one-out linear probe accuracy (and class-separation SNR) across all 12 fresh dev roots on the primary `X / nearest_opp_l90` trajectories:

| Representation | `k=1` CF-Bit LOO (SNR) | `k=3` CF-Bit LOO (SNR) | `k=1` Donor-vs-Sham LOO | `k=3` Donor-vs-Sham LOO |
|---|---:|---:|---:|---:|
| Pre-projector `L_state` | 99.93% (2.81) | 98.18% (2.53) | **95.54%** | 88.18% |
| Pre-projector `L_pre_norm` | 99.93% (2.78) | 98.18% (2.61) | — | — |
| Pre-projector `H_null` ($\ker(\text{lm\_head})$) | **100.00%** (3.12) | **99.09%** (2.30) | 91.70% | **90.01%** |
| Pre-projector `H_state` | 100.00% (3.38) | 97.72% (2.98) | 93.10% | 87.37% |
| Pre-projector `H_pre_norm` | 100.00% (3.46) | 97.59% (3.25) | — | — |
| Pre-projector `H_vis` | 100.00% (3.53) | 96.55% (3.15) | 89.88% | 83.59% |
| Post-projector `lm_head_logits` | 99.74% (3.93) | **90.10%** (`-9.0 pp` vs. `H_null`) | **82.06%** (`-13.5 pp` vs. `L`) | **70.21%** (`-19.8 pp` vs. `H_null`) |

Pre-projector state (`H_null`, `L_state`, pre-norm residuals) clearly preserves both the counterfactual bit (`98.2%–100.0%`) and donor-vs-sham distinction (`88.2%–95.5%`), whereas `lm_head` projection loses `13.5–19.8 pp` of donor-vs-sham separability and `9.0 pp` of counterfactual-bit separability at `k = 3`.

---

## 8. Pinned EvalMath `--report --strict` Outcome and Next Compute Decision

- **Pinned script:** `vendor/evalmath_preflight.py` (exact Git blob `bc45006d675378ab963aae42dd3270939e25e150`, SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`).
- **Exit status:** **`2`** (`results/preflight.exit`).
- **Report verdict (`results/preflight-report.json`):** `verdict = "NO_POSITIVE_PILOT_SIGNAL"`, `pilot_observation = "NO_POSITIVE_PILOT_SIGNAL"`, `statistical_gate = "BLOCKED"`, `confirmation_authorized = false`, `mean_pilot_effect = -0.000651`, `pilot_world_sigma = 0.015068`, `observed_worst_sham = 0.0078125`, `mechanistic_variation_floor = 0.10`, `reasons = ["heldout_unsealed", "sham_quantile_uncalibrated", "pilot_effect_not_above_mechanistic_variation_floor"]`.

**Next compute decision:**
1. **Stop scaling damped-rotation / spectral JEPA latent-delta predictors for L-only cross-visit transport.** Drop the spectral story on this instrument: latent MSE wins do not translate into causal behavior, `rot` ties/loses to `real`, and `wrong_clock` beats both at unseen `k = 3`. Do **not** allocate confirmation roots or sham-calibration compute to this contrast.
2. **If pursuing a separate follow-up:** Address the two audited mechanisms directly rather than changing predictor spectral parameterizations:
   - Test **joint $(H_{\text{null}}, L)$ upstream-state forcing transport** (directly targeting behavioral/forcing vectors rather than post-relaxation equilibrium L-deltas, since `full_upstream_swap` reached `54%–69%` while `oracle_delta_L` failed at `0.5%–6.7%`).
   - Guided by the `13.5–19.8 pp` pre-to-post projector loss logged above, test a **supply-side bridge on the pre-projector BPD state** (`H_null`/`L_state`) strictly against an **equal-strength generic variance penalty** on separate newly registered roots before changing optimizers.

---

## 9. Artifacts and Replay Bundle

- Protocol & registration: [PROTOCOL.md](PROTOCOL.md) · [REGISTRATION.json](REGISTRATION.json)
- Source & tests: [unary_env.py](unary_env.py) · [predictors.py](predictors.py) · [experiment.py](experiment.py) · [audit.py](audit.py) · [replay_verify.py](replay_verify.py) · [test_rot_jepa01.py](test_rot_jepa01.py)
- Vendored pinned EvalMath: [vendor/evalmath_preflight.py](vendor/evalmath_preflight.py)
- Receipts & audits: [results/main/summary.json](results/main/summary.json) · [results/main/receipt.json](results/main/receipt.json) · [results/main/pilot.json](results/main/pilot.json) · [results/audit-main.json](results/audit-main.json) · [results/replay-verify.json](results/replay-verify.json) · [results/preflight-report.json](results/preflight-report.json) · [results/smoke-receipt.json](results/smoke-receipt.json)
- Raw audited logits (`12` dev roots, `49.71 MB` total): `results/main/raw/raw-1261321.npz` .. `raw-1261332.npz`
- Immutable SHA-256 manifest: [SHA256SUMS.json](SHA256SUMS.json)
