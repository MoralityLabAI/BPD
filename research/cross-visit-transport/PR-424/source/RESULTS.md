# LVMI02 Results: Cross-Visit Causal State Transport in Three-Visit Integer Transformers

Date: 2026-12-17. Branch: `research/lvmi02-cross-visit-transport` (branched from pinned LVMI01 commit `dcda7afed8d96ee41977178cf5db4872e42cbd27`).

## Executive Verdict & Claim-Level Summary

| Evidence Lane | Scope | Measured Outcome / Verdict |
|---|---|---|
| **Pinned LVMI01 Baseline Reproduction** | Commit `dcda7afe`, 593 manifest files, 36 archived Lean 4.19.0 certificates | **PASS:** 593/593 SHA-256 exact match, 36/36 certificates rebuilt from source (`all_passed = true`), 29/29 tests (23/23 WSL Lean + 6/6 Windows CPU PyTorch). Original LVMI01 files left untouched. |
| **Main 3-Visit Tied Contrast** (`n = 12` dev roots, 524 params) | `transported_shift_int` vs `raw_shift` on simultaneous correctness across `{ID, INC, DEC, ADD2}` | **NARROW WRITE OMITTED RELEVANT STATE (population-frozen transport negative):** `raw = 60.42%`, `transported = 58.68%` (`-1.74pp`, 95% root-bootstrap `[-30.90, +31.60]pp`, Holm `p = 0.9807`); `upstream_bundle_v2 = 100.00%` (`0.00%` same-state corruption). EvalMath `--report --strict`: **`NO_POSITIVE_PILOT_SIGNAL`** (`BLOCKED`, exit `2`). |
| **Main 3-Visit Untied Comparator** (`n = 12` dev roots, 1,500 params, separately tuned) | `transported_shift_int` vs `raw_shift` on simultaneous correctness across `{ID, INC, DEC, ADD2}` | **UNRESOLVED LOCALIZATION RESULT:** `raw = 8.68%`, `transported = 24.83%` (`+16.15pp`, CI95 `[+5.73, +26.22]pp`, Holm `p = 0.0579` fails G1; `max_sham = 15.62%` fails G2; `rst_sim = 58.33%` fails G3; `v1_pos = 60.42%` fails G5), `upstream_bundle_v2 = 74.48%` (`7.64%` same-state corruption across ITT roots). EvalMath `--report --strict`: **`CALIBRATE_SHAMS`** (`BLOCKED`, exit `2`). |
| **Separate 2-Visit Extrapolation Diagnostic** (`n = 12` `tied_2visit` roots) | 2 inference visits (in-distribution) vs 3 inference visits (extrapolation) | **INVARIANT MANIFOLD EXIT:** `98.61%` clean / `90.28%` V1 positive control at 2 visits collapses to `33.94%` clean (`2.60%` clean rev sim) at 3 visits, while `upstream_bundle_v1 = 97.92%` proves the tied block still executes Visit-1-manifold states cleanly. |
| **Exact Finite Lean 4.19.0 Replay** | 34 exported integer models + integer transport operator `M_int` on canonical 4-state fixture | **34/34 KERNEL-CHECKED:** 6 universal structural theorems + 10,456 exact 4-class logit vectors (41,824 integer logits), zero `sorry`, zero `ofReduceBool`, standard axioms `{propext, Classical.choice, Quot.sound}` only. Scope strictly separate from learned model generalization. |

No GPU, paid APIs, or confirmation data were used (`heldout_sealed = false`, `confirmation_authorized = false`).

---

## Registration, Calibration Amendment, and Provenance

1. **Initial registration:** Frozen prior to any training or evaluation at commit `69f2c5f8dd9641c0211f1bd69be63860ae3206ce` (`REGISTRATION.json` SHA-256 `84ba92d4e0999fd76f9f8ec9a737dcf7a3bca97a80368df2df7427f391f8e0e5`).
2. **Pre-development calibration amendment (`v1.1`):** Committed prior to running any transport-fit (`10..17`) or development (`101..112`) root at `bf7cdc3bdc23c391c24aea132648b208e6c17f7f` (`REGISTRATION.json` SHA-256 `56d633fd955f18240aafffa899e6d7508ce908fb1a64ea7b62c77596fdb8b3b5`; see [AMENDMENT_PRE_DEV_CALIBRATION.md](AMENDMENT_PRE_DEV_CALIBRATION.md)). Updated optimizer to `2,400` cosine-annealed AdamW steps (`clean_batch_size = 128`, `v1_iit_batch_size = 96`, `grad_clip = 2.0`, `aux_weight = 1.0`, `iit_weight = 2.0`, `85%/15%` reversible/reset sampling across all 12 ops) with separate calibration LR grids (`tied`: `{0.015, 0.020}`; `untied`: `{0.006, 0.008, 0.010}`; `tied_2visit`: `{0.015, 0.025}`).
3. **Calibration selection (`seeds = [0, 1]`):**
   - `tied` (3-visit, 524 params): selected `lr = 0.015` (`clean = 1.000`, `v1_pos = 1.000`).
   - `untied` (3-visit, 1,500 params): selected `lr = 0.008` (`clean = 0.974`, `v1_pos = 0.875`).
   - `tied_2visit` (2-visit diagnostic, 524 params): selected `lr = 0.025` (`clean = 1.000`, `v1_pos = 1.000`).
4. **Frozen transport map selection (`transport_fit_seeds = [10..17]`, strictly on `TRANSPORT_FIT_OPS = {REF0, REF1, REF2, REF3, RST1, RST3}`):**
   - `tied`: `lam = 1.0`, `refine = 150`, `rank = 2`, training-root `rev_sim = 0.875`, `rst_sim = 0.984`, SHA `aed10168c7d6...`.
   - `untied`: `lam = 0.1`, `refine = 150`, `rank = 2`, training-root `rev_sim = 0.479`, `rst_sim = 0.943`, SHA `e2e88423bca6...`.
   - `tied_2visit`: `lam = 1.0`, `refine = 150`, `rank = 2`, training-root `rev_sim = 0.083`, `rst_sim = 0.250`, SHA `7d04294f634a...`.
5. **Disjointness & execution parity:** Calibration `[0, 1]`, transport-fit `[10..17]`, and development `[101..112]` seed sets are pairwise disjoint. `TRANSPORT_FIT_OPS` and `DEV_OPS = {ID, INC, DEC, ADD2, RST0, RST2}` are disjoint. Float64-STE vs arbitrary-precision integer forward parity passed with **0 mismatches** on every saved model checkpoint (100% exact).

---

## Main Three-Visit Contrast (`development_seeds = [101..112]`, ITT)

Independent statistical unit = 1 independently trained 3-visit model root (`n = 12` roots per architecture, 48 opposite-state pairs + 16 same-state pairs per root; 48 pairs do not increase independent root count). All failed clean fits and failed positive-control roots are retained in ITT scoring.

### 1. Primary Behavioral Signature & Controls (Root Means & 95% Bootstrap CIs)

| Arm / Control | Tied 3-Visit (`n = 12`, 524p) | Untied 3-Visit (`n = 12`, 1,500p) |
|---|---:|---:|
| Clean baseline overall accuracy (6 dev ops) | **99.83%** `[99.57, 100.00]` | **91.32%** `[86.72, 95.83]` |
| Clean eligible recipients (all 6 dev ops exact) | **98.96%** (0 failed roots) | **74.48%** (5 roots `< 90%` retained) |
| Visit-1 same-visit positive control (2-step rev sim) | **98.61%** `[96.53, 100.00]` | **60.42%** `[39.58, 79.86]` (7 roots `< 80%`) |
| **Raw shift (V1→V2, rev sim ITT)** | **60.42%** `[39.58, 78.47]` | **8.68%** `[1.56, 16.49]` |
| **Transported shift int (V1→V2, rev sim ITT)** | **58.68%** `[44.10, 73.26]` | **24.83%** `[16.67, 32.99]` |
| Transported shift float (audit reference) | 60.42% `[46.01, 74.65]` | 23.26% `[15.45, 31.25]` |
| Transported query-only 8D (secondary diagnostic) | 0.69% `[0.00, 1.91]` | 1.22% `[0.17, 2.78]` |
| Max of 4 exact-dose shuffled-map shams | **7.29%** `[4.17, 10.76]` | **15.62%** `[10.94, 20.66]` |
| Mean of 4 exact-dose shuffled-map shams | 2.78% `[1.43, 4.30]` | 5.99% `[4.21, 7.73]` |
| Exact-dose matched random write (raw-matched) | 3.99% `[2.26, 5.90]` | 5.73% `[4.34, 6.94]` |
| Exact-dose matched random write (transport-matched) | 3.65% `[2.60, 4.86]` | 4.17% `[3.12, 5.21]` |
| **Upstream bundle V2-donor (separate dose!)** | **100.00%** `[100.00, 100.00]` | **74.48%** `[62.50, 86.98]` |
| Upstream bundle V2 same-state donor (rev sim) | 100.00% `[100.00, 100.00]` | 76.04% `[63.54, 88.54]` |
| Upstream bundle V1-donor cross-visit (separate dose!) | **89.58%** `[75.00, 100.00]` | **4.17%** `[0.00, 10.42]` |
| *Eligible-only conditional:* Raw / Trans / Bundle-V2 | 60.98% / 58.98% / 100.00% | 7.99% / 21.16% / 68.40% |

### 2. Paired Contrasts, Recovery/Corruption Accounting, & Registered Failure Gates

| Contrast / Metric | Tied 3-Visit (`n = 12`) | Untied 3-Visit (`n = 12`) |
|---|---:|---:|
| **Primary: Transported − Raw** | **−1.74pp** `[-30.90, +31.60]` (`3+ / 9-`, Holm `p = 0.9807`) | **+16.15pp** `[+5.73, +26.22]` (`10+ / 2-`, raw `p = 0.0193`, Holm `p = 0.0579`) |
| Transported − Max Shuffled Sham | **+51.39pp** `[+37.33, +65.28]` (`12+ / 0-`, Holm `p = 0.00098`) | **+9.20pp** `[-0.69, +18.58]` (`8+ / 3- / 1=`, Holm `p = 0.2266`) |
| Upstream Bundle V2 − Transported | **+41.32pp** `[+26.74, +55.90]` (`12+ / 0-`) | **+49.65pp** `[+40.45, +58.16]` (`12+ / 0-`) |
| Exact recovery (rev sim): Raw / Transported | 60.42% / 58.68% | 8.51% / 24.65% |
| Reset sim accuracy: Raw / Transported / Bundle-V2 | 91.67% / **84.72%** / 98.96% | 62.85% / **58.33%** / 100.00% |
| Clean-to-wrong reset corruption: Raw / Trans / Bundle-V2 | 4.26% / **7.99%** / 0.54% | 24.57% / **26.74%** / 0.00% |
| Same-state clean-to-wrong corruption: Trans / Bundle-V2 | 0.65% / **0.00%** | **12.64%** / **7.64%** |
| Non-zero physical delivery rate (Raw / Transported) | 100.0% / 100.0% (0 failed deliveries) | 100.0% / 100.0% (0 failed deliveries) |
| **Failed gates (out of G1–G7)** | `G1_primary_over_raw`, `G3_reset_preservation`, `G7_evalmath_strict_blocked` | `G1`, `G2`, `G3`, `G4`, `G5`, `G7_evalmath_strict_blocked` |

### 3. Clean-vs-Intervention Split Comparator (`task_only`, same 12 development seeds)

| Architecture | `task_only` Clean Acc | `task_only` Clean Rev Sim | `task_only` V1 Pos Ctrl | `task_only` V2 Raw |
|---|---:|---:|---:|---:|
| Tied (`n = 12`) | **90.89%** | 76.56% | **1.39%** | 1.74% |
| Untied (`n = 12`) | **74.57%** | 27.60% | **0.00%** | 3.65% |

Passing the clean 3-visit task does not imply satisfying the Visit-1 or cross-visit intervention contract.

### 4. Physical Displacement & State Radius (Narrow vs Upstream Bundle Reported Separately)

| Measurement | Tied 3-Visit | Untied 3-Visit |
|---|---:|---:|
| Mean Visit-2 base persistent state radius ($\|B^{(2)}\|_2$) | 147.58 | 98.66 |
| Raw shift mean $\|\delta\|_2$ (rel. dose) | 87.39 (0.615) | 85.16 (0.907) |
| Transported shift mean $\|\delta\|_2$ (rel. dose) | 98.92 (0.696) | 104.81 (1.116) |
| Shuffled-map sham mean $\|\delta\|_2$ | **98.92** (100% exact integer $L_2^2$ match) | **104.81** (100% exact integer $L_2^2$ match) |
| *SEPARATE (NOT dose-matched):* Upstream bundle V2 mean $\|\delta\|_2$ (rel. dose) | **196.24** (1.364) | **104.09** (1.086) |
| *SEPARATE (NOT dose-matched):* Upstream bundle V1 mean $\|\delta\|_2$ | **184.95** | **133.69** |

### 5. Upstream Bundle Component Ablations (Visit-2 Donor)

| Ablated Component Set | Tied Rev Sim | Tied Rst Sim | Tied Mean $\|\delta\|_2$ | Untied Rev Sim | Untied Rst Sim | Untied Mean $\|\delta\|_2$ |
|---|---:|---:|---:|---:|---:|---:|
| `full_bundle` (`T0 + T1 + T3`) | **100.00%** | 98.96% | 196.24 | **74.48%** | 100.00% | 104.09 |
| `only_query_subspace` (`T3[0:2]`) | **67.88%** | 91.49% | 94.86 | 11.28% | 96.88% | 45.99 |
| `only_query_complement` (`T3[2:8]`) | 0.00% | 78.47% | 61.56 | **22.22%** | 95.49% | 36.46 |
| `only_token_0` (`T0[0:8]`) | 15.80% | 98.26% | 121.89 | 0.69% | 98.26% | 57.61 |
| `only_token_1` (`T1[0:8]`) | 2.08% | 97.40% | 90.19 | 0.87% | 98.61% | 52.31 |
| `bundle_minus_query_subspace` | **20.31%** (−79.7pp) | 91.67% | 168.47 | **26.91%** (−47.6pp) | 97.74% | 90.57 |
| `bundle_minus_query_complement` | **67.53%** (−32.5pp) | 78.30% | 185.20 | **11.63%** (−62.9pp) | 94.62% | 95.73 |
| `bundle_minus_token_0` | **72.05%** (−28.0pp) | 98.26% | 149.21 | 64.06% (−10.4pp) | 98.26% | 83.41 |
| `bundle_minus_token_1` | 88.54% (−11.5pp) | 97.74% | 171.60 | 64.41% (−10.1pp) | 98.44% | 87.39 |

**Mechanistic finding:**
- In **tied** 3-visit models, root outcomes are strongly **bimodal** across independent seeds:
  - 9/12 roots (`102–109, 111`) keep the variable largely active in `Token 3 [0:2]` (`raw = 66.7%–91.7%`, `bundle_v1 = 100%`), where the population-frozen rank-2 transport map (which splits the write across `T0`, `T1`, and `T3`) degrades them by `−22.9pp` to `−62.5pp`.
  - 3/12 roots (`101, 110, 112`) completely fail raw shift (`6.25%`, `0.00%`, `0.00%`), yet the **same frozen rank-2 multi-token transport map jumps them to `87.50%`, `97.92%`, and `95.83%`** (`+81.25pp` to `+97.92pp` over raw, while `query_only_8d = 0.00%` and `max_sham = 6.25%–16.67%`!).
  - Across all 12 tied roots, ablating `query_complement` (`−32.5pp`) and `token_0` (`−28.0pp`) shows that the narrow 2D write on `Token 3 [0:2]` omits causally necessary multi-token/complement state, while a single population-frozen rank-2 map cannot accommodate both localization basins.
- In **untied** 3-visit models, `raw_shift` collapses to `8.68%` (`0.0%–4.2%` even on the 4 perfect-clean roots `104, 107, 109, 111`), and `only_query_complement` (`22.22%`) exceeds `only_query_subspace` (`11.28%`), with removing `query_complement` collapsing the bundle by `−62.9pp`. Block 2 rotates state into root-specific coordinates of `Token 3 [2:8]` that no single cross-root linear map can align across independent random initializations, and Block 3 cannot read a Visit-1 state bundle directly (`bundle_v1 = 4.17%`).

### 6. Per-Root Breakdown (All 12 Independent Development Roots Retained)

| Seed | Tied Clean | Tied V1-Pos | Tied Raw | Tied Trans | Tied MaxSham | Tied B-V2 | Untied Clean | Untied V1-Pos | Untied Raw | Untied Trans | Untied MaxSham | Untied B-V2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 1.000 | 1.000 | 0.062 | **0.875** | 0.167 | 1.000 | 0.781 | 0.000 | 0.021 | 0.062 | 0.167 | 0.438 |
| 102 | 0.990 | 0.917 | 0.688 | 0.312 | 0.083 | 1.000 | 0.833 | 0.250 | 0.000 | 0.021 | 0.271 | 0.500 |
| 103 | 1.000 | 1.000 | 0.833 | 0.604 | 0.062 | 1.000 | 0.948 | 1.000 | 0.333 | 0.146 | 0.146 | 0.812 |
| 104 | 0.990 | 1.000 | 0.667 | 0.229 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.396 | 0.083 | 1.000 |
| 105 | 1.000 | 1.000 | 0.792 | 0.167 | 0.062 | 1.000 | 0.854 | 0.250 | 0.292 | 0.458 | 0.312 | 0.625 |
| 106 | 1.000 | 0.917 | 0.750 | 0.521 | 0.188 | 1.000 | 0.906 | 0.583 | 0.000 | 0.167 | 0.250 | 0.562 |
| 107 | 1.000 | 1.000 | 0.917 | 0.667 | 0.083 | 1.000 | 1.000 | 0.833 | 0.042 | 0.292 | 0.188 | 1.000 |
| 108 | 1.000 | 1.000 | 0.917 | 0.646 | 0.083 | 1.000 | 0.885 | 0.250 | 0.042 | 0.271 | 0.042 | 0.625 |
| 109 | 1.000 | 1.000 | 0.729 | 0.500 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.458 | 0.188 | 1.000 |
| 110 | 1.000 | 1.000 | 0.000 | **0.979** | 0.062 | 1.000 | 0.792 | 0.333 | 0.000 | 0.104 | 0.083 | 0.500 |
| 111 | 1.000 | 1.000 | 0.896 | 0.583 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.354 | 0.062 | 1.000 |
| 112 | 1.000 | 1.000 | 0.000 | **0.958** | 0.083 | 1.000 | 0.958 | 0.750 | 0.312 | 0.250 | 0.083 | 0.875 |

---

## Commutation Audit, Float-to-Integer Bridge, & Segregated Observational Probe

- **Before-vs-after transition commutation audit** (edit at Visit 1 before `op2 ∈ {ID, INC, DEC, ADD2}` vs edit at Visit 2 after `op2`):
  - `tied`: `transported_int` achieves `80.99%` per-op agreement (`58.33%` simultaneous rev both-correct, scaled logit L1 gap `2.51`) vs `raw_shift` `78.96%` (`59.38%`, gap `2.65`) vs `sham_0` `29.54%` (`1.04%`, gap `6.58`).
  - `untied`: `transported_int` achieves `55.01%` per-op agreement (`24.13%` both-correct, gap `5.67`) vs `raw_shift` `41.23%` (`8.51%`, gap `7.94`) vs `sham_0` `35.91%` (`5.21%`, gap `9.08`).
- **Float-to-integer transport approximation mismatch audit** (`floor(round(64 M) @ Delta / 64)` vs `round(M @ Delta)`):
  - `tied`: `7,308 / 13,824` coordinate rounding differences (max `|diff| = 2`), `150 / 3,456` (`4.34%`) prediction mismatches, `rev_sim_int − rev_sim_float = −1.74pp` (`58.68%` vs `60.42%`).
  - `untied`: `7,040 / 13,824` coordinate rounding differences (max `|diff| = 2`), `248 / 3,456` (`7.18%`) prediction mismatches, `rev_sim_int − rev_sim_float = +1.56pp` (`24.83%` vs `23.26%`).
- **Observational linear probe (NON-CAUSAL, segregated):**
  - `tied`: LOO linear decoding of $s_1$ from Visit-1 `Token 3 [0:2]` = **`97.92%`**, and of $s_2$ from Visit-2 `Token 3 [0:2]` = **`86.98%`** (`76.04%` from full 8D query) — despite raw Visit-2 causal intervention dropping to `60.42%` overall and `0.00%` on seeds `110, 112`. Linear decodability at both visits does not establish causal transfer.
  - `untied`: Visit-1 `Token 3 [0:2]` LOO = `91.67%`, collapsing to `24.48%` at Visit-2 `Token 3 [0:2]`.

---

## Separate Two-Visit Extrapolation Diagnostic (`tied_2visit`, `n = 12`)

Kept strictly separate from the main 3-visit contrast (`results/extrapolation_2visit_summary.json`):

| Evaluation Depth | Clean Overall | Clean Rev Sim | V1 Pos Ctrl | V2 Raw | V2 Trans | V2 MaxSham | Bundle V2 | Bundle V1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **2 inference visits (in-distribution)** | **98.61%** | **96.88%** | **90.28%** | — | — | — | — | — |
| **3 inference visits (extrapolation)** | **33.94%** | **2.60%** | **0.00%** | 3.65% | 4.86% | 1.91% | 2.60% | **97.92%** |

Although the 2-visit tied checkpoint fails to extrapolate cleanly to a 3rd visit (`33.94%` clean, `2.60%` clean rev sim), transplanting a Visit-1 state bundle into Visit 2 recovers **`97.92%`** simultaneous reversible accuracy at Visit 3. Thus the shared block still implements the transition rule cleanly on Visit-1-manifold states, but Visit 2 pushes trajectories off that invariant manifold.

---

## Pinned EvalMath `--report --strict` Receipts

Vendored `MoralityLabAI/EvalMath` commit `641088594873f15eb01d3880449c56867b6d788a` (`evalmath_preflight.py` SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`), executed with `--report --strict` (`results/preflight/receipt.json`):

| Architecture | Schema | Raw Exit Code | `verdict` | `statistical_gate` | `mean_pilot_effect` | Floor | Worst Sham | `reasons` |
|---|---|---:|---|---|---:|---:|---:|---|
| `tied` | `EvalMath/mechinterp-power-report/v2` | **2** | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `-0.0174` | `0.15` | `0.1875` | `heldout_unsealed`, `sham_quantile_uncalibrated`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |
| `untied` | `EvalMath/mechinterp-power-report/v2` | **2** | `CALIBRATE_SHAMS` | `BLOCKED` | `+0.1615` | `0.15` | `0.3125` | `heldout_unsealed`, `sham_quantile_uncalibrated` |

---

## Exact Lean 4.19.0 Replay Certificates & Scope Separation

- **Toolchain:** `Lean (version 4.19.0, x86_64-unknown-linux-gnu, commit 6caaee842e94, Release)`.
- **Universal structural theorems (`formal/CrossVisit.lean`):** `donor_capture_v1_independent_of_suffix`, `donor_capture_v2_independent_of_suffix`, `token2_not_causally_upstream`, `upstream_bundle_matches_donor`, `tied_three_visit_unroll`, `perm_preserves_l2Sq` — all kernel-checked with only standard axioms (`propext`, `Quot.sound` or none).
- **Per-model certificates:** **34/34 `EXACT_FINITE_REPLAY_CERTIFIED`** (12/12 `tied` dev, 12/12 `untied` dev, 6/6 `tied_2visit` extrapolation certified at both 2 and 3 visits, 4/4 `task_only` split controls), verifying **10,456 exact 4-class integer logit vectors (41,824 integer logits)** and **408 exact integer sham-dose equalities**, with **zero `sorryAx`**, **zero `ofReduceBool`**, and **zero custom axioms**.
- **Scope boundary:** Each certificate proves the exact exported integer deployment program and exact integer transport operator (`M_int`, `P_0 M_int`) on the canonical 4-state finite fixture only. Float64 training, PyTorch autograd, float-vs-integer transport rounding discrepancies (`4.34%` tied / `7.18%` untied prediction diffs), and out-of-sample generalization across unseen roots remain empirical evidence outside the Lean theorem scope.

---

## Single Next Experiment Justified by the Evidence

**Per-root low-rank transport fit strictly on disjoint `TRANSPORT_FIT_OPS` (`REF0..3, RST1, RST3`) vs multi-token subspace writes, paired with a `>= 59`-root independent sham-calibration cohort (after stabilizing untied Visit-1 IIT convergence).**

Why this exact single experiment follows directly from the LVMI02 receipts:
1. In **tied** models, the negative population-level contrast (`−1.74pp`, `NO_POSITIVE_PILOT_SIGNAL`) hides a sharp bimodal split (`9` coordinate-preserving roots vs `3` multi-token-shifting roots `101, 110, 112` where frozen rank-2 transport gained `+81.25pp` to `+97.92pp`), while ablations show `query_complement` (`−32.5pp`) and `token_0` (`−28.0pp`) carry omitted causal state. Fitting a rank-limited linear transport map **per root** (strictly on disjoint `TRANSPORT_FIT_OPS`, evaluated on disjoint `DEV_OPS`) separates inter-root basin heterogeneity from irreducible rank-$>2$ omitted state.
2. In **untied** models, ablations pinpoint `query_complement` (`−62.9pp`) as the primary Visit-2 carrier, indicating root-specific coordinate rotation that a single cross-root map cannot align; stabilizing untied Visit-1 IIT convergence so `G5 >= 80%` and fitting per-root rank-2 transport on disjoint `TRANSPORT_FIT_OPS` tests true per-root coordinate change cleanly.
3. Scaling independent roots to `>= 59` resolves EvalMath's `CALIBRATE_SHAMS` (`sham_quantile_uncalibrated`) blocker before any separately authorized sealed confirmation cohort is ever constructed.
