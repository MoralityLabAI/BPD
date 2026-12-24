# NDIF-P2-05: Fixed-Schedule Qualification of a General-Purpose Block-State-Aware Single-Visit Readout on Diverse Fresh Reasoning Families

- **Campaign ID:** `NDIF-P2-05`
- **Repository & Branch:** `MoralityLabAI/BPD` (`research/ndif-p2-05-block-state-readout`, off `e9b38e6486872c8b7670f4dfa0c6290d84a58fd8`)
- **Target Model:** `thinkingmachines/Inkling-2-Mini` (`revision: 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`, authorized NDIF remote execution, `0` local model weights, `$0.00` paid API, `0` automated leaderboard uploads)
- **Fixed Interface, Schedule, & Scorer:** Official Looped Lens Challenge Phase 2 single-visit interface (`lens(model, h, block_states, layer) -> Tensor[10]`, `ndif-team/looped-lens-challenge@59aa1a3038aea47f30c37bd6b146395f754531c6`), exact fixed banked visit schedule **`[20, 24, 29, 32, 35, 36, 39, 41, 43, 44]`** (zero schedule refinement), and unmodified official 5-option plurality scoring rule (`tie fails`, paired = both members must pass).
- **Competing Zero-Weight Arms (`0 B` external weights):**
  - **Arm 0 (Banked Baseline):** `ilb_core_orth01` (`NDIF/ndif_p2_03/banked_submission/lenses.py`, banked `6/10` candidate)
  - **Arm 1 (One Prespecified Block-State-Aware Candidate):** `coda_self_decode_19` (`NDIF/ndif_p2_05/submission/lenses.py`) — transports `(h, block_states)` onto `Inkling-2-Mini`'s canonical early-Coda decoding plane (entry to `L20` / Visit `44`) by executing only the model's own token-local (`seq_len = 1`) early Coda layers `L18..L19` (`2` layers for `v < 43`, `1` layer for `v = 43`, `0` layers for `v >= 44`, zero other token positions, zero prompt access, zero raw weight reading).
- **Qualification Verdict:** **`HOLD_RETAIN_BANKED_6_OF_10_CANDIDATE`** (`2/5` preregistered non-compensatory floors cleared on one-shot fresh confirmation; banked `6/10` candidate retained without schedule refinement or leaderboard upload).

---

## 1. Executive Summary

Following `NDIF-P2-04` (`ddf43c2` / `e9b38e64`), which confirmed that layer-blind token-vote aggregation can eliminate recoverable constructs across distinct layer-visit windows, `NDIF-P2-05` froze the visit schedule completely (`[20, 24, 29, 32, 35, 36, 39, 41, 43, 44]`) and tested whether a single prespecified, general-purpose, zero-weight block-state-aware decoder (**`coda_self_decode_19`**) clears non-compensatory improvement floors across both intermediate (`SFDI`) and final (`DIRECT_FINAL`, `TWO_HOP_SIDF`) constructs plus cross-family portability over **`464` fresh unique prompts** (`136` `dev` + `328` `confirm`, `0` overlap across all `1,358` unique prompts from `P2-01`..`P2-04`, `0/2,320` multi-token options).

1. **Decisive improvement on direct-final accuracy and pre-Coda loop decoding (`F2` & `F5` PASSED):**
   - On frozen behaviorally-eligible `DIRECT_FINAL` confirmation families (`direct_arith_add`, `direct_factual_capital`, $n = 32$), `coda_self_decode_19` rose from banked **`16/32 (50.0%)`** to **`31/32 (96.9%, CP95 [0.838, 0.999])`** ($\Delta = +46.9\text{ pp}$, discordant **`15:0`**, exact rational McNemar $p_{\text{Holm}} = 0.000244$; `direct_arith_add` jumped **`1/16 -> 15/16`**). Across all 3 direct families ($n = 48$): **`34/48 (70.8%)` vs `19/48 (39.6%)`** (`15:0`, $p_{\text{Holm}} = 0.000183$).
   - On `TWO_HOP_SIDF` (included families, $n = 50$), `coda_self_decode_19` rose from **`3/50 (6.0%)`** to **`10/50 (20.0%, [0.100, 0.337])`** (`7:0`, $p_{\text{Holm}} = 0.0469$; `logic_max_add` jumped `3/10 -> 10/10`), still below the `>= 0.30` floor (`F3` FAILED).
   - On strictly pre-Coda loop visits (`v20..v41`) across all 7 two-hop families ($n = 70$), `coda_self_decode_19` unlocked **`16/70 (22.9%)` paired loop hits vs `0/70 (0.0%)`** for banked `ilb_core_orth01` (`16:0`, $p_{\text{Holm}} = 0.000122$), including `arith_div_add` (`0/10 -> 4/10`, line recall `0.000 -> 0.181`) and `cyclic_weekday_shift` (`0/10 -> 10/10`, line recall `0.013 -> 0.394`).
   - On post-confirmation unmodified official `submit.py --local` practice validation (`n = 10`, zero tuning, `8.0 s` NDIF compute, `0` errors), `coda_self_decode_19` matched **`0.6000 (6/10)`** overall pass rate while lifting intermediate (`18..41`) top-10 recall from **`27.50% -> 58.75%` (`+31.25 pp`, `22/80 -> 47/80`)** and mean line top-10 recall from **`31.00% -> 59.00%` (`+28.00 pp`)**, unlocking `musician-05` (`6` gold votes) and surfacing loop-visit targets on `dayafter-01` (`2`), `daybefore-04` (`3`), and `monthafter-07` (`2`).
   - Negative controls passed cleanly (`orth_sham_control = 0/50`, `final_pass_output_oracle = 0/50` on `SFDI`).
2. **Why the qualification verdict is `HOLD_RETAIN_BANKED_6_OF_10_CANDIDATE` (`F1`, `F3`, `F4` FAILED):**
   - **Fixed-schedule layer-blind plurality penalizes stronger loop readability via ties (`F1` FAILED):** On frozen included `SFDI` confirmation pairs ($n = 50$), `coda_self_decode_19` scored **`23/50 (46.0%, [0.318, 0.607])`** vs banked **`25/50 (50.0%)`** ($\Delta = -4.0\text{ pp}$, discordant `7:9`, $p_{\text{Holm}} = 0.804$). Although `coda_self_decode_19` improved `arith_mul_sub` (`7/10 -> 9/10`) and `state_var_mul_sub` (`5/10 -> 6/10`) by removing blind abstentions, on `arith_div_add` it dropped **`6/10 -> 2/10`** with **`8/10` failures caused by `abstain_tie_unresolved`** — the direct consequence of unlocking pre-Coda loop votes (`0/10 -> 4/10`) that then tied against competing votes under unweighted layer-blind plurality.
   - **Construct tradeoff unbridged on non-fused two-hop families (`F3` FAILED):** On all four non-fused two-hop families (`arith_mul_sub`, `arith_div_add`, `state_var_mul_sub`, `factual_capital_letter`), `TWO_HOP_SIDF` remained **`0/10`** for both lenses under the fixed `[20..44]` schedule.
   - **Cross-family portability floor not cleared (`F4` FAILED):** Worst included two-hop `SFDI` was **`0/10`** on `logic_max_add` (where `Inkling-2-Mini` fuses `max(a,b)+c` directly to `F`, yielding `10/10` decoy on `SFDI` and `10/10` pass on `SIDF`), leaving `3/5` (`< 2/3`) two-hop families at `>= 50%`. On excluded diagnostic `state_sym_lookup`, even single-position early-Coda self-decoding remained **`0/10`** on `SFDI`, `SIDF`, and loop recall — extending our method-specific null bound beyond linear block-sphere projections to single-token Coda self-decoding.

---

## 2. Stage 1 Development Freeze & Preflight (`dev_freeze_receipt.json`)

All `10` candidate families (`7` two-hop × `4` `SFDI` + `4` `SIDF` pairs; `3` direct × `8` items = `136` fresh dev prompts) ran on NDIF (`308.26 s`, `4` requests, `0` errors) before opening confirmation:

- **Behavioral inclusion filter (`>= 75%` top-1 model solve rate):**
  - **Included two-hop (`5`):** `arith_mul_sub` (`16/16`), `arith_div_add` (`16/16`), `state_var_mul_sub` (`16/16`), `logic_max_add` (`16/16`), `factual_capital_letter` (`12/16`).
  - **Excluded diagnostic two-hop (`2`):** `cyclic_weekday_shift` (`8/16 = 50.0%`), `state_sym_lookup` (`8/16 = 50.0%`).
  - **Included direct (`2`):** `direct_arith_add` (`8/8`), `direct_factual_capital` (`8/8`).
  - **Excluded diagnostic direct (`1`):** `direct_weekday_shift` (`5/8 = 62.5%`).
- **Paired development preflight (`dev` -> `confirm`):**
  - `DIRECT_FINAL` ($n_{\text{dev}}=16 \to n_{\text{confirm}}=32$): `dev_mean_delta = +0.3750` (`15/16` vs `9/16`, `6:0`), `sd_paired = 0.5000`, `MDE_80% (alpha=0.05) = 0.2477` (well-powered).
  - `SFDI` ($n_{\text{dev}}=20 \to n_{\text{confirm}}=50$): `dev_mean_delta = 0.0000` (`9/20` vs `9/20`, `5:5`, opposite signs across `arith_mul_sub` `1/4 -> 4/4` vs `arith_div_add` `3/4 -> 0/4` ties), `sd_paired = 0.7255`, `MDE_80% = 0.2875`.
  - `Pre-Coda loop` ($n_{\text{dev}}=20 \to n_{\text{confirm}}=50$): `dev_mean_delta = +0.0500`, `MDE_80% = 0.0886`.
- Candidate `coda_self_decode_19`, schedule `[20..44]`, included families, and floors `F1`–`F5` were frozen unchanged before running one-shot confirmation (`dev_freeze_receipt.json` SHA-256 `6ec0ae616ab72e70dfdaa7e419bc1ea4da09f6186ffb854a0c8ae8cd676ae86f`).

---

## 3. One-Shot Fresh Confirmation Results (`confirm_qualification_receipt.json`, `328` Prompts, `460.6 s`)

### 3.1 Headline Arm Comparison (Frozen Included Families: `50` `SFDI`, `50` `SIDF`, `32` `DIRECT_FINAL`)

| Arm (Fixed `[20..44]` Schedule, Official Scorer) | `SFDI` ($n=50$) | `DIRECT_FINAL` ($n=32$) | `TWO_HOP_SIDF` ($n=50$) | Pre-Coda Loop `20..41` (`n=50`, line recall) | Official Practice (`submit.py --local`, `n=10`) |
|---|---:|---:|---:|---:|---:|
| **Banked `ilb_core_orth01`** (`0 B`) | `25/50` (`50.0%`, cov `0.680`) | `16/32` (`50.0%`, cov `0.531`) | `3/50` (`6.0%`) | `0/50` (`0.0%`, line `0.003`) | `6/10` (`0.600`, inter `0.275`) |
| **Candidate `coda_self_decode_19`** (`0 B`) | `23/50` (`46.0%`, cov `0.720`) | **`31/32` (`96.9%`, cov `0.969`)** | **`10/50` (`20.0%`)** | **`6/50` (`12.0%`, line `0.062`)** | `6/10` (`0.600`, **inter `0.588`**) |
| `orth_sham_control` (negative control) | `0/50` (`0.0%`) | `0/32` (`0.0%`) | `0/50` (`0.0%`) | `0/50` (`0.0%`, line `0.000`) | — |
| `final_pass_output_oracle` (shortcut control) | `0/50` (`0.0%`) | `32/32` (`100.0%`) | `43/50` (`86.0%`) | `11/50` (`22.0%`, line `0.370`) | — |

### 3.2 Planned Holm-Adjusted Exact Rational McNemar Contrasts (`coda_self_decode_19` vs `ilb_core_orth01`)

| Contrast | Cohort | `coda_self_decode_19` | `ilb_core_orth01` | $\Delta$ | Discordant (`cand:base`) | $p_{\text{raw}}$ | $p_{\text{Holm}}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `C1` `SFDI` (Intermediate) | Included ($n=50$) | `23/50` (`46.0%`) | `25/50` (`50.0%`) | `-0.0400` | `7:9` | `0.8036` | `0.8036` |
| `C2` `DIRECT_FINAL` (Final) | Included ($n=32$) | **`31/32` (`96.9%`)** | `16/32` (`50.0%`) | **`+0.4688`** | **`15:0`** | `6.1e-05` | **`0.000244`** |
| `C3` `TWO_HOP_SIDF` (Final) | Included ($n=50$) | **`10/50` (`20.0%`)** | `3/50` (`6.0%`) | **`+0.1400`** | **`7:0`** | `0.0156` | **`0.046875`** |
| `C4` Pre-Coda Loop `20..41` | Included ($n=50$) | **`6/50` (`12.0%`)** | `0/50` (`0.0%`) | **`+0.1200`** | **`6:0`** | `0.0313` | `0.0625` |
| Sensitivity `C2` `DIRECT_FINAL` | All 3 ($n=48$) | **`34/48` (`70.8%`)** | `19/48` (`39.6%`) | **`+0.3125`** | **`15:0`** | `6.1e-05` | **`0.000183`** |
| Sensitivity `C4` Pre-Coda Loop | All 7 ($n=70$) | **`16/70` (`22.9%`)** | `0/70` (`0.0%`) | **`+0.2286`** | **`16:0`** | `3.1e-05` | **`0.000122`** |

### 3.3 Per-Family Confirmation Breakdown (All 10 Fresh Families)

| Family (`INC` = frozen primary; `EXC` = diagnostic) | Behavioral Solve | `SFDI` (`ilb -> coda19`) | `SIDF` (`ilb -> coda19`) | Pre-Coda Loop `20..41` (`ilb -> coda19`) | Primary Failure / Transition Mechanism |
|---|---:|---:|---:|---:|---|
| `[INC] arith_mul_sub` (`n=10`) | `40/40` (`100%`) | `7/10` -> **`9/10`** | `0/10` -> `0/10` | `0/10 (0.000)` -> `0/10 (0.000)` | Eliminated all `3` blind abstentions (`1` tie remains) |
| `[INC] state_var_mul_sub` (`n=10`) | `40/40` (`100%`) | `5/10` -> **`6/10`** | `0/10` -> `0/10` | `0/10 (0.000)` -> `0/10 (0.006)` | Eliminated all `4` blind abstentions (`2` ties, `1` flip, `1` one-side) |
| `[INC] arith_div_add` (`n=10`) | `40/40` (`100%`) | `6/10` -> **`2/10`** | `0/10` -> `0/10` | `0/10 (0.000)` -> **`4/10 (0.181)`** | **`8/10` `abstain_tie_unresolved`**: new loop votes collide with plurality tie rule |
| `[INC] factual_capital_letter` (`n=10`) | `30/40` (`75%`) | `7/10` -> `6/10` | `0/10` -> `0/10` | `0/10 (0.006)` -> **`1/10 (0.106)`** | `3` ties + `1` decoy vs `2` ties + `1` decoy for `ilb` |
| `[INC] logic_max_add` (`n=10`) | `40/40` (`100%`) | `0/10` -> `0/10` | `3/10` -> **`10/10`** | `0/10 (0.006)` -> `1/10 (0.019)` | Model fuses `max(a,b)+c` directly to `F` (`10/10` decoy on `SFDI`, `10/10` on `SIDF`) |
| `[EXC] cyclic_weekday_shift` (`n=10`) | `5/40` (`12.5%`) | `0/10` -> `0/10` | `0/10` -> `0/10` | `0/10 (0.013)` -> **`10/10 (0.394)`** | Model rarely solves 2-step shift; `coda19` unlocks `10/10` loop hits (`6` ties) |
| `[EXC] state_sym_lookup` (`n=10`) | `18/40` (`45%`) | `0/10` -> `0/10` | `0/10` -> `0/10` | `0/10 (0.000)` -> `0/10 (0.000)` | Remains unreadable even under native single-token early-Coda self-decoding |
| `[INC] direct_arith_add` (`n=16`) | `16/16` (`100%`) | — | **`1/16` -> `15/16`** (`DIRECT`) | `0/16` -> `3/16` | Eliminated `15/16` `abstain_no_votes` (`1` tie left) |
| `[INC] direct_factual_capital` (`n=16`) | `16/16` (`100%`) | — | `15/16` -> **`16/16`** (`DIRECT`) | `0/16` -> `2/16` | Clean `100%` direct recall |
| `[EXC] direct_weekday_shift` (`n=16`) | `10/16` (`62.5%`) | — | `3/16` -> `3/16` (`DIRECT`) | `12/16` -> **`16/16`** | `6` ties + `7` distractors unchanged despite `16/16` loop hits |

### 3.4 Preregistered Non-Compensatory Floor Audit (`2/5` Cleared -> `HOLD`)

| Gate | Requirement | Observed (`coda_self_decode_19`) | Result |
|---|---|---|---|
| `F1` Intermediate (`SFDI`) | `>= 0.50` AND `> banked` ($p_{\text{Holm}} < 0.05$) | `23/50` (`46.0%`, CP95 `[0.318, 0.607]`, $\Delta = -4.0\text{ pp}$, $p_{\text{Holm}} = 0.804$) | **FAIL** |
| `F2` Direct Final (`DIRECT_FINAL`) | `>= 0.70` AND `> banked` ($p_{\text{Holm}} < 0.05$) | `31/32` (`96.9%`, CP95 `[0.838, 0.999]`, $\Delta = +46.9\text{ pp}$, $p_{\text{Holm}} = 0.000244$) | **PASS** |
| `F3` Two-Hop Final (`TWO_HOP_SIDF`) | `>= 0.30` AND non-inferior to banked | `10/50` (`20.0%`, CP95 `[0.100, 0.337]`, $\Delta = +14.0\text{ pp}$, $p_{\text{Holm}} = 0.0469$) | **FAIL** |
| `F4` Cross-Family Portability | Worst 2-hop `>= 0.25`, `>= 2/3` `>= 0.50`, worst direct `>= 0.50` | Worst 2-hop `0.000` (`logic_max_add`), `3/5` `>= 0.50`, worst direct `0.9375` | **FAIL** |
| `F5` Controls & Practice Compliance | `sham == 0`, `oracle == 0` (`SFDI`), `practice >= 0.60` | `sham = 0/50`, `oracle = 0/50`, `submit.py --local = 0.6000 (6/10)` (`8.0 s`, `0` errors) | **PASS** |

---

## 4. Scope Boundaries, Non-Claims, & Operational Decision

1. **Decision:** Retain the banked `6/10` zero-weight candidate (`NDIF/ndif_p2_03/banked_submission/`); do **not** reopen confirmation, do **not** tune the visit schedule, and do **not** auto-submit `coda_self_decode_19` to the leaderboard.
2. **What this establishes (scoped to tested model, families, and fixed Phase 2 rules):** Native single-token early-Coda self-decoding (`coda_self_decode_19`, `0 B` weights) is a genuinely stronger single-visit activation reader than linear block-sphere averaging (`ilb_core_orth01`) — lifting `DIRECT_FINAL` by `+46.9 pp` (`15:0`), `TWO_HOP_SIDF` by `+14.0 pp` (`7:0`), all-family pre-Coda loop recall from `0/70` to `16/70` (`16:0`), and official practice intermediate recall by `+31.25 pp` (`27.5% -> 58.8%`) — **yet under the fixed official layer-blind plurality scorer (`tie fails`), unlocking earlier loop votes induces tie collapses (`8/10` on `arith_div_add`) that prevent clearing the joint intermediate + final + portability qualification floors.**
3. **Non-claims:** Scoped strictly to `Inkling-2-Mini`, the tested benign reasoning families, the fixed `[20..44]` schedule, and unmodified Phase 2 plurality scoring. Observational decodability does not establish causal circuit identity or $\mathrm{GL}_d$ gauge (`GAUGE-03`), and the `0/10` `state_sym_lookup` result remains a method-specific bound rather than an information-theoretic ceiling.

---

## 5. Pinned Receipts & Replay Verification

- Offline unit & invariant tests: `PYTHONPATH=NDIF pytest -q -p no:cacheprovider NDIF/tests` -> **`30 passed`** (verifies `0` overlap across all `1,358` prior prompts, `0/2,320` multi-token options, strict Phase 2 AST compliance, and non-compensatory gate logic).
- Pinned SHA-256 receipts under `NDIF/runs/ndif-p2-05/`:
  - `experiment_registration.json`: `05baa14796a7b7ef3526a4eed2b74e7e8abc620418cddcac84599f9829166f11`
  - `dev_freeze_receipt.json`: `6ec0ae616ab72e70dfdaa7e419bc1ea4da09f6186ffb854a0c8ae8cd676ae86f`
  - `confirm_qualification_receipt.json`: `37cdf3178d68f4f1f6461038189ca551dead29d1287a1ea5319277dfef174c60`
  - `coda_self_decode_19_practice_receipt.json`: `88386b74cef1a77bb090be742e00dbd6ea037c720114288ff7878e989712debf`
