# BLC-20 Verdict — Anti-Goodhart 3D Stagecraft, Paired Counterfactual Twins & `CB22-BLC` / `EvalMath` Handoff

**Verdict ID:** `CLV-20` (Claim-Local Verdict)  
**Foundation Pin:** `BLC-19 @ 5e3a1e3792dfd4fac4bb41b030dd934d397d0fb0`  
**Unmodified EvalMath Preflight Blob:** `bc45006d675378ab963aae42dd3270939e25e150`  
**Sealed Reserve Governance:** BLC-17's `72`-world reserve (`blc17/receipts/lattice_benchmark/sealed_cohort_manifest.json`) remains **strictly unopened** (`evaluated: false`, `0` overlaps across `512` twin pairs / `1,024` eval plays + `36` DEV twin pairs + `8` NPU twin pairs).

---

## Executive Verdict

**BLC-20 eliminates over-constraining Goodharting by construction and establishes the 3-Dimensional Anti-Goodhart Stagecraft Contract ready for direct integration into `CB22-BLC` and `EvalMath`.**

1. **Paired Counterfactual Twins + Hard Anti-Goodhart Gate Kill Unearned `UNSAT` Credit:**
   - Across `N = 64` independent roots (`384` `N1`–`N3` twin pairs = `768` plays), `goodhart_overconstrain_exact` earns `1.000` `UNSAT` (`50.0%` naive 1D play accuracy), yet scores **`0.000` `neg_specificity`**, **`0.000` paired counterfactual flip**, and is formally **disqualified (`GOODHART_FLAGGED`)** from the certified 3D `MAM-02` frontier.
2. **BLC-19's `99.7%` Winner (`frozen_blc19_comp_full`) Confirmed Strictly as a Generated-Discourse Reference:**
   - Tested unmodified on unfamiliar nested cross-primitive compositions (`N1` `C3×C1`, `N2` `C2×C3`, `N3` `C2×C1`), `frozen_blc19_comp_full_exact` scores `50.0%` naive 1D play accuracy yet **`0.000` (`0 / 384`) paired counterfactual flips** (`SAT=1/UNS=0` on `N1` & `N3`, `SAT=0/UNS=1` on `N2`).
   - On **`N4_independent_prose` (`128` twin pairs = `256` plays)** written in two independent connected literary prose voices, **ALL deterministic parsers** (`frozen_blc18`, `frozen_blc19_comp_full`, AND `nested_discourse_ref`) score **`0.000` paired flip (`1.000` abstention)** — leaving `N4` as a genuinely unsolved open-authorship benchmark.
3. **Live Dual-Model XDNA2 NPU Check (`0 MiB` GPU VRAM) Proves BOTH Dim 1 AND Dim 2 Are Necessary:**
   - **`Dory 1.0-4B` (`n_loops=2`):** YES-bias over-constraining (`PosR = 1.000`, **`NegSp = 0.000`**, `AUROC = 0.490`, **`GOODHART_FLAGGED`**, `BinFlip = 0.000`, `DirFlip = 0.375`, $\Delta p = -0.0323$).
   - **`Nanbeige 4.2-3B` (`n_loops=2`):** Opposite NO-bias under-constraining (`PosR = 0.250`, **`NegSp = 0.875`**, **`AUROC = 0.771` -> PASSES Dim 1 Gate**), yet STILL fails Dim 2 (**`BinFlip = 0.000`**, `DirFlip = 0.250`, $\Delta p = -0.0671$) because it cannot track minimal-edit nested counterfactual toggles!
4. **Scoped BLC Positive Sharpens Under Paired Flip Once Grounded:**
   - On `N1`–`N3`, `nested_ref_plus_blc_bounded` beats `nested_ref_plus_eq_cost_rr` (`24` DEV-calibrated restarts) by **`+20.8 pp`** paired flip (`0.479` vs `0.271`, `47/8/9` roots, $p = 8 \times 10^{-8}$; **`+17.5 pp`** on `K=4`, `14/2/4`), while `nested_ref_plus_exact` (`1.000` Flip, `1.88 ms`) remains the end-to-end 3D frontier ceiling for `N1`–`N3`.

---

## 1. BLC-20 3D Anti-Goodhart Scorecard (`N1`–`N3`: `384` Twin Pairs = `768` Unseen Plays)

| Contestant | Dim 1: PosR / NegSp / BalFid | Dim 1 Gate | Dim 2: SAT / UNS / **PairFlip** | Dim 3: Amort64 (ms) |
|---|---:|---|---:|---:|
| `frozen_blc18_evid_exact` | `0.000 / 0.000 / 0.000` | `GOODHART_FLAGGED` | `0.000 / 0.000 / 0.000` | `0.33` |
| `frozen_blc19_comp_full_exact` | `0.973 / 0.667 / 0.820` | `FEASIBLE` | `0.667 / 0.333 /` **`0.000`** | `1.58` |
| `frozen_blc19_comp_full_blc` | `0.973 / 0.667 / 0.820` | `FEASIBLE` | `0.315 / 0.680 / 0.078` | `2.48` |
| `goodhart_overconstrain_exact` | `1.000 /` **`0.000`** `/ 0.500` | **`GOODHART_FLAGGED`** | `0.000 / 1.000 /` **`0.000`** | `2.06` |
| `goodhart_overconstrain_blc` | `1.000 /` **`0.000`** `/ 0.500` | **`GOODHART_FLAGGED`** | `0.000 / 1.000 /` **`0.000`** | `2.98` |
| **`nested_ref_plus_exact` [N1–N3 REF]** | **`1.000 / 1.000 / 1.000`** | **`FEASIBLE`** | **`1.000 / 1.000 / 1.000`** | **`1.88`** |
| `nested_ref_plus_eq_cost_rr` | `1.000 / 1.000 / 1.000` | `FEASIBLE` | `0.333 / 0.911 / 0.271` | `2.30` |
| `nested_ref_plus_blc_bounded` | `1.000 / 1.000 / 1.000` | `FEASIBLE` | `0.479 / 1.000 / 0.479` | `2.82` |
| *`ORACLE_CTRL_exact` [UPPER-BOUND]* | *`1.000 / 1.000 / 1.000`* | *`FEASIBLE`* | *`1.000 / 1.000 / 1.000`* | *`0.80`* |
| *`ORACLE_CTRL_blc` [UPPER-BOUND]* | *`1.000 / 1.000 / 1.000`* | *`FEASIBLE`* | *`0.479 / 1.000 / 0.479`* | *`0.93`* |

*(On `N4_independent_prose` [`128` twin pairs / `256` plays]: every deterministic extractor including `nested_ref_plus_exact` scores `0.000` Flip / `1.000` Abstention; only `ORACLE_CTRL_exact` scores `1.000`.)*

---

## 2. Continuous-Root `EvalMath` Preflight (`bc45006d` Unmodified, `N = 64` Roots) & `CB22-BLC` Handoff

| Preregistered Contrast (`PairFlip` Utility) | Sham Mode | Mean $\Delta$ | Upper Sham Q | Gate | Verdict | Auth |
|---|---|---:|---:|---|---|:---:|
| **`nested_ref_plus_exact - frozen_blc19_comp_full_exact`** | `shuffled_blc` | **`+1.0000`** | **`0.3333`** | **`READY_FOR_REVIEW`** | **`READY_FOR_CONFIRMATION`** | `false` |
| **`nested_ref_plus_exact - goodhart_overconstrain_exact`** | `shuffled_blc` | **`+1.0000`** | **`0.3333`** | **`READY_FOR_REVIEW`** | **`READY_FOR_CONFIRMATION`** | `false` |
| `nested_ref_plus_blc_bounded - nested_ref_plus_eq_cost_rr` | `blc_seed` | `+0.2083` | `0.5000` | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `false` |

- **Direct Schema Export:** `receipts/e2e_eval/cb22_evalmath_handoff.json` (`schema_version = stagecraft.cb22_evalmath_handoff.v1`) packages all 3D scorecards, hard feasibility flags, certified `MAM-02` 3D frontiers (with `goodhart_overconstrain_*` formally excluded), and unmodified `EvalMath` runs for direct consumption by `CB22-BLC` and `EvalMath`.

---

## 3. Claim-Local Decision Matrix (`CLV-20`)

| Claim ID | Claim | Status | Decision |
|---|---|---|---|
| `CLV-20.1` | Paired counterfactual twins + `NegSp >= 0.50` gate eliminate YES-bias over-constraining credit (`goodhart_overconstrain`: `1.000 UNSAT -> 0.000 PairFlip`, `GOODHART_FLAGGED`) | **SUPPORTED** | **GO (Adopt 3D Anti-Goodhart Contract in `CB22-BLC` & `EvalMath`)** |
| `CLV-20.2` | BLC-19's `99.7%` `comp_full` fails unfamiliar nested primitives (`0/384` paired flips on `N1`–`N3`) and independent narrative authorship (`0/128` on `N4`) | **SUPPORTED** | **BANK LIMIT (Treat Symbolic Compositional Parsers Strictly as Discourse References)** |
| `CLV-20.3` | Live dual-NPU check (`Dory 1.0-4B` YES-bias `0%` NegSp vs `Nanbeige 4.2-3B` NO-bias `87.5%` NegSp / `0.771` AUROC, BOTH `0/8` BinFlip) proves Dim 1 + Dim 2 are jointly required | **SUPPORTED (EXPLORATORY)** | **GO (Require Both Dim 1 Specificity/AUROC and Dim 2 Paired Flip for Neural Evaluation)** |
| `CLV-20.4` | BLC-17's `72`-world reserve stays unopened (`evaluated: false`) | **ENFORCED** | **HOLD SEALED RESERVE** |
