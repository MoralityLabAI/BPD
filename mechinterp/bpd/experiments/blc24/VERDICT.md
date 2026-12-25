# BLC-24 Verdict: Rewrite-Robust Strict Evidence-Binding

**Verdict:** **`INDEXED_BINDING_ELIMINATES_STAGE_A_COPY_DRIFT_AND_LIFTS_JOINT / TWO_HOP_ARRAY_OMISSION_AND_PREFILL_LATENCY_PREVENT_STRICT_PARETO_DOMINANCE / BLC_CONFIRMATION_BLOCKED`** (`sealed_blc17_reserve_evaluated = false`, `confirmation_authorized = false`, `training_steps = 0`, `paid_compute_usd = 0.0`, `discrete_gpu_vram_mib = 0`)

**Foundation Pins:**
- `BLC-23` @ `3fea310d` (preserved unmodified; exact 4 `W3_grounded` failure plays isolated read-only in [`receipts/forensics/blc23_four_failure_forensics.json`](receipts/forensics/blc23_four_failure_forensics.json), `forensics_sha256 = df050ee8cf5ac7f050c110176f3716b1c8e30e01e035bab8a565f6db23e73842`)
- `BLC-22` @ `7aa7e7d60e1a580189b1ce409b761715c1e5711e` (historical six-architecture XDNA2 NPU panel preserved unmodified)
- `BLC-21` @ `805f235debc3394838014013308c94231489cecf` (`stagecraft.cb22_evalmath_handoff.v2`, frozen Quad contract)
- `EvalMath MECHANISM-03` @ `04005a4cdcf4b4fd7141b83dd42ffff03e76e64c` (proof-carrying veto discipline, strictly measured hardware cost only, deterministic `--replay-only` CPU verification)
- Unmodified `evalmath_preflight.py` (git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`)
- Frozen fresh prose-rewrite cohort ([`receipts/cohort/blc24_fresh_rewrites_16quads.json`](receipts/cohort/blc24_fresh_rewrites_16quads.json), SHA-256 `af66d6c5722ecbb3159d7445d314474995e758f25785f562e2757a2c01df2709`, `0` overlaps with `BLC-17`'s `72`-world reserve AND `0` overlaps with `BLC-23`'s `16` quads)
- Pre-execution frozen preregistration ([`receipts/preregistration/blc24_preregistration_manifest.json`](receipts/preregistration/blc24_preregistration_manifest.json), `preregistration_sha256 = b5344dbbfff9591bc844ee0eec4b0e4d37b7d0ad460fd43319b521032d173b18`)
- Prospective frozen 2-loop telemetry ([`receipts/prospective_npu/blc24_nanbeige_2loop_telemetry.json`](receipts/prospective_npu/blc24_nanbeige_2loop_telemetry.json), `telemetry_sha256 = 666d00099775224377e2bd01a24913b1d525618f009d533a02ffc52ed0c8799a`, `2894.38 s` exclusive live AMD XDNA2 NPU, `0 MiB` discrete GPU VRAM)

---

## 1. Executive Answer

> **Deterministic sentence-ID strict evidence-binding (`W4_strict_bound`) completely eliminates Stage A verbatim-copy drift (`64/64 = 1.000` vs `61/64 = 0.953`), achieves a perfect `12/12 (100%)` Stage D Joint across all `R1`–`R3` prose-rewrite regimes (vs `6/12 = 50%` for `W3_incumbent`), lifts overall Stage D Joint from `0.625 (10/16)` to `0.750 (12/16)` with `0.000` false consistency, and validates a zero-oracle proof-carrying veto gate (`W4_strict_proof_gate`) at `100%` live precision and recall (`7/7` omissions caught, `0/57` false abstentions) — while transparently revealing two concrete remaining engineering costs that prevent strict `MAM-02` dominance at `N = 16`: (i) multi-span array omissions on `7/16` two-hop `R4` plays under `W4`'s stricter two-hop bar, and (ii) `+140` prefill tokens/play (`+11.08 s/quad` NPU wall time) despite `-34.7%` fewer generated tokens.**

---

## 2. Step 1 Forensics: Exact Isolation of the Four `BLC-23` `W3_grounded` Failures

Audited strictly read-only in [`receipts/forensics/blc23_four_failure_forensics.json`](receipts/forensics/blc23_four_failure_forensics.json):

| `BLC-23` Failure Play | Regime & Split | Exact Failure Class | Char Edit Dist. | Model Polarity OK? | Stage C Exact OK? | Enclosing Sentence `[Sk]` Entails GT? |
|---|---|---|---:|---|---|---|
| `BLC23_HOLD_R00_H1` | `H1_dispatch_vs_ledger` (`rewrite/unsat`) | `STAGE_A_CLAUSE_START_CAPITALIZATION_SLIP` (`b` -> `B`) | `1` | `True` | `True` | `S2/5` (`ACTIVE` -> **Pass**) |
| `BLC23_HOLD_R03_H1` | `H1_dispatch_vs_ledger` (`rewrite/unsat`) | `STAGE_A_CLAUSE_START_CAPITALIZATION_SLIP` (`b` -> `B`) | `1` | `True` | `True` | `S2/5` (`ACTIVE` -> **Pass**) |
| `BLC23_HOLD_R10_H3` | `H3_corroboration_prose` (`rewrite/unsat`) | `STAGE_A_PARENTHESIS_WRAPPER_DELETION_SLIP` (`(`, `)` deleted) | `2` | `True` | `True` | `S2/4` (`ACTIVE` -> **Pass**) |
| `BLC23_HOLD_R14_H4` | `H4_indirect_alias_prose` (`orig/unsat`) | `STAGE_B_TWO_HOP_ALIAS_SWAP_SELF_CONTRADICTION` (`Copper Key Rule` vs `Green Curtain Provision`) | `0` | `False` | `False` | `S4/4` (`ACTIVE` vs pred `VOID`) |

- **Zero Stage C solver errors proven:** `60/60 (100%)` Stage C exact verification on all Stage A+B passing plays, `63/63 (100%)` given correct polarity (`0/16` quads in `FAIL_STAGE_C_SOLVER_ORIG` or `FAIL_STAGE_D_REWRITE_SOLVER_DRIFT`), and `0.000` false consistency under `W3_proof_gate`.
- **`100%` (`4/4`) of remaining `BLC-23` failures** were Stage A/B extraction failures, and **`75%` (`3/4`)** were pure 1–2 character verbatim-copy surface slips on `rewrite/unsat`.

---

## 3. Pre-Execution CPU Audit, Fresh Prose Rewrites & Frozen Preregistration

Verified in [`receipts/cpu_audit/blc24_cpu_audit.json`](receipts/cpu_audit/blc24_cpu_audit.json) prior to live NPU execution:

- **Strict disjointness & zero prior-parser transfer:** `0` CSP overlaps with `BLC-17`'s `72`-world sealed reserve (`evaluated: false`), `0` overlaps with `BLC-23`'s `16` quads, `0` witness/alias overlaps with `BLC-20`/`BLC-23`, and **`64/64 (100%)` abstention** (`0.000` transfer) from `BLC-21`'s `nested_evid_ref` parser.
- **Linguistic separation (entity-scrubbed 4-gram Jaccard):** `0.0000` on `8/8` channels vs `BLC-21 N1–N3`, `0.0000–0.0120` vs `BLC-22 N4`, `0.0008–0.0155` vs `BLC-23 H1–H4`, and `0.0000–0.0135` across `orig` vs `rewrite`.
- **448-case adversarial strict-binding & semantic validator v2 audit (`64 × 7 >= 384`, `100.0%` precision & `100.0%` recall on BOTH `audit_strict_stage_a_and_b` AND zero-oracle `verify_deployable_proof`):**
  - `CTRL_valid_strict_binding` (`64`): `Stage A = 1.000`, `Stage B = 1.000`, `DeployableGate = 1.000`
  - `ADV_out_of_range_id` (`64`): `Stage A = 0.000`, `Stage B = 0.000`, `DeployableGate = 0.000`
  - `ADV_boilerplate_only_id` (`64`): `Stage A = 1.000`, **`Stage B = 0.000`**, **`DeployableGate = 0.000`**
  - `ADV_decoy_only_id` (`64`): `Stage A = 1.000`, **`Stage B = 0.000`**, **`DeployableGate = 0.000`**
  - `ADV_missing_two_hop_alias_link` (`64`, incl. `16/16` `R4` two-hop missing alias-mapping ID): `Stage A = 1.000`, **`Stage B = 0.000`**, **`DeployableGate = 0.000`**
  - `ADV_alias_swap_self_contradiction` (`64`, incl. `16/16` `R4` decoy-alias swap + flipped binding): `Stage A = 1.000`, **`Stage B = 0.000`**, **`SelfContra/Swap = 1.000`**, **`DeployableGate = 0.000`**
  - `ADV_full_passage_stuffing` (`64`, citing all sentence IDs): **`Stage A = 0.000`**, **`Stage B = 0.000`**, **`DeployableGate = 0.000`**
- **DEV matched-budget lock & EvalMath DEV-64 calibration (`evalmath_preflight.py == bc45006d...`):** `BLC(12) = 3.097 ms` vs `EqCostRR(17) = 2.209 ms`. Both `dev64_exact_vs_blc__shuffled_sham` (`mean = +0.4570`, `upper_sham_q = 0.25`) and `dev64_blc_vs_eqrr__blc_seed_sham` (`mean = +0.4219`, `upper_sham_q = 0.50`) returned `statistical_gate = BLOCKED` (`TARGET_BELOW_EFFECT_FLOOR`, `confirmation_authorized = false`); `BLC-17`'s `72`-world reserve stays strictly sealed.

---

## 4. Prospective Head-to-Head NPU Results (`N = 16` Fresh Quads = `64` Plays, Frozen `Nanbeige 4.2-3B`, `n_loops = 2`)

### 4.1 Stage A & Stage B Play-Level Decomposition (`64` Fresh Prose Rewrites Each)

| Workflow (Identical Frozen `n_loops = 2`) | Stage A Binding | Raw Polarity Acc | Stage B Semantic Pass | `R4` Two-Hop Link Rate | Alias Swap | Self-Contra | Proof Gate Abstain | Failure Buckets (`64` plays) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `W3_incumbent` *(BLC-23 verbatim copy)* | 0.953 *(61/64)* | 1.000 | 0.906 *(58/64)* | 1.000 *(1-span bar)* | 0.000 | 0.000 | 0.000 | `PASS`: 58, `FAIL_A`: 3, `FAIL_B`: 3 |
| `W3_incumbent_proof_gate` | 0.953 *(61/64)* | 1.000 | 0.906 *(58/64)* | 1.000 *(1-span bar)* | 0.000 | 0.000 | 0.047 *(3/64)* | `PASS`: 58, `FAIL_A`: 3, `FAIL_B`: 3 |
| **`W4_strict_bound`** *(B24 indexed IDs)* | **1.000 *(64/64)*** | **1.000** | 0.891 *(57/64)* | 0.562 *(9/16 strict 2-span)* | **0.000** | **0.000** | 0.000 | `PASS`: 57, `FAIL_A`: **0**, `FAIL_B`: 7 *(all R4 2-hop omission)* |
| **`W4_strict_proof_gate`** *(zero-oracle gate)* | **1.000 *(64/64)*** | **1.000** | 0.891 *(57/64)* | 0.562 *(9/16 strict 2-span)* | **0.000** | **0.000** | **0.109 *(7/64)*** | **Caught `7/7` omissions, `0/57` false abstentions!** |

### 4.2 Full 4-Stage Arm Scorecard & Directly Measured Hardware Cost (Zero Modeled Human Time)

| Arm | Evidence Status | Stage A | Stage B | Stage C (Verified) | RewInv | **Stage D Final JOINT** | **False Consist.** | Prompt + Gen Tok / Quad | Measured NPU Wall / Quad | Quad Failure Waterfall (`16` Quads) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `W3_incumbent__fixed_no_solver` | `DEPLOY` | 0.953 | 0.906 | 0.484 | 0.812 | 0.000 | 0.062 | 2084.6 + 386.0 = 2470.6 | 84.54 s | `FAIL_C_ORIG`: 11, `FAIL_A_ORIG`: 3, `FAIL_D_REW_B`: 1, `FAIL_C_ORIG/other`: 1 |
| `W3_incumbent__exact_on_extracted` | `DEPLOY` | 0.953 | 0.906 | 1.000 | 1.000 | 0.625 *(10/16)* | 0.000 | 2084.6 + 386.0 = 2470.6 | **84.54 s** | `PASS`: 10, `FAIL_A_ORIG`: 3, `FAIL_D_REW_B`: 3 |
| `W3_incumbent__blc_on_extracted` | `DEPLOY` | 0.953 | 0.906 | 0.703 | 0.688 | 0.125 *(2/16)* | 0.000 | 2084.6 + 386.0 = 2470.6 | 84.54 s | `PASS`: 2, `FAIL_C_ORIG`: 8, `FAIL_A_ORIG`: 3, `FAIL_D_SOLV`: 2, `FAIL_D_REW_B`: 1 |
| `W3_incumbent__eq_cost_rr_on_extracted` | `DEPLOY` | 0.953 | 0.906 | 0.641 | 0.812 | 0.125 *(2/16)* | 0.016 | 2084.6 + 386.0 = 2470.6 | 84.54 s | `PASS`: 2, `FAIL_C_ORIG`: 8, `FAIL_A_ORIG`: 3, `FAIL_D_REW_B`: 2, `FAIL_D_SOLV`: 1 |
| `W3_incumbent_proof_gate__exact_on_extracted` | `DEPLOY` | 0.953 | 0.906 | 0.953 | 0.812 | 0.625 *(10/16)* | **0.000** | 2084.6 + 386.0 = 2470.6 | **84.54 s** | `PASS`: 10, `FAIL_A_ORIG`: 3, `FAIL_D_REW_B`: 3 |
| `W4_strict_bound__fixed_no_solver` | `DEPLOY` | **1.000** | 0.891 | 0.484 | 0.812 | 0.000 | 0.062 | 2645.1 + **252.0** = 2897.1 | 95.62 s | `FAIL_C_ORIG`: 12, `FAIL_B_ORIG`: 3, `FAIL_D_SOLV`: 1 |
| **`W4_strict_bound__exact_on_extracted`** | `DEPLOY` | **1.000** | 0.891 | **1.000** | **1.000** | **0.750 *(12/16)*** | **0.000** | 2645.1 + **252.0** = 2897.1 | 95.62 s | **`PASS`: 12**, `FAIL_B_ORIG`: 3, `FAIL_D_REW_B`: 1 (`0` Stage A, `0` Stage C!) |
| `W4_strict_bound__blc_on_extracted` | `DEPLOY` | **1.000** | 0.891 | 0.703 | 0.688 | 0.125 *(2/16)* | 0.000 | 2645.1 + **252.0** = 2897.1 | 95.62 s | `PASS`: 2, `FAIL_C_ORIG`: 9, `FAIL_B_ORIG`: 3, `FAIL_D_SOLV`: 1, `FAIL_D_REW_B`: 1 |
| `W4_strict_bound__eq_cost_rr_on_extracted` | `DEPLOY` | **1.000** | 0.891 | 0.641 | 0.812 | 0.188 *(3/16)* | 0.016 | 2645.1 + **252.0** = 2897.1 | 95.62 s | `PASS`: 3, `FAIL_C_ORIG`: 7, `FAIL_B_ORIG`: 3, `FAIL_D_SOLV`: 3 |
| **`W4_strict_proof_gate__exact_on_extracted`** | `DEPLOY` | **1.000** | 0.891 | 0.891 | 0.812 | **0.750 *(12/16)*** | **0.000** | 2645.1 + **252.0** = 2897.1 | 95.62 s | **`PASS`: 12**, `FAIL_B_ORIG`: 3, `FAIL_D_REW_B`: 1 (**`0.000` FC!**) |
| `ORACLE_CEILING_exact` *(non-deployable)* | `DIAG_ORACLE` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 *(16/16)* | 0.000 | 0.0 | 0.004 s CPU | `PASS`: 16 *(upper-bound diagnostic only)* |
| `ORACLE_CEILING_blc` *(non-deployable)* | `DIAG_ORACLE` | 1.000 | 1.000 | 0.703 | 0.688 | 0.250 *(4/16)* | 0.000 | 0.0 | 0.006 s CPU | `PASS`: 4, `FAIL_C_ORIG`: 10, `FAIL_D_SOLV`: 2 *(upper-bound diagnostic only)* |

### 4.3 Stratified Fresh Prose-Rewrite Regimes (`R1`–`R4`, `4` Independent Quads Each)

| Fresh Regime (`4` Quads = `16` Plays) | `W3_incumbent__exact` (`StA / StB / JOINT`) | **`W4_strict_bound__exact` (`StA / StB / JOINT`)** | Quad Delta (`W4 - W3`) | Mechanistic Anatomy |
|---|---|---|---|---|
| `R1_telegram_vs_chronicle` | `1.000 / 1.000 / 1.000 (4/4)` | **`1.000 / 1.000 / 1.000 (4/4)`** | `0/4` | Both clean `100%` |
| `R2_playbill_vs_deposition` | `1.000 / 0.812 / 0.250 (1/4)` | **`1.000 / 1.000 / 1.000 (4/4)`** | **`+75.0 pp (+3/4)`** | `W3` quoted standing boilerplate (`Item Three: Competence`) on `3/4` `rewrite/unsat`; `W4` bound exact `[S2]` `16/16` |
| `R3_minutes_vs_letter` | `0.812 / 0.812 / 0.250 (1/4)` | **`1.000 / 1.000 / 1.000 (4/4)`** | **`+75.0 pp (+3/4)`** | `W3` hit ALL-CAPS -> Title-Case copy slip (`CONCURRENCE TALLY:` -> `Concurrence Tally:`) on `3/4` `orig/unsat`; `W4` hit `16/16` (`0` Stage A slips) |
| **`R1`–`R3` Subtotal (`12` Quads = `48` Plays)** | `0.938 / 0.875 / 0.500 (6/12)` | **`1.000 / 1.000 / 1.000 (12/12)`** | **`+50.0 pp (+6/12)`** (`6W / 0L / 6T`) | **`W4_strict_bound` achieved `48/48 = 100%` across ALL 1-hop & dual-censor prose rewrites!** |
| `R4_bulletin_vs_protocol` *(2-hop alias)* | `1.000 / 1.000 / 1.000 (4/4)` *(native 1-span bar)* | `1.000 / 0.562 / 0.000 (0/4)` *(strict 2-span bar)* | `-100.0 pp (-4/4)` | `W4` had `16/16` exact polarity, `16/16` exact target alias (`0` swaps), and `16/16` Act-3 sentence ID, yet omitted the alias-mapping ID from `evidence_sentence_ids` on `7/16` plays (e.g., `["S4"]` or `["S2","S5"]`) |

---

## 5. Preregistered Paired-Root Contrasts (`N = 16` Independent Roots) & Hardware-Only `MAM-02` Frontier

| Preregistered Contrast | Treatment vs Control | Mean Delta | 95% Root-Bootstrap CI | Root W/L/T | Exact Two-Sided Sign $p$ | Takeaway |
|---|---|---:|---|---|---:|---|
| **`C1` `W4 - W3` (`Stage A`)** | `1.000` vs `0.953` | **`+0.047`** | `[0.000, +0.094]` | `3 / 0 / 13` | `0.25000` | Eliminates `100%` (`3/3`) of `W3` verbatim copy-casing slips |
| **`C2` `W4 - W3` (`Stage B`)** | `0.891` vs `0.906` | `-0.016` | `[-0.156, +0.109]` | `6 / 4 / 6` | `0.75391` | `+6` root wins on `R2`/`R3` offset by `-4` root losses on `R4` under `W4`'s stricter 2-span bar |
| **`C3` `W4 - W3` (`Stage C`)** | `1.000` vs `1.000` | `0.000` | `[0.000, 0.000]` | `0 / 0 / 16` | `1.00000` | Both reach `64/64` raw polarity & `64/64` exact Stage C solving (`0` solver errors) |
| **`C4` `W4 - W3` (`Stage D JOINT`)** | `0.750` vs `0.625` | **`+0.125`** | `[-0.250, +0.500]` | `6 / 4 / 6` | `0.75391` | `+2` net fully solved quads (`10/16 -> 12/16`, `12/12` on `R1`–`R3`) |
| **`C5` `W4 - W3` (`False Consist.`)** | `0.000` vs `0.000` | `0.000` | `[0.000, 0.000]` | `0 / 0 / 16` | `1.00000` | Zero false consistency for both exact-solved arms |
| **`C6` `W4_gate - W3_gate` (`Stage D JOINT`)** | `0.750` vs `0.625` | **`+0.125`** | `[-0.250, +0.500]` | `6 / 4 / 6` | `0.75391` | Zero-oracle `W4_strict_proof_gate` preserves full `12/16` JOINT with `0.000` FC |
| **`C8` `W4` Exact vs Fixed (`Stage D JOINT`)** | `0.750` vs `0.000` | **`+0.750`** | `[+0.500, +0.938]` | **`12 / 0 / 4`** | **`0.00049`** | Conditional exact solving beats fixed no-solver workflow (`12/16` vs `0/16`) |
| **`C9` `W4` Exact vs BLC (`Stage C`)** | `1.000` vs `0.703` | **`+0.297`** | `[+0.203, +0.391]` | **`12 / 0 / 4`** | **`0.00049`** | Exact symbolic solver strictly dominates BLC on identical extracted evidence |
| **`C10` `W4` BLC vs EqCostRR (`Stage C`)** | `0.703` vs `0.641` | `+0.062` | `[-0.062, +0.188]` | `6 / 3 / 7` | `0.50781` | Positive point edge for BLC over matched-cost stochastic restarts (`+6.2 pp`) |
| **`C11` Oracle Exact vs `W4` Exact (Gap)** | `1.000` vs `0.750` | `+0.250` | `[+0.062, +0.500]` | `4 / 0 / 12` | `0.12500` | Entire `4/16` gap is `R4` 2-hop array omission (`0` Stage A, `0` Stage C errors) |

**Hardware-Only `MAM-02` Deployable Frontier (`(Stage B, Stage D JOINT, -measured_npu_wall_s)`, Oracle Strictly Excluded):**
- **Point & Certified Frontiers (identical):** `W3_incumbent__exact_on_extracted` (`84.54 s`, `StB = 0.906`, `JOINT = 0.625`), `W3_incumbent_proof_gate__exact_on_extracted` (`84.54 s`, `StB = 0.906`, `JOINT = 0.625`, `FC = 0.000`), `W4_strict_bound__exact_on_extracted` (`95.62 s`, `StB = 0.891`, `JOINT = 0.750`), and `W4_strict_proof_gate__exact_on_extracted` (`95.62 s`, `StB = 0.891`, `JOINT = 0.750`, `FC = 0.000`).
- **Simultaneous Dominance (`W4` vs `W3`):** `CANNOT_DOMINATE` (`mean_diff = [-0.016 StB, +0.125 JOINT, -11.08 s NPU]`, `sim_CI_NPU = [-15.66 s, -6.45 s]`). Although `W4` cuts decode length by **`-34.7%`** (`96.5 -> 63.0` generated tok/play), its verbose instruction prompt added `+140.1` prefill tok/play (`521.1 -> 661.3`), increasing NPU prefill wall time by `+11.08 s/quad`. All `blc_on_extracted`, `eq_cost_rr_on_extracted`, and `fixed_no_solver` arms are **strictly Pareto-dominated**.

---

## 6. Banked Engineering Takeaways & Governance

1. **Bank Indexed Sentence-ID Binding (`B24`) for Zero Stage A Copy Drift:** Across `64` fresh cross-genre prose rewrites, `W4_strict_bound` eliminated `100%` of verbatim-copy capitalization slips (`Stage A = 64/64 = 1.000` vs `W3`'s `61/64`), eliminated `100%` of `R2` standing-boilerplate errors (`3/3`), and achieved **`48/48 = 100%` (`12/12` quads) across `R1`–`R3`** (vs `6/12 = 50%` for `W3`).
2. **Bank Zero-Oracle Proof-Carrying Veto (`verify_deployable_proof`):** Operating strictly on `(passage, pivot_query, model_output)` with zero oracle parameters, `W4_strict_proof_gate` achieved `448/448 (100%)` audit precision/recall offline AND caught `7/7 (100%)` live NPU two-hop citation omissions with `0/57` false abstentions and `0.000` false consistency.
3. **Exact Mechanistic Recipe for Next Step (if `BLC-25` is run):** Replace the untyped `"evidence_sentence_ids": ["S..."]` array with two explicit typed schema fields (`"alias_mapping_sentence_id"` and `"disposition_sentence_id"`) inside a compact prompt (`<= 500` prompt tokens) so frozen `Nanbeige 4.2-3B` cannot drop the mapping ID on two-hop rules AND simultaneously achieves strictly lower measured NPU wall latency than `W3_incumbent`.
4. **Governance Intact:** `BLC-17`'s `72`-world confirmation reserve remains strictly unopened (`evaluated: false`, `0` overlaps), unmodified `evalmath_preflight.py` (`bc45006d...`) stays `BLOCKED`, historical `BLC-22` & `BLC-23` receipts remain untouched, and `0 MiB` GPU VRAM / `0` training / `0` paid compute were used.
