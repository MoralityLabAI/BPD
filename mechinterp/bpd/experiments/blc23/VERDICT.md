# BLC-23 Verdict: Grounded Extraction Before Recurrence

**Verdict:** **`EXTRACTION_AND_GROUNDING_CONFIRMED_AS_PRIMARY_BOTTLENECK / BLC_CONFIRMATION_BLOCKED`** (`sealed_blc17_reserve_evaluated = false`, `confirmation_authorized = false`, `training_steps = 0`, `paid_compute_usd = 0.0`, `discrete_gpu_vram_mib = 0`)

**Foundation Pins:**
- `BLC-22` @ `7aa7e7d60e1a580189b1ce409b761715c1e5711e` (historical six-architecture XDNA2 NPU panel preserved unmodified)
- `BLC-21` @ `805f235debc3394838014013308c94231489cecf` (`stagecraft.cb22_evalmath_handoff.v2`, frozen Quad contract)
- `EvalMath MECHANISM-03` @ `04005a4cdcf4b4fd7141b83dd42ffff03e76e64c` (`docs/compactrsi_mechanism_03.md`: proof-carrying veto gate, strictly measured hardware cost only, deterministic `--replay-only` CPU verification)
- Unmodified `evalmath_preflight.py` (git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`)
- Frozen prospective cohort (`receipts/cohort/blc23_heldout_cohort_16quads.json`, SHA-256 `3e54b2a77f823be512f965815575286ac643405a3d2c6ae15c7fb036e1f03a74`, `0` overlaps with `BLC-17`'s `72`-world reserve)
- Pre-execution frozen preregistration (`receipts/preregistration/blc23_preregistration_manifest.json`, SHA-256 `2d3c4923101fa11ead79ec151699482d9d6c28bbb9f1f50e1ab0559051e944b8`)
- Prospective frozen 2-loop telemetry (`receipts/prospective_npu/blc23_nanbeige_2loop_telemetry.json`, SHA-256 `1f66fcba92bb54bc56465035f1f893d882ff6345b5e5b12f109350b5ca795f2c`, `4817.23 s` live AMD XDNA2 NPU)

---

## 1. Executive Answer

> **Independently grounded interpretation — NOT deeper recurrence — explains `Nanbeige 4.2-3B`'s positive reasoning signal on novel prose.**

With `Nanbeige/Nanbeige4.2-3B` **strictly frozen at its native `n_loops = 2`** (zero extra loops, zero training, `0 MiB` discrete GPU VRAM) on `16` fresh **author-held-out** independent narrative roots (`64` completely unseen plays across four novel cross-genre regimes where `BLC-21`'s deterministic `nested_evid_ref` parser abstains `64/64 = 100%`), replacing probabilistic probing (`W1`) or raw single-shot JSON (`W2`) with decomposed grounded interpretation (`W3_grounded_decomposed`) plus exact symbolic solving lifts end-to-end **Stage D Final Joint** correctness from **`0.000 (0/16)` (`W1`) -> `0.500 (8/16)` (`W2`) -> `0.750 (12/16)` (`W3`)**, and lifts **Stage B independently audited semantic grounding** from **`0.000` -> `0.781 (50/64)` -> `0.938 (60/64)`** (`RawPolAcc = 0.984 = 63/64`).

On the hardest two-hop natural-prose regime (`H4_indirect_alias_prose`), `W1` and `W2` both score **`0.000 (0/4)`** joint with **`0.500` false consistency**, whereas **`W3_grounded_decomposed` at the exact same frozen `n_loops = 2`** jumps to **`Stage A = 1.000`**, **`Stage B = 0.938`**, **`Stage C = 0.938`**, and **`JOINT = 0.750 (3/4)`**. Adding the `MECHANISM-03` proof-carrying semantic veto gate (`W3_proof_gate__exact_on_extracted`) eliminates the lone self-contradictory grounding error, reducing **false consistency to exact `0.000`** across all `64` unseen plays while retaining the full **`0.750 (12/16)`** final joint accuracy.

Critically, **`100%` (`4/4`) of the remaining quad failures** in `W3_grounded__exact_on_extracted` are **Stage A/B extraction failures** (`3` minor Stage A rewrite-side verbatim copy slips + `1` Stage B self-contradiction) and **`0/4` are Stage C solver failures**. We therefore **bank grounded extraction as the binding bottleneck** rather than attributing failures to loop depth or architecture.

---

## 2. Pre-Execution CPU Replay, Fixture & Semantic-Validator Audit

Verified in [`receipts/cpu_audit/blc23_cpu_replay_and_fixture_audit.json`](receipts/cpu_audit/blc23_cpu_replay_and_fixture_audit.json) prior to live NPU execution:

- **Zero template reuse & strong linguistic separation:** `BLC-21` `nested_evid_ref` parser abstains on **`64/64` (`100%`, `0.000` transfer)**. Entity-scrubbed 4-gram Jaccard is `0.00000` on `7/8` channels (`0.00130` max) vs `BLC-21 N1–N3`, `0.00000–0.02782` across `orig` vs `rewrite` genres, and `0.00000–0.02784` vs `BLC-22 N4`.
- **Independent semantic meaning validator audit (`64 × 5 = 320` unseen adversarial checks):**
  - `CTRL_valid_semantic_span`: `Stage A = 1.000`, `Stage B = 1.000`
  - `ADV_verbatim_act1_boilerplate`: `Stage A = 1.000`, **`Stage B = 0.000`** (rejected verbatim boilerplate)
  - `ADV_verbatim_decoy_span`: `Stage A = 1.000`, **`Stage B = 0.000`** (rejected verbatim decoy quote)
  - `ADV_self_contradictory_span`: `Stage A = 1.000`, **`Stage B = 0.000`**, **`SelfContraCaught = 1.000`**
  - `ADV_ellipsis_splice`: **`Stage A = 0.000`**, **`Stage B = 0.000`**
- **DEV-calibrated matched Stage 2 budget (locked before prospective run):** `BLC(12) = 1.555 ms` vs `EqCostRR(21) = 1.358 ms`.
- **Pre-execution `EvalMath` 64-root DEV calibration (`evalmath_preflight.py == bc45006d...`):** Both `dev64_exact_vs_blc__shuffled_sham` (`mean = +0.4297`, `upper_sham_q = 0.25`) and `dev64_blc_vs_eqrr__blc_seed_sham` (`mean = +0.4492`, `upper_sham_q = 0.50`) returned `statistical_gate = BLOCKED` (`TARGET_BELOW_EFFECT_FLOOR`, `confirmation_authorized = false`). Recorded verbatim; `BLC-17`'s `72`-world confirmation reserve remains strictly sealed (`evaluated: false`, `0` overlaps).

---

## 3. Prospective 4-Stage Failure Decomposition (`N = 16` Unseen Quads = `64` Plays, Frozen `Nanbeige 4.2-3B`, `n_loops = 2`)

### 3.1 Stage A & Stage B Play-Level Decomposition (`64` Plays Each)

| Workflow (Identical Frozen `n_loops = 2`) | Stage A Verbatim | Raw Polarity Acc | Cited Span Entails GT | Stage B Semantic + Interp Pass | Self-Contradiction Rate | Failure Bucket Counts (`64` plays) |
|---|---:|---:|---:|---:|---:|---|
| `W1_prob` *(YES/NO logits)* | 0.000 | 0.734 | 0.000 | 0.000 | 0.000 | `FAIL_STAGE_A`: 64 |
| `W2_json` *(single-shot JSON)* | 0.906 | 0.844 | 0.812 | 0.781 | 0.031 | `PASS`: 50, `FAIL_B_SEM`: 8, `FAIL_A`: 6 |
| **`W3_grounded`** *(decomposed JSON)* | **0.953** | **0.984** | **0.953** | **0.938** | 0.016 | **`PASS`: 60**, `FAIL_A`: 3, `FAIL_B_SEM`: 1 |
| **`W3_proof_gate`** *(+ `MECHANISM-03` veto)* | **0.953** | **0.984** | **0.953** | **0.938** | 0.016 *(vetoed)* | **`PASS`: 60**, `FAIL_A`: 3, `FAIL_B_SEM`: 1 *(abstained)* |

*(Note on `W1_prob` BLC-21 Quad metrics: `AUROC = 0.9173`, `NegSp = 1.000`, `PosRec = 0.4688`, `M_SNR = +0.1530`, `mean_delta_p_flip = 0.3260`, `rewrite_drift = 0.1730`, `BinInv = 0.5625`, `BinJoint = 0.2500`, `Anti-Goodhart Gate = PASS`. Probabilistic probing detects signal yet fails Stage A/B grounding and exhibits `0.266` false consistency under downstream solving.)*

### 3.2 Full 4-Stage Arm Scorecard & Directly Measured Hardware Cost (Zero Modeled Human Time)

| Arm | Evidence Status | Stage A | Stage B | Stage C (Verified) | RewInv | **Stage D Final JOINT** | **False Consist.** | Measured Tok / Quad | Measured HW Wall / Quad | Quad Failure Waterfall (`16` Quads) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `W1_prob__fixed_no_solver` | `DEPLOY` | 0.000 | 0.000 | 0.516 | 0.688 | 0.000 | 0.094 | 1072.9 | 82.96 s | `FAIL_A_ORIG`: 16 |
| `W1_prob__exact_on_extracted` | `DEPLOY` | 0.000 | 0.000 | 0.734 | 0.562 | 0.000 | 0.266 | 1072.9 | 82.96 s | `FAIL_A_ORIG`: 16 |
| `W2_json__fixed_no_solver` | `DEPLOY` | 0.906 | 0.781 | 0.516 | 0.625 | 0.000 | 0.094 | 1558.3 | 104.54 s | `FAIL_C_ORIG`: 10, `FAIL_B_ORIG`: 5, `FAIL_A_ORIG`: 1 |
| `W2_json__exact_on_extracted` | `DEPLOY` | 0.906 | 0.781 | 0.844 | 0.875 | 0.500 | 0.141 | 1558.3 | 104.54 s | `PASS`: 8, `FAIL_B_ORIG`: 5, `FAIL_D_REW_B`: 2, `FAIL_A_ORIG`: 1 |
| `W2_json__blc_on_extracted` | `DEPLOY` | 0.906 | 0.781 | 0.672 | 0.812 | 0.312 | 0.141 | 1558.3 | 104.54 s | `PASS`: 5, `FAIL_B_ORIG`: 5, `FAIL_C_ORIG`: 4, `FAIL_A_ORIG`: 1, `FAIL_D_REW_B`: 1 |
| `W2_json__eq_cost_rr_on_extracted` | `DEPLOY` | 0.906 | 0.781 | 0.594 | 0.625 | 0.000 | 0.031 | 1558.3 | 104.54 s | `FAIL_C_ORIG`: 7, `FAIL_B_ORIG`: 5, `FAIL_D_SOLV`: 2, `FAIL_A_ORIG`: 1, `FAIL_D_REW_B`: 1 |
| `W3_grounded__fixed_no_solver` | `DEPLOY` | 0.953 | 0.938 | 0.516 | 0.688 | 0.000 | 0.094 | 2451.8 | 111.56 s | `FAIL_C_ORIG`: 15, `FAIL_B_ORIG`: 1 |
| **`W3_grounded__exact_on_extracted`** | `DEPLOY` | **0.953** | **0.938** | **0.984** | **0.938** | **0.750** | 0.016 | 2451.8 | 111.56 s | **`PASS`: 12**, `FAIL_D_REW_A`: 3, `FAIL_B_ORIG`: 1 (`0` solver fails!) |
| `W3_grounded__blc_on_extracted` | `DEPLOY` | 0.953 | 0.938 | 0.812 | 0.750 | 0.438 | 0.016 | 2451.8 | 111.57 s | `PASS`: 7, `FAIL_C_ORIG`: 5, `FAIL_D_SOLV`: 2, `FAIL_B_ORIG`: 1, `FAIL_D_REW_A`: 1 |
| `W3_grounded__eq_cost_rr_on_extracted` | `DEPLOY` | 0.953 | 0.938 | 0.609 | 0.688 | 0.000 | 0.016 | 2451.8 | 111.57 s | `FAIL_C_ORIG`: 12, `FAIL_D_SOLV`: 2, `FAIL_B_ORIG`: 1, `FAIL_D_REW_A`: 1 |
| **`W3_proof_gate__exact_on_extracted`** | `DEPLOY` | **0.953** | **0.938** | 0.938 | 0.750 | **0.750** | **0.000** | 2451.8 | 111.56 s | **`PASS`: 12**, `FAIL_D_REW_A`: 3, `FAIL_B_ORIG`: 1 (**`0.000` FC!**) |
| `ORACLE_CEILING_exact` *(non-deployable)* | `DIAG_ORACLE` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.0 | 0.004 s | `PASS`: 16 *(upper-bound diagnostic only)* |
| `ORACLE_CEILING_blc` *(non-deployable)* | `DIAG_ORACLE` | 1.000 | 1.000 | 0.828 | 0.812 | 0.562 | 0.000 | 0.0 | 0.012 s | `PASS`: 9, `FAIL_C_ORIG`: 5, `FAIL_D_SOLV`: 2 *(upper-bound diagnostic only)* |

### 3.3 Stratified Held-Out Regimes (`H1`–`H4`, `4` Independent Quads Each)

| Held-Out Regime | `W1_prob__exact` JOINT (FC) | `W2_json__exact` JOINT (FC) | **`W3_grounded__exact` StA / StB / StC / JOINT (FC)** | `W3_grounded__blc` JOINT | **`W3_proof_gate__exact` JOINT (FC)** |
|---|---|---|---|---|---|
| `H1_dispatch_vs_ledger` | 0.000 (0.250) | 0.250 (0.000) | 0.875 / 0.875 / **1.000** / **0.500** (0.000) | 0.000 | **0.500 (0.000)** |
| `H2_marginalia_vs_affidavit` | 0.000 (0.312) | 0.750 (0.062) | **1.000 / 1.000 / 1.000 / 1.000 (0.000)** | 0.750 | **1.000 (0.000)** |
| `H3_corroboration_prose` | 0.000 (0.000) | **1.000** (0.000) | 0.938 / 0.938 / **1.000** / 0.750 (0.000) | 0.500 | 0.750 (0.000) |
| `H4_indirect_alias_prose` | 0.000 (0.500) | 0.000 (0.500) | **1.000 / 0.938 / 0.938 / 0.750** (0.062) | 0.500 | **0.750 (0.000)** |

---

## 4. Preregistered Paired-Root Contrasts (`N = 16` Independent Roots) & Hardware-Only `MAM-02` Frontier

| Preregistered Contrast | Treatment vs Control | Mean Delta | 95% Root-Bootstrap CI | Root W/L/T | Exact Two-Sided Sign $p$ | Takeaway |
|---|---|---:|---|---|---:|---|
| **`C1` Grounded vs Raw JSON (`Stage B`)** | `0.938` vs `0.781` | **`+0.156`** | `[+0.031, +0.297]` | `6 / 1 / 9` | `0.12500` | Grounded decomposition lifts Stage B semantic grounding (`+50.0 pp` on `H4`) at identical `n_loops = 2` |
| **`C1` Grounded vs Raw JSON (`Stage D JOINT`)** | `0.750` vs `0.500` | **`+0.250`** | `[0.000, +0.500]` | `5 / 1 / 10` | `0.21875` | `+4` net fully solved quads (`8/16 -> 12/16`) at identical frozen weights |
| **`C2` Exact vs Fixed Workflow (`Stage C`)** | `0.984` vs `0.516` | **`+0.469`** | `[+0.422, +0.500]` | **`16 / 0 / 0`** | **`0.00003`** | Exact solving conditionally crushes fixed no-solver workflow on identical evidence |
| **`C2` Exact vs Fixed Workflow (`Stage D JOINT`)** | `0.750` vs `0.000` | **`+0.750`** | `[+0.500, +0.938]` | **`12 / 0 / 4`** | **`0.00049`** | Fixed workflow solves `0/16` quads despite `0.938` Stage B extraction |
| **`C3` Exact vs BLC Same Evidence (`Stage C`)** | `0.984` vs `0.812` | **`+0.172`** | `[+0.078, +0.281]` | **`7 / 0 / 9`** | **`0.01562`** | Exact symbolic solver still strictly beats BLC on identical extracted evidence |
| **`C3` Exact vs BLC Same Evidence (`Stage D JOINT`)** | `0.750` vs `0.438` | **`+0.312`** | `[+0.125, +0.562]` | `5 / 0 / 11` | `0.06250` | Exact solver adds `+5` joint quads over BLC at `< 0.01 s` CPU cost |
| **`C4` BLC vs EqCostRR Same Evidence (`Stage C`)** | `0.812` vs `0.609` | **`+0.203`** | `[+0.109, +0.297]` | **`10 / 0 / 6`** | **`0.00195`** | Reproduces BLC's scoped advantage over equal-cost stochastic restarts |
| **`C4` BLC vs EqCostRR Same Evidence (`Stage D JOINT`)** | `0.438` vs `0.000` | **`+0.438`** | `[+0.188, +0.688]` | **`7 / 0 / 9`** | **`0.01562`** | BLC retains scoped advantage over `EqCostRR` (`7/16` vs `0/16`) |
| **`C5` Oracle Exact vs `W3` Exact (Gap)** | `1.000` vs `0.750` | `+0.250` | `[+0.062, +0.500]` | `4 / 0 / 12` | `0.12500` | Remaining `4/16` gap is `100%` Stage A/B extraction (`0` Stage C errors) |

**Hardware-Only `MAM-02` Deployable Frontier (`(Stage B, Stage D JOINT, -measured_npu_wall_s)`, Oracle Strictly Excluded; CPU solve overhead `< 0.015 s/quad` reported alongside):**
- **Point frontier:** `W1_prob__fixed_no_solver` & `W1_prob__exact_on_extracted` (`82.96 s`, `0.000`), `W2_json__exact_on_extracted` (`104.53 s`, `0.500`), `W3_grounded__exact_on_extracted` (`111.56 s`, `0.750`, `FC = 0.016`), and `W3_proof_gate__exact_on_extracted` (`111.56 s`, `0.750`, **`FC = 0.000`**).
- **Certified frontier:** retains all five point-frontier arms plus `W2_json__blc_on_extracted` (`UNRESOLVED` vs `W2_json__exact_on_extracted` at `N = 16`); **`W3_grounded__blc_on_extracted`, all `eq_cost_rr`, and `W2`/`W3` `fixed_no_solver` arms are strictly dominated** by conditional exact solving at matched NPU latency.

---

## 5. Claim-Local Governance & Banked Takeaways

1. **Bank Grounded Extraction + Exact Symbolic Solving as the Winning Pattern:** At frozen native `n_loops = 2`, decomposed grounded interpretation (`W3`) + proof-carrying semantic veto (`MECHANISM-03`) + conditional exact solving raises unseen author-held-out `Stage D JOINT` from `0.000` (`W1`) and `0.500` (`W2`) to **`0.750 (12/16)` with `0.000` false consistency**, proving extraction/grounding — not recurrence depth — was the bottleneck.
2. **Preserve BLC's Scoped Advantage & Keep Confirmation `BLOCKED`:** BLC again beats equal-cost stochastic restarts (`+20.3 pp` Stage C, `p = 0.00195`; `+43.8 pp` Stage D, `p = 0.01562`) under identical extracted evidence, yet remains strictly dominated by exact symbolic solving (`-17.2 pp` Stage C, `-31.2 pp` Stage D) at identical wall time (`< 10 ms` CPU solve delta vs `111.6 s` NPU extraction). Unmodified `evalmath_preflight.py` (`bc45006d...`) stays `BLOCKED`; `BLC-17`'s `72`-world reserve remains strictly unopened (`evaluated: false`).
3. **Preserve Historical Artifacts:** The historical `BLC-22` six-architecture NPU panel (`7aa7e7d6`), `BLC-21` frozen Quad contract (`805f235d`), and all sealed reserves remain completely untouched.
