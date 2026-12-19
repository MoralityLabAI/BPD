# BPD-CYBORG-02 Protocol: Freezing the 4-State Algorithm and Qualifying Per-Root Unlabeled Output-Encoding Calibration on Fresh Tied Roots

**Status:** Frozen prior to training or scoring any fresh tied roots.  
**Starting commit:** `d02a4a3d86b925e88168e59e073092e4202b703d` (`MoralityLabAI/BPD`, Draft PR `#428`, `BPD-CYBORG-01`; zero files under `research/bpd-cyborg-01/` or `research/lean_mechinterp/lvmi02/` modified; strictly separate from `#427`/`#429` untied 8D work).  
**Branch:** `research/bpd-cyborg-02-output-encoding`  
**Evidence classification:** **Fresh development roots only** (`fresh_seeds = [301..364]`, `n = 64` independent tied 3-visit `v1_causal_iit` roots, strictly disjoint from LVMI-02 `[0, 1]`, `[10..17]`, `[101..112]` and untied `[201..224]`; all `64/64` retained in ITT). **No confirmation cohort** (`heldout_sealed = false`, `confirmation_authorized = false`, `pilot_from_development_only = true`).

---

## 1. Scientific Question & Motivation

In `BPD-CYBORG-01` (`#428`), a frozen 152-int 4-state deterministic FSM (`bounded_fsm`, extracted with zero oracle labels from LVMI-02 fit roots `[10..17]`) replaced the full 24D persistent block (`full_bundle_24d`, 0% native complement leakage) and preserved `100.0%` of the complete reversible signature on `8/12` exposed `tied` dev roots at Visit 3 with zero retuning, while `3/12` roots (`102, 106, 110`) collapsed to `0.0%` solely because their frozen native readout head misclassified 1 of the 4 shared population output prototypes (`E24`). Across all `12` roots, Visit 2 averaged `70.83%` and Visit 3 averaged `71.09%`, failing full-preservation gates (`G1 >= 80%`, `G4 reset >= 90%`).

This study tests whether **freezing the shared 4-state algorithm (all 48 transition rules + 8 input centroids from `#428`) and calibrating ONLY the 4 output prototype vectors (`4 × 24 = 96` ints) per root on separate, unlabeled prefixes** rescues those failures on **fresh tied roots** while keeping the entire native model and readout head frozen.

---

## 2. Strictly Disjoint, Label-Free Per-Root Output Calibration

- **Frozen algorithm (NEVER refitted):**
  - `centroids_2d_int` (`4 × 2 = 8` ints) and `transition_table` (`4 × 12 = 48` 2-bit rules) loaded verbatim from `research/bpd-cyborg-01/results/fitted_artifacts/tied_artifacts.json` (SHA-pinned).
  - Native model weights and native readout head remain **100% frozen** on every root.
- **Strictly disjoint unlabeled calibration prefixes:**
  - Scored evaluation fixture (`PRIMARY_PREFIXES_32 × DEV_OPS`) uses `op1 ∈ DEV_REVERSIBLE_OPS`, `op2 ∈ DEV_REVERSIBLE_OPS`, and `op3 ∈ DEV_OPS = {ID, INC, DEC, ADD2, RST0, RST2}`.
  - Calibration uses **ONLY** `TRANSPORT_FIT_OPS = {REF0, REF1, REF2, REF3, RST1, RST3}` at Visit 1 and Visit 2 (and Visit 3 for the secondary V3-sep diagnostic): **zero overlap in `op1`, `op2`, `op3`, or prefixes, zero oracle state labels `(s0, s1, s2, s3)`, zero Visit-3 calls in primary calibration, and zero native readout-head queries!**
  - **Primary tiny budget (`N_cal = 16`, 4 samples/state spanning both nuisances):** `[(s0, (s0 + j) % 2, "REF0", op2) for s0 in 0..3 for j, op2 in enumerate(("REF0", "REF1", "REF2", "REF3"))]`.
  - **Budget sensitivity ladder:** `N_cal = 8` (2 samples/state: `op2 ∈ {"REF0", "REF1"}`, `nu = (s0 + j) % 2`) and `N_cal = 32` (8 samples/state: all 8 `(s0, nu)` × `op2 ∈ {"REF0", "REF1", "REF2", "REF3"}`).
- **Calibration algorithm (`calibrate_output_prototypes_unlabeled`):**
  1. Run the frozen fresh root's native Visit 1 and Visit 2 on each unlabeled calibration prefix to obtain `(h1, op2) -> h2_native`.
  2. Query ONLY the frozen `#428` FSM (`q_hat = fsm.next_state(h1[3][0:2], embed_op(op2)[3:7])`) to assign `flatten_persistent(h2_native)` to bucket `q_hat ∈ {0, 1, 2, 3}`.
  3. Set `proto_cal[q] = round_half_away(mean(bucket[q])) ∈ Z^24` (falling back to `shared_proto[q]` only if `bucket[q]` is empty, logged verbatim).
  4. **Primary arm (`fsm_cal_proto_v2_n16`):** Deploy this single calibrated 4-vector output table directly at **BOTH Visit 2 replacement AND Visit 3 direct transfer** (`full_bundle_24d`, 0% complement leakage).
  5. **Secondary V3 diagnostic (`fsm_cal_proto_v3_sep_n16`):** Same 16 disjoint prefixes stepped once more with `op3 = "REF0"` (`TRANSPORT_FIT_OPS`, zero labels, zero head queries) to calibrate a Visit-3-specific 4-vector output table.

---

## 3. Fresh Tied Roots, Controls, Scoring, and End-to-End Cost

- **Fresh tied roots (`n = 64`, `seeds = [301..364]`):** Trained via batched GPU exact-STE (`NVIDIA GeForce RTX 5080 Laptop GPU` under `vramorama`) using LVMI-02's exact `tied` `v1_causal_iit` recipe (`lr = 0.015`, `2400` cosine AdamW steps, `clean_batch = 128`, `v1_iit_batch = 96`, `aux_weight = 1.0`, `iit_weight = 2.0`, `grad_clip = 2.0`, `float64` STE, strictly independent per-root init, RNG streams, gradient clipping, and AdamW updates). Every exported exact-integer `model.json` is audited for `0` bit mismatches against `lvmi02/model.py`; all `64/64` roots retained in ITT.
- **Arms & hard controls (`full_bundle_24d`, 0% native complement flow, verified by weight-destruction unit test):**
  1. `intact` (native frozen block)
  2. `fsm_shared_proto` (exact `#428` baseline, `0` calibration)
  3. **`fsm_cal_proto_v2_n16` (PRIMARY CANDIDATE)** + `fsm_cal_proto_v2_n8` + `fsm_cal_proto_v2_n32`
  4. `fsm_cal_proto_v3_sep_n16` (Visit 3 secondary diagnostic)
  5. **`fsm_wrong_rules_cal_n16` (algorithmic-necessity control):** wrong transition table `T_wrong[q][op] = (T[q][op] + 1) % 4` calibrated by the **exact same** unlabeled `N_cal = 16` output-calibration procedure!
  6. **`fsm_cal_permuted_proto` (4 derangements of calibrated state prototypes):** verifies state-index alignment matters!
  7. **`matched_dose_shams` (4 exact integer `L2^2` coordinate derangements of `fsm_cal_proto_v2_n16`)** + `matched_random_write` (exact `L2^2`) + `zero` + `identity`.
- **Behavioral endpoints (scored at BOTH Visit 2 and Visit 3, plus counterfactual override on LVMI-02's 48 opposite + 16 same-state pairs):**
  - Complete simultaneous 4-op reversible signature (`rev_sim` on `PRIMARY_PREFIXES_32` and LVMI-02 16p parity subset),
  - Complete simultaneous reset correctness (`rst_sim` on `{RST0, RST2}`) + `reset_clean_to_wrong_rate`,
  - Clean-to-wrong reversible loss & same-state alternate-history corruption,
  - **Visit-3 failure-rescue rate:** exact fraction of `fsm_shared_proto` failing roots (and `0%` single-misread-state roots) rescued to `>= 90%` / `100%` by `fsm_cal_proto_v2_n16`.
- **End-to-end cost INCLUDING calibration:** Measure exact calibration wall-clock time (`CPU exact-integer` and `RTX 5080 CUDA`), per-trajectory deployment latency, amortized E2E latency & speedup at `N_infer ∈ {32, 100, 1000, 10000}`, and exact break-even horizon `N_break_even`.
- **Separate exposed `#428` sanity diagnostic (`seeds [101..112]`):** Kept strictly separate from the fresh `n = 64` cohort (`results/exposed_cyborg01_diagnostic.json`), verifying exact `#428` baseline parity and checking rescue of `#428`'s exact 3 Visit-3 zero-score roots (`102, 106, 110`).

---

## 4. Frozen Qualification Gates & EvalMath

All primary claims require the following gates on the `n = 64` fresh tied roots (ITT):
- **Q1 (Output calibration beats shared encoding at BOTH visits):** `fsm_cal_proto_v2_n16 − fsm_shared_proto > +10.0pp` (paired root mean, Holm `p < 0.05`) at BOTH Visit 2 and Visit 3.
- **Q2 (Full behavioral preservation & reset safety):** `fsm_cal_proto_v2_n16` clears `rev_sim >= 90.0%` AND `rst_sim >= 95.0%` (`reset_clean_to_wrong <= 3.0%`) at BOTH Visit 2 and Visit 3 (recovering the `#428` `G1`/`G4` failures!).
- **Q3 (Rescues Visit-3 single-misread-state failures):** Rescues `>= 75%` of `fsm_shared_proto` Visit-3 failing roots (`rev_sim < 0.90`) on fresh roots.
- **Q4 (Algorithmic necessity — beats wrong-rule calibration & shams):** `fsm_cal_proto_v2_n16` beats `fsm_wrong_rules_cal_n16`, `max(fsm_cal_permuted_proto)`, and `max_matched_sham` by `>= +50pp` at BOTH visits (Holm `p < 0.001`).
- **Q5 (End-to-end cost break-even):** Positive amortized E2E speedup (`> 1.25×` at `N_infer = 1,000` trajectories) including full one-time calibration overhead.
- **Q6 (Pinned EvalMath `--report --strict`, `64108859`, SHA-256 `9b6ce098...`):** Executed on `n = 64` fresh roots (`>= 59` sham-calibration threshold) preserving exact raw exit codes (`heldout_sealed = false` -> exit `2`, documenting cleanly whether `sham_quantile_uncalibrated` is cleared).
