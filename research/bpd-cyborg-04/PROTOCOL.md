# BPD-CYBORG-04 Protocol: Sealed Confirmation Cohort (`n = 256`) for Unlabeled Per-Visit 24D I/O Interface Calibration

**Status:** Frozen pre-readout sealed confirmation preregistration (committed prior to training any `[501..756]` root or running any confirmation readout).
**Evidence status:** `sealed_confirmation_cohort`, `heldout_sealed = true`, `confirmation_authorized = true` (explicitly authorized by the human user after `BPD-CYBORG-03` [`#431`] cleared `R1–R5` and returned `SEAL_FRESH_CONFIRMATION` on `4/7` `EvalMath@64108859` contrasts).
**Parent lineage:** Stacked strictly on `BPD-CYBORG-03` (`#431`, commit `027cdb3c6185498ea0b33b4b11b318d3e3804eec`), `BPD-CYBORG-02` (`#430`, commit `95f0a13f99472a93e67cb017aed77359bc36e8f6`), and `BPD-CYBORG-01` (`#428`, commit `d02a4a3d86b925e88168e59e073092e4202b703d`). Zero edits are made outside `research/bpd-cyborg-04/`. Kept strictly separate from untied 8D studies (`#427` / `#429`).

---

## 1. Purpose, Cohort Sizing & Strict Isolation

`BPD-CYBORG-03` (`#431`) evaluated unlabeled per-visit 24D I/O interface calibration (`192` calibrated ints per root, frozen `#428` 48-entry transition table and 8-int Visit-1 centroids) on `n = 64` fresh development tied roots (`[401..464]`), clearing `R1–R5` and returning `EvalMath` `SEAL_FRESH_CONFIRMATION` on `4/7` contrasts while reporting `approx_worlds_for_80pct_power = 122` for `v3_cal_24d_io_vs_shared` and `250` for `v3_cal_24d_io_vs_cyborg02`.

This study executes a **brand-new, strictly disjoint sealed confirmation cohort of `n = 256` independently initialized and trained tied 3-visit `v1_causal_iit` model roots (`seeds = [501..756]`)**:
- Powers all `4` core mechanism contrasts (`7` worlds required), `v3_cal_24d_io_vs_shared` (`122` worlds required), AND `v3_cal_24d_io_vs_cyborg02` (`250` worlds required) simultaneously in one frozen readout.
- **Strict seed disjointness:** `[501..756]` is strictly disjoint from `LVMI-02` `transport_fit` (`[10..17]`), exposed `#428` (`[101..112]`), `#430` (`[301..364]`), `#431` (`[401..464]`), and the concurrent scale-up cohort (`[1001..2999]`).
- **Full ITT:** `0` roots dropped; every trained root — including any unconverged native model — is retained in all primary analyses, contrasts, and failure counts.
- **Zero peeking & strict phase separation:** All `256` confirmation roots are trained (in 4 strictly independent 64-seed GPU chunks: `[501..564]`, `[565..628]`, `[629..692]`, `[693..756]`, verifying 0-mismatch exact integer parity before saving each chunk) prior to running ANY evaluation on `[501..756]`. Smoke tests touch only exposed root `101`.
- **Single shot:** No hyperparameter, op set, calibration procedure, or gate threshold may be modified after `[501..756]` outcomes are read out. Negative or mixed outcomes will be reported faithfully without rerunning or tuning.

---

## 2. Frozen Algorithm & Parameters (100% Identical to `#428` & `#431`)

Directly imports `research/bpd-cyborg-03/interface_24d.py` (SHA-256 `20f7cd8d5eed841a6e6d03240791a67ca4dc65e436476bc93dc1dc5f6625a46a`) without modifying a single line:
- **Frozen `#428` tied FSM bundle** (`research/bpd-cyborg-01/results/fitted_artifacts/tied_artifacts.json`, file SHA-256 `448175396891866861938b526a6c58aad7571c75bb7931dad7c58bee50aec04b`; inner `bounded_fsm.artifact_sha256` = `b6b39ae062d851b2166162658f1844dc549071594b7452b77ae22532a91f6535`):
  - `48` frozen transition-rule ints (`T[4][12]`).
  - `8` frozen Visit-1 2D input centroid ints (`c_v1[4][2]`).
- **Per-root unlabeled 24D I/O interface calibration (`192` calibrated ints):**
  - Primary prefix bank: `CAL_PREFIXES_16` (`16` prefixes, strictly `TRANSPORT_FIT_OPS` only, `0` `DEV_OPS`, `0` `PRIMARY_PREFIXES_32` overlap, `0` oracle labels, `0` native readout-head queries).
  - Sensitivity prefix banks: `CAL_PREFIXES_8` and `CAL_PREFIXES_32`.
  - Chained `op3 = "REF0"` yields `P_v2[4][24]` (`96` ints, reused as Visit-2 output prototypes and Visit-3 24D nearest-centroid input centroids) and `P_v3[4][24]` (`96` ints, Visit-3 output prototypes).
- **Training recipe (`LVMI-02` exact tied `v1_causal_iit`):** `depth = 3`, `scale = 64`, `steps = 2400`, `lr = 0.015`, cosine schedule (`eta_min = 0.05 * lr`), `aux_weight = 1.0`, `iit_weight = 2.0`, `clean_batch_size = 128`, `v1_iit_batch_size = 96`, `gradient_clip_norm = 2.0`, `reversible_sample_prob = 0.85`, float64 STE, strictly independent per-root init/RNG/clipping/AdamW updates, verified for 0-mismatch exact integer export parity against `lvmi02/model.py`.
- **Comparators & controls:** `intact`, `fsm_shared_proto`, `fsm_cyborg02_v2_cal_n16`, `fsm_cal_24d_io_n{8,16,32}`, `fsm_both_v2_v3_n16`, non-isomorphic wrong-rule controls (`fsm_wrong_rules_swap_ops_cal_n16`, `fsm_wrong_rules_row_shift_cal_n16`, both given identical `N_cal = 16` calibration), `4` state derangements (`max_permuted_proto`), `4` exact integer `L2²`-matched coordinate derangement shams (`max_matched_sham`), `matched_random_write`, `identity`, `zero`, and `48` opposite + `16` same-state counterfactual overrides at both Visit 2 and Visit 3.

---

## 3. Frozen Confirmation Gates (`C1–C6`, Mirroring `#431` `R1–R6`)

All primary inference uses the same 6-test Holm-Bonferroni family (`P1–P6`, one-sided exact sign tests):
- `P1`: V2 `cal_24d_io_n16 > shared`
- `P2`: V3 `cal_24d_io_n16 > shared`
- `P3`: V3 `cal_24d_io_n16 > cyborg02_v2_cal_n16`
- `P4`: V2 `cal_24d_io_n16 > max_wrong_rules_cal`
- `P5`: V3 `cal_24d_io_n16 > max_wrong_rules_cal`
- `P6`: V3 `cal_24d_io_n16 > max_matched_sham`

Gates:
- **C1 (Primary superiority):**
  - Visit 2: `cal_24d_io_n16 - shared >= +10.0 pp` (Holm `p < 0.05`).
  - Visit 3: `cal_24d_io_n16 - shared >= +20.0 pp` AND `cal_24d_io_n16 - cyborg02_v2_cal_n16 >= +20.0 pp` (both Holm `p < 0.05`).
- **C2 (Full-24D preservation, reset safety, and counterfactual takeover at BOTH visits):**
  - `rev_sim >= 90.0%`, `rst_sim >= 95.0%`, `reset_clean_to_wrong <= 5.0%`, CF opposite-state `rev_sim >= 90.0%`, CF `same_state_c2w <= 5.0%` at both Visit 2 and Visit 3.
- **C3 (Visit-3 failure rescue & exact-zero collapse bound):**
  - Rescues `>= 75.0%` of confirmation roots where `fsm_shared_proto < 90%` at Visit 3 to `>= 90%`.
  - V3 exact-`0%` roots under `fsm_cal_24d_io_n16` **`<= 8 / 256` (`<= 3.125%`)**, matching `#431`'s exact frozen `R3` rate (`2 / 64 = 3.125%`). As a pre-declared stricter secondary reference (not overriding the frozen `#431` rate), `<= 5 / 256` (`<= 1.953125%`, `<= 2.0%`) is also reported verbatim.
- **C4 (Non-isomorphic algorithmic necessity & matched-dose shams at BOTH visits):**
  - Beats `max(swap_ops, row_shift)` non-isomorphic wrong-rule controls, `max_permuted_proto`, and `max_matched_sham` by `>= +50.0 pp` at both Visit 2 and Visit 3, with Holm `p < 0.001` vs `max_wrong_rules_cal` at both visits.
- **C5 (End-to-end cost INCLUDING `48`-block calibration and 24D V3 nearest-centroid encoder):**
  - CPU exact-integer amortized speedup `>= 1.25×` at `N = 1,000` trajectories at both Visit 2 and Visit 3 (also reporting `N ∈ {32, 100, 1000, 10000}`, exact break-even horizon, `both_v2_v3_n16`, and RTX 5080 batched `B = 4096` benchmark).
- **C6 (Pinned `EvalMath@64108859 --report --strict` integrity):**
  - Exact planner path `research/lean_mechinterp/lvmi02/vendor/evalmath_preflight.py`, exact SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`.
  - Primary confirmation receipt (`results/preflight/receipt.json`) mirrors `#431`'s exact 7-contrast rational `Fraction` spec on `[501..756]` with truthful metadata: `heldout_sealed = true`, `pilot_from_development_only = false`, `confirm_units_planned = 256`, `units_independent = true`. **Important pre-readout schema note:** Inspection of `evalmath_preflight.py` (lines 112 and 172) confirms it is strictly a *development-pilot planner* that unconditionally adds `"development_pilot_unverified"` whenever `pilot_from_development_only` is not `True` (forcing `verdict = "AUDIT_PROVENANCE"`, `statistical_gate = "BLOCKED"`, and raw exit code `2`) and hardcodes `confirmation_authorized = false`. We MUST NOT falsify `pilot_from_development_only = true` on the confirmation cohort to chase exit `0`; we preserve the exact raw exit code (`2`) and document every contrast's raw output honestly.
  - Alongside that, we record a strictly separate pre-readout planning receipt (`results/preflight_planning_from_cyborg03_dev/receipt.json`) running `EvalMath@64108859` on `#431`'s actual development pilot (`[401..464]`) with `pilot_from_development_only = true`, `heldout_sealed = true`, `confirm_units_planned = 256`, showing verbatim which contrasts clear `READY_FOR_CONFIRMATION` vs `TARGET_BELOW_EFFECT_FLOOR` at `n = 256` before any `[501..756]` root is trained.

Also reported unconditionally: `fsm_both_v2_v3_n16` (simultaneous V2+V3 replacement), `N_cal ∈ {8, 16, 32}` sensitivity, V3 24D input-encoder accuracy vs frozen 2D, readout-head `4/4` compatibility (`P_v3` vs `P_v2` vs shared), empty-bucket fallback count, full accounting of every root below `90%` at Visit 3, and exposed `#428` (`[101..112]`) bit-exact pipeline reproduction in a strictly separate JSON (`exposed_cyborg01_diagnostic.json`).
