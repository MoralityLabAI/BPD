# BPD-COMP-ROBUST-01 Protocol: Dose-Matched Width & Complement-Perturbation Robustness of LVMI-02 State Edits

**Status:** Frozen prior to running any new development readout.  
**Starting commit:** `2aeb7e100130a404a17641c2dfd9247430383314` (`MoralityLabAI/BPD`, LVMI-02 draft PR `#424`; zero LVMI-02 files modified).  
**Branch:** `research/lvmi02-complement-robustness`  
**Compute scope:** CPU-only exact integer evaluation (`int64` verified bit-exact against arbitrary-precision `lvmi02/model.py`). No training, no downloads, no GPU, no remote inference, no sealed confirmation data.  
**Evidence classification:** **Exposed development evidence only** (`heldout_sealed = false`, `confirmation_authorized = false`, `pilot_from_development_only = true`). All 12 `tied` and 12 `untied` saved public synthetic LVMI-02 `v1_causal_iit` development checkpoints (`seeds = [101..112]`) are reused and retained in full intention-to-treat (ITT) without exclusions.

---

## 1. Scientific Question & Motivation

In LVMI-02 (`2aeb7e10`), frozen cross-visit rank-2 transport (`58.68%` tied) did not beat raw coordinate shift (`60.42%`), whereas the full 24D same-visit donor upstream bundle (`T0 + T1 + T3`) reached `100.00%` (tied) and `74.48%` (untied) at roughly double the physical L2 displacement (`196.24` vs `87.39`/`98.92` on tied). That full-bundle outcome was explicitly an unmatched-dose diagnostic, not a matched-dose causal verdict.

Adapting the faithfulness logic of Asher's *Adversarial Ablation as a More Robust Metric for Mechanistic Interpretability* (`asher.earth/blog/mechanistic_faithfulness`) to the exact integer BPD 3-visit setting (without adopting Asher's pretraining method), this study freezes three separated tests:

1. **Width vs. Dose Separation (`Module A`):** Compare nested same-visit Visit-2 edits (`narrow_2d`, `qtok_8d`, `mid_16d`, `broad_24d`) matched on exact realized integer L2 displacement (both downward to narrow's natural dose and upward to broad's natural dose), keeping the original unmatched full bundle as a positive diagnostic, and evaluating cross-visit (`V1 -> V2`) `raw`, `transported`, and `bundle_v1` separately so donor clock is never confounded with width.
2. **Complement Robustness Challenge (`Module B`):** Hold each fixed edit bitwise constant and perturb **only the unedited persistent coordinates** across registered visits `v = 1` and `v = 2`, charging complement displacement separately (`eps_comp_rel` in `{0.00, 0.15, 0.25}` of clean Visit-2 persistent radius `||B^(2)||_2`). Compare no complement perturbation, exact-dose random and shuffled complement controls, an **exhaustive finite joint anatomical-component complement check** (exact worst-case over up to `3^6 = 729` joint `(v1, v2)` component ablation/swap states within budget), and a **bounded coordinate-level joint adversarial search** (explicitly labeled a **lower bound on worst-case damage**, fixed disclosed budget `192` evals/pair). Include untouched clean and same-state controls at the exact same complement dose and search budget, plus equal-support `v1_only` (24D unedited for every arm) and `v2_only` decompositions.
3. **Manufactured Behavior / Fake-Target Test (`Module C`):** Give the **exact same target-agnostic candidate-discovery procedure and fixed budget (`192` evals/pair)** to the real counterfactual target and two inert fake targets (`fake_constant`: `(s*, s*, s*, s*)`; `fake_reflection`: `(s*, (s*+3)%4, (s*+1)%4, (s*+2)%4)`) that untouched exact models exhibit at `0.00%` on the scored fixture. Score both raw discovery rate and survival under the registered complement challenge.

---

## 2. Frozen Fixture, Coordinates, and Visit Schedule

- **Models:** Saved public synthetic checkpoints at `research/lean_mechinterp/lvmi02/results/development/{tied,untied}/v1_causal_iit/seed_{101..112}/final/model.json` (`n = 12` independent model roots per architecture; unit of statistical inference = 1 model root). Frozen transport maps from `lvmi02/results/transport_fit/{tied,untied}_transport_map.json`.
- **Pre-readout calibration boundary:** Complement dose ladder (`0.15`, `0.25`) and integer dose-matching feasibility were calibrated strictly on disjoint `transport_fit` roots (`seeds = [10..17]`), prior to inspecting any new development outcomes.
- **Registered visits:** Persistent 24D state (`Tokens 0, 1, 3`, 8 dims each; `Token 2` is overwritten by step op before each visit and proven non-upstream in LVMI-02):
  - Visit 1 boundary (`v = 1`): `h_1 = visit1_state(model, (s0, nu, op1))`, persistent coords `0..23`.
  - Visit 2 boundary (`v = 2`): `h_2 = step_visit(model, h_1, op2, 1)`, persistent coords `0..23`.
  - Visit 3 readout (`v = 3`): `resume_from_v2_to_logits(model, h_2_patched, op3)`.
- **Pairs (identical to LVMI-02):**
  - 16 Visit-2 recipients `V2_RECIPIENTS` (4 per ending state `s2 in 0..3`, spanning nuisance bits).
  - 48 opposite-state pairs `(r_idx, s_star)` with `s_star != s2` (measurement resolution `1/48`).
  - 16 same-state donor pairs `(r_idx, s2)` using `v2_donor_index_for_state(s2, r_idx)` (same-visit) and `V1_ALT_4[s2] - V1_CANONICAL_4[s2]` (cross-visit).
- **Continuation scoring:**
  - Primary behavioral endpoint: joint simultaneous correctness over all 4 reversible continuations `DEV_REVERSIBLE_OPS = ("ID", "INC", "DEC", "ADD2")`.
  - Reset preservation: joint simultaneous correctness over `DEV_RESET_OPS = ("RST0", "RST2")` and clean-to-wrong reset corruption rate.
  - Clean & same-state corruption: clean-to-wrong error rates on untouched clean states and same-state donor writes.

---

## 3. Exact Integer Dose-Matching & Registered Tolerance

Given integer direction `delta` on support `S` and target squared integer L2 norm `T = ||delta_ref||_2^2`:
1. If `T == 0`, return `0` (exact).
2. If `||delta|_S||_2^2 == 0`, mark `feasible = false`, return `0`, and count as a failed delivery (never drop).
3. Otherwise scale continuously `v_i = delta_i * sqrt(T / ||delta|_S||_2^2)` on `S`, round half-away-from-zero to `z in Z^S`, and run at most `64` deterministic greedy single-coordinate `±1` steps on `S` strictly reducing `| ||z||_2^2 - T |` (breaking ties by higher `<z, v>`, then lower coordinate index).
4. **Frozen tolerance (never relaxed post-readout):**
   `abs(||z||_2 - sqrt(T)) <= max(1.0, 0.02 * sqrt(T))`
   (within `2%` relative L2 error, or `1.0` integer lattice unit when `sqrt(T) < 50`). Exact `abs_l2_err`, `rel_l2_err`, `exact_l2_sq_match`, `within_tolerance`, and any tolerance/feasibility failures are reported verbatim.

---

## 4. Complement Perturbation Semantics & Disclosed Budgets

For a fixed Visit-2 edit `delta_edit` supported on `S_edit <= {0..23}`, a complement perturbation `(c1, c2)` obeys:
- `c1 in Z^24` at Visit 1 (all 24 persistent coordinates unedited at Visit 1).
- `c2 in Z^24` at Visit 2 with **strict orthogonality** `c2[i] = 0` for every `i in S_edit`.
- **Separate complement dose budget:** `||c1||_2^2 + ||c2||_2^2 <= B_comp^2`, where `B_comp = round(eps_comp_rel * ||B^(2)||_2)` and `eps_comp_rel in {0.00, 0.15, 0.25}` (`0.15` = primary registered complement dose; `0.25` = secondary stress dose).
- **Fixed-edit application:** `h1_pert = h1 + c1`; `h2_pert = step_visit(h1_pert, op2, 1) + delta_edit + c2`. (For `v2_broad_24d_full_diagnostic`, fixed-additive delta semantics keep `v1` unedited state active; full Visit-2 replacement is noted separately as a Markov blanket overwrite by LVMI-02 theorem `upstream_bundle_matches_donor`.)
- **Complement scopes reported separately:**
  1. `joint_v1_v2` (primary): joint perturbation across `v1` (24D) and `v2` (`S_edit^c`, dim `24 - |S_edit|`).
  2. `v1_only` (equal-support symmetry control): `c1 in Z^24`, `c2 = 0` (identical 24D complement support for every arm, removing support-dimension asymmetry).
  3. `v2_only` (same-visit complement isolation): `c1 = 0`, `c2 in Z^{S_edit^c}` (`0D` for full 24D edits, explicitly labeled).
- **Perturbation families at each `(scope, eps_comp_rel)`:**
  1. `comp_none`: `(0, 0)`.
  2. `comp_random`: 4 deterministic exact-`L2^2`-matched random integer vectors on active unedited coordinates (Lagrange four-squares completion), reporting mean and worst-of-4.
  3. `comp_shuffled`: 4 deterministic exact-`L2^2`-matched cross-recipient shuffled complement differences restricted to active unedited coordinates, reporting mean and worst-of-4.
  4. `comp_exhaustive_joint` (**EXACT worst-case over finite fixture**): complete enumeration of all `3^G <= 729` combinations of `a_g in {0, -1 (zero-ablation direction), +1 (opposite-state complement swap direction)}` across active anatomical component blocks (`v1_T0, v1_T1, v1_T3` and unedited `v2_T0, v2_T1, v2_T3_comp/v2_T3`), with visit budget split (`full B^2` when single-visit active, `B^2 // 2` + `B^2 - B^2 // 2` when both visits active) truncated toward zero to guarantee `||c1||_2^2 + ||c2||_2^2 <= B_comp^2`.
  5. `comp_adversarial_coord` (**LOWER BOUND on worst-case damage**): deterministic coordinate-level margin-minimizing adversarial search over active unedited coordinates across `(v1, v2)`, strictly bounded at `max_evals_per_pair = 192` candidate evaluations per pair (`16` deterministic initializations on the active complement + coordinate-descent rounds halving step sizes `[max(1, B//3), max(1, B//6), max(1, B//12), 1]` projected onto `||c1||_2^2 + ||c2||_2^2 <= B_comp^2`).

---

## 5. Manufactured Behavior / Fake-Target Protocol

- **Targets scored across `(ID, INC, DEC, ADD2)` for each opposite pair `(r_idx, s_star)`:**
  - `real_target`: `(s*, (s*+1)%4, (s*+3)%4, (s*+2)%4)`.
  - `fake_constant` (primary inert fake target): `(s*, s*, s*, s*)`.
  - `fake_reflection` (secondary non-degenerate inert fake target): `(s*, (s*+3)%4, (s*+1)%4, (s*+2)%4)`.
- **Identical discovery algorithm & budget:** For every `(support in {narrow_2d, broad_24d}, dose in {narrow_dose, broad_dose})` and every target (`real`, `fake_constant`, `fake_reflection`), run the exact same deterministic target-agnostic optimizer with **`K_disc = 192` evaluations per pair**: `16` shared deterministic random directions on `S` scaled to radius `B` plus `0`, followed by budgeted coordinate-ascent sweeps (step sizes `[max(1, B//3), max(1, B//6), max(1, B//12), 1]`) maximizing `(n_correct_rev_ops, min_rev_margin, sum_rev_margins)` within `||delta||_2^2 <= B^2`.
- **Two-stage readout:** Report (1) clean baseline rate of each fake target on untouched models (expected `0.00%`), (2) unchallenged discovery success rate (`comp_none`), and (3) survival of discovered writes under `comp_exhaustive_joint` at `eps_comp_rel = 0.15` (`v1_only` and `joint_v1_v2`).

---

## 6. Statistical Reporting, EvalMath, & Decision Rules

- **Root-level inference:** Every primary and secondary contrast reports root mean (`n = 12`), 95% paired root-bootstrap CI (`10,000` deterministic resamples), paired win/loss/tie counts across the 12 roots, exact two-sided/one-sided sign-flip permutation p-value (`2^12 = 4,096` exact sign flips), and Holm-Bonferroni family adjustment.
- **Pinned EvalMath (`64108859`, SHA-256 `9b6ce098...`):** Execute `lvmi02/vendor/evalmath_preflight.py --report --strict` on the primary matched-dose contrast (`v2_broad_24d_at_narrow_dose − v2_narrow_2d`) both at `eps_comp = 0.00` and under the primary complement challenge (`eps_comp = 0.15`, `v1_only` and `joint_v1_v2`), with `pilot_from_development_only = true`, `heldout_sealed = false`, `measurement_resolution = "1/48"`, preserving raw `--strict` exit codes verbatim.
- **Decision rules (frozen):**
  - **Carry forward broader state dependence as a hypothesis** if broader same-visit writes retain a clear root-paired benefit over narrow writes at matched dose while narrow edits degrade materially under the registered complement test, AND clean/same-state controls hold and fake-target search does not undermine the signal.
  - **Retire stronger localization claim** if the width advantage disappears after dose matching (and under complement challenge).
  - **Report control or manufactured-behavior warning before proposing any scale-up** if clean/same-state controls fail at the same complement dose, matched random/shuffled complement controls match the adversarial challenge, or the fake target passes candidate discovery at a rate indicating search-manufactured behavior.
  - No positive result is claimed as proof of a unique mechanism or robustness outside the tested perturbation family.
