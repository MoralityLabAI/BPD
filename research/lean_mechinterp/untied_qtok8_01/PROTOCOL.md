# BPD-UNTIED-QTOK8-01 Protocol: Fair Stress Test of the Untied 8D Query-Token Edit

**Status:** Frozen after clean-only budget calibration, strictly prior to training or reading any edited outcomes on fresh untied roots.  
**Starting commit:** `520dc43334eb3acd6f98374b686e552cdc45630d` (`MoralityLabAI/BPD`, Draft PR `#427`; zero files under `lvmi02/` or `comp_robust01/` modified).  
**Branch:** `research/bpd-untied-qtok8-stress`  
**Execution mode:** GPU-first (`NVIDIA GeForce RTX 5080 Laptop GPU`, CUDA `float64` exact-integer arithmetic scheduled via `vramorama`), gated on bit-for-bit parity against `#427`'s saved exact-integer fixture (`untied seed 101`, `0` bit mismatches verified prior to fresh roots).  
**Evidence classification:** **Fresh development roots only** (`fresh_seeds = [201..224]`, `n = 24` independent untied 3-visit `v1_causal_iit` roots, strictly disjoint from LVMI-02 `[0, 1]`, `[10..17]`, `[101..112]`). **No confirmation cohort** (`heldout_sealed = false`, `confirmation_authorized = false`, `pilot_from_development_only = true`). **Same-visit Visit-2 edits only** (no cross-visit transport).

---

## 1. Scientific Question

In `#427` (`BPD-COMP-ROBUST-01`), the untied 8D query-token edit (`T3[0:8]`, `qtok_8d`) beat the same-dose 2D query-subspace edit (`T3[0:2]`, `narrow_2d`) by `+21.01pp` across `12/12` reused LVMI-02 untied roots (`32.29%` vs `11.28%`, `p = 0.00049`). This follow-up tests whether that lead survives three strict stress tests on **fresh untied roots** before investing any compute in cross-visit transport:

1. **Clean-calibrated complement budget (frozen prior to edited readouts):** Using ONLY untouched clean runs of disjoint calibration roots (`lvmi02/results/transport_fit/untied`, `seeds = [10..17]`, `n = 8`, zero edits scored), we swept `eps_comp_rel in [0.00..0.15]` and froze:
   - **Primary calibrated complement budget:** **`eps_comp_rel = 0.02`** (`B_comp = round(0.02 * ||B^(2)||_2) ≈ 1.9` integer units), where untouched clean models retain **`89.6%`** (`v2_only`) / **`90.6%`** (`joint_v1_v2`) of clean complete-signature accuracy under the `192`-eval coordinate adversary (`comp_adversarial_coord`), **`96.9%`** / **`94.8%`** under the exhaustive anatomical-block fixture (`comp_exhaustive_joint`), and **`100.0%`** reset accuracy.
   - **Secondary stress budgets:** **`eps_comp_rel = 0.05`** (moderate stress: `93.8%` `exh`, `72.9%` `coord192`) and **`eps_comp_rel = 0.10`** (exhaustive block stress: `82.3%` `exh`).
2. **Same-visit location specificity on fresh untied roots (`n = 24`, `seeds = [201..224]`):** Train 24 fresh independent untied 3-visit `v1_causal_iit` roots (exact LVMI-02 recipe: `lr = 0.008`, `2400` cosine AdamW steps, per-root independent initialization, data stream, and gradient clipping; bit-exact GPU vs `lvmi02/model.py` export parity verified on all 24 roots; all 24 retained in ITT). Compare at the **exact same realized integer L2 displacement** (`T = ||delta_narrow_2d||_2^2`, frozen tolerance `|actual_l2 - target_l2| <= max(1.0, 0.02 * target_l2)`):
   - `v2_qtok_8d_at_narrow_dose` (`T3[0:8]`, coords `16..23`)
   - `v2_narrow_2d` (`T3[0:2]`, coords `16..17`)
   - **8 unconstrained random 8D supports** (`v2_rand8d_uncon_0..7`, fixed 8-subsets of `{0..23}` excluding `T3[0:8]`, matched to `T`) — tests whether the query-token location matters vs any 8 dimensions anywhere!
   - **4 query-anchored random 8D supports** (`v2_rand8d_anch_0..3`, `{16, 17}` + 6 random coords from `{0..15}`, matched to `T`) — tests whether `T3[2:8]` specifically beats adding 6 non-query dimensions to `T3[0:2]`!
   - **2 anatomical non-query 8D controls** (`v2_token0_8d_at_narrow_dose` = `0..7`, `v2_token1_8d_at_narrow_dose` = `8..15`), plus `v2_qtok_8d_natural` (natural unscaled 8D), `v2_broad_24d_at_narrow_dose`, `v2_broad_24d_full_diagnostic`, 4 exact-`L2^2` random-direction shams (`v2_rand_dir_sham_0..3`), untouched clean, and same-state controls (`same_state_qtok_8d_matched`, `same_state_narrow_2d`, `same_state_rand8d_uncon_0`).
   - **Primary scorer:** Complete simultaneous 4-op reversible continuation signature across `DEV_REVERSIBLE_OPS = ("ID", "INC", "DEC", "ADD2")` (NOT average per-op accuracy).
3. **Hard Reset & Equal-Budget Fake-Target Veto Gates:**
   - **V1 (Clean-Control Integrity on Fresh Roots):** At `eps_primary = 0.02` (`v2_only`), untouched clean models on the 24 fresh roots must retain `>= 80%` of clean baseline under `comp_adversarial_coord` (`192` evals/pair) and `>= 85%` under `comp_exhaustive_joint`.
   - **V2 (Reset Preservation Veto):** On `v2_qtok_8d_at_narrow_dose`, simultaneous reset correctness (`RST0, RST2`) must be `>= 90.0%` unchallenged (clean-to-wrong reset corruption `<= 5.0%`), AND `>= 85.0%` under `v2_only` `comp_adversarial_coord` (`eps = 0.02`, reset corruption within `+5pp` of clean untouched). Same-state clean-to-wrong reversible corruption must not exceed `v2_narrow_2d`.
   - **V3 (Equal-Budget Fake-Target Veto):** Give `real_target`, `fake_constant = (s*, s*, s*, s*)`, and `fake_reflection = (s*, (s*+3)%4, (s*+1)%4, (s*+2)%4)` the **exact same target-agnostic `192`-eval discovery procedure and shared initializations** on `qtok_8d` (at `narrow_dose` and `qtok_natural_dose`), `narrow_2d` (at `narrow_dose`), `rand8d_uncon_0` (at `narrow_dose`), and `rand8d_anch_0` (at `narrow_dose`). **`qtok_8d` is VETOED / RETIRED if ANY of:**
     - (a) unchallenged discovery of `fake_constant` OR `fake_reflection` on `qtok_8d` at `narrow_dose` is **`>= 15.0%`** (while clean baseline is `< 2%`), OR
     - (b) either fake target survives calibrated `v2_only` `comp_adversarial_coord` (`eps = 0.02`) AND reset preservation (`rst_sim >= 80%`) at **`>= 5.0%`**, OR
     - (c) `real_target − max(fake_constant, fake_reflection)` fails to clear **`+20.0pp`**.

---

## 2. Primary Advancement Gates (Same-Visit -> Cross-Visit Gate)

Cross-visit transport follow-up compute is justified **ONLY IF ALL gates clear simultaneously** on the 24 fresh untied roots (ITT):
- **G1 (Beats 2D narrow at matched dose):** `v2_qtok_8d_at_narrow_dose − v2_narrow_2d >= +10.0pp` (paired root mean, exact/bootstrap Holm `p < 0.05`) BOTH unchallenged AND under calibrated `v2_only` `comp_adversarial_coord` (`eps = 0.02`).
- **G2 (Beats random 8D supports at matched dose — location matters):** `v2_qtok_8d_at_narrow_dose − mean(v2_rand8d_uncon_0..7) >= +10.0pp` (Holm `p < 0.05`), beats `max(v2_rand8d_uncon_0..7)`, AND beats `mean(v2_rand8d_anch_0..3)` BOTH unchallenged AND under calibrated `v2_only` `comp_adversarial_coord` (`eps = 0.02`).
- **G3 (All Hard Vetoes Pass):** `V1` (clean control intact), `V2` (reset preservation), and `V3` (fake-target veto) all PASS.
- **G4 (Pinned EvalMath `--report --strict`):** Executed on `qtok_8d − narrow_2d` and `qtok_8d − mean(rand8d_uncon)` (both unchallenged and under calibrated `v2_only` `comp_adversarial_coord`, `eps = 0.02`) using `../lvmi02/vendor/evalmath_preflight.py` (`64108859`, SHA-256 `9b6ce098...`) with raw exit codes preserved verbatim (`heldout_sealed = false`, `confirmation_authorized = false`).

If **ANY** veto (`V1`, `V2`, `V3`) triggers or either `G1` or `G2` fails, **retire the untied 8D query-token edit** and do NOT spend compute on cross-visit transport.
