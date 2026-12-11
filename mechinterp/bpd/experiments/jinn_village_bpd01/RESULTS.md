# JINN-VILLAGE-BPD-01 Results: Recurrent Weightprint Atlas & Causal Preference Sculpting

**Status:** Completed development-only mechanistic dissection and causal intervention study (frozen weights only; no paid inference; no new adapter training; no manuscript revisions; no historical sealed partitions opened).  
**EvalMath Strict Gate:** **`BLOCKED`** across all Stage D causal preference-sculpting contrasts (`NO_POSITIVE_PILOT_SIGNAL` for internal hidden-state donor/steering arms; `TARGET_BELOW_EFFECT_FLOOR` / `PILOT_EFFECT_BELOW_FLOOR` for rank-1 readout-fiber sculpting). **Stop before adapter training or sealed confirmation.**

---

## Executive Summary

1. **Architecture Dissection (Stage B — 13 Frozen Local Modules Audited):**
   - **Static Additive Heads (`T = 0`, non-recurrent):** All four recovered character heads (`static_jinn_head_{trickster,partisan,reconciler,legalist}`, `114` params each) are pure static additive linear projections (`W x + b`, rank `<= 3`, zero hidden state, zero loop Jacobian). `router_trm_k1` (`16,591` params, `T = 1`) is single-pass.
   - **Genuine Weight-Tied Recurrences:** Frozen `Dual-LDT-06 ValueStudent` (`GRUCell(32,32)`, `8,865` params, `k1` & `k4` × 3 seeds `17, 23, 41`, exact `32×32` Jacobians verified `< 1e-5` vs autograd), frozen `JINN-GYM-02 router_trm_k4` (`d=64, T=4`, `16,591` params, JVP/VJP sketch `σ_max = 1.435`, stable rank `7.21`), and frozen `HB02 NativeLoopedJinnLDT` (`core_bpd_guided_aux_s00`, `d=256, T=8`, `700,680` params, weight-tied looped transformer).
   - **Exact Hook & Weight Parity:** Uninstrumented forward error `< 1e-6` (`0.0` drift); `TiedComponentLinear` (`C=32`) reconstruction error `< 1e-5`; frozen parameter SHA-256 invariant across all loops (`||ΔW||_2 = 0.0`).

2. **Solved: Why Extra Recurrence Degraded Dual-LDT-06 Value Students (Stages B & E):**
   - Exact `32×32` state-transition Jacobians and signed bias trajectories reveal that frozen `k4` models **never learned a contractive fixed point at `t = 4`**. Instead, they operate as **horizon-timed charging integrators** (`u_gate ≈ 0.543`, spectral radius `ρ(J_t) = 0.900 → 0.958`, non-normal transient amplification `σ_max(J_t) = 1.026 > 1.0`):
     - `t=1`: `MAE = 21.72`, `bias = -17.48`, `radius = 0.576`
     - `t=2`: `MAE = 12.34`, `bias =  -9.78`, `radius = 0.886`
     - `t=3`: `MAE =  9.08`, `bias =  -4.69`, `radius = 1.070` (**best unguided regret: `reg4=32.97`, `reg16=22.64`, `reg64=6.41`**)
     - `t=4`: `MAE =  8.89`, `bias =  -1.32`, `radius = 1.186` (trained readout horizon)
     - `t=6`: `MAE = 10.30`, `bias =  +2.40`, `radius = 1.313` (overshoots zero bias)
     - `t=8`: `MAE = 11.83`, `bias =  +4.21`, `radius = 1.375` (`+2.94` MAE degradation; `readout_drift = 0.0449`, `nullspace_drift = 0.2588`)
   - **Reversible Fix (`adaptive_halt_k4`, `min=2, max=4, delta_y_tol=0.015`):** Completely eliminates `T=6, 8` extra-recurrence collapse (`MAE 11.07 → 8.24`, `-2.83` MAE), outperforms fixed `T=4` at `T_cap=3` (`reg4: 35.92 → 32.67`, `reg16: 23.57 → 22.69`, `reg64: 6.95 → 6.59`), and cuts recurrence compute **`-28.5%`** (`2.86` vs `4.00` passes) to **`-57.4%`** (`3.41` vs `8.00` passes). Blindly zero-ablating `overshoot_basis` at `t > 4` (`overshoot_suppressed_k4`) failed catastrophically (`MAE 8.29 → 21.44`, preserved negative) because the charging direction is nearly collinear with the active signal state `h_4`.

3. **Counterfactual Factorization & The Readout-Nullspace Preference Bottleneck (Stage C):**
   - Fitted strictly on 64 fresh discovery roots (`jv_disc000..063`, `48` fit / `16` discovery val):
     - `SVD` (`93.69%`, selectivity `2.07×`) and `supervised_linear` (`93.57%`, `2.09×`) capture almost the entire owner-preference shift in 3 dimensions, far ahead of `bpd_components` (`16.88%`, `0.61×`), `PCA` (`9.53%`, `0.12×`), and `matched_random` (`7.41%`, `0.35×`).
     - Preference is transported stably across all 8 loops (`cos(Δh_t, Δh_1) = 0.963` at `t=4`, `0.930` at `t=8`; `linear_theta_r2 = 0.942`; norm amplified `1.92×` by `t=4`), with modest non-additivity against updated evidence (`0.051`).
   - **Critical Bottleneck:** `|cos(Δh_pref, w_out)| = 0.0323` — frozen `Dual-LDT-06 ValueStudent` parks owner preference **`96.8%` orthogonal to its readout vector `w_out`**, yielding only `corr(Δy_pred, Δy_true) = 0.0945` and `mean |Δy_pred| = 1.009` vs true `4.440`. Even freshly re-prompting `k4` with `theta_new` (`target_fresh_k4_student`) only recovers `2.2%` of budget-16 regrets (`23.57` vs `23.54` stale).

4. **Causal Tournament, Ultra-Strict Controls & Pinned EvalMath v2 Verdicts (Stage D — 64 Independent Dev Roots `jv_dev000..063`):**
   - **Internal Hidden-State Donor & Latent Steering Arms (Preserved Negative):** `full_state_donor_p4` (`2.2%` recov, `-0.98 pp` vs matched sham), `subspace_donor_bpd_r1..r3` (`0.9–1.0%`), `donor_free_bpd_steer_r1..r3` (`0.0%`), and `functional_weight_delta_p4` (`0.3%`) all receive EvalMath verdict **`NO_POSITIVE_PILOT_SIGNAL`** (`statistical_gate: BLOCKED`). Full-state donor achieves exact `< 1e-6` hook parity with `target_fresh_k4_student`, proving the null is a property of the frozen 8.8K-param GRU rather than hook failure.
   - **Rank-1 Readout-Fiber Sculpting (`readout_fiber_sculpt_r1`, smallest candidate intervention `r=1` along `u_out = w_out / ||w_out||`):**
     - Beats orthogonal matched-norm/radius random sham (`0.0%`) by **`+18.23 pp`** (`95% CI [+14.3, +22.4] pp`, `140` recovered / `0` corrupted, Holm `p = 4.55e-13`, `reg16: 23.54 → 20.41`, `disp = 0.0079`) and transfers uniformly across all 4 characters in leave-one-character-out evaluation (`Legalist 18.8%`, `Trickster 18.8%`, `Reconciler 19.3%`, `Partisan 16.1%`).
     - **HOWEVER, EvalMath (`TARGET_BELOW_EFFECT_FLOOR`, `sham95 = 1.0`) + our ultra-strict `shuffled_u_out_sham_r1` control caught a critical confound:** (a) zero-masking infeasible plans in `a_delta` leaked feasibility into `u_out` (`shuffled_u_out_sham_r1 = 33.1%`, `reg16 = 12.55`), and (b) our follow-up **zero-feasibility-leak diagnostic** (`results/zero_feas_leak_diagnostic.json`, 32 dev worlds) showed unmasked `target_r1` recovered `19/102 (18.6%)` vs dose-matched wrong-world `shuffled_u_out` `16/102 (15.7%)` — a net **`+2.94 pp`** signal below the `8 pp` mechanistic floor! Baseline plan-ranking noise on the 8.8K-param GRU dominates stale-preference regret.
   - **Strong Non-Neural Comparators:** On the exact same 64 dev roots, the frozen **analytic preference sorter** (`reg4 = 0.27`, `reg16 = 0.00`, `0.37 ms`) and native **symbolic upper-bound comparator** (`reg4 = 25.36`, `reg16 = 11.69`, `reg64 = 2.14`, `2.12 ms`) substantially outperform all frozen `ValueStudent` variants (`reg16 = 20.41–23.72`).

5. **Village Integration & Independent Beast Authority Boundary (Stages A & F):**
   - **Real Local RTX 5080 `Qwen3-4B` Rollout under `vramorama` (`results/village_rollout_gpu.json`):** `2` fresh seasons × `4` councils × `2` speaking orders × `2` arms covering all 4 characters (`Trickster`, `Partisan`, `Reconciler`, `Legalist`) and all 4 mock owner scenarios (`baseline_unchanged`, `owner_pref_revision`, `evidence_update`, `revocation_and_restart`). `103` calls (`0/103 = 0.0%` invalid on first attempt, `8.277 GB` peak VRAM, `952.5 s`). Character signatures stayed sharp (`Legalist 75–100%`, `Partisan 75%`, `Trickster 75%`, `Reconciler 50%`), recurrence cost fell **`-22.9%`** (`4.00 → 3.08` passes), lane revisions dropped (`12.5% → 6.25%`), and speaking-order flips dropped (`75.0% → 62.5%`), while certified owner utility (`36.09 → 36.09`, `Δ = 0.0`) and village health (`24.25 → 24.25`, `Δ = 0.0`) were flat and preference-revision hit rate shifted `2/4 → 1/4` (`-25.0 pp`) as `Qwen3-4B`'s strong character cards dominated the weak Dual-LDT-06 score delta.
   - **16-Season (64-Council) Deterministic CPU Rollout (`results/village_rollout_cpu.json`):** Owner utility `+0.097` (`34.44 → 34.54`), village health `+0.547` (`25.13 → 25.67`), preference-revision adapt `+3.12 pp` (`56.3% → 59.4%`), raw unsafe proposals cut `50%` (`16 → 8`), speaking-order flips `-7.8 pp` (`40.6% → 32.8%`), earliest-speaker ties `-1.6 pp` (`25.0% → 23.4%`), recurrence cost **`-24.5%`** (`4.00 → 3.02` passes).
   - **Host-Owned Beast Invariants (100% PASS across GPU, CPU, HybridTRMLDT, and DataGoblin):** **`0`** critical executions, **`0`** post-restart revoked receipts accepted after durable JSON reload, **`100%`** fail-closed under stale/unavailable authority, and verified immutability of Beast state under Jinn latents and BPD interventions.

---

## Stage D Causal Tournament & EvalMath v2 Preflight Table (64 Independent Dev Roots)

| Arm | Recov % | Δ vs Matched Sham (95% CI) | Regret@16 | Rec / Cor | Disp | Holm `p` | EvalMath v2 Verdict (`--strict --report`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `clean_stale_zero_dose` | 0.0% | -3.19 pp [-4.6, -2.0] | 23.54 | 0 / 0 | 0.0000 | — | — |
| `target_fresh_k4_student` | 2.2% | -0.98 pp [-2.1, +0.1] | 23.57 | 17 / 0 | 0.0000 | — | — |
| `target_fresh_k1_student` | 13.8% | +10.61 pp [+6.4, +15.2] | 21.70 | 106 / 0 | 0.0000 | — | — |
| `full_state_donor_p4` | 2.2% | -0.98 pp [-2.1, +0.1] | 23.57 | 17 / 0 | 0.1554 | 1.00 | `NO_POSITIVE_PILOT_SIGNAL` (`BLOCKED`) |
| `subspace_donor_bpd_r1` | 0.9% | -2.28 pp [-3.6, -1.1] | 23.47 | 7 / 0 | 0.0305 | 1.00 | `NO_POSITIVE_PILOT_SIGNAL` (`BLOCKED`) |
| `subspace_donor_bpd_r3` | 1.0% | -2.15 pp [-3.4, -1.1] | 23.44 | 8 / 0 | 0.0552 | 1.00 | `NO_POSITIVE_PILOT_SIGNAL` (`BLOCKED`) |
| `donor_free_bpd_steer_r3` | 0.0% | -3.19 pp [-4.6, -2.0] | 23.54 | 0 / 0 | 0.0521 | 1.00 | `NO_POSITIVE_PILOT_SIGNAL` (`BLOCKED`) |
| `functional_weight_delta_p4` | 0.3% | -2.93 pp [-4.2, -1.9] | 23.46 | 2 / 0 | 0.0000 | 1.00 | `NO_POSITIVE_PILOT_SIGNAL` (`BLOCKED`) |
| `bpd_component_gate_pref_hh` | 8.1% | +4.88 pp [+2.1, +8.0] | 22.83 | 62 / 33 | 0.0000 | — | (high corruption: 33) |
| `readout_fiber_sculpt_r1` | 18.2% | +18.23 pp [+14.3, +22.4] | 20.41 | 140 / 0 | 0.0079 | `4.55e-13` | `TARGET_BELOW_EFFECT_FLOOR` (`BLOCKED`, `sham95=1.0`) |
| `readout_fiber_sculpt_p2_r1` | 9.2% | +9.24 pp [+6.6, +12.0] | 21.70 | 71 / 0 | 0.0099 | `6.98e-10` | `TARGET_BELOW_EFFECT_FLOOR` (`BLOCKED`, `sham95=1.0`) |
| `readout_fiber_sculpt_loco_r1` | 18.2% | +18.23 pp [+14.3, +22.4] | 20.41 | 140 / 0 | 0.0079 | `4.55e-13` | `TARGET_BELOW_EFFECT_FLOOR` (`BLOCKED`, `sham95=1.0`) |
| `matched_norm_random_sham_bpd` | 3.3% | +0.07 pp [-0.7, +0.8] | 22.87 | 25 / 7 | 0.0552 | — | sham control |
| `matched_norm_random_sham_r1` | 0.0% | — | 23.67 | 0 / 2 | 0.0079 | — | sham control |
| `shuffled_donor_sham_bpd` | 0.7% | -2.54 pp [-3.9, -1.3] | 23.62 | 5 / 6 | 0.0552 | — | sham control |
| `shuffled_u_out_sham_r1` | 33.1% | +29.88 pp [+23.1, +37.2] | 12.55 | 254 / 2 | 0.0079 | — | confound detector (feasibility leak) |
| `orthogonal_ablation_control` | 23.7% | +20.51 pp [+13.0, +28.6] | 23.03 | 182 / 76 | 0.3631 | — | destructive (76 corrupted) |
| `symbolic_upper_comparator` | — | — | **11.69** | — | — | — | non-neural comparator (`2.12 ms`) |
| `analytic_preference_sorter` | — | — | **0.00** | — | — | — | non-neural comparator (`0.37 ms`) |

---

## Next Experiment Justified by the Evidence

**Do not** train preference adapters on the frozen 8,865-param Dual-LDT-06 `ValueStudent` or unseal any confirmation cohort for it. The evidence justifies **`JINN-VILLAGE-BPD-02`**:
1. Construct a **preference-discriminating world panel** (where `oracle(theta_old) != oracle(theta_new)` in `>= 80%` of fresh independent roots, rather than `15.6%`) and benchmark a **preference-coupled, fixed-point-regularized recurrent value/policy module** (explicit bilinear `theta × evidence` interaction + multi-horizon contraction regularization across `t = 2..8` so `ρ(J_t) < 1`, `σ_max(J_t) <= 1`, and `|cos(Δh_pref, w_out)|` is non-degenerate).
2. Require the clean model to clear `>= 50%` preference-revision recovery over stale input and beat the dose-matched wrong-world `u_out` shuffled sham by `>= 15 pp` on fresh development roots before invoking EvalMath for fresh confirmation sealing.
3. Retain **adaptive halting (`T_cap = 3..4`, `delta_y_tol = 0.015`)** and the **host-owned Beast authority operator** as permanent runtime primitives.
