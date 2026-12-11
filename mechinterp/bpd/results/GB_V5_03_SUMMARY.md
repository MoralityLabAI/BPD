# GB-V5-03 Phase 5: BPD Research-Operator Mechanistic Interpretability & Recurrent-Trajectory-Aware Protection

**Campaign:** `GB-V5-03` (`research/gb-v5-03-research-mechanisms`, building on `GB-V4-03` @ `ff6b2fb950b67507a0cd0bc09c9d4ffa4e4a02ee` and inventory snapshot `2c43f053e69e463390e7868f48528c4a3ba0fb48`)  
**Receipt:** [`gb_v5_03_research_operator_mechinterp.json`](gb_v5_03_research_operator_mechinterp.json)  
**Implementation:** [`../research_operator_mechinterp.py`](../research_operator_mechinterp.py) (`pytest mechinterp/bpd/tests/test_research_operator_mechinterp.py`)  
**Execution Hardware:** CPU (`workers=4`, `wall = 1,153.96s`, zero GPU contention; analytically `RTX 3050` compatible at `< 64 MiB` peak memory)  
**Sealed Cohort Custody:** `sealed_cohorts_touched = false` (`NC09`, `AMM03`–`AMM11`, `ARG-03-N`, `FSI-04` untouched).

> [!IMPORTANT]
> **Epistemic Scope:** Every result in this summary comes strictly from the local PyTorch looped-transformer student (`LoopedResearchOperatorStudent`, `46.7K–159.0K` parameters) trained on synthetic multi-step research-action, hypothesis-revision, and retention tasks. None of these state-geometry or activation-patching measurements make claims about Inkling-2-Mini internals. Capability-density sweeps report empirical achievable bounds within this architecture and training protocol.

---

## 1. 5-Seed Continual Research-Operator Mitigation (`d=96, r=8, T=6`, seeds `101..505`)

Stage 1 trains the shared recurrent core on Task A (multi-step `plan/execute/state` maintenance) + Retention (`pre_reason = 1.0000`, `pre_retain = 1.0000`). Stage 2 freezes the base weights and adapts LoRA + readout on Task B (`diagnose/revise` after falsification/faults). Importantly, the three geometric regularizers (`bpd_subspace_protection`, `norm_matched_random_protection`, and `recurrent_trajectory_protection`) use **zero Stage-1 ground-truth labels during Stage 2** (unlabeled anchor trajectories only), while `replay_balanced_lora` establishes the explicit labeled-replay ceiling.

| Strategy | Stage-1 Labels in Stage 2 | Joint Mean ± Std | Reason (`Task A`) | Revise (`Task B`) | Zero-Shot Mixed | Retain | Reason Forgetting | Visit-5 State Cosine | Left Angle (°) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ordinary_sequential_lora` | None | `0.6935 ± 0.0892` | `0.6208` | `1.0000` | `0.4458` | `0.7075` | `+0.3792` | `0.6930` | `51.23°` |
| `orthogonal_gradient_projection` | None | `0.7073 ± 0.1007` | `0.5967` | `1.0000` | `0.4617` | `0.7708` | **`+0.4033`** | **`0.6785`** | **`56.50°`** |
| `modular_skill_adapters` | None | `0.7079 ± 0.0553` | `0.6508` | `0.9692` | `0.3525` | `0.8592` | `+0.3492` | `0.7584` | `45.53°` |
| `bpd_subspace_protection` (final visit `T-1` only) | None | `0.8246 ± 0.0581` | `0.9308` | `0.9933` | `0.4417` | `0.9325` | `+0.0692` | `0.9831` | `48.04°` |
| `norm_matched_random_protection` (all 6 visits, $R_t$) | None | `0.8423 ± 0.0398` | `0.9267` | `1.0000` | `0.5192` | `0.9233` | `+0.0733` | `0.9780` | `51.02°` |
| **`recurrent_trajectory_protection` (all 6 visits, $U_t$ + KL)** | **None** | **`0.8504 ± 0.0217`** | **`0.9992`** | **`1.0000`** | `0.4025` | **`1.0000`** | **`+0.0008`** | **`0.9839`** | `49.66°` |
| `replay_balanced_lora` (labeled replay ceiling) | Labeled S1+Mixed | `0.9950 ± 0.0063` | `1.0000` | `1.0000` | `0.9800` | `1.0000` | `+0.0000` | `0.9039` | `52.58°` |

### Mechanistic Takeaways
1. **Why OGP fails under recurrent weight sharing:** Single-visit weight-space `orthogonal_gradient_projection` suffered the **worst** Task-A forgetting (`+40.33 pp` vs `+37.92 pp` ordinary sequential LoRA), lowest visit-5 state cosine (`0.6785`), and largest left-subspace rotation (`56.50°`). Because the perturbed state compounds through $\delta h_{t+1} = J_{\text{state}}^{(t)} \delta h_t + J_{\text{weight}}^{(t)} \delta\theta$, projecting $\nabla_\theta L$ orthogonal to Stage-1 weight factors does not prevent $\delta h_t$ from drifting off-trajectory across subsequent visits.
2. **All-visit trajectory coverage beats single-visit final-step protection:** Even projecting onto *random* orthogonal subspaces $R_t$ across all 6 visits (`joint = 0.8423`) outperformed single final-visit BPD projection $U_{T-1}$ (`0.8246`), confirming that early-visit perturbations compound across the loop.
3. **Recurrent-trajectory-aware protection eliminates forgetting without Stage-1 labels:** Protecting sensitivity-weighted task subspaces $U_t$ across all 6 visits plus unlabeled anchor KL reduced Task-A forgetting from `+0.4033` (OGP) and `+0.0692` (single-visit BPD) down to **`+0.0008`** (`99.92%` Task A, `100.0%` Task B, `100.0%` Retain), achieving the highest representation stability at every single visit (`[0.9967, 0.9930, 0.9906, 0.9884, 0.9859, 0.9839]`) and beating the GB-V4-03 `0.8444` joint frontier with half the cross-seed variance (`±0.0217`).
4. **Honest zero-shot mixed-mode limit:** Without labeled mixed-mode examples, unlabeled trajectory protection achieves `0.4025` on unseen mode-agnostic `mixed_switch` prompts (`0.9800` with explicit mixed replay in `replay_balanced_lora`), showing that geometric preservation protects *learned* regimes but does not invent an unseen routing tag zero-shot.

---

## 2. Per-Visit Geometry & Single-Visit vs Multi-Visit 6-Arm Dose-Matched Causal Patching

Early-exit accuracy across visits `0..5` on the trained `recurrent_trajectory_protection` student reveals distinct computational horizons:
- **Task A (`plan/execute/state`):** `0.6797 (v0) -> 0.8828 (v1) -> 1.0000 (v2..v5)` (converges in 2 visits).
- **Task B (`diagnose/revise`):** `0.4141 (v0) -> 0.7734 (v1) -> 0.9219 (v2) -> 0.9766 (v3) -> 1.0000 (v4..v5)` (requires 4 visits, centroid cosine `-0.0980 -> -0.3016`).

6-arm physically dose-matched patching (`REPORT -> REVISE`, `n = 10` pairs, `base_margin = -4.404`):

| Patch Schedule | Arm | Mean Margin | Margin Shift | Target Argmax Flip | Clean-Item Corruption | Mean Dose L2 |
|---|---|---:|---:|---:|---:|---:|
| Single-visit `[1]` (`scale=0.65`) | `donor_causal_patch` | `-4.024` | `+0.381` | **`0.000`** | `0.000` | `3.324` |
| Single-visit `[1]` (`scale=0.65`) | `orthogonal_random_control` | `-4.340` | `+0.064` | `0.000` | `0.000` | `3.324` |
| Single-visit `[1]` (`scale=0.65`) | `matched_irrelevant_state` | `-4.505` | `-0.101` | `0.000` | `0.000` | `3.324` |
| **Multi-visit `[1..5]` (`scale=0.35`)** | **`donor_causal_patch`** | **`+7.174`** | **`+11.578`** | **`1.000`** | `0.200` | `6.182` |
| Multi-visit `[1..5]` (`scale=0.35`) | `matched_irrelevant_state` | `+0.003` | `+4.407` | **`0.000`** | `0.200` | `6.182` |
| Multi-visit `[1..5]` (`scale=0.35`) | `orthogonal_random_control` | `-3.118` | `+1.286` | **`0.000`** | `0.000` | `6.182` |
| Multi-visit `[1..5]` (`scale=0.35`) | `off_manifold_random_control` | `-3.179` | `+1.225` | **`0.000`** | `0.000` | `6.182` |
| Multi-visit `[1..5]` (`scale=0.35`) | `within_manifold_wrong_direction` | `-9.272` | `-4.868` | **`0.000`** | `0.000` | `6.182` |

- **Negative / Boundary Finding Preserved:** Single-visit patching shifts margins (`+0.381`) without causing any decision flip (`0.0%`), whereas cumulative multi-visit patching achieves **`100.0%` selective decision-level argmax flips vs `0.0%` across all four matched controls** (`matched_irrelevant_state`, `orthogonal_random_control`, `off_manifold_random_control`, `within_manifold_wrong_direction`). However, because clean-item collateral corruption at `scale = 0.35` reached `20.0%` (`> 15.0%` strict collateral threshold), the pre-registered boolean gate `decision_level_causal_flip_verified_in_local_student` remained **`False`**, identifying collateral selectivity at lower per-visit injection norms as the concrete next BPD experiment.

---

## 3. Empirical Achievable Capability-Density Frontier (Width × Rank × Depth, 3 seeds each)

Eight of nine configurations trained with unlabeled `recurrent_trajectory_protection` exceeded the V4-03 `0.8444` local-student joint frontier:

| Config (`d_r_T`) | Trainable / Total Params | Forward MFLOPs | Joint Mean | Reason | Revise | Zero-Shot Mixed | Retain | Beats V4-03 `0.8444` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`d64_r8_T6`** | **`8,712 / 46,728`** | **`4.95M`** | **`0.8785`** | `1.0000` | `1.0000` | `0.5139` | `1.0000` | **Yes** |
| `d96_r8_T6` | `13,064 / 94,664` | `10.37M` | `0.8451` | `0.9986` | `1.0000` | `0.3819` | `1.0000` | Yes |
| **`d128_r8_T6`** | **`17,416 / 158,984`** | **`17.76M`** | **`0.8802`** | `0.9944` | `0.9792` | **`0.5472`** | `1.0000` | **Yes (peak)** |
| `d96_r2_T6` | `5,000 / 86,600` | `9.40M` | `0.8566` | `1.0000` | `0.9986` | `0.4278` | `1.0000` | Yes |
| **`d96_r4_T6`** | **`7,688 / 89,288`** | **`9.72M`** | **`0.8674`** | `0.9986` | `1.0000` | `0.4708` | `1.0000` | **Yes (peak rank)** |
| `d96_r16_T6` | `23,816 / 105,416` | `11.66M` | `0.8528` | `1.0000` | `1.0000` | `0.4111` | `1.0000` | Yes |
| `d96_r8_T2` | `13,064 / 94,664` | `3.46M` | `0.8573` | `0.9986` | `0.8569` | `0.5736` | `1.0000` | Yes (under-converged Revise) |
| `d96_r8_T4` | `13,064 / 94,664` | `6.91M` | `0.8507` | `1.0000` | `1.0000` | `0.4028` | `1.0000` | Yes |
| `d96_r8_T8` | `13,064 / 94,664` | `13.83M` | `0.8257` | `0.9986` | `1.0000` | `0.3792` | `0.9250` | **No (depth degradation)** |
