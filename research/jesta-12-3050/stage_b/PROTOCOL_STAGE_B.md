# JESTA-12 Stage B — Independent INTACT/SADL Controllability Geometry Instrument (Proposed Preregistration & Calibration)

**Status:** Instrument engineering, exact mathematical verification, official SADL verbatim port, and 64-root non-neural oracle headroom calibration complete (`2026-12-14`). **NO broad neural training has been executed and NO confirmation cohort has been generated or opened.**

## 1. Scientific Scope & Separation from Stage A

Stage B is an independent procedural controllability geometry instrument designed per `research/jesta-12-3050/PROTOCOL.md` Section B rather than scaling Stage A's negative predecessor (`JESTA-11`). It isolates whether learning causal dynamics / intent-conditioned representations under non-orthogonal observation gauges, independent predictable nuisance channels, switching regimes, and sensor dropouts can recover minimum-energy physical controllability geometry without collapsing encoder supply.

- **Evidence tier of this bundle:** Exact linear-algebraic witnesses + non-neural 64-root oracle/baseline calibration + unit-tested verbatim official SADL module (`stage_b/sadl_official.py`). Zero neural networks have been trained on Stage B roots.
- **No automatic escalation:** Stage A outcomes do not authorize Stage B neural training; neural training requires separate authorization after pre-data review of this preregistration.

## 2. Disjoint Seed Namespace & Provenance

- **Stage B seed namespace:** `26310000..26319999` (audited across all `research/jesta-*` and `research/workstreams/` — **zero collisions** with Stage A `2623xxxx / 2627xxxx / 2628xxxx` or any prior workstream).
- **Calibration development roots (64 independent roots):** `26310000..26310063`, each defining an independent 4D-state / 4D-nuisance / rank-2-action switching system, random non-orthogonal invertible observation gauge $S \in GL(8)$, causal identification trajectory, and paired evaluation queries.
- **Exact unit-check witness seed:** `26319999` (synthetic algebra check, never enters scored rows).
- **SADL unit-test seeds:** `26319901..26319903`.
- **Confirmation population:** **NOT GENERATED / SEALED.** Any future confirmation must freeze a fresh disjoint seed block outside `26310000..26319999` with a separate explicit authorization.

## 3. Procedural Controlled System & Exact Geometry

Implemented in `stage_b/control_instrument.py`:

- **Physical controllable latent state:** $z_{\text{phys}} \in \mathbb{R}^4$, rank-2 action $u_t \in \mathbb{R}^2$, horizons $H \in \{1, 4, 8\}$, $K = 4$ switching/returning dynamics modes with physical spectral scale $\rho_{\text{phys}} = 0.62$.
- **Independent predictable nuisance:** $z_{\text{nuis}} \in \mathbb{R}^4$ driven by independent autonomous stable dynamics ($\rho_{\text{nuis}} = 0.94$, higher autocorrelation than physical state to expose naive observation-space predictive objectives).
- **Non-orthogonal observation gauge:** $o_t = S [z_{\text{phys},t}; z_{\text{nuis},t}] + \varepsilon_t$ with invertible non-orthogonal $S \in GL(8)$ ($\kappa(S) \approx 6.0$), mixing controllable and nuisance subspaces obliquely in observation space.
- **Regime switching & partial observability:** Switching/returning mode schedule across $K=4$ modes and 25% sensor dropouts during causal trajectory collection.
- **Paired evaluation queries (144 scored queries per root = 24 pairs × 3 horizons × 2 query types + $H=1$ unreachable & counterfactual swap probes):**
  - *Controllable physical goals:* $d_{\text{phys}} \in \operatorname{im}(C_H)$, $d_{\text{nuis}} = 0$, scored by true physical task success ($\|z_{\text{phys}}(H) - z_{\text{goal}}\|_2 \le 0.28$) and realized control energy $\|u\|_2^2$.
  - *Paired nuisance-only goals:* $d_{\text{phys}} = 0$, $d_{\text{nuis}} \neq 0$, scored by nuisance rejection (zero/minimal spurious physical displacement and spurious energy).
  - *Unreachable $H=1$ goals:* $\operatorname{rank}(C_1) = 2 < 4$; goals outside $\operatorname{im}(C_1)$ receive an explicit reachability flag (`is_reachable = False`, `energy = inf`), never zero cost; scored by `reachability_auroc_H1`.
  - *Counterfactual goal swaps:* Opposite physical displacements testing action-effect swap cosine (`counterfactual_swap_cosine`).
- **Primary scalar score per root:** `geom_success = sqrt(ctrl_success * nuis_rejection_success)` so trivial degenerate policies (`zero_action`: `ctrl_success = 0.0`, `nuis_rejection = 1.0`) score `0.0000` rather than `0.5000`.

### Exact Mathematical Witnesses Verified (`stage_b/calibration_64/stage_b_calibration.json`)

1. **Constrained-optimization gauge invariance under non-orthogonal $S$ ($\kappa(S) = 6.0$):**
   - $H=1$ ($\operatorname{rank} C_1 = 2$, rank-deficient): `constrained_u_diff = 5.55e-16`, `constrained_energy_diff = 0.0`.
   - $H=4$ ($\operatorname{rank} C_4 = 4$): `constrained_u_diff = 9.83e-16`, `constrained_energy_diff = 1.33e-15`.
   - $H=8$ ($\operatorname{rank} C_8 = 4$): `constrained_u_diff = 2.00e-15`, `constrained_energy_diff = 4.00e-15`.
2. **Explicit rank-deficient Gram pseudoinverse non-equivariance witness:**
   - For $H=1$ and non-orthogonal $S$, $\|(S C_1 C_1^T S^T)^+ - S^{-T}(C_1 C_1^T)^+ S^{-1}\|_F = 6.478421$, proving the pseudoinverse operator itself is not equivariant and validating the constrained minimum-norm SVD formulation (`solve_min_energy_control`).
3. **Unreachable target separation ($H=1$):**
   - `H1_unreachable_flag_ok = true`, `H1_unreachable_residual = 1.140175`, `H1_unreachable_energy_is_inf = true`.
4. **Multi-horizon action-ambiguity nullspace optimality:**
   - $H=4$: `nullspace_dim = 4`, nullspace perturbation changes final state by `9.99e-16` while strictly increasing control energy (`3.7471 -> 3.9971`).
   - $H=8$: `nullspace_dim = 12`, nullspace perturbation changes final state by `9.96e-16` while strictly increasing control energy (`3.8793 -> 4.1293`).

## 4. Official SADL Implementation & Exact Verbatim Parity (`stage_b/sadl_official.py`)

Per `PROTOCOL.md` Section B ("verify official SADL source license/version and exact formula; no improvised regularizer labeled SADL"):

- **Upstream provenance:** `https://github.com/zju3dv/SADL`, commit `45dc31a0c7019231932fe28dce28d49037a8cdda` (2026-11-23), **MIT License** (`LICENSE` SHA-256 `18050da872ba66b9323605ed190258b991f6ee4e523c1018d654df5276e71ef4`; see `stage_b/THIRD_PARTY_NOTICES.md`).
- **Ported components:** Exact `SIGReg(knots=17, num_proj=1024)` and `CanonicalCapacityMatching` (`OfficialSADL`) with canonical defaults verified from `src/model/single_baseline.py` and `src/protocol.py`: `mode="reference_excitation_free_energy"`, `demand_alpha=0.5`, `ridge=1e-3`, `snr=9.0`, `eps=1e-6`, `output_weight=0.015`, `bridge_weight=0.01`.
- **Unit & parity receipts (`stage_b/sadl_unit_tests.json`):**
  - Exact **`0.0`** absolute difference vs verbatim upstream `src/model/collapse_study/regularizers.py` (SHA-256 `bd39bc1dc872d71d1698fadffc6fa1409357d6f8e5deec20970ef71f21700a7e`) across `d0`, `k_exc`, `k_tr`, `q`, `supply_loss`, and `total_loss`.
  - Activates on mean-dominated encoder behind a centered/BN projector (`bridge_active = 1.0`, non-zero gradient routed **exclusively** to encoder `h`, exact zero gradient on projector `z`).
  - Exact `0.0` supply loss when encoder supply meets/exceeds projector demand (`k >= q`) and exact `0.0` at complete collapse (`q = 0`).
  - Global scale and orthogonal rotation invariant (`k_exc` and `k_tr` error `< 1e-5`).

## 5. 64-Root Oracle Headroom & Non-Neural Baseline Calibration

Executed across 64 independent roots (`26310000..26310063`, `144` paired queries/root) and verified bit-identical on independent same-host replay:

| Arm | `geom_success` (Primary) | `ctrl_success` | `nuis_rejection` | Spurious Nuisance Energy | `H=1` Reachability AUROC | Counterfactual Swap Cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle_least_energy` *(privileged)* | **1.0000** | 1.0000 | 1.0000 | `8.57e-31` | 1.0000 | +1.0000 |
| `causal_oblique_ctrl` *(strong causal baseline)* | **0.4747** | 0.3340 | 0.6849 | 0.3937 | 0.9884 | +0.9602 |
| `causal_orth_subspace` | 0.0543 | 0.0603 | 0.0566 | 4.0075 | 0.9186 | +0.9611 |
| `causal_obs_ls` | 0.0475 | 0.0493 | 0.0584 | 42.8732 | 0.6959 | +0.9307 |
| `sham_metric0` | 0.0125 | 0.0087 | 0.0588 | 42.9636 | 0.5202 | -0.1570 |
| `sham_metric1` | 0.0133 | 0.0095 | 0.0482 | 42.9671 | 0.5071 | -0.0860 |
| `zero_action` | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.5000 | 0.0000 |

### Key Geometry Findings & Non-Strawman Headroom

1. **Why orthogonal projection fails under non-orthogonal gauges:** `causal_orth_subspace` captures `99.84%` of the true physical controllable subspace (`ctrl_subspace_preservation_mean = 0.9984`), yet suffers `28.62%` oblique nuisance leakage, failing `94.6%` of tasks (`geom_success = 0.0543`). Solving the causal 4×4 Sylvester decoupling equation $A_{11} X - X A_{22} = -A_{12}$ yields the causal oblique projector $L = U_{\text{ctrl}}^T - X U_\perp^T$, cutting spurious nuisance energy **108×** (`42.87 -> 0.394`) and raising `geom_success` by **`+0.4204`** (`64/64` wins, 95% bootstrap CI `[+0.3919, +0.4495]`, exact two-sided sign `p = 1.084e-19`).
2. **Non-strawman privileged oracle headroom:** Above the strong causal oblique baseline (`0.4747`), the privileged mode-aware oracle achieves `1.0000`, leaving **`+0.5253`** headroom (`64/64` wins, 95% bootstrap CI `[+0.4946, +0.5555]`, `p = 1.084e-19`) driven specifically by latent mode switching ($K=4$) and 25% sensor dropouts — genuinely requiring dynamic belief/representation inference rather than a static linear projector.
3. **Pinned EvalMath Strict Preflight (`preflight.py` SHA-256 `9b6ce098facb...`):**
   - **95/95 matched metric-shuffled sham variation floor:** `observed_worst_sham = 0.0797855923 < 0.0800` across 64 independent roots (`order_statistic_rank = 64`), keeping the registered scientific floor at **`0.0800`**.
   - **`oracle_least_energy - causal_oblique_ctrl`:** `mean = +0.5253`, `pilot_world_sigma = 0.1207`, `approx_resolvable_effect = 0.1171` (at 128 confirmation worlds, 6 planned comparisons), `approx_worlds_for_80pct_power = 28`, EvalMath verdict = `SEAL_FRESH_CONFIRMATION` (exit `2`, only blocking reason `heldout_unsealed`, `confirmation_authorized = false`).

## 6. Proposed Neural Pilot Preregistration (NOT EXECUTED — Requires Explicit Authorization)

Before allocating any RTX 3050 neural training compute:

1. **Arms (all trained from causal observation/action trajectories only, identical data/updates/seeds per root, paired across independent roots with training seed nested):**
   - `jepa_sigreg`: JEPA + intent-conditioned action head + projector demand regularizer (`SIGReg`, `bridge_weight=0.0`).
   - `jepa_sadl`: Identical architecture + verbatim official `OfficialSADL` (`output_weight=0.015`, `bridge_weight=0.01`).
   - `jepa_sadl_ctrl`: Identical + horizon-conditioned minimum-energy control cost objective.
   - `sham_metric_shuffled` & `sham_iso_cost`: Matched metric-shuffled and same-rank isotropic cost shams.
   - `loop_1` vs `loop_4`: Tied 1-step vs 4-step recurrent refinement under equal parameter updates and measured FLOP budgets.
   - Non-neural anchors retained alongside: `causal_oblique_ctrl` (strong causal baseline) and `oracle_least_energy` (privileged diagnostic ceiling only).
2. **Model scale & numerical discipline:** `0.1M–1.0M` trainable parameters (hard cap `<= 3M`), batch size `32–64`, FP32 reference first (BF16 only after parity), undercomplete latent widths `4` and `8`, full ITT accounting including any collapsed/failed fits.
3. **Required metrics:** Encoder (`h`) and projector (`z`) effective ranks separately (`k_exc`, `k_tr`, `q`), closed-loop `geom_success` (primary), `ctrl_success`, `nuis_rejection`, control energy at success, $H=1$ reachability AUROC, action ambiguity/multi-modality check, multi-horizon transfer, counterfactual swap cosine, and compute/thermal receipt.
4. **Deferred items:** Optimizer comparisons (Muon vs AdamW) and Theta geometry probes remain deferred until a causal control gain over `causal_oblique_ctrl` exceeds the `0.08` floor.
