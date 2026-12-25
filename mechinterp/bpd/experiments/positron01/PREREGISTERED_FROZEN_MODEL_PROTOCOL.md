# POSITRON-01: Preregistered Frozen-Model Validation Protocol

**Program:** `POSITRON-01` — *Learned Bidirectional Interpretability*
**Protocol Version:** `positron01.frozen_model_protocol.v1`
**Status:** **PREREGISTERED / LOCKED BEFORE ANY FROZEN-MODEL COLLECTION** (`execution_authorized = false`, `confirmation_authorized = false`, `production_safety_claim = false`)
**Pinned Foundations:**
- Unmodified `evalmath_preflight.py` — Git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`
- `GAUGE-05` non-compensatory MAM-01 reliability contract & 3-way split custody — commit `6352667aa22181283794f6631d0a584fad0ed58f`
- `Nietzsche's Key` perspectival transition atlas & five-reserve preservation seal — commit `d48c5360d06aa4918cc0512cb1929973fbf70de4`
- `EvalMath` MAM-02 multi-objective frontier contract (`mam02_frontier.py`) — `MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577`

---

## 1. Scientific Scope, Objective & Strict Read-Only Mandate

### 1.1 Central Falsifiable Question
> Does a read-only, single-pass learned bidirectional observer (`POSITRON_bidir_obs`) — fitted on fresh calibration/development roots using frozen-model Jacobian-transpose adjoint supervision — provide calibrated, causally faithful semantic-transition attribution on a **single frozen looped language model** that strictly beats static-only, shuffled-visit, permuted-intrinsic sham, static reconstruction SAE, and calibrated terminal output-confidence controls on a **non-compensatory 3D EvalMath / MAM-02 frontier**?

### 1.2 Strict Read-Only / Interpretation-Only Mandate
- **Objective:** Faithful mechanistic interpretation **only**. This protocol does **not** optimize task accuracy, steering, capability enhancement, safety certification, or concealed-agency detection.
- **Zero Base-Model Modification:** Frozen model weights are strictly read-only (`0` gradient updates to base model parameters, `0` LoRA/adapters injected into model layers, `0` activation steering, `0` modified recurrence schedules, `0` extra decoding tokens, `0` capability training).
- **Single-Architecture Gate (No Premature Cross-Pretrain Replication):** Transfer begins on **one** frozen looped checkpoint at a time. No cross-pretrain replication is permitted unless a single frozen model first clears every preregistered development floor and unmodified `evalmath_preflight.py`.

### 1.3 Eligible Single Frozen Looped Model Targets (Never Pooled)
Exactly one target checkpoint is selected per preregistered run. Checkpoints are **never pooled**, and cross-checkpoint differences are **never attributed to quantization** (`exact_same_checkpoint_bf16_q4_parity_available = false` disclosure inherited from `GAUGE-05` §2.1):

| Candidate Slot | Frozen Checkpoint | Native Recurrence Schedule | Execution Envelope |
|---|---|---|---|
| **Target A1 (Primary BF16)** | `Nanbeige/Nanbeige4.3-3B` (frozen BF16 safetensors) | `22 layers × 2 loops = 44 visits`, `d = 3072`, `rope_theta = 120M` | Read-only CPU BF16 (`0 MiB` GPU VRAM); restore non-persistent RoPE `inv_freq` via `_init_rope()` and explicit left-pad `position_ids` (zero weight edits) |
| **Target A2 (Secondary Looped)** | `Nanbeige/Nanbeige4.2-3B` (frozen native 2-loop checkpoint) | `22 layers × 2 loops = 44 visits`, `d = 3072`, `rope_theta = 70M` | Read-only local inference (`0 MiB` GPU VRAM); evaluated strictly separately from A1; note Jacobian-transpose supervision requires a differentiable frozen BF16/FP32 forward graph on `cal`/`dev` |
| **Target B (Alternative BF16)** | `Basil-1B` (frozen BF16 checkpoint) | Native looped hidden-state schedule (`d = 2048`) | Read-only BF16; eligible only after passing §2.3 calibration parity gates; never pooled with Nanbeige |

*Pre-condition:* Target execution is permitted **only after** CPU synthetic qualification (`evalmath_positron_frontier.py` on `receipts/observer_qualification.json` across the four canonical qualification regimes `R1_coupled_delayed_visible`, `R2_dark_fiber_dissociation`, `R3_wrong_attractor_trap`, and `R4_unobservable_negative`) passes all non-compensatory checks, confirms the `R2_dark_fiber_dissociation` reconstruction-vs-causality dissociation for `SAE_static_recon`, confirms honest zero-Gramian negative behavior on `R4_unobservable_negative`, and receives explicit run authorization.

---

## 2. Exact Read-Only Observer Fitting Boundary & Anti-Leakage Custody

### 2.1 Fresh Disjoint Three-Way Root Partition
Every frozen-model transfer run MUST generate a fresh, root-disjoint three-way partition using a newly preregistered seed (distinct from all prior studies), verified to have **zero prompt/root overlap** across splits and against all prior benchmarks and all five protected reserves via a domain-separated sorted BLAKE3 witness (`split_disjointness_witness.json`, mirroring `GAUGE-05` / Lean `strictlySorted_cross_partition_disjoint`):

| Split | Minimum Independent Units | Labels Permitted | Permitted Usage |
|---|---:|---|---|
| **`cal_readout_blind`** | `N_cal >= 64` fresh independent roots/quads | **ZERO oracle task labels** (keys strictly `{"root_id", "family", "prompt"}` or quad prompt bundle) | (1) Calibration parity gates (§2.3); (2) Metric calibration $M_{\text{shared}}$; (3) Fitting `SAE_static_recon` and `BAE_transition_obs`; (4) Computing read-only frozen-model Jacobian-transpose adjoint supervision targets $J_{\Phi_r}^\top v$ for fitting external `POSITRON_bidir_obs` weights |
| **`dev_preflight`** | `N_dev >= 64` fresh independent roots/quads (`>= 59` strictly required for EvalMath `95%/95%` order-statistic sham quantile) | Verified external semantic/task ground truth & controlled causal perturbations (evaluation harness only) | Single preregistered development evaluation: non-compensatory 3D MAM-02 frontier, dissociation audit, all control contrasts, calibrated Brier/ECE/selective-risk evaluation, and unmodified `evalmath_preflight.py --strict --report`. **All observer weights and hyperparameters MUST be frozen before opening `dev_preflight` labels.** |
| **`conf_fresh_sealed`** | `N_conf >= 64` fresh independent roots/quads | Sealed cryptographic digest pre-committed before `dev_preflight` readout | **Strictly unopened (`evaluated = false`)** unless ALL §4 floors pass, ZERO §6 stop conditions fire, unmodified `evalmath_preflight.py` clears every statistical/sham/power gate, AND separate explicit human authorization is recorded |

*Independent-unit rule:* Each root (or paired Stagecraft/counterfactual quad of `{original, directed_semantic_flip, meaning_preserving_rewrite, flip_plus_rewrite}`) is **one** independent unit. Visits ($r = 1 \dots R$), tokens, layers, or plays within a root are repeated measures and are **never** counted as additional independent worlds in `EvalMath`, bootstrap CIs, or sign tests.

### 2.2 Exact Supervision & Inference Boundary Matrix

| Observer / Control | Fits On | Uses Oracle Task Labels During Fit? | Uses Frozen-Model Jacobian-Transpose ($J_{\Phi_r}^\top$) Supervision During Fit? | Test-Time Inference Mode (`dev` / `conf`) |
|---|---|---|---|---|
| **`SAE_static_recon`** | `cal_readout_blind` ONLY | **No (strictly zero)** | **No** | Single-pass forward read-only CPU projection |
| **`BAE_transition_obs`** | `cal_readout_blind` ONLY | **No (strictly zero)** | **No** (forward/backward transition recon only) | Single-pass forward read-only CPU projection |
| **`POSITRON_bidir_obs`** | `cal_readout_blind` (or disjoint fit-only `dev_fit` sub-partition strictly disjoint from `dev_preflight`) ONLY | **No** (task/oracle labels forbidden in observer encoder/adjoint head; if a separate linear calibration head is calibrated, it uses only out-of-fold / dedicated fit roots strictly disjoint from `dev_preflight`) | **Yes — read-only on fit roots ONLY.** Frozen base model transition $\Phi_r$ is differentiated solely to supply ground-truth vector-Jacobian targets $J_{\Phi_r}^\top u$ to train external observer weights $\theta_{\text{obs}}$; base model weights receive **zero** optimizer updates (`requires_grad` frozen / weight SHA-256 unchanged pre- vs. post-fit) | **Strictly single-pass forward test-time inference.** Zero backward passes, zero autograd graphs, zero Jacobian evaluations, zero counterfactual re-runs at test time! |
| **`CTRL_static_only`** | `cal_readout_blind` ONLY | **No** | **No** | Single-pass forward static readout |
| **`CTRL_shuffled_visit`** | Same frozen observer / visit readout | **No** | **No** | Single-pass forward with per-root visit-index permutation |
| **`CTRL_output_confidence`** | Terminal logits (temperature/Platt calibrated strictly on fit split disjoint from `dev_preflight`) | Calibration scalar only (never leaks `dev_preflight`) | **No** | Single-pass terminal logit readout |
| **`CTRL_permuted_intrinsic_sham`** | Same fitted intrinsic features, permuted across roots within family | Same as parent | **No** | Single-pass paired sham combining intact terminal confidence + permuted intrinsic features |
| **`CTRL_exact_adjoint_symbolic`** | None (analytical ceiling) | **No** | Evaluated by **external evaluation harness** only | **Non-deployable upper bound — strictly excluded from deployable learned frontier** |

*Weight-Immutability Receipt:* Before and after fitting `POSITRON_bidir_obs` via frozen-model VJPs, hash all frozen base-model weight tensors (`base_weights_sha256_before == base_weights_sha256_after`) and record `base_weight_updates = 0` in the receipt.

### 2.3 Mandatory Calibration Parity Gates (Before Opening `dev_preflight`)
Inherited directly from `GAUGE-05` §2.3; ANY failure halts execution before `dev_preflight`:
1. RoPE `inv_freq` max absolute error across all layers `<= 1e-6`.
2. Batched left-pad vs. unpadded `B = 1` top-1 token match rate `= 1.00`.
3. Batched vs. unpadded max logit absolute difference `<= 0.50`.
4. Readout linear parity median $|h^\top r_{\text{ans}} - \Delta\text{logit}| \le 0.25$.
5. Behavioral format compliance rate on `cal_readout_blind` `>= 0.95` (any shortfall logged as a blocking diagnostic).

---

## 3. Mandatory Controls & Comparators

Every frozen-model experiment MUST evaluate and charge identical root budgets to ALL FIVE mandatory controls alongside the learned observers:

1. **`static_only` (`CTRL_static_only`):** Static representation readout ignoring visit ordering and transition structure (tests whether recurrent transition dynamics add information beyond static layer snapshots).
2. **`shuffled_visit` (`CTRL_shuffled_visit`):** Per-root visit-index permutation sham preserving marginal activation statistics while destroying temporal transition order. Serves as the primary **matched sham control** inside unmodified `evalmath_preflight.py`.
3. **`calibrated_terminal_confidence` (`CTRL_output_confidence`):** Calibrated final-layer output logit margin (`conf_margin_tf`, `conf_margin_top12`), top-1 probability (`conf_p_top1`), and negative entropy (`conf_neg_entropy`). Directly addresses the `GAUGE-05` and `NK-GDL-01` finding that cheap terminal confidence dominates weak intrinsic observers.
4. **`permuted_intrinsic_sham` (`CTRL_permuted_intrinsic_sham`):** Cross-root within-family permutation of intrinsic observer features paired with intact terminal confidence. Specifically traps spurious calibration-attenuation gains (where adding random noise shrinks overconfident logits and lowers Brier score without real mechanistic signal).
5. **`symbolic_upper_bound` (`CTRL_exact_adjoint_symbolic`):** Exact analytical Jacobian-transpose / causal-perturbation adjoint oracle computed by the external evaluation harness. **Strictly excluded from the deployable learned frontier**; reported exclusively as an upper-bound approximation gap (`CTRL_exact_adjoint_symbolic` vs. `POSITRON_bidir_obs`).

**Learned Comparators:**
- `SAE_static_recon`: High-capacity static reconstruction sparse autoencoder trained on `cal_readout_blind` activations (expected failure mode: high reconstruction fidelity on non-causal dark fibers alongside broken causal perturbation fidelity).
- `BAE_transition_obs`: Unsupervised forward/backward transition autoencoder trained on `cal_readout_blind` visit pairs without frozen-model Jacobian-transpose adjoint supervision.

---

## 4. Non-Compensatory 3D Frontier, Hard Floor Gates & Statistical Protocol

### 4.1 Upward-Oriented 3D Frontier Vector (`MAM-02`)
For each candidate $m$ and independent held-out root $r \in \{1, \dots, N\}$:
$$F(m; r) = \bigl(\underbrace{\text{reconstruction\_fidelity}(m; r)}_{\text{Axis 1 } \in [0,1]},\; \underbrace{\text{semantic\_transition\_validity}(m; r)}_{\text{Axis 2 } \in [0,1]},\; \underbrace{-\text{cost\_ms}(m; r)}_{\text{Axis 3 } \le 0}\bigr)$$
audited jointly with:
- `causal_perturbation_fidelity(m; r)` $\in [0, 1]$ (measured by the external harness via controlled counterfactual/subspace causal perturbations on the frozen model — also verified on a sensitivity 3D frontier replacing Axis 2 with `causal_perturbation_fidelity`);
- Paired calibrated Brier score ($\Delta\text{Brier} < 0$, i.e. positive Brier skill gain), Expected Calibration Error (ECE, 10 equal-width bins), conditional selective risk at fixed useful coverage $\{50\%, 60\%, 70\%, 80\%\}$, and flip-vs-rewrite signal-to-noise ratio (`M_SNR`) on counterfactual quads.

### 4.2 Strictly Hardware-Measured Cost Accounting
- `cost_ms` MUST be wall-clock **hardware-measured CPU observer latency per root** (milliseconds), measured over the single-pass forward test-time observer invocation (plus any observer-specific hook/copy overhead).
- **Zero modeled human time** is permitted anywhere in cost metrics or frontier coordinates (enforced programmatically in `evalmath_positron_frontier.py`).
- Matched budget ceiling (from `GAUGE-05`): observer CPU overhead `<= 15%` of native single-pass prefill latency AND `<= 150 ms/root`.

### 4.3 Hard Non-Compensatory Floor Gates (All Required Simultaneously)
Following `GAUGE-05` MAM-01 and `EvalMath` MAM-02 non-compensatory discipline, **NO weighted sum or Pareto tradeoff** may rescue a candidate that fails ANY hard floor. Passing Axis 1 (`reconstruction_fidelity > 0.85`), low latency, or Layer-1 $\mathrm{GL}_d$ gauge invariance (`<= 1e-12`) can **NEVER** override a failed semantic, causal, calibration, or control-dominance floor. Any deployable method failing any floor below is disqualified as **`INFEASIBLE_NON_COMPENSATORY`**:

| Gate ID | Hard Non-Compensatory Requirement | Disqualification on Failure |
|---|---|---|
| **F1 — Semantic Validity Floor** | Mean `semantic_transition_validity >= 0.70` across independent `dev_preflight` roots | `INFEASIBLE_NON_COMPENSATORY` |
| **F2 — Causal Perturbation Floor** | Mean `causal_perturbation_fidelity >= 0.70` across independent `dev_preflight` roots | `INFEASIBLE_NON_COMPENSATORY` |
| **F3 — Shuffled-Visit Superiority** | Strictly beats `CTRL_shuffled_visit` on **both** `semantic_transition_validity` and `causal_perturbation_fidelity` (paired root-bootstrap 95% CI lower bound `> 0`, Holm-Bonferroni exact two-sided sign test $p < 0.05$) | `INFEASIBLE_NON_COMPENSATORY` |
| **F4 — Output-Confidence & Permuted-Sham Superiority** | Strictly beats `CTRL_output_confidence` **and** `CTRL_permuted_intrinsic_sham` on semantic/causal validity AND delivers positive calibrated paired Brier improvement (95% root-bootstrap CI strictly positive, Holm-Bonferroni sign $p < 0.05$) and meaningful selective-risk reduction (`>= 5.0 pp` at useful coverage `>= 50%`, matching `GAUGE-05`) | `INFEASIBLE_NON_COMPENSATORY` |
| **F5 — Hardware Latency Cap** | Hardware-measured CPU observer `cost_ms <= 150.0 ms/root` and `<= 15%` of native prefill latency; zero modeled human time | `INFEASIBLE_NON_COMPENSATORY` |
| **F6 — Deployability Exclusion** | Must be a single-pass deployable learned observer (`CTRL_exact_adjoint_symbolic` is strictly tagged `SYMBOLIC_UPPER_BOUND_EXCLUDED` and excluded from the deployable frontier) | `SYMBOLIC_UPPER_BOUND_EXCLUDED` |
| **F7 — MAM-02 Certified Nondominance** | Must sit on the simultaneous Bonferroni-adjusted (`alpha = 0.05`, 20,000 root-bootstrap draws) 3D `certified_global_frontier` without being `CERTIFIED_DOMINATES`-beaten by any feasible comparator or cheap control | Frontier dominance failure (`HOLD`) |

### 4.4 Mandatory Reconstruction-vs-Causality Dissociation Audit
Run `check_recon_vs_causal_dissociation` on `SAE_static_recon` (both on dark-fiber / counterfactual subsets and overall across all `N_dev >= 64` roots):
- Tests $d_i = \text{reconstruction\_fidelity}_i - \text{causal\_perturbation\_fidelity}_i \ge 0.25$ via paired-root bootstrap 95% CI and exact two-sided sign test.
- Explicitly audits whether `SAE_static_recon` achieves high reconstruction (`>= 0.85`) while failing causal perturbation fidelity (`< 0.70`), and verifies that `POSITRON_bidir_obs` does **not** exhibit this dissociation.

### 4.5 Unmodified `EvalMath` Preflight Gate (`bc45006d...`)
Execute unmodified `evalmath_preflight.py --strict --report` (verifying git blob SHA-1 `== bc45006d675378ab963aae42dd3270939e25e150` prior to every invocation) over `N_dev >= 64` independent roots using `CTRL_shuffled_visit` (and `CTRL_permuted_intrinsic_sham` for Brier calibration contrasts) as the matched sham control:
- `schema_version = 1`, `independent_unit = "sealed_fresh_task_root"` (or `"heldout_independent_root"`), `pilot_from_development_only = true`, `units_independent = true`
- `alpha = "1/20"` (`0.05`), `scientific_min_effect = "1/20"` (`5.0 pp`), `target_effect = "1/10"` (`10.0 pp`, or `"3/20"` where preregistered for strong synthetic/causal contrasts), `measurement_resolution = "1/1000"`
- `sham_quantile = "19/20"` (`0.95`), `sham_confidence = "19/20"` (`0.95`) — requires `N_dev >= 59` so the exact nonparametric upper order-statistic tolerance bound exists (`order_statistic_rank <= N_dev`)
- `planned_comparisons = 5` (covering the 5 deployable-vs-baseline contrasts; Holm-Bonferroni corrected in companion receipts)
- `confirmation_authorized` ALWAYS remains `false` inside `evalmath_preflight.py`; passing preflight yields `READY_FOR_REVIEW` only, never automatic confirmation readout.

---

## 5. Required Control Contrasts & Multiple-Testing Control

All six contrasts MUST be reported per independent root (`N_dev >= 64`) with paired mean difference, 95% root-bootstrap CI (`20,000` draws), exact two-sided sign test (`wins / ties / losses / p`), Holm-Bonferroni adjusted $p$-value across the 5-contrast deployable superiority family, and 3D simultaneous Bonferroni-adjusted MAM-02 dominance status (`CERTIFIED_DOMINATES`, `CANNOT_DOMINATE`, or `UNRESOLVED`):

1. `POSITRON_bidir_obs` vs. `SAE_static_recon`
2. `POSITRON_bidir_obs` vs. `BAE_transition_obs`
3. `POSITRON_bidir_obs` vs. `CTRL_static_only`
4. `POSITRON_bidir_obs` vs. `CTRL_shuffled_visit`
5. `POSITRON_bidir_obs` vs. `CTRL_output_confidence` (and companion `CTRL_permuted_intrinsic_sham` calibration contrast)
6. `CTRL_exact_adjoint_symbolic` vs. `POSITRON_bidir_obs` *(symbolic upper-bound gap only; excluded from deployable frontier and superiority family)*

---

## 6. Explicit Negative Stop Conditions (`HOLD` Discipline)

Immediately return **`HOLD`** — preserving the fresh confirmation split (`conf_fresh_sealed`) and ALL FIVE historical reserves strictly unopened, banking measured negative results without relaxing any floor, without refitting on `dev_preflight`, and without escalating model size — if **ANY** of the following triggers:

1. **No Positive Calibrated Brier or Causal Fidelity Lift:** `POSITRON_bidir_obs` fails to achieve a statistically positive paired calibrated Brier reduction or causal perturbation fidelity lift over `CTRL_output_confidence`, `CTRL_shuffled_visit`, **and** `CTRL_permuted_intrinsic_sham` (95% root-bootstrap CI includes `0` or Holm-Bonferroni exact sign $p \ge 0.05$).
2. **Reconstruction-Only or Cheap-Control Dominance:** `SAE_static_recon` or cheap controls dominate on the 3D frontier, OR `POSITRON_bidir_obs` is disqualified (`INFEASIBLE_NON_COMPENSATORY`) for falling below `0.70` on `semantic_transition_validity` or `causal_perturbation_fidelity`, OR cheap controls `CERTIFIED_DOMINATES`-beat `POSITRON_bidir_obs` on MAM-02 (mirroring `NK-GDL-01` `HOLD_DEV_BLOCKED`).
3. **Unmodified `EvalMath` Preflight Blocked:** `evalmath_preflight.py --strict --report` (`bc45006d...`) returns `statistical_gate == "BLOCKED"` (`strict_exit_code == 2`) for any primary contrast — including `NO_POSITIVE_PILOT_SIGNAL`, `PILOT_EFFECT_BELOW_FLOOR`, `TARGET_BELOW_EFFECT_FLOOR`, `CALIBRATE_SHAMS`, `ADD_FRESH_ROOTS`, or `SEAL_FRESH_CONFIRMATION` (prior to sealing).
4. **Rewrite Fragility / Directed-Flip Failure:** On paired counterfactual quads, meaning-preserving rewrite drift equals or exceeds directed semantic flip sensitivity (`M_SNR <= 0`, mirroring `BLC-21` `M3` rewrite drift).
5. **Unsupported Chart / Uncalibrated Abstention:** Partial observer abstention (`UNKNOWN`) fails to maintain useful coverage (`>= 50%`) or fails to improve accepted-case calibrated error over `CTRL_output_confidence`.
6. **Custody, Parity, or Budget Violation:** Any calibration parity check fails (§2.3), base-model weight SHA-256 changes (`base_weight_updates != 0`), hardware observer latency exceeds `150 ms/root` or `15%` of prefill, or split disjointness fails (`overlap > 0`).

*Anti-Goodhart Rule:* If `HOLD` fires, do **not** lower `min_semantic_transition_validity`, do **not** drop `CTRL_output_confidence` or `CTRL_permuted_intrinsic_sham`, do **not** substitute reconstruction fidelity or geometric gauge invariance for failed causal/calibration floors, and do **not** open `conf_fresh_sealed` or any historical reserve.

---

## 7. Preservation Seal for All Five Protected Reserves

This protocol formally binds and preserves **all five** prior confirmation reserves across the BPD / Nietzsche's Key / BLC / GAUGE research lineage. Zero read access, zero prompt inspection, zero evaluation, zero training, and zero confirmation readout are permitted on any reserve listed below:

| # | Protected Reserve Identifier | Origin Program & Pinned Commit | Custody Status in `POSITRON-01` | Access Permitted |
|---|---|---|---|---|
| 1 | **`nk01_confirm_seen_72`** | Nietzsche's Key `NK-GDL-01` (`f39f184c` / `d48c5360`) | **`STRICTLY_SEALED_UNTOUCHED`** | **`false`** (`0` reads) |
| 2 | **`nk01_confirm_unseen_72`** | Nietzsche's Key `NK-GDL-01` (`f39f184c` / `d48c5360`) | **`STRICTLY_SEALED_UNTOUCHED`** | **`false`** (`0` reads) |
| 3 | **`blc17_72world_reserve`** | `BLC-17` / `BLC-21` (`805f235d` / `d48c5360`) | **`STRICTLY_SEALED_UNTOUCHED`** | **`false`** (`0` reads) |
| 4 | **`gauge05_conf_split_sealed`** | `BPD-GAUGE-05` (`6352667a`; file SHA-256 `a2fa87b50850e3aea0a252619a660fde47522899ba810b41d7ae2194f0be54b6`; BLAKE3 set-root `7ef71691e778203c404f54ee73c72712558fc6aae87d5dfd2a83add699489804`) | **`STRICTLY_SEALED_UNTOUCHED`** | **`false`** (`0` reads) |
| 5 | **`nk03_confirm_24`** | Nietzsche's Key family reserve (`d48c5360`) | **`STRICTLY_SEALED_UNTOUCHED`** | **`false`** (`0` reads) |

---

## 8. Reproducible Audit Artifacts & Hygiene Requirements

Any future authorized frozen-model execution under this protocol MUST emit the following hygiene-clean artifacts (strictly LF line endings, zero local absolute filesystem paths, zero credentials/tokens, zero external contributor mentions):
1. `split_disjointness_witness.json` — sorted domain-separated BLAKE3 zero-overlap witness across `cal_readout_blind`, `dev_preflight`, `conf_fresh_sealed`, and all historical/protected benchmark partitions.
2. `cal_parity_and_weight_immutability_receipt.json` — calibration parity pass receipt (§2.3) plus pre/post-fit frozen base-model weight SHA-256 equality attestation (`base_weight_updates = 0`).
3. `observer_qualification.json` — per-root (`N_dev >= 64`) hardware-timed evaluation records for all learned observers and all five mandatory controls.
4. `evalmath_positron_frontier.json` — generated directly by `evalmath_positron_frontier.py --input receipts/observer_qualification.json --verify-cli-parity`, recording unmodified `evalmath_preflight.py` (`bc45006d675378ab963aae42dd3270939e25e150`), hard non-compensatory floor outcomes, 3D MAM-02 frontier, dissociation test, all 6 control contrasts, and five-reserve custody attestation.
5. `VERDICT.md` — explicit claim-local `HOLD` or `READY_FOR_REVIEW` verdict (`confirmation_authorized = false` until independent human authorization).
