# POSITRON-01 Verdict: Learned Bidirectional Interpretability

**Verdict:** **`QUALIFIED_ON_SYNTHETIC_OBSERVABLE_SUPPORT / HOLD_ON_FROZEN_MODEL_CONFIRMATION`** (`confirmation_authorized = false`, `execution_authorized = false`, `production_safety_claim = false`)

**Pinned Foundations:**
- `BLC-22` @ `7aa7e7d60e1a580189b1ce409b761715c1e5711e`
- `GAUGE-05` @ `6352667aa22181283794f6631d0a584fad0ed58f`
- `NietzscheKey` (`PERSPECTIVAL_TRANSITION_ATLAS.md`) @ `d48c5360d06aa4918cc0512cb1929973fbf70de4`
- Unmodified `evalmath_preflight.py` (git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`)
- Five protected sealed reserves (`nk01_confirm_seen_72`, `nk01_confirm_unseen_72`, `blc17_72world_reserve`, `gauge05_conf_split_sealed`, `nk03_confirm_24`): **STRICTLY UNTOUCHED (`0` reads, `0` evaluations)**

---

## 1. Executive Summary

`POSITRON-01` reconciles `BLC`'s forward–backward adjoint duality with `BAE-01` (Dark Fibers $K_s = \ker Dq(s)$), `NietzscheKey` (perspectival transition atlas with `UNKNOWN` abstention), and `GAUGE-05` / `EvalMath` (MAM-01/MAM-02 non-compensatory floors). All three workstreams — Lean 4 formal foundations, CPU-only learned observer toy qualification, and non-compensatory 3D EvalMath frontier + preregistration — converge on a single sharp claim:

> **Retrospective task relevance can be learned as a single-pass read-only forward observer (`POSITRON_bidir_obs`) that faithfully predicts causal perturbations and semantic transitions on frozen recurrent systems — strictly when observability outside the dark fiber $K_s = \ker Dq(s)$ is nonzero and non-compensatory behavioral/calibration floors hold — while high static reconstruction (`SAE`) and even high forward-transition accuracy (`BAE`) provably and empirically coexist with broken causal attribution.**

No base-model weights were modified (`base_weight_updates = 0`, frozen weight SHA-256 bit-identical), zero GPU VRAM was used (`0 MiB`, `20.25 s` CPU-only qualification), and zero sealed reserves were accessed.

---

## 2. Workstream 1 — Lean 4.35.0 Mathematical Foundations (`12/12` Kernel-Checked Theorems)

In [`lean/PositronFoundations.lean`](lean/PositronFoundations.lean) (compiled with `lean -DwarningAsError=true`, exit code `0`, zero `sorry`, standard kernel axioms only) and [`THEORY_NOTE.md`](THEORY_NOTE.md), we establish the exact separation between **exact adjoint conservation**, **approximate reversibility**, and **semantic preservation**:

1. **Universal Algebraic Conservation (`exact_adjoint_conservation`, `multi_step_adjoint_conservation`, `k_step_adjoint_conservation`):** $\langle \lambda_k, v_k \rangle = \langle \lambda_0, v_0 \rangle$ holds identically for every finite chain of linearizations — including rank-deficient and semantically inverted maps. Conservation alone certifies nothing.
2. **Six Formal Non-Implications (Constructive Counterexamples):**
   - Conservation $\not\Rightarrow$ reversibility/injectivity (`conservation_does_not_imply_reversibility`, $M = \mathrm{diag}(1,0)$).
   - Conservation + exact orthogonality + zero reconstruction error $\not\Rightarrow$ semantic preservation (`conservation_and_reversibility_do_not_imply_semantic_preservation`, $M = \mathrm{diag}(1,-1)$).
   - Arbitrarily small relative reconstruction error ($\mathrm{NMSE} < 1/K$) $\not\Rightarrow$ semantic preservation (`approx_reversibility_does_not_imply_semantic_preservation`).
   - Zero static reconstruction error + zero observational readout error $\not\Rightarrow$ faithful causal attribution (`perfect_reconstruction_coexists_with_wrong_causal_attribution`).
   - $100\times$ lower Euclidean MSE at matched capacity $\not\Rightarrow$ better causal attribution (`lower_euclidean_mse_strictly_worse_causal_attribution`).
   - Geometric invariance alone $\not\Rightarrow$ certification (`geom_invariance_alone_does_not_certify`); dark fibers annihilate adjoint witnesses (`dark_fiber_kills_adjoint_witness`).
3. **Positive Conditional Certificate (`commuting_bidirectional_consistency_certificate`):** Certifies grounded commutation and sign-faithful perturbation shifts **only when** calibrated support + `UNKNOWN` abstention (`abstention_outside_support`), non-compensatory calibration floors, exact adjoint pullback escaping $\ker(Dq)$ with linearization margin, and the commuting partial-chart diagram hold simultaneously.

---

## 3. Workstream 2 — CPU-Only Learned Observer Qualification (`N = 64` Held-Out Independent Roots)

Executed on a single strictly frozen coupled nonlinear recurrent system ($R = 4$ visits, $D = 24$ dims, Haar-rotated $Q \in O(24)$, frozen weight SHA-256 `9ae5c499064598e1343d0198feb54b4950a8cede4ad42c6ee9abc66e2e8f75c6`, analytic derivative FD error $\le 5.45 \times 10^{-9}$) across `N_train = 128`, `N_dev = 32`, and `N_heldout = 64` independent world roots (`16` per regime, `12` independently specified benign perturbations per root, physically matched `96 B` code budget across all learned/matched controls, single forward pass at test time):

### 3.1 Overall Held-Out (`N = 64`) vs. Observable Support (`R1–R3`, `N = 48`)

| Method | `code_bytes` | Overall (`N=64`) Recon | Overall (`N=64`) SemVal | Overall (`N=64`) Causal | Observable (`R1–R3`, `N=48`) Recon | Observable (`R1–R3`, `N=48`) SemVal | Observable (`R1–R3`, `N=48`) Causal | Overall Abst (`R4` Abst) | Overall `cost_ms` | Observable `R1–R3` Floor Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`POSITRON_bidir_obs`** | 96 | 0.5905 | 0.6406 | **0.6529** | 0.6989 | **0.8542** | **0.8705** | 0.250 (**1.000**) | 4.454 | **`FEASIBLE_CERTIFIED_FRONTIER`** |
| `BAE_transition_obs` | 96 | **0.9426** | 0.6823 | 0.1332 | **0.9665** | 0.8194 | 0.1776 | 0.000 (0.000) | 5.057 | `INFEASIBLE_NON_COMPENSATORY` |
| `SAE_static_recon` | 96 | 0.8955 | 0.4271 | 0.0052 | 0.9087 | 0.5278 | 0.0060 | 0.000 (0.000) | 4.734 | `INFEASIBLE_NON_COMPENSATORY` |
| `CTRL_static_only` | 96 | 0.0639 | 0.4583 | 0.0484 | 0.0778 | 0.5278 | 0.0645 | 0.000 (0.000) | 1.009 | `INFEASIBLE_NON_COMPENSATORY` |
| `CTRL_shuffled_visit` | 96 | 0.2218 | 0.3802 | 0.1232 | 0.2923 | 0.5000 | 0.1643 | 0.234 (0.938) | 3.760 | `INFEASIBLE_NON_COMPENSATORY` |
| `CTRL_output_confidence` | 16 | 0.2123 | 0.4635 | 0.0484 | 0.2748 | 0.5347 | 0.0601 | 0.000 (0.000) | 1.159 | `INFEASIBLE_NON_COMPENSATORY` |
| `CTRL_exact_adjoint_symbolic` *(upper bound)* | 960 | 1.0000 | 0.7500 | 0.7402 | 1.0000 | 0.9167 | 0.9862 | 0.000 (0.000) | 7.463 | `SYMBOLIC_UPPER_BOUND_EXCLUDED` |

### 3.2 Per-Regime Diagnostic Breakdown (`N = 16` Held-Out Roots Each)

- **`R1_coupled_delayed_visible`** (cross-visit norm growth `3.00×`, delayed-visible Gramian mean `125.5`):
  `POSITRON_bidir_obs` achieves `SemVal = 0.8542`, `Causal = 0.8682` (`Abst = 0.000`), cleanly beating `SAE_static_recon` (`Causal = 0.0061`) and `BAE_transition_obs` (`SemVal = 0.8750`, `Causal = 0.2062`) on causal perturbation attribution despite lower raw Euclidean reconstruction (`0.6035` vs `0.8913` / `0.9539`).
- **`R2_dark_fiber_dissociation`** (`97.7%` dark-fiber nuisance energy):
  `SAE_static_recon` achieves **`Recon = 0.9572`** yet **`Causal = 0.0001`** and `SemVal = 0.3333`. `BAE_transition_obs` achieves `Recon = 0.9857` and `SemVal = 0.8333` yet `Causal = 0.1594`. `POSITRON_bidir_obs` achieves **`SemVal = 0.9167`** and **`Causal = 0.9498`** (`+0.9496` over `SAE`, `16/16` wins, $p = 3.05 \times 10^{-5}$).
- **`R3_wrong_attractor_trap`** (high-confidence wrong attractors, wrong terminal confidence `0.988`):
  `CTRL_output_confidence` collapses (`SemVal = 0.3958`, `Causal = 0.0766`), whereas `POSITRON_bidir_obs` achieves `SemVal = 0.7917`, `Causal = 0.7936` (`BAE` reaches `SemVal = 0.7500` but `Causal = 0.1672`).
- **`R4_unobservable_negative`** (zero delayed-visible Gramian, max norm `1.15e-30`, Latin-balanced 25% uniform transitions):
  All seven methods — including `CTRL_exact_adjoint_symbolic` (`SemVal = 0.2500`, `Causal = 0.0021`) — are bounded near uniform chance (`max SemVal = 0.2708`, `max Causal = 0.0134`). `POSITRON_bidir_obs` emits **100% honest `UNKNOWN` abstention (`1.000` on `R4` vs `0.000` on `R1–R3`)**.

### 3.3 Paired Independent-Root Contrasts (Holm-Bonferroni Adjusted)

On observable support (`R1–R3`, `N = 48`), `POSITRON_bidir_obs` wins **`48W / 0T / 0L` (Holm $p = 3.55 \times 10^{-14}$)** on causal perturbation fidelity against **every** deployable baseline (`SAE`: `+0.8645`; `BAE`: `+0.6930`; `CTRL_static_only`: `+0.8060`; `CTRL_shuffled_visit`: `+0.7062`; `CTRL_output_confidence`: `+0.8104`), and on `N = 64` overall beats `SAE` (`+0.6477`, `48W/15T/1L`, Holm $p = 3.55 \times 10^{-13}$), `BAE` (`+0.5197`, `48W/16T/0L`, Holm $p = 3.55 \times 10^{-14}$), `CTRL_shuffled_visit` (`+0.5297`, `48W/16T/0L`, Holm $p = 3.55 \times 10^{-14}$), `CTRL_static_only` (`+0.6045`, `48W/16T/0L`, Holm $p = 3.55 \times 10^{-14}$), and `CTRL_output_confidence` (`+0.6045`, `48W/13T/3L`, Holm $p = 1.97 \times 10^{-11}$). On forward `SemVal`, `BAE_transition_obs` and `POSITRON_bidir_obs` are an honest statistical near-tie (`R1–R3` diff `+0.0347`, Holm $p = 0.332$; overall `N = 64` diff `-0.0417`, Holm $p = 0.345$ due to `POSITRON`'s `R4` abstention) — sharpening the central distinction that **forward transition modeling alone does not recover retrospective causal sensitivity**.

---

## 4. Workstream 3 — Non-Compensatory 3D EvalMath Frontier & Banked Negative Results

Audited by [`evalmath_positron_frontier.py`](evalmath_positron_frontier.py) into [`receipts/evalmath_positron_frontier.json`](receipts/evalmath_positron_frontier.json) with `6/6` exact CLI subprocess parity against unmodified `evalmath_preflight.py` (`bc45006d...`):

1. **Confirmed Reconstruction-vs-Causality Dissociation (`SAE_static_recon` & `BAE_transition_obs`):**
   - On `R2_dark_fiber_dissociation` (`N = 16`): `SAE` `recon - causal = +0.9571`, `95% CI [0.9510, 0.9628]`, `16/16 > 0.25`, sign $p = 3.05 \times 10^{-5}$.
   - Overall (`N = 64`): `SAE` `recon - causal = +0.8903`, `64/64`, sign $p = 1.08 \times 10^{-19}$.
   - Under an **unconstrained compensatory** 3D frontier (`Recon, SemVal, -Cost`), all six deployable methods — including broken `SAE` and `BAE` — would falsely appear Pareto-nondominated! Under non-compensatory floors (`SemVal >= 0.70`, `Causal >= 0.70`, strict control superiority, `cost_ms <= 150 ms`), both `SAE` and `BAE` are disqualified (`INFEASIBLE_NON_COMPENSATORY`).
2. **Singleton Deployable Frontier on Observable Support (`R1–R3`, `N = 48`):**
   - Both the primary 3D frontier (`Recon, SemVal, -Cost`) and causal sensitivity frontier (`Recon, Causal, -Cost`) yield `certified_global_frontier = ["POSITRON_bidir_obs"]`. `CTRL_exact_adjoint_symbolic` is strictly excluded as `SYMBOLIC_UPPER_BOUND_EXCLUDED`.
3. **Explicit Banked Negative Result #1 — Pooled `N = 64` Unconditional Floor Failure (`R4` Abstention):**
   - Because `25%` of pooled roots (`16/64`) belong to zero-Gramian `R4_unobservable_negative` where `POSITRON_bidir_obs` honestly abstains (`UNKNOWN`), unconditional pooled averages drop to `SemVal = 0.6406` and `Causal = 0.6529` (below the unrelaxed `0.70` hard floor; theoretical ceiling `0.75`), yielding `certified_deployable_frontier = []` on pooled `N = 64`. We bank this honestly rather than relaxing floors or dropping abstention.
4. **Explicit Banked Negative Result #2 — Unmodified `evalmath_preflight.py` (`bc45006d...`) Returns `BLOCKED`:**
   - Across all `6/6` preflight runs (`N = 64`, `order_statistic_rank = 64/64`), unmodified `evalmath_preflight.py --strict --report` returns `statistical_gate = "BLOCKED"` (`strict_exit_code = 2`, `confirmation_authorized = false`):
     - `negative_control_sae_vs_static_causal`: `NO_POSITIVE_PILOT_SIGNAL` (`mean = -0.0432`, `worst_sham = 0.5822`).
     - `positron_vs_sae_causal` (`mean = +0.6477`), `positron_vs_shuffled_visit_causal` (`mean = +0.5297`), `positron_vs_shuffled_visit_semantic` (`mean = +0.2604`), `positron_vs_static_only_semantic` (`mean = +0.1823`), `positron_vs_output_confidence_semantic` (`mean = +0.1771`): all `TARGET_BELOW_EFFECT_FLOOR` because single-root discrete sham differences (`CTRL_shuffled_visit - CTRL_static_only`) reach `worst_sham = 0.5822` (causal) and `1.0000` (3-transition semantic) at `N = 64` (`95%/95%` order-statistic rank `64/64`).
   - Preserved verbatim without relaxing EvalMath tolerances or editing `evalmath_preflight.py`.

---

## 5. Claim-Local Decision & Next Gate

- **Banked Positive:** Formally proved (12/12 Lean 4.35.0 theorems) and empirically qualified on CPU (`N = 64` roots, `20.25 s`) that single-pass learned bidirectional observers trained with frozen-model adjoint supervision isolate retrospective causal relevance that static SAE reconstruction (`0.0001` on `R2`) and forward-only BAE transition models (`0.1776` on `R1–R3`) miss, while honestly abstaining (`1.000`) when delayed-visible observability vanishes (`R4`).
- **Banked Negative / Governance `HOLD`:** Pooled unconditional frontier (`[]`) and unmodified `evalmath_preflight.py` (`BLOCKED` under discrete single-root sham maxima) remain strictly on **`HOLD`** (`confirmation_authorized = false`). Any future frozen-LLM transfer (e.g. single frozen looped `Nanbeige` or `Basil` BF16 checkpoint on fresh disjoint splits) MUST follow [`PREREGISTERED_FROZEN_MODEL_PROTOCOL.md`](PREREGISTERED_FROZEN_MODEL_PROTOCOL.md) with `0` base-weight updates, all five mandatory controls, hardware-only CPU latency accounting, and all five historical confirmation reserves strictly untouched.
