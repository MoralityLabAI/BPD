# NK-COHOMOLOGY-01 Report — Local-to-Global Semantic Consistency (Centipede Local Observers)

**Study ID:** `NK-COHOMOLOGY-01-LOCAL-TO-GLOBAL-SEMANTIC-CONSISTENCY`  
**Formal & Fixture Verdict:** **`QUALIFIED_THEOREM_AND_PREDICTIONS_LOCKED`** (`confirmation_authorized = false`, `synthetic_wholesale_transfer_claimed = false`, `production_safety_claim = false`, `0.0 MiB` discrete GPU VRAM, all `5/5` sealed reserves `SEALED_UNTOUCHED`).  
**Companion Documents:** [`THEORY.md`](THEORY.md) · [`PREDICTIONS.md`](PREDICTIONS.md) · [`VERDICT.md`](VERDICT.md) · [`PREREGISTRATION.json`](PREREGISTRATION.json) · [`lean/NkCohomology01/SemanticCohomology.lean`](lean/NkCohomology01/SemanticCohomology.lean)

---

## 1. Executive Summary

Prior Nietzsche's Key studies established that apparent recurrent contraction is coordinate-gauge sensitive (`NK-GDL-01`, `f39f184c`) and that local context-indexed partial observers are strictly safer than purported universal decoders (`NK-GDL-02`, `0dc455be`). `NK-COHOMOLOGY-01` addresses the constructive next question: **given a finite family of local Centipede observers attached across recurrent visits and verified rewrite/flip pairs, when can local observations be glued into a unique, gauge-invariant global semantic trajectory — and what exact mathematical obstructions block gluing?**

We formalize the Centipede local-observer graph and its canonical **Centipede Quad Prism** $P_{R+1} \times C_4$, audit when a cochain complex is genuinely justified versus trivial or undefined, prove **18 kernel-verified `sorry`-free theorems in pure Lean 4.35.0** (zero Mathlib dependency, `-DwarningAsError=true`, `0` warnings), verify all algebraic, Hodge, Loewner, counterexample, and partial-support claims across **7 deterministic CPU fixtures (`0/200` adversarial Loewner violations)**, and freeze **5 falsifiable empirical predictions (`P1–P5`)** for future native-model testing without claiming wholesale transfer from synthetic arithmetic cohomology.

![Centipede Prism Topology, Bianchi Regimes, and Hodge Separation](plots/fig1_centipede_prism_and_hodge_regimes.svg)

---

## 2. Standalone Lean 4.35.0 Kernel Verification (`18/18` Theorems, `0` Warnings, `sorry`-Free)

Compiled via [`src/verify_lean_proofs.py`](src/verify_lean_proofs.py) (`lean -DwarningAsError=true`, [`receipts/lean_verification.json`](receipts/lean_verification.json), source SHA-256 `1a60c5a4f924e632691efa37d283066fe3d17f355824d679a6f3f975516173e4`):

| # | Lean Theorem (`NkCohomology01.*`) | Axioms | Formal Result |
| :---: | :--- | :--- | :--- |
| T1 | `naive_cochain_is_coboundary` | `[]` | Single-state naive differences $\omega_{\mathrm{naive}}$ are always coboundaries ($[\omega_{\mathrm{naive}}] = 0$: fake-cohomology rule). |
| T2 | `cochain_complex_iff_flat` | `[propext]` | $(\forall s,\; \delta^1(\delta^0 s)(f) = 0) \iff T_{e_2} \circ T_{e_1} = T_{e_3} \circ T_{e_4}$ (no invertibility required). |
| T3 | `layer1_latent_transport_invariance` | `[propext, Quot.sound]` | Arbitrary vertex latent bijections leave both $\omega_{\mathrm{int}}$ and $\omega_{\mathrm{offset}}$ strictly identical. |
| T4a | `layer2_sheaf_iso_cochain_and_exactness` | `[Quot.sound]` | Cellular sheaf isomorphism commutes with $\delta^0$ and preserves coboundary exactness. |
| T4b | `layer2_local_system_delta1_and_flatness` | `[]` | Semantic stalk automorphisms intertwine $\delta^1$ and preserve 2-cell flatness. |
| T5 | `layer3_affine_shift_invariance` | `[Quot.sound]` | Observer shift $\omega \mapsto \omega + \delta^0 b$ preserves exactness, flat $\delta^1$, and Hodge harmonic component $h$. |
| T6 | `hodge_pythagoras_optimality_unique` | `[]` | Exact Pythagoras $\|\omega\|^2 = \|\delta^0 b^*\|^2 + \|h\|^2$, global least-squares optimality, and PD uniqueness of $h$. |
| T7 | `tree_vanishing_invertible` | `[propext, Quot.sound]` | On any finite tree ($\beta_1 = 0$) with invertible $T_e$, $H^1(G; \mathcal{F}) = 0$ (unbranched visit chains are gauge-blind). |
| T8 | `fundamental_cycle_exact_iff_invertible` | `[propext, Classical.choice, Quot.sound]` | Exact gluing iff $\exists x,\; x - \mathrm{cycleLin}_e(x) = \mathrm{cycleHol}_e(\omega)$ (reducing to $\mathrm{cycleHol}_e = 0$ when monodromy-free). |
| T9 | `centipede_prism_bianchi_identity` | `[propext]` | Exact Discrete Bianchi / Stokes identity on every prism slice $r$ (no invertibility required). |
| T10 | `quad_holonomy_conservation` | `[propext]` | Flat zero-curvature walls conserve $\mathrm{hol}(Q_R) = T_{\mathrm{vis}}^{\circ R}(\mathrm{hol}(Q_0))$; injective `RESOLVE` forces nonzero wall curvature. |
| T11 | `prism_exact_iff_base_and_walls` | `[propext, Quot.sound]` | On flat $P_{R+1} \times C_4$ (no invertibility!), $\omega \in \mathrm{im}\,\delta^0 \iff \mathrm{hol}(Q_0) = 0 \land \forall r,k,\; W_{r,k}(\omega) = 0$. |
| T12a | `anchored_uniqueness_and_observability` | `[Quot.sound]` | Unique anchored gluing + zero target-relevant dark fiber $\implies$ unique recovery of true trajectory $q(h)$. |
| T12b | `anchored_kernel_trivial_connected_inv` | `[propext, Quot.sound]` | On connected invertible graphs, any nonempty anchor set kills $\ker(\delta^0) \cap \ker(\mathrm{res}_{V_{\mathrm{anc}}})$. |
| T13 | `ce1_tree_noninvertible_obstruction` | `[propext, Quot.sound]` | `CE-1`: 3-vertex convergent fork tree ($\beta_1 = 0$) with $T = (0,0)$ has un-gluable $\omega = (0,1)$. |
| T14 | `ce2_hidden_cycle_blindness` | `[propext, Quot.sound]` | `CE-2a/b/c`: Complete non-invertible 3-cycle dichotomy (sheaf FN, surjectivity lemma + local FP, anchored FN). |
| T15 | `ce3_dark_fiber_and_ce4_curvature` | `[propext, Quot.sound]` | `CE-3a/b` (dark-fiber & unanchored ghosts on $P_2 \times C_4$) + `CE-4` (curved square $\delta^1 \delta^0 b = -2$). |
| T16 | `ce5_hollow_cylinder_and_ce6_relu_gap` | `[propext, Quot.sound]` | `CE-5` (hollow cylinder flat walls, un-gluable, exact `Int` Hodge `32 = 24 + 8`) + `CE-6` (ReLU non-transfer). |

---

## 3. Deterministic CPU Verification Fixtures (`F1`–`F7`, [`receipts/cpu_fixtures_receipt.json`](receipts/cpu_fixtures_receipt.json))

### 3.1 Cochain Invariance, Centipede Prism $P_4 \times C_4$, and Tree/Monodromy Checks (`F1`–`F3`)

- **`F1` (3-Layer Gauge Invariance & `9×` Visit-Drift Control):** On $P_3 \times C_4$ (`12V, 20E, 11 squares`, `d = 2`, flat signed transport $T_{\mathrm{flip}} = -I$):
  - `T1` naive cochain harmonic norm: `4.89e-14` (`0`); `T2` flatness error `‖D1 D0‖_∞ = 0.0`.
  - `T3` Layer-1 `GL(4)` latent transport max diff: `5.33e-15`.
  - `T4` Layer-2 sheaf isomorphism with congruence metric $W'_k = ((\alpha^k)^{-1})^\top W_k (\alpha^k)^{-1}$: cochain commutation error `1.78e-15`, harmonic norm diff **`0.0`**, $\eta_{\mathrm{obs}}$ diff **`0.0`**.
  - `T5` Layer-3 **`9×` cross-loop visit-drift stress test** (mirroring `Nanbeige4.2-3B` in `P2`): raw norm jumps `28.78 → 94.88` (`3.3×`), obstruction ratio $\eta_{\mathrm{obs}}$ drops **`10.9×`** (`0.3192 → 0.0294`), while harmonic obstruction norm $\|\omega_{\mathrm{harm}}\|_{W_1}$ stays strictly invariant (`diff = 7.11e-15`).
- **`F2` (Centipede Quad Prism $P_4 \times C_4$ — Exact Topology, 3-Way Hodge & Bianchi Regimes):**
  - Exact dimensions: `16V, 28E, 12 walls, 4 quads`, $\dim H^0 = 1$, $\beta_1(1\text{-skel}) = 13$, $\dim H^1(X_{\mathrm{cyl}}) = 1$, $\dim H^1(X_{\mathrm{full}}) = 0$, $\dim H^2(X_{\mathrm{full}}) = 3$.
  - `PERSIST` (topological cylinder class): `hol(Q_0..Q_3) = [1, 1, 1, 1]`, wall curvature `[0, 0, 0]`, Bianchi err `0.0`, $\eta_{\mathrm{top}} = 0.250$, $\eta_{\mathrm{curv}} = 0.000$.
  - `RESOLVE` (genuine resolution at slice $1 \to 2$): `hol = [1, 1, 0, 0]`, wall curvature `[0, 1, 0]`, exact Bianchi ratio **$\rho_{\mathrm{bianchi}}(1) = 1.000$**, $\eta_{\mathrm{top}} = 0.125$, $\eta_{\mathrm{curv}} = 0.2185$.
  - `FORGETFUL_ERASE` (rank-0 visit erasure at slice $1$): `hol = [1, 1, 0, 0]` with `[0, 0, 0]` wall curvature *only* by collapsing $T_{\mathrm{vis}} \to 0$.
- **`F3` (Tree Vanishing & Monodromy Verification):** Unbranched chains $P_2, P_4, P_8$ ($\beta_1 = 0$) yield `max ‖ω_harm‖ <= 2.44e-14` across 75 random cochains. On a Möbius-twisted 4-cycle ($T_{\mathrm{cycle}} = -1$), `hol = 2` is an exact $\mathbb{Z}$-coboundary $s = (1,1,1,1)$ while `hol = 1` admits only the non-integer rational solution $s = (\frac{1}{2}, \frac{1}{2}, \frac{1}{2}, \frac{1}{2})$, verifying the monodromy correction in `T8`.

### 3.2 Quantitative Gluing Stability (`F5`) & Partial Support $X_{\mathrm{supp}}$ (`F6`–`F7`)

![Adversarial Loewner Stability Bounds and Partial-Support Sentinel Audit](plots/fig2_loewner_stability_and_partial_support.svg)

- **`F5` (Anchored Gluing & 200 Adversarial Loewner SPD Trials):**
  - Anchored spectral gap $\sigma_{\min}(\delta^0_{\mathrm{anc}}) = 0.3275$; edge residual norm `0.9124 >= η = 0.9099`; true trajectory error `0.9475 <= sharp Theorem 5D bound 3.6726 < naive total-noise bound 4.6050` (harmonic noise cancels from $s^* - s_{\mathrm{true}}$).
  - Across `200` adversarial SPD perturbations pushing eigenvalues to $1 \pm 0.99a$ over $a \in \{0.05, 0.15, 0.30, 0.50, 0.70\}$: **`0 / 200` violations** across all five Loewner bounds (tightness up to `0.983` on $\sigma_{\min}$ and `0.932` on $\eta_{\mathrm{obs}}$).
- **`F6` (Partial-Support Restriction $X_{\mathrm{supp}}$ vs. Forced-Total Imputation):**
  - On zero-abstention `S0`, $X_{\mathrm{supp}}$ and $X_{\mathrm{tot}}$ match identically (`0.3267`, `0.0` sentinel jump).
  - On partially abstaining cyclic prisms `S1` (`12.5%` abstain, $\beta_1 = 10$) and `S2` (`37.5%` abstain, $\beta_1 = 6$), $X_{\mathrm{supp}}$ has **`0.0` sentinel drift**, while forced-total $X_{\mathrm{tot}}$ jumps by `+6.22` (`0.33 → 6.54`) and `+16.75` (`0.33 → 17.08`) under sentinel shift `0 → 10`.
  - On heavily abstaining `S3` (`75%` abstain, leaving a single chain with $\beta_1 = 0$), $X_{\mathrm{supp}}$ explicitly outputs **`UNDECIDABLE_ACYCLIC`** rather than misreporting `0.0` consistency, whereas $X_{\mathrm{tot}}$ swings from `1.4e-14` (`sent=0`) to `32.19` (`sent=10`).
- **`F7` (Read-Only Diagnostic Mapping on Pinned `NK-GDL-02` `0dc455be` Dev Metrics):**
  - `Dory 1.0-4B` vs. `Huginn-0125` on `BLC-21` `N1–N3` (`95.5%–100%` unanchored chart agreement, CKA `0.243 → 0.389`, yet `0.000` `EvidFlip` and `-0.069` flip cosine) illustrates `CE-3` / Prediction `P4` (`COMMON_ERROR_MIRAGE` under unanchored/dark-fiber collapse).
  - Held-out `N4` (`0.0%–1.56%` vertex survival $\implies$ 4-cycle survival upper bound `< 2.4e-7`) illustrates Prediction `P5`, where $X_{\mathrm{supp}}$ properly abstains (`ABSTAIN / UNDECIDABLE_ACYCLIC`).

---

## 4. Six Exact Counterexamples & Non-Transfer Boundary (`F4`, `T13`–`T16`)

![Exact Counterexamples CE-1 through CE-6 and ReLU Non-Transfer Witness](plots/fig3_counterexamples_ce1_to_ce6.svg)

All six counterexamples (`CE-1` through `CE-6`) agree identically between pure Lean 4.35.0 (`T13`–`T16`) and exact-rational Python (`F4`). In particular, `CE-6` proves explicitly why **synthetic arithmetic cohomology does not transfer wholesale**: a piecewise-linear ReLU diamond square is identically flat with zero cohomological obstruction across the entire calibration half-line $x_0 \ge 1$, yet crosses a single hidden ReLU boundary at held-out $x_0 = -1$ (strictly away from any kink!), producing $(\delta^1 \omega_{\mathrm{int}})(f) = +1 \neq 0$, broken Jacobian flatness ($0 \neq 1$), and opposite downstream semantic poles ($+1$ vs. $-1$).

---

## 5. Prospective Path Forward (`P1–P5`)

The five preregistered predictions in [`PREDICTIONS.md`](PREDICTIONS.md) (`P1` single-chain blindness vs. prism observability, `P2` Hodge separation of `Nanbeige4.2-3B`'s `9×` cross-loop jump, `P3` Bianchi curvature localization of `RESOLVE` vs. forgetful erasure, `P4` anchored observability + dark-fiber gating of `COMMON_ERROR_MIRAGE`, and `P5` $X_{\mathrm{supp}}$ + `UNDECIDABLE_ACYCLIC` vs. forced-total imputation) specify exact falsifiers for future frozen-model evaluation under `EvalMath` / `MAM-02` discipline without opening any sealed confirmation reserves.
