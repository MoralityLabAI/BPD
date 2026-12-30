# NTH-NEST-WIRE20-01 — Formal Proof Ledger (`NthNestWire20.lean`)

Kernel-verified pure Lean 4.35.0 (`Init`-only, zero Mathlib dependency, `set_option autoImplicit false`, `-DwarningAsError=true`) formalization unifying Nth-degree nesting architectures and Wire-20 / Wire 2.0 mathematics across four pillars:

- **Part A (`NestedTower`, `NestedPCurv`)** — Inductive `N`-level reversible covering towers, multiplicative visit composition, lossless base-to-`N` observable lifting, unique deck-automorphism determination, and discrete Grothendieck–Katz `p`-curvature obstructions over `Int` vs. `Z/pZ`.
- **Part B (`Schur-Kreiss`, `Cascade`, `TC_leaky`)** — Exact `2×2` Schur core powers and nested powers, normal positive-gate non-overshoot across arbitrary nesting depth `N`, exponential-in-`N` shear compounding in upper-bidiagonal `(N+1)×(N+1)` cascades (`J_N(ρ, η)`) despite strictly contractive eigenvalues `|ρ| < 1`, signed per-channel gate symmetry breaking vs. isotropic positive scalar gates, single-level Schur–Kreiss early exit, hierarchical `N`-level telescoping, and uniform-in-depth `TC_leaky` contraction ceilings.
- **Part C (`RatSlope`, `BPDComponent`, `NestedBottleneck`)** — Exact integer cross-multiplied `N`-fold Harder–Narasimhan disjoint-site tensor slope additivity for all (including entangled) subsets `Z`, explicit non-disjoint boundary violation counterexamples for every `N`, and `N`-stage nested Arakelov dark-fiber degree-loss, volume-loss, rank-conservation, and faithfulness laws.
- **Part D (`Wire-20` & `Wire 2.0`)** — Arbitrary-dimension Pythagorean dark-fiber conservation, orthogonal-projector dark-fiber Pythagoras, exact rectangular two-sided Woodbury inverse & zero-extra-matmul low-rank wire action, Nested Wrong-Basin Indistinguishability (`Nested-WBI`) for any purely `O(d)`-invariant wire (even infinite bytes), minimal signed contragredient affine witness `W_aff(x) = ⟨w, x - c⟩` under `GL(d) ⋉ R^d` (plus exact kernel separation criterion and dark-fiber null counterexample), direct rational minimax prefix-deadline wave/visit allocation ceilings and attainment (`TGR-OMEGA-20`), and exact Wire-20 (`20 B/visit = 10 × fp16`) vs. Wire 2.0 (`72 B/visit = 36 × fp16`, exact `3.6×` ratio) byte accounting.

---

## Verification Receipt Summary

| Metric | Verified Value |
| --- | --- |
| Formalization File | `research/nth_nest_wire20_01/formal/NthNestWire20.lean` |
| SHA-256 | `a4e08e16253c0a006b0968d04ab30a6cdc6064abefae0f6645d8fa4849f90596` |
| Size / Lines | `177,853` bytes / `3,771` lines |
| Toolchain | `leanprover/lean4:v4.35.0` (`commit eb6cafb7290e8bd5f2937522d8d804f58f02bafc`) |
| Verification Command | `elan run leanprover/lean4:v4.35.0 lean -DwarningAsError=true research/nth_nest_wire20_01/formal/NthNestWire20.lean` |
| Exit Code | `0` (`0` errors, `0` warnings) |
| Audited Headline Theorems (`#print axioms`) | **`50`** (Part A: `13`, Part B: `15`, Part C: `8`, Part D: `14`) |
| Total Public `theorem` Declarations | `162` (`50` headline + `112` algebraic/rational/lattice infrastructure) |
| Private Helper `theorem` Declarations | `46` |
| `sorry` / `admit` / Custom `axiom` / `native_decide` | **`0` / `0` / `0` / `0`** |

---

## Proof Architecture

All proofs compile strictly against Lean 4.35.0 core `Init` with `set_option autoImplicit false`:

1. **Section 0 — Core Exact Algebra (`L34–L1453`):**
   - `CRing`, `CRingHom`, `Int` ring instance, constructive modular ring `ZMod p := Fin p` (`Pos p`), canonical reduction homomorphism `modPHom p : Int → ZMod p`, and `finSum`.
   - Arbitrary-dimension vectors `Vec n R`, rectangular matrices `RMat m n R`, square matrices `Mat n R`, invertible group `GLMat n R`, and orthogonal group `OrthMat d R` (with central reflection `OrthMat.negOne = -I`).
   - Exact cleared-denominator nonnegative rationals `QNN` with exact geometric (`geomNum0`, `geomNum1`) and arithmetico-geometric (`arithGeomNum`) identities powering Schur–Kreiss and `TC_leaky` bounds without real-number axioms.
2. **Part A — N-Level Nested Covering Towers & Discrete `p`-Curvature (`L1455–L1935`):**
   - `RevSystem`, `CoverLift`, `DeckAut`, `CoverIso`, `NestedTower`, multiplicative visit multiplicity `totalVisits r N = ∏_{k<N} r(k)`, and `unitalPCurv p Φ = Φ^p - I`.
3. **Part B — Recursive N-Degree Schur–Kreiss Compounding vs. Stability (`L1937–L2706`):**
   - Exact `2×2` integer core `schurCore`, recursively nested powers `nestedPowerMat2`, normal positive-gate products `normalGatedProd`, `(N+1)×(N+1)` upper-bidiagonal shear cascade `cascadeMat N ρ η`, signed vs. isotropic diagonal gates `diagGate2`, and `MetricSpaceQ` + `KreissEarlyExitGate` hierarchical early-exit telescoping.
4. **Part C — N-Fold Harder–Narasimhan Tensor Slopes & Arakelov Loss (`L2708–L3083`):**
   - Exact signed rational slopes `RatSlope`, constructive `BPDComponent` with N-fold disjoint tensor product `nFoldTens`, and `ArakelovLattice` / `ExactProjection` / `NestedBottleneck` chains.
5. **Part D — Wire-20 & Wire 2.0 Foundations (`L3085–L3709`):**
   - Arbitrary-dimension inner-product Pythagoras and orthogonal-projector residual conservation, exact rectangular Woodbury inverse, `NestedTraj` + `OrthInvariantWire` + `resolveSpiral` / `wrongSpiral`, affine chart group `AffChart` + contragredient `wAff`, `natPrefixSum` + `deadlineCeiling` minimax wave allocation, and canonical `Wire20Layout` / `Wire20V2Layout` byte accounting.

---

## Complete Headline Theorem Table & Axiom Audit (50 Audited Theorems)

### Part A — N-Level Nested Covering Towers & Discrete `p`-Curvature (`13` Theorems)

| # | Theorem | Line | Key Mathematical Result | Axioms (`#print axioms`) |
| --- | --- | --- | --- | --- |
| A1 | `nestedTower_word_equivariant` | `L1602` | `(T.projToBase N).proj (runWord w s) = runWord w ((T.projToBase N).proj s)` for all `N, w, s` | `[]` |
| A2 | `nestedTower_invWord_equivariant` | `L1610` | Inverse-word equivariance across arbitrary nesting degree `N` | `[]` |
| A3 | `nestedTower_observable_lossless_lift` | `L1619` | Base-level readout lifts losslessly to level `N` and is invariant under every deck automorphism `σ` | `[]` |
| A4 | `nestedTower_deck_aut_unique_on_connected_regular` | `L1629` | Pointwise-unique deck automorphism connecting any two fiber points in a connected regular `N`-tower | `[]` |
| A5 | `nestedTower_cover_iso_unique_up_to_deck` | `L1644` | Any two compatible `N`-level tower isomorphisms into a connected regular target differ by a unique `σ` | `[]` |
| A6 | `nestedTower_visit_product_composition` | `L1681` | `totalVisits r (N+1)` word repetitions factor into `r N` outer iterations of `totalVisits r N` inner visits, projecting equivariantly to level `0` | `[propext]` |
| A7 | `totalVisits_pos` | `L1692` | `∀ k < N, 0 < r k → 0 < totalVisits r N` | `[]` |
| A8 | `unipotent_shear_pCurv_exact` | `L1709` | For any `E² = 0` over any `CRing R`, `(I + E)^p = I + p • E` and `Ψ_p(I + E) = p • E` | `[propext, Quot.sound]` |
| A9 | `unipotent_shear_int_obstruction` | `L1730` | Any nonzero integral `E` (`E² = 0`) has `Ψ_p(I + E) ≠ 0` and `(G(I+E)G⁻¹)^p ≠ I` for all `p > 0, G ∈ GL(d, Int)` | `[propext, Quot.sound]` |
| A10 | `unipotent_shear_char_p_collapse` | `L1774` | Modulo `p > 0`, every square-zero integral shear collapses: `Ψ_p((I + E) mod p) = 0` (`char-p` blindness) | `[propext, Quot.sound]` |
| A11 | `unipotent_unitShear_mod_p_iff_dvd` | `L1786` | For `p > 1`, `Ψ_q((I + E_01) mod p) = 0 ↔ p ∣ q` (coprime orders preserve nonzero modular `p`-curvature) | `[propext, Quot.sound]` |
| A12 | `nested_cyclic_covers_simultaneous_trivialization` | `L1855` | If every level `k < N` has finite cyclic cover order `m_k ∣ M` (up to `GL` gauge), all levels trivialize at `M`, and commuting level products trivialize at `M` | `[propext, Quot.sound]` |
| A13 | `nested_level_unipotent_obstruction_breaks_tower` | `L1911` | A single nonzero integral unipotent shear at level `k₀` blocks common finite trivialization at every `M > 0`, while collapsing mod `p` for every `p ∣ M` | `[propext, Quot.sound]` |

### Part B — Recursive N-Degree Schur–Kreiss Compounding vs. Normal Stability (`15` Theorems)

| # | Theorem | Line | Key Mathematical Result | Axioms (`#print axioms`) |
| --- | --- | --- | --- | --- |
| B1 | `schur2_pow_exact` | `L2013` | `S(ρ, η)^k = [[ρ^k, k · ρ^(k-1) · η], [0, ρ^k]]` for all `k : Nat` | `[propext, Quot.sound]` |
| B2 | `schur2_comp_exact` | `L2044` | `S(r₁, e₁) · S(r₂, e₂) = S(r₁ r₂, r₁ e₂ + e₁ r₂)` | `[propext]` |
| B3 | `schur2_nested_power_exact` | `L2057` | `((S(ρ, η)^{r₀})^{r₁}...)^{r_{N-1}} = S(ρ^K, K · ρ^{K-1} · η)` where `K = totalVisits r N` | `[propext, Quot.sound]` |
| B4 | `normal_positive_gate_nested_monotone` | `L2091` | Zero-shear (`η = 0`) `N`-level nesting with positive contractive scalar gates `0 < g_k ≤ q_k` and `|ρ_k| ≤ q_k` contracts monotonically with zero overshoot | `[propext, Quot.sound]` |
| B5 | `cascade_mat_upper_triangular_and_eigenvalues` | `L2217` | `(N+1)×(N+1)` nested cascade `J_N(ρ, η)` is upper-triangular with all `N + 1` diagonal eigenvalues equal to `ρ` | `[propext, Classical.choice, Quot.sound]` |
| B6 | `cascade_normal_zero_overshoot` | `L2234` | When `η = 0`, `‖J_N(ρ, 0)^t v‖² = (ρ²)^t ‖v‖²` (exact zero overshoot for every `N, t, v`) | `[propext, Quot.sound]` |
| B7 | `cascade_exponential_shear_compounding_exact` | `L2268` | Exact closed-form `(J_N(ρ, η)^N e_N)_0 = η^N` and `(J_N(ρ, η)^N e_N)_N = ρ^N` for all nesting depths `N` | `[propext, Quot.sound]` |
| B8 | `cascade_exponential_transient_amplification` | `L2336` | For `0 ≤ p < q < e` (`|ρ| = p/q < 1`, `η = e/q > 1`), `(p²)^N < (q²)^N < (e²)^N ≤ ‖J_N(p, e)^N e_N‖²` (exponential-in-`N` blowup despite contractive spectrum) | `[propext, Quot.sound]` |
| B9 | `cascade_flat_vs_nested_witness` | `L2366` | Concrete witness (`ρ = 1/2, η = 3`): top-level normalized transient grows as `3, 9, 27, 81 = 3^N` across `N = 1, 2, 3, 4` | `[propext, Quot.sound]` |
| B10 | `signed_gate_breaks_symmetry_and_normality` | `L2390` | For symmetric `M = [[a, b], [b, d]]`, `‖(G M)ᵀ(G M) - (G M)(G M)ᵀ‖_F² = 8 b² (a + d)²` under `G = diag(1, -1)`; breaks symmetry and normality strictly when `b ≠ 0, a + d ≠ 0` | `[propext, Quot.sound]` |
| B11 | `isotropic_positive_gate_preserves_symmetry_and_normality` | `L2453` | Isotropic scalar gate `diag(g, g)` preserves exact symmetry `(G M)ᵀ = G M` and zero commutator norm² `= 0` | `[propext, Quot.sound]` |
| B12 | `signed_vs_isotropic_gate_concrete_witness` | `L2471` | Contractive symmetric `M = (1/10)[[4, 2], [2, 4]]`: signed gate gives asymmetric matrix with commutator norm² `= 2048 > 0`; isotropic gate gives symmetric matrix with `0` | `[]` |
| B13 | `single_level_schur_kreiss_early_exit` | `L2563` | Single-level Schur–Kreiss early-exit certificate: `dist(x_{t0+1}, x_{t0+H}) ≤ (ρ/(1 - ρ) + η/(1 - ρ)²) · δ` | `[propext, Quot.sound]` |
| B14 | `nested_early_exit_telescoping_bound` | `L2617` | Hierarchical `N`-level early-exit telescoping bound across `N` Schur–Kreiss levels with contractive leaky weights `leak_k ≤ 1` | `[propext, Quot.sound]` |
| B15 | `tc_leaky_uniform_depth_ceiling` | `L2650` | Under strict leaky contraction `E(k+1) ≤ (p/q) E(k) + ε` (`p < q`, `E(0) = 0`), `E(N) ≤ (q/(q - p)) · ε` uniformly for ALL nesting depths `N` | `[propext, Quot.sound]` |

### Part C — N-Fold Harder–Narasimhan Tensor Slopes & Arakelov Dark-Fiber Loss (`8` Theorems)

| # | Theorem | Line | Key Mathematical Result | Axioms (`#print axioms`) |
| --- | --- | --- | --- | --- |
| C1 | `BPDComponent.nFoldTens_rk` | `L2829` | `rk(c₁ ⊗ ... ⊗ c_N) = ∏_{k=1}^N rk(c_k)` | `[propext]` |
| C2 | `BPDComponent.nFoldTens_slope_add` | `L2836` | N-fold disjoint tensor slope additivity by induction on `N`: `μ(c₁ ⊗ ... ⊗ c_N) ≤ ∑_{k=1}^N μ_k` | `[propext, Classical.choice, Quot.sound]` |
| C3 | `BPDComponent.nFold_family_tensor_slopes_add` | `L2897` | Every arbitrary subset `Z` (separable or entangled) of `F₁ × ... × F_N` satisfies `μ(Z) ≤ ∑_{k=1}^N μ_k` | `[propext, Classical.choice, Quot.sound]` |
| C4 | `BPDComponent.nFold_non_disjoint_boundary_counterexample` | `L2916` | Constructive counterexample for every `N`: boundary overlap synergy `+1` strictly violates `∑_{k=1}^N μ_k` | `[propext, Quot.sound]` |
| C5 | `NestedBottleneck.nested_bottleneck_dark_fiber_deg_loss` | `L3014` | `deg₀(X) - deg_N(X_N) ≤ ∑_{k=0}^{N-1} deg_k(X_k ∩ ker f_k)` across `N` nested bottlenecks | `[propext, Quot.sound]` |
| C6 | `NestedBottleneck.nested_bottleneck_dark_fiber_vol_loss` | `L3030` | `∑_{k<N} deg(ker_k) ≤ ∑_{k<N} vol(ker_k)` and total Arakelov degree loss `≤ ∑_{k<N} vol(ker_k)` | `[propext, Quot.sound]` |
| C7 | `NestedBottleneck.nested_bottleneck_rank_conservation` | `L3050` | Exact `N`-stage rank conservation `rk₀(X) = rk_N(X_N) + ∑_{k=0}^{N-1} rk_k(X_k ∩ ker f_k)` | `[propext, Quot.sound]` |
| C8 | `NestedBottleneck.nested_bottleneck_faithful_zero_loss` | `L3063` | Trivial dark fiber (`X_k ∩ ker f_k = ⊥`) at all stages `k < N` implies `deg₀(X) ≤ deg_N(X_N)` | `[propext, Quot.sound]` |

### Part D — Wire-20 (`20 B/visit`) & Wire 2.0 (`72 B/visit`) Foundations (`14` Theorems)

| # | Theorem | Line | Key Mathematical Result | Axioms (`#print axioms`) |
| --- | --- | --- | --- | --- |
| D1 | `pythagorean_dark_fiber_conservation` | `L3094` | `⟨x_wire, x_resid⟩ = 0 → ‖x_wire + x_resid‖² = ‖x_wire‖² + ‖x_resid‖²` in arbitrary `d, R` | `[]` |
| D2 | `orthogonal_projector_dark_fiber_pythagoras` | `L3106` | Symmetric idempotent projector `P` induces orthogonal wire/residual split with `‖x‖² = ‖P x‖² + ‖x - P x‖²` | `[propext, Quot.sound]` |
| D3 | `woodbury_low_rank_wire_identity` | `L3141` | Exact two-sided inverse `(A + U C V) W = W (A + U C V) = I` for `W = A⁻¹ - A⁻¹ U S⁻¹ V A⁻¹` (`S = C⁻¹ + V A⁻¹ U`), plus factored zero-extra-matmul vector action | `[propext, Quot.sound]` |
| D4 | `gram_and_holonomy_traces_are_orth_invariant` | `L3269` | All cross-level inner products, squared norms, and holonomy power traces `tr(Φ_k^p)` are strictly `O(d, R)`-invariant | `[propext, Quot.sound]` |
| D5 | `nested_wbi_indistinguishability` | `L3316` | **Nested-WBI**: ANY purely `O(d+1)`-invariant wire (even infinite bytes) gives identical output on `resolveSpiral` (`x₀ ≥ 10`) vs. reflected `wrongSpiral` (`x₀ ≤ -10`) across all `N` nesting levels | `[propext, Quot.sound]` |
| D6 | `wAff_affine_contragredient_invariant` | `L3367` | `W_aff((A⁻¹)ᵀ w, A c + b, A x + b) = W_aff(w, c, x)` under ALL `(A, b) ∈ GL(d, R) ⋉ R^d` | `[propext, Quot.sound]` |
| D7 | `wAff_separates_iff_non_ker` | `L3377` | `W_aff(w, c, x_star) ≠ W_aff(w, c, x_wrong) ↔ ⟨w, x_star - x_wrong⟩ ≠ 0` | `[propext, Quot.sound]` |
| D8 | `wAff_breaks_nested_wbi_sign_flip` | `L3411` | Single signed scalar `W_aff` flips sign (`≥ 10` vs. `≤ -10`) between `resolveSpiral` and `wrongSpiral` at every level `k` and step `t` | `[propext, Quot.sound]` |
| D9 | `wAff_dark_fiber_null_counterexample` | `L3454` | Explicit witness with `x_star ≠ x_wrong` in `ker(w)` where `W_aff` is blind for every center `c` | `[propext, Quot.sound]` |
| D10 | `minimax_wave_prefix_ceiling_upper_bound` | `L3545` | Every feasible schedule `∑_{j≤k} a_j ≤ C_k` achieving rate `R ≤ a_i / w_i` satisfies `R ≤ C_k / ∑_{j≤k} w_j` for all `k` | `[propext, Quot.sound]` |
| D11 | `minimax_wave_total_capacity_ceiling` | `L3571` | Total-capacity ceiling `R ≤ cap / ∑ w_i`, plus uniform discrete floor `r · m ≤ cap` | `[propext, Quot.sound]` |
| D12 | `minimax_wave_profile_exact_attainment` | `L3600` | Any feasible schedule matching a bottleneck prefix ceiling `kStar` attains the exact global rational minimax optimum (no feasible schedule can beat it) | `[propext, Quot.sound]` |
| D13 | `omega20_wave_schedule_optimum_witness` | `L3632` | Concrete 4-wave `TGR-OMEGA-20` witness (`w = [1,2,4,8]`, `C = [4,10,21,50]`, `a* = [3,6,12,24]`) attaining exact minimax rate `3` | `[propext, Quot.sound]` |
| D14 | `wire20_and_wire2_0_byte_accounting` | `L3697` | Exact `Wire-20 = 4+2+4+4+4+2 = 20 B/visit = 10 × fp16`, `Wire-2.0 = 64+4+2+2 = 72 B/visit = 36 × fp16`, and exact `5 · Wire2.0 = 18 · Wire20` (`3.6×`) across any `N`-level nesting | `[propext, Quot.sound]` |

---

## Axiom Audit Breakdown

Every single one of the `50` headline theorems was audited directly inside `NthNestWire20.lean` via `#print axioms` during the `-DwarningAsError=true` kernel check:

| Axiom Set | Count | Notes |
| --- | --- | --- |
| `[]` (no axioms) | `8` | Pure constructive kernel terms (`A1–A5, A7, B12, D1`) |
| `[propext]` | `3` | Standard propositional extensionality (`A6, B2, C1`) |
| `[propext, Quot.sound]` | `36` | Standard propositional extensionality + quotient soundness (`funext` / `omega`) |
| `[propext, Classical.choice, Quot.sound]` | `3` | Standard classical choice (`B5, C2, C3`) |
| `sorryAx` | **`0`** | Zero unfinished proofs |
| `Lean.ofReduceBool` / `Lean.trustCompiler` | **`0`** | Zero compiler-trusted `native_decide` reductions |
| Custom `axiom` declarations | **`0`** | Zero user-declared axioms |

---

## Honest Scope & Limitations

1. **Exact integer / cleared-denominator rational arithmetic vs. floating point:** All inequalities and matrix identities are proved over exact `Int`, `Nat`, `ZMod p`, `QNN`, `RatSlope`, and abstract `CRing R` without floating-point rounding error. Quantization error from `fp16` / `bf16` rounding is modeled algebraically only via modular `char-p` collapse (A10–A11) and explicit residual budgets; IEEE-754 ULP error bounds are outside this formalization's scope.
2. **Linearized / metric abstractions of neural nesting:** The Schur–Kreiss cascade (`J_N(ρ, η)`), `TC_leaky` recurrence, and Arakelov bottleneck projections establish exact theorems under their stated hypotheses (linear upper-triangular coupling, metric triangle inequality with Schur step factors, exact rank/degree projections). Nonlinear activation saturation, stochastic gradient noise, and non-exact empirical projections must be validated empirically on actual trained checkpoints rather than inferred solely from these idealized theorems.
3. **Intrinsic dark-fiber blind spot of any 1D witness:** As formally proved in `wAff_dark_fiber_null_counterexample` (D9), a single contragredient covector `w` (`2 B` fp16) breaks `Nested-WBI` if and only if `⟨w, x_star - x_wrong⟩ ≠ 0`. Any wrong-basin shift orthogonal to `w` lies in the dark fiber `ker(w)` and requires either multi-witness coverage (e.g., Wire 2.0's 32-dim subspace projection) or aligned covector calibration.
4. **Finite-state reversible covering towers:** Part A formalizes discrete finite-step reversible state-transition towers and matrix `p`-curvature over commutative rings rather than infinite profinite étale fundamental groups or analytic differential equations.
5. **Discrete integrality gap in minimax wave allocation:** Theorems D10–D12 prove the exact rational minimax ceiling `C_k / ∑_{j ≤ k} w_j` and exact attainment whenever a discrete schedule matches the bottleneck profile (`a_i / w_i ≥ C_{k*} / ∑_{j ≤ k*} w_j`). When `C_{k*}` is not divisible by `∑_{j ≤ k*} w_j`, discrete integer schedules `a : Fin m → Nat` can incur an integrality rounding gap below the rational ceiling (bounded explicitly in the uniform case by `r * m ≤ cap` in D11).
