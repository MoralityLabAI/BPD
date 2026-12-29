# BPD Track 4: Harder–Narasimhan Tensor Subobject Slopes, Arakelov `distAt` Metric, and `IsGate` Locality

- **Research ID:** `bpd-hn-slopes-gln-01`
- **Branch:** `research/bpd-hn-slopes-gln-01`
- **Evidence Tier:** Formal Lean 4.35.0 kernel proofs + deterministic CPU exact-rational (`fractions.Fraction`) and floating-point synthetic fixtures (`0 MiB` GPU VRAM; zero pretrained/native checkpoints; zero sealed cohorts accessed).
- **Upstream Mathematical Reference:** `constantterm/gln` (`GaussianModel/Foundations/Defs/TensorSubobjectAxioms.lean`, `FactorExchange.lean`, `Slopes/Degree.lean`, `Slopes/RankDegreeLattice.lean`, `Slopes/TensorSlopes.lean`, `Sheaves/Reduction/Length.lean`, `ChargedBits/Defs.lean`, `Assembly/GatesAndCharges.lean`).

---

## 1. Mathematical Association with BPD / BAE / BLC

This study transfers three structural invariants from `constantterm/gln`'s Arakelov / Harder–Narasimhan subobject foundations into Behavioral Parameter Decomposition (BPD), Bounded Autoencoder / Bidirectional Latent Compactification (BAE / BLC) bottlenecks, bilinear attention ($W_Q^\top W_K$), and local circuit edits:

| `constantterm/gln` Construct | BPD / Mechinterp Counterpart | Formal Lean 4.35.0 Target (`formal/BPDHNSlopes.lean`) |
|---|---|---|
| `Degrees`: `deg D X = vol D X - ht X`, `ht ≥ 0`, `ht_prod`, `vol_prod` | Parameter/latent subobject utility = explained energy / divisor volume `vol` minus description/MDL height `ht ≥ 0` | `ArakelovLattice.deg`, `deg_le_vol`, `DirectProduct.deg_prod` |
| `Degrees.exact`: `deg(X) ≤ deg(X ∩ ker f) + deg(f(X))` | **BAE / BLC bottleneck law:** degree lost through linear bottleneck $f$ is bounded by dark-fiber degree `deg(X ∩ ker f) ≤ vol(X ∩ ker f)` | `projection_degree_loss_bound`, `projection_loss_le_ker_vol`, `projection_visible_retention_bound`, `projection_total_slope_le_max`, `deg_supermodular_of_exact_diff` |
| `SlopesLe`, `HarderNarasimhanLattice.Le.trans`, `Le.inf` | Canonical Harder–Narasimhan filtration ordering parameter components by decreasing slope `μ = deg / rk`; transitivity and intersection stability | `ArakelovLattice.SlopesLe`, `slopesLe_trans`, `slopesLe_inf`, `slopesLe_chain` |
| `On S X`, `On Sᶜ Y`, `deg_tens`, `slopes_tens`, `Adds.law_eq` | **Bilinear attention ($W_Q^\top W_K$) & multi-head BPD composition:** disjoint-site tensor products satisfy Leibniz degree `rk(Y) deg(X) + rk(X) deg(Y)` and additive maximal slope `μ_max(X ⊗ Y) ≤ μ_max(X) + μ_max(Y)` | `DisjointTensorSystem.deg_tens`, `rk_tens_quot`, `deg_tens_quot`, `slopes_tens_add_box`, `BPDComponent.component_slopes_tens_add`, `non_disjoint_slope_violation` |
| `lenAt`, `distAt`, `distAt_liouville`, `Invariant`, `distAt_perm` | **Gauge-invariant subspace comparison:** `distAt` is symmetric, vanishes on identical tightly-packed (`ht = 0`) subobjects, obeys the Liouville height gap `ddeg(V) (rkDist - distAt) ≤ 2 (ht X + ht Y)`, and is invariant under site permutations / orthogonal gauge actions | `rkDist_triangle`, `DistAtSystem.distAt_comm`, `distAt_liouville_gap`, `distAt_self_zero_of_tight`, `lenDist_triangle_of_tight`, `distAt_act_inv` |
| `IsGate I γ`, `isGate_inv`, `perm_graph`, `Charges.gate_fix` | **Local reversible circuit-edit algebra:** edits reading/writing only site mask $I$ form a group (`id`, `inv`, `comp`), commute identically on disjoint supports ($I \cap J = \emptyset$), transform equivariantly under site permutations ($\sigma \gamma \sigma^{-1}$ on $\sigma(I)$), and induce zero `distAt` displacement on complementary off-support subobjects | `isGate_id`, `isGate_mono`, `isGate_inv`, `isGate_comp`, `isGate_comm_disjoint`, `isGate_conj`, `conjGate_comp`, `localEdit_zero_displacement_off_support`, `localEdit_comm_on_subobjects` |

---

## 2. Formal Lean 4.35.0 Verification Summary

- **File:** `formal/BPDHNSlopes.lean` (`Init`-only; no external Mathlib cache dependency)
- **Compiler:** `Lean (version 4.35.0, x86_64-w64-windows-gnu, commit eb6cafb7290e8bd5f2937522d8d804f58f02bafc, Release)`
- **Theorem count:** `67` kernel-checked `theorem` declarations (`0` errors, `0` warnings)
- **Soundness audit:** `0` `sorry`, `0` `admit`, `0` custom `axiom` declarations.
- **`#print axioms` summary (35 audited headline theorems):**
  - **No axioms at all:** `isGate_id`, `isGate_mono`, `isGate_comp`
  - **`[propext]` or `[Quot.sound]` only:** `distAt_comm`, `distAt_act_inv`, `localEdit_preserves_distAt`, `isGate_comm_disjoint`, `isGate_conj`, `conjGate_comp`, `localEdit_comm_on_subobjects`
  - **`[propext, Quot.sound]` only:** `RatSlope.le_trans`, `RatSlope.add_le_add`, `RatSlope.slopeBound_tens_leibniz`, `deg_le_vol`, `slopesLe_trans`, `slopesLe_inf`, `projection_degree_loss_bound`, `projection_visible_retention_bound`, `projection_total_slope_le_max`, `DirectProduct.deg_prod`, `deg_supermodular_of_exact_diff`, `DirectProduct.slope_prod_le_max`, `DisjointTensorSystem.deg_tens`, `rk_tens_quot`, `deg_tens_quot`, `slopes_tens_add_box`, `non_disjoint_slope_violation`, `rkDist_triangle`, `distAt_liouville_gap`, `distAt_self_zero_of_tight`, `lenDist_triangle_of_tight`, `isGate_inv`, `localEdit_zero_displacement_off_support`
  - **`[propext, Classical.choice, Quot.sound]` (standard Lean axioms only):** `slopesLe_chain`, `BPDComponent.component_slopes_tens_add`

Key design highlight: slopes are represented as exact cross-multiplied integer ratios `RatSlope` (`num : Int`, `den : Nat`, `den_pos : 0 < den`), eliminating floating-point and real-number axioms. In Section 3, `BPDComponent.component_slopes_tens_add` proves full Harder–Narasimhan tensor slope additivity **constructively without any tensor-stability axiom** for **all arbitrary subsets** `Z` of bilinear pairs `(x, y)` (including non-separable subsets), while `BPDComponent.non_disjoint_slope_violation` certifies that shared-site constructive interference can strictly breach `a + b`.

---

## 3. Reproducible CPU Computational Verification

Implemented in `src/bpd_hn_slopes.py`, tested by `tests/test_bpd_hn_slopes.py` (`12/12` pytest tests passing), with deterministic replay receipt committed at `receipts/bpd_hn_slopes_receipt.json` (`seed = 20261229`).

### (a) Exact Projection Subadditivity (BAE / BLC Bottleneck Compression)
- **Exact-rational `Q^5` subspace lattice (40/40 passed):** Implemented exact `Fraction` RREF, join/meet, kernel/image, matroid/tropical divisor volume `vol_D(X) = min_{basis I} ∑_{i ∈ I} D_i` (satisfying `Degrees.exact` via Cauchy–Binet), and basis-independent Plücker-GCD saturated-lattice squared covolume `covol_sq(X)` giving genuine Arakelov height `ht(X) = 0.5 log covol_sq(X) ≥ 0`. Across all 40 randomized integral coordinate projections:
  - `vol_D(X) ≤ vol_D(X ∩ ker f) + vol_E(f(X))` (`max_tropical_vol_slack = 4`, zero violations)
  - `ht(X) ≥ ht(X ∩ ker f) + ht(f(X))` (`min_arakelov_ht_surplus = 0.0`)
  - `deg_D(X) ≤ deg_D(X ∩ ker f) + deg_E(f(X))` (`max_exact_deg_violation = 0.0`)
- **Synthetic BAE/BLC bottleneck sweep ($d = 8$, rank-6 BPD matrix, $k = 1 \dots 8$):** With an intrinsic $O(d)$-invariant convex MDL height $ht(M) = \alpha \|M\|_F^2 \log(1 + \|M\|_F^2 / s)$, `deg_total = 50.543543` remains strictly constant across all $k$, and `degree_loss = deg_total - deg_img` stays strictly bounded by `dark_fiber_bound = deg_ker ≤ vol_ker`, decreasing from `47.213715 ≤ 47.621019` at $k = 1$ to `0.0 ≤ 0.0` at $k = 8$.

### (b) Tensor Slope Additivity on Bilinear $Q$–$K$ Circuits vs Non-Disjoint Interference
- **Exact-rational component tensor (`Fraction`):** $Q$ (`μ_max = 8`, ranks `[1, 2, 1]`) and $K$ (`μ_max = 6`, ranks `[1, 2, 1]`) yield $Q \otimes K$ with exact `μ_max(Q ⊗ K) = 14 = 8 + 6`, exact discrete slope-measure convolution (`U.law = S.law ∗ T.law`), strict polygon concavity, and `511 / 511` non-empty subsets (all separable and non-separable combinations) bounded by `14` and bounded above by the HN polygon.
- **Floating-point bilinear matrix comparison:**
  - Disjoint Kronecker composition $W_Q \otimes W_K$ matches product singular values to `2.66e-15` and attains exact additive maximal slope `μ_max = 2.18490665` (`= μ_max(W_Q) + μ_max(W_K)`).
  - Non-disjoint shared-site constructive contraction ($W_{Q,\text{shared}} W_{K,\text{shared}}$ aligning two head paths onto a single rank-1 mode) lifts the top singular value from `12.0` to `15.0`, strictly exceeding the disjoint additive slope ceiling by `+0.22314355` (`= log(15/12)`) at identical height and `+0.32314355` under shared-site height amortization — empirically confirming the necessity of the `On S X ∧ On Sᶜ Y` site-disjointness hypothesis.

### (c) Arakelov `distAt` Metric, Liouville Gap & Gauge Invariance
- **Exact prime-divisor `distAt([p], X, Y)` (`F_p`-reduction of saturated integer lattices):**
  - Canonical mod-2 collision witness $X = \mathrm{span}(1,0,0,0)$, $Y = \mathrm{span}(1,2,0,0) \subset \mathbb{Q}^4$: `rkDist = 2`, `distAt([2]) = 0`, `liouville_lhs = 2 log 2 = 1.386294 ≤ log 5 = 1.609438 = liouville_rhs`.
  - `45 / 45` randomized exact checks across primes $p \in \{2, 3, 5\}$ verify exact symmetry, self-vanishing, Liouville bound, and invariance under signed site permutations $g \in B_4$.
  - Coordinate (tightly packed, `ht = 0`) subspaces satisfy `distAt([p], X, Y) == rkDist(X, Y)` identically across $p \in \{2, 3, 5, 7\}$.
- **Continuous orthogonal/permutation gauge invariance (`30 / 30` random trials in $\mathbb{R}^{12}$):**
  - `max_sym_err = 1.78e-15`, `max_self_err = 1.07e-14`, `max_orth_gauge_err = 7.11e-15`, `max_perm_gauge_err = 3.55e-15`.

### (d) `IsGate` Local Circuit-Edit Algebra
- Exhaustively verified across all `32` states of $\mathbb{F}_2^5$ (`id`, `CNOT_01`, `Toffoli_234`, `CNOT_12`, non-involution 8-cycle `GraySBox_234`) and all `27` states of $\mathbb{Z}_3^3$ (`TernAdd_01`, `TernShift_2`):
  - Exact `writes` + `reads` satisfaction for gates, inverses (including non-involution `GraySBox_234^-1 != GraySBox_234`), and union-support compositions.
  - Exact commutativity for disjoint supports (`CNOT_01` on `{0,1}` with `Toffoli_234` and `GraySBox_234` on `{2,3,4}`; `TernAdd_01` on `{0,1}` with `TernShift_2` on `{2}`).
  - Explicit non-commutativity witness for overlapping supports (`CNOT_01` vs `CNOT_12`).
  - `30 / 30` random site-permutation conjugations preserve `IsGate` on the transported support $\sigma(I)$.
  - Bridge check: the $32 \times 32$ permutation operator for `CNOT_01` fixes the 8D complementary subspace supported on $\{2,3,4\}$ with `distAt = 0.0`.

---

## 4. Scope, Limitations, and Next Decision

- **Scope boundary:** All formal theorems and empirical receipts apply to the declared algebraic lattices, rational subspaces, synthetic BPD/BAE linear matrices, and finite discrete circuit graphs. They do **not** constitute native pretrained transformer causal evidence (which remains governed by prospective native protocols and EvalMath mechanistic-resolution preflight) and leave all sealed cohorts (`ARG-03-N`, `NC09`, `AMM03..11`, `FSI04`) completely untouched.
- **Theoretical boundary:** Full non-decomposable Harder–Narasimhan tensor slope stability (`slopes_tens` for arbitrary non-orthogonal real/complex subbundles in characteristic 0) is imported as the `DisjointTensorSystem` abstraction and constructively proved without circularity for all arbitrary subsets of orthogonal BPD component tensor products (`BPDComponent.component_slopes_tens_add`). Extending the constructive proof to general non-orthogonal matrix subbundles requires formalizing geometric invariant theory / Faltings–Totaro–Bost semistability.
- **Next unresolved decision:** Whether to attach the exact HN slope polygon & `distAt` gauge diagnostic as an auxiliary CPU-only reporting metric inside an existing development BPD/BAE sweep once a prospective native protocol is authorized.

---

## 5. Reproduction Commands

```bash
# 1. Kernel-check the pure Lean 4.35.0 formalization and print axioms
elan run leanprover/lean4:v4.35.0 lean research/bpd-hn-slopes-gln-01/formal/BPDHNSlopes.lean

# 2. Replay the deterministic CPU verification suite and regenerate the receipt
python research/bpd-hn-slopes-gln-01/src/bpd_hn_slopes.py

# 3. Run all 12 unit & replay tests
python -m pytest -v research/bpd-hn-slopes-gln-01/tests/test_bpd_hn_slopes.py
```
