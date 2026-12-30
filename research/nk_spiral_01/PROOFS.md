# NK-SPIRAL-01 Proofs, Counterexamples, and Lean 4 Formalization

**Study ID:** `NK-SPIRAL-01-FINITE-DIMENSIONAL-RECURRENT-REASONING-DYNAMICS`
**Formal file:** [`formal/nk_spiral_dynamics.lean`](formal/nk_spiral_dynamics.lean) (pure Lean 4.35.0 core, Init-only, zero Mathlib)
**Verification commands (CPU):**
```powershell
elan run leanprover/lean4:v4.35.0 lean -DwarningAsError=true research/nk_spiral_01/formal/nk_spiral_dynamics.lean
```
Standalone `lake build` wrapper (same file as module root, `srcDir = "src"`, toolchain `leanprover/lean4:v4.35.0`): `lake build nk_spiral_dynamics` → **`Build completed successfully (3 jobs)`, exit `0`**, zero `sorry`.
**Result:** exit code `0`, `0` errors, `0` warnings (`-DwarningAsError=true`), **ZERO `sorry`, ZERO `admit`, ZERO custom axioms**. Headline axioms audit (`#print axioms`): `[propext]` or `[propext, Quot.sound]` (standard Lean kernel axioms only); `fixed_point_transfer` and `gauge_covariant_semiconjugacy` depend on **no axioms at all**. Preamble (commutative-ring/matrix/gauge algebra `CRing`, `Mat`, `GLMat`) reused from `NK-PCURVATURE-GLN-01` `formal/NKPCurvature.lean` at pin `f47dcfd6` (same lineage file, unchanged).

**Headline kernel-verified theorems (12):**

| ID | Lean declaration (`NKSpiral.*`) | Statement summary | Axioms |
| :---: | :--- | :--- | :--- |
| S1 | `semiconjugacy_telescope` | per-visit exact semiconjugacy `P(v+1)(F v x) = G v (P v x)` for all `v < V` implies the multi-visit telescope `P V (chain F V x) = chain G V (P 0 x)` | `propext` |
| S2 | `kernel_necessity` | exact semiconjugacy `G (P x) = Q (A x)` ∀x forces dark-fiber invariance `P x = 0 → Q (A x) = 0` (rectangular compressed maps over any commutative ring) | `propext, Quot.sound` |
| S3a | `prodR_gauge_telescope` | open-chain product telescope: `prodR_k Φ' = g_k · (prodR_k Φ) · g_0⁻¹` under two-sided visit gauges `Φ'_i = g_{i+1}Φ_i g_i⁻¹` | `propext, Quot.sound` |
| S3b | `closed_cycle_holonomy_similar` | closed gauge `g_k = g_0` gives `H' = g_0 H g_0⁻¹` (similarity) | `propext, Quot.sound` |
| S3c | `closed_cycle_trace_powers` | closed chart change preserves every trace power: `tr(H'^m) = tr(H^m)` for all `m` (with `pow_conj_eq` companion) | `propext, Quot.sound` |
| S4a | `open_chain_trace_defect` | **counterexample CE-O (exact integers):** open gauges destroy the invariant: `tr H' = -2 ≠ 5 = tr H` | `propext, Quot.sound` |
| S4b | `open_chain_second_power_defect` | second power witness `tr(H'^2) = 16 ≠ 13 = tr(H^2)` | `propext, Quot.sound` |
| S4c | `open_chain_not_conjugate` | the open-chain gauged transport is **not conjugate** to the original for any gauge `h` (no inner chart change repairs it) | `propext, Quot.sound` |
| S5 | `wrong_attractor_zero_defect` | **counterexample CE-W:** exact semiconjugacy with zero defect + contraction onto fixed point `0` whose compressed semantic `P 0 = 0` differs from target `1` | `propext, Quot.sound` |
| S6 | `fixed_point_transfer` | exact semiconjugacy transfers fixed points: `F x = x ⇒ G (P x) = Q x` | *(none)* |
| S7 | `gauge_covariant_semiconjugacy` | gauge-covariant re-expression preserves exact semiconjugacy under visit gauges | *(none)* |
| — | `rectmul_zeroVec`, `rectmul_zeroMap`, `chain_zero`, `chain_succ` | helper lemmas (compressed-map algebra) | — |

---

## P1. Exact semiconjugacy: proof of Theorem 1 (THEORY.md §2)

Setting: `P : X → Y` surjective linear, `Q = P_{v+1}`, `F = F_v` linear, `G = G_v` linear, `X = ker P ⊕ X_1`, `X_1 = (ker P)^⊥` w.r.t. chart metric `M_v`, `s = (P|_{X_1})^{-1}`.

(1)⇒(2): `x ∈ ker P ⇒ QFx = G(Px) = G0 = 0`, so `F(ker P) ⊆ ker Q`. For `y ∈ Y`: `y = Ps(y)` so `Gy = GPs(y) = QFs(y)`.
(2)⇒(1): `x = s(Px) + u`, `u ∈ ker P`. `QFx = QFs(Px) + QFu = G(Px) + 0 = GPx` using `F(ker P) ⊆ ker Q` (linearity splits the sum). ∎
Non-surjective case: `QF = GP ⇒ ker P ⊆ ker(QF)` by evaluating at `ker P`. Conversely `ker P ⊆ ker(QF)` makes `G(Px) := QFx` well defined on `im P` (representatives differ by `ker P`) and extends off `im P` arbitrarily. ∎

**Lean:** S2 `kernel_necessity` is the necessity direction over any commutative ring with rectangular compressed maps; S6 `fixed_point_transfer` is the fixed-point transfer corollary; S7 is the gauge-covariance direction of Theorem 4.

## P2. Multi-visit error bounds: proof of Theorem 5 (THEORY.md §3)

Defect recursion: with `y_{v+1} = G_v(y_v)`, `y_0 = P_0x_0`, `x_{v+1} = F_v(x_v)`,
`e_{v+1} = ‖P_{v+1}x_{v+1} − y_{v+1}‖ ≤ ‖P_{v+1}F_v(x_v) − G_v(P_vx_v)‖ + ‖G_v(P_vx_v) − G_v(y_v)‖ ≤ δ_v + L_v e_v`
by triangle inequality and Lipschitz `L_v = Lip(G_v)`. Unrolling: `e_V ≤ Σ_{v=0}^{V-1} δ_v ∏_{j=v+1}^{V-1} L_j`. Under rotation–contraction with block radii `r_j ≤ ρ < 1` and neutral rotations isometric in `M` (so `L_j ≤ ρ_j ≤ ρ`), weights decay geometrically: `e_V ≤ Σ_v δ_v ρ^{V-1-v} ≤ δ_max/(1−ρ)`. Expansion blocks `L_j ≤ κ`: `e_V ≤ δ_max (κ^V − 1)/(κ − 1)`. Chart-change gauge factors (Theorem 6): when observers are re-expressed gauge-covariantly (`P'_v = P_v∘g_v^{-1}`), the defect is exactly invariant, `δ'_v = δ_v` (S7 / THEORY.md Theorem 4) and the cumulative bound carries no gauge factor. When observers are **kept in old coordinates** while dynamics moves to new charts, the residual carries the gauge condition number: `‖(P_{v+1}F_v − G_vP_v)∘g_v‖ ≤ κ_g δ_v` with `κ_g = sup_v ‖g_v‖‖g_v^{-1}‖`, multiplying the certificate by at most `κ_g^{V}`; closed loops remove the factor (S3c similarity).

**Stopped-horizon certificate:** `TC(V) := Σ_{v=0}^{V-1} δ_v ∏_{j=v+1}^{V-1} L_j`; verdict `APPROXIMATE_SEMANTICS` iff `TC(V) ≤ τ_sem`; under neutral irrational rotation `L_j = 1` so `TC(V) ≥ Σ δ_v` grows linearly unless `δ_v ≡ 0` — formal stop condition (no infinite-horizon certification from finite visits).

## P3. Attractor classification: proof sketch of Theorem 8 (THEORY.md §4)

Linearize `A_v = DF_v(x*_v)` at the fixed-point chain. Spiral block `r R(θ)`: `‖(rR(θ))^k x‖ = r^k ‖x‖` in the eigen-chart metric (rotation is an isometry), so convergence/divergence is decided by `r` alone; visit count to `ε`: `k ≥ ⌈log(ε/‖x_0−x*‖)/log r⌉`. Rational neutral `θ/2π = p/q`: `R(θ)^q = I` ⇒ periodic orbit, nonconvergent. Irrational: orbit dense on the invariant circle (Kronecker), visit averages drift; observer abstains within horizon. Wrong-answer attractor: stable fixed point `x_w` with `s_w = P(x_w) ≠ s_target`; exact RCC transfers it visit-to-visit (S6), contraction keeps orbits inside its basin, label `REINFORCE_WRONG` with zero commutation defect (CE-W, S5).

## P4. Change of chart: proofs of Theorems 10–12 (THEORY.md §5)

Closed cycle: S3a telescope + `g_k = g_0` gives `H' = g_0Hg_0^{-1}` (S3b); `pow_conj_eq` gives `(H')^m = g_0H^mg_0^{-1}`; `trace_conj` gives equal trace powers for all `m` (S3c); Newton's identities ⇒ equal characteristic polynomial ⇒ equal eigenvalue multiset. p-curvature equivariance `Ψ_p^{(1)}(H') = g_0Ψ_p^{(1)}(H)g_0^{-1}` and vanishing-set invariance follow from the pin `T2/T3` conjugation laws.
Open chain: `H' = g_kHg_0^{-1}` with `g_k ≠ g_0`; invariants preserved iff `tr((g_kHg_0^{-1})^m) = tr(H^m)` for `m ≤ d` (S4a/S4b witness the failure at `m = 1,2`); S4c proves no gauge `h` conjugates `H'` back to `H`, i.e. the chart change is not inner — invariant genuinely destroyed although every visit gauge is invertible.
Semantic transfer (Theorem 12): gauge-covariant decoding `P_v = P'_v∘g_v` plus exact source RCC gives target RCC by S7; violations break commutation even under exact dynamical conjugation (mirage separation, `NK-GDL-01` M4).

## Counterexamples

**CE-O (open chart change destroys eigenvalues; Lean S4a–S4c, exact integers).** `H = diag(2,3)`, visit gauges `g_0 = [[1,1],[0,1]]`, `g_1 = [[0,1],[1,0]]` (both unimodular integer, kernel-verified invertible by `decide`), one-visit transport `H' = g_1Hg_0^{-1} = [[0,3],[2,−2]]`. `tr H' = −2 ≠ 5`, `tr(H'^2) = 16 ≠ 13`, eigenvalues `{1.5 ± 1.9365i}` (complex pair) vs `{2,3}`: open chart change destroys the eigenvalue invariant; `det` alone survives (`det H' = det H = 6`), so determinant-based gates are blind to this defect while trace powers are not.

**CE-W (wrong attractor with zero defect; Lean S5).** `X = ℤ²`, `F ≡ 0` (contraction radius 0, every orbit at fixed point `0` in one visit), `P(x_1,x_2) = x_1 + x_2`-type rank-1 compression `projRow`, `G ≡ 0`. Exact semiconjugacy `G(Px) = P(Fx) = 0 = 0` holds with **zero commutation defect**; attractor semantic `P(0) = 0 ≠ 1 = s_target` ⇒ `REINFORCE_WRONG` despite perfect commutation — commutation alone cannot certify correctness (companion of `NK-GDL-01` G3a).

**CE-S (static alignment ≠ dynamical conjugation) and CE-M (mirage)** remain pinned to `NK-GDL-01` `f39f184c` Fixtures G2/G3/M4; not re-derived here.

## P5. Hypothesis H-NEW scope (see THEORY.md §6 / SYNTH.md R6)

The finite stopped Ω/ζ weighting is a **new combinatorial hypothesis**: weights `ω_v ∝ 2^{-|p_v|}`, `ζ_v ∝ (2^{|p_v|} + value(p_v))^{-1}` over a finite prefix-free event code stopped at horizon `L`, normalized on the finite support. It is **not** derived from Chaitin's uncomputable halting Ω (no universal machine, no halting-probability estimate, no prefix-code enumeration beyond the finite support), **not** from arithmetic shtuka theory, and carries **zero cryptanalytic content**. Bibliographic references are factual only: the normalization/alias algebra follows `TGR-OMEGA-13` THEORY §1 (branch `codex/dg-omega-13`, commit `ef62882b`, denominator binary integer `1p` per Calude–Stay §2, arXiv cs/0606033, as cited there).
