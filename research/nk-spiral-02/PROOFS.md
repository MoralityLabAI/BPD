# NK-SPIRAL-02 Formal Proofs, Counterexamples, and Lean 4.35.0 Kernel Audit

**Study ID:** `NK-SPIRAL-02-SEMANTIC-TRANSPORT-AND-WRONG-BASIN-SEPARATION`  
**Formal Package:** [`formal/`](formal/) (`lean-toolchain`: `leanprover/lean4:v4.35.0`, pure Init-only Lean 4.35.0 core, **zero Mathlib**, **zero external Lake dependencies**)  
**Primary Proof Module:** [`formal/NkSpiral02/SemanticTransport.lean`](formal/NkSpiral02/SemanticTransport.lean) (`2,802` lines, SHA-256 `cf26e6a8cc0bc2a60316d32e06c32e48d36ee09afa8a5e7062f51adbf1ec52d6`)  
**Machine-Readable Audit Receipt:** [`receipts/lean_audit_receipt.json`](receipts/lean_audit_receipt.json)

---

## 1. Reproducible Verification Commands

From the repository root (`research/nk-spiral-02/formal/`):

```bash
# 1. Full Lake build (with moreLeanArgs = ["-DwarningAsError=true"] in lakefile.toml)
elan run leanprover/lean4:v4.35.0 lake build

# 2. Direct standalone kernel verification + #print axioms output
elan run leanprover/lean4:v4.35.0 lean -DwarningAsError=true NkSpiral02/SemanticTransport.lean
```

*(Note: Build artifacts under `formal/.lake/` are cleaned after verification so the repository stays free of untracked binaries; running `lake build` above reproduces all 4 build jobs offline in ~8 seconds.)*

**Verification Summary:**
- `lake build`: exit code `0`, `Build completed successfully (4 jobs)`, `0` errors, `0` warnings.
- `lean -DwarningAsError=true NkSpiral02/SemanticTransport.lean`: exit code `0`, `0` errors, `0` warnings.
- **27/27 kernel-verified declarations** (`25` headline theorems + `2` ordered-field corollaries), **`set_option autoImplicit false`**, **ZERO `sorry`**, **ZERO `admit`**, **ZERO custom axioms**, **ZERO `Lean.ofReduceBool` / `Lean.trustCompiler`**.
- **Axiom discipline:** Every declaration depends strictly on standard Lean 4 kernel axioms:
  - `4` declarations depend on **no axioms at all** (`[]`),
  - `9` declarations depend only on `[propext]`,
  - `1` declaration depends only on `[Quot.sound]`,
  - `8` declarations depend only on `[propext, Quot.sound]`,
  - `5` concrete `Rat`-instantiated witness declarations depend on `[propext, Classical.choice, Quot.sound]` (where `Classical.choice` enters solely via Lean 4 Init's `Rat` arithmetic).

---

## 2. Complete Theorem & Axiom Audit Table (27 Verified Declarations)

| ID | Pillar | Lean Declaration (`NkSpiral02.*`) | Line | Summary of Formal Statement | Kernel Axioms |
| :---: | :---: | :--- | :---: | :--- | :--- |
| **T1** | P1 | `defect_decomp_bound` | 1187 | $\delta_v(x) \le \delta_v^{\parallel}(x) + \eta_v^{\ker}(x)$ in any `SemiMetric` over `OrdCRing R` | *(none)* |
| **T2** | P1 | `linear_defect_exact_decomp` | 1202 | $P(\Pi^{\parallel} x) = P x$ and exact vector identity $Q F x - G P x = (Q F \Pi^{\parallel} x - G P x) + Q F \Pi^{\ker} x$ | `Quot.sound` |
| **T3** | P1 | `leaky_semiconjugacy_telescope` | 1236 | Multi-visit error $e_V \le \sum_{v=0}^{V-1}(\delta_v^{\parallel} + \eta_v^{\ker})\prod_{j=v+1}^{V-1} L_j$ | `propext` |
| **T4** | P1 | `leaky_telescope_tight_witness` | 1343 | Sharpness witness ($\delta^\parallel = 1, \eta^{\ker} = 2, L = \frac{1}{2}$) achieving $e_V = \mathrm{TC}_{\mathrm{leaky}}(V)$ for all $V$ | `propext, Classical.choice, Quot.sound` |
| **T5** | P1 | `zero_leakage_reduces_to_section` | 1394 | $\eta_v^{\ker} = 0\ (\forall v < V) \implies \mathrm{TC}_{\mathrm{leaky}}(V) = \mathrm{TC}_{\mathrm{sec}}(V)$ identically | *(none)* |
| **T6** | P1 | `contraction_geometric_sum_bound` | 1442 | $(1 - \rho)\,\mathrm{TC}_{\mathrm{leaky}}(V) \le d_{\max}(1 - \rho^V) \le d_{\max}$ over any `OrdCRing R` | `propext` |
| **T6b** | P1 | `contraction_geometric_sum_bound_field` | 1474 | Uniform horizon-independent bound $\mathrm{TC}_{\mathrm{leaky}}(V) \le d_{\max}(1-\rho^V)/(1-\rho) \le d_{\max}/(1-\rho)$ over `OrdField R` | `propext` |
| **T7** | P1 | `expansion_amplification_bound` | 1496 | $(\kappa - 1)\,\mathrm{TC}_{\mathrm{leaky}}(V) \le d_{\max}(\kappa^V - 1)$ for $\kappa \ge 1$ over any `OrdCRing R` | `propext` |
| **T7b** | P1 | `expansion_amplification_bound_field` | 1512 | $\mathrm{TC}_{\mathrm{leaky}}(V) \le d_{\max}(\kappa^V - 1)/(\kappa - 1)$ for $\kappa > 1$ over `OrdField R` | `propext` |
| **T8** | P2 | `covariant_chart_defect_invariance` | 1561 | Exact covariant observer $P'_v = P_v g_v^{-1}$ preserves $\delta_v$, $\delta_v^{\parallel}$, and $\eta_v^{\ker}$ identically | *(none)* |
| **T9** | P2 | `single_step_chart_change_defect_bound` | 1584 | Imperfect re-anchoring drift $\gamma_v$: $\delta'_v(g_v x) \le \delta_v^{\parallel}(x) + \eta_v^{\ker}(x) + \gamma_{v+1} + L_v \gamma_v$ | *(none)* |
| **T10** | P2 | `successive_chart_change_telescope_bound` | 1639 | Step-wise multi-visit bound $e'_V \le \sum_{v=0}^{V-1}(\delta_v^{\parallel} + \eta_v^{\ker} + \gamma_{v+1} + L_v\gamma_v)\prod_{j>v} L_j$ | `propext` |
| **T11** | P2 | `successive_chart_change_endpoint_bound` | 1716 | Interior drift cancellation: $d(P'_V x'_V, y_V) \le \gamma_V + \mathrm{TC}_{\mathrm{leaky}}(V)$ and $e'_V \le \gamma_V + (\prod L_j)\gamma_0 + \mathrm{TC}_{\mathrm{leaky}}(V)$ | `propext` |
| **T12** | P2 | `closed_holonomy_trace_power_invariance` | 1796 | Closed gauge $g_V = g_0 \implies \mathrm{tr}(H'^m) = \mathrm{tr}(H^m)$ for all $m \in \mathbb{N}$ over any `CRing R` | `propext, Quot.sound` |
| **T13** | P2 | `open_holonomy_trace_mismatch_identity` | 1812 | Exact identity $\mathrm{tr}(H') - \mathrm{tr}(H) = \mathrm{tr}((g_0^{-1}g_V - I)H) = \mathrm{tr}((g_V g_0^{-1} - I)(g_0 H g_0^{-1}))$ (and anchored $g_0 = I$ form) | `propext, Quot.sound` |
| **T14** | P2 | `open_chart_mismatch_nonzero_witness` | 1893 | **CE-O2:** Orthogonal integer $h \in O(2, \mathbb{Z})$ with $\det h = +1$ and $\det h = -1$, yet $\mathrm{tr}(H') = 0 \neq 5 = \mathrm{tr}(H)$ | `propext, Quot.sound` |
| **T15** | P3 | `isometry_preserves_gram_invariants` | 2015 | Every $(Q, b) \in O(d) \ltimes R^d$ preserves $G^{\mathrm{state}}, G^{\mathrm{delta}}, G^{\mathrm{sd}}$ and all functionals factoring through them (`CanonSpiral` 36D) | `propext, Quot.sound` |
| **T16** | P3 | `isometry_preserves_contraction_and_holonomy` | 2048 | Euclidean transport preserves squared contraction distance, all $\mathrm{tr}(H^m)$, zero defect, and zero kernel leakage | `propext, Quot.sound` |
| **T17** | P3 | `wrong_basin_indistinguishability_impossibility` | 2237 | **WBI (`CE-WBI`):** Contracting inward spirals (`RESOLVE` $x^*=(1,0)$ vs `REINFORCE_WRONG` $x_w=(-1,0)$ from $x_0=0$) are identically equal on every $O(2)$-invariant observable | `propext, Classical.choice, Quot.sound` |
| **T18** | P3 | `unsigned_line_witness_insufficient` | 2296 | **CE-UL:** Unsigned 1D distance $\|\langle w, x \rangle\|$ along any line $w$ evaluates identically on $X^+$ and $X^-$ at every visit | `propext, Classical.choice, Quot.sound` |
| **T19** | P4 | `signed_witness_gl_invariant` | 2340 | Contragredient witness $w' = (g^{-1})^\top w$ satisfies $\langle w', g x \rangle = \langle w, x \rangle$ for ALL $g \in \mathrm{GL}(d, R)$ | `propext, Quot.sound` |
| **T20** | P4 | `mahalanobis_basin_llr_aff_invariant` | 2351 | Mahalanobis basin LLR $\Lambda(x) = q_M(x-\mu_w) - q_M(x-\mu_v)$ is strictly invariant under ALL $(g, b) \in \mathrm{GL}(d, R) \ltimes R^d$ | `propext, Quot.sound` |
| **T20b** | P4 | `mahalanobis_llr_affine_witness_form` | 2387 | For symmetric $M^\top = M$, $\Lambda(x) = \langle 2 M(\mu_v - \mu_w), x \rangle + (q_M(\mu_w) - q_M(\mu_v))$ (exact 1D affine contragredient form) | `propext, Quot.sound` |
| **T21** | P4 | `minimal_signed_witness_separates_basins` | 2596 | Universal strict separation for all $x^* \neq x_w$, plus concrete `WBI` separation $W(X^+_{v+1}) > 0 > W(X^-_{v+1})$ for every visit $v \ge 0$ | `propext, Classical.choice, Quot.sound` |
| **T22** | P4 | `leaky_witness_basin_certification` | 2659 | $W(y_V) > \mathrm{TC}_{\mathrm{leaky}}(V) \implies W(P_V(x_V)) > 0$ for any 1-Lipschitz witness over any `OrdCRing R` | `propext` |
| **T23** | P4 | `witness_dark_fiber_failure_counterexample` | 2696 | **WBS-DF (`CE-WBS-DF`):** $x^* - x_w \in \ker w \implies \langle w', g x^* \rangle = \langle w', g x_w \rangle$ in every $\mathrm{GL}(d)$ chart; explicit $w_\perp = (0, 1) \neq 0$ witness | `propext, Classical.choice, Quot.sound` |
| **T24** | P4 | `signed_witness_separation_iff` | 2723 | Exact necessity-and-sufficiency boundary: $w$ separates (and up to sign strictly orders) $x^*, x_w$ iff $x^* - x_w \notin \ker w$ | `propext` |

---

## 3. Concise Proof Sketches by Pillar

### Pillar 1 (`T1`–`T7b`): Leaky Approximate Semiconjugacy
- **Single-visit split (`T1`, `T2`):** Insert $P_{v+1}(F_v(\Pi_v^{\parallel} x))$ into $d_{Y_{v+1}}(P_{v+1} F_v(x), G_v P_v(x))$ and apply the semimetric triangle inequality to get `T1`. In the linear setting (`T2`), expanding $x = \Pi^{\parallel} x + \Pi^{\ker} x$ through `rectMul_add` yields both $P(\Pi^{\parallel} x) = P x$ (since $P(\Pi^{\ker} x) = 0$) and the exact vector identity $Q F x - G P x = (Q F \Pi^{\parallel} x - G P x) + Q F \Pi^{\ker} x$.
- **Leaky telescope (`T3`):** Define `certSum a L V := finSum (fun v : Fin V => a v * suffixProd L (v + 1) V)` and prove the one-step recurrence `certSum a L (V + 1) = L V * certSum a L V + a V` (`certSum_succ`). Induction on $V$ using the triangle inequality, `T1`, and the $L_V$-Lipschitz hypothesis gives $e_V \le \mathrm{TC}_{\mathrm{leaky}}(V)$.
- **Tightness witness (`T4`):** On `tightF (x0, x1) = (x0/2 + 1 + x1, x1)` starting at `(0, 2)` with `tightG y = y/2`, induction proves $x_V = (u_V, 2)$ with $u_V \ge 0$, $y_V = 0$, $\delta_v^{\parallel} = 1$, $\eta_v^{\ker} = 2$, and $u_{V+1} = \frac{1}{2} u_V + 3 = \mathrm{TC}_{\mathrm{leaky}}(V + 1)$, so $e_V = |u_V - 0| = u_V = \mathrm{TC}_{\mathrm{leaky}}(V)$ identically for all $V \in \mathbb{N}$.
- **Geometric contraction & expansion (`T5`–`T7b`):** `T5` follows pointwise from `finSum_congr`. For `T6`/`T7`, induction on $V$ establishes the exact ring identities $(1 - \rho)\sum_{v=0}^{V-1} \rho^{V-1-v} = 1 - \rho^V$ and $(\kappa - 1)\sum_{v=0}^{V-1} \kappa^{V-1-v} = \kappa^V - 1$ (`geom_sum_contraction_identity`, `geom_sum_expansion_identity`). Monotonicity of `certSum` (`certSum_le`) and multiplication by the nonnegative gap $(1 - \rho)$ or $(\kappa - 1)$ yields the `OrdCRing` bounds; multiplying by $(1 - \rho)^{-1} > 0$ or $(\kappa - 1)^{-1} > 0$ yields the `OrdField` bounds.

### Pillar 2 (`T8`–`T14`): Chart Changes & Holonomy Mismatch
- **Covariant invariance & imperfect drift (`T8`–`T11`):** With $F'_v = g_{v+1} F_v g_v^{-1}$ and $P'_v = P_v g_v^{-1}$, cancellation $g_v^{-1} g_v = \mathrm{id}$ proves `T8` definitionally. Under imperfect drift $d(P'_v(g_v x), P_v(x)) \le \gamma_v$, two triangle inequalities and the $L_v$-Lipschitz property of $G_v$ prove `T9`, and induction on $V$ using `chain_transportMap` ($x'_v = g_v x_v$) yields the step-wise sum bound `T10`. Applying `chain_transportMap` directly at visit $V$ cancels all interior drifts $\gamma_1, \dots, \gamma_{V-1}$, yielding both endpoint bounds in `T11` via `chain_lipschitz`.
- **Holonomy closed vs. open (`T12`–`T14`):** Telescoping $\Phi'_v = g_{v+1}\Phi_v g_v^{-1}$ gives $H' = g_V H g_0^{-1}$ (`holonomy_gauge_telescope`). If $g_V = g_0$, `GLMat.conj_pow` and `GLMat.trace_conj` yield `T12`. For open chains (`T13`), trace cyclicity $\mathrm{tr}(A B) = \mathrm{tr}(B A)$ gives $\mathrm{tr}(g_V H g_0^{-1}) = \mathrm{tr}(g_0^{-1} g_V H)$, so $\mathrm{tr}(H') - \mathrm{tr}(H) = \mathrm{tr}((g_0^{-1} g_V - I) H)$, and inserting $g_0^{-1} g_0 = I$ gives the $g_0$-transported form $\mathrm{tr}((g_V g_0^{-1} - I)(g_0 H g_0^{-1}))$.

### Pillar 3 (`T15`–`T18`): Wrong-Basin Indistinguishability (`WBI`)
- **Gram & dynamical invariance (`T15`, `T16`):** Over any `OrdField R`, `(V + 1) · 1 > 0` (`OrdCRing.natCast_pos`), so the mean operator is well defined and equivariant under Euclidean affine isometries (`trajMean_affIso`). Hence centered states and step deltas transform linearly by $Q$, and orthogonality $\langle Q u, Q v \rangle = \langle u, v \rangle$ (`OrthMat.preserves_dot`) leaves $G^{\mathrm{state}}, G^{\mathrm{delta}}, G^{\mathrm{sd}}$ identically unchanged (`T15`). `T16` follows from `affIso_left_inv`, `OrthMat.preserves_normSq`, and `GLMat.trace_conj`.
- **`WBI` impossibility & unsigned-line insufficiency (`T17`, `T18`):** On `wbiSpiralMat` $A = \frac{1}{2} R(\pi/2)$, direct algebra gives $\|A u\|^2 = \frac{1}{4}\|u\|^2$ (`wbiSpiralMat_contraction`) and $A^2 = -\frac{1}{4} I_2$ (`wbiSpiralMat_rotation_sq`). Since $-I_2$ commutes with $A$, fixes the origin $0$, and maps $x^* = (1, 0)$ to $x_w = (-1, 0)$, induction gives $X^-_v = (-I_2) X^+_v$ for all $v$ (`wbiTraj_isometry`). Thus every $O(2)$-invariant observable — and every functional of the Gram matrices — evaluates identically on $X^+$ and $X^-$ (`T17`), and `Rat.abs_neg` gives `|-wᵀ x| = |wᵀ x|` (`T18`).

### Pillar 4 (`T19`–`T24`): Signed Contragredient Witness (`NK-WBS`) & Dark-Fiber Boundary
- **Full $\mathrm{GL}(d) \ltimes R^d$ invariance (`T19`, `T20`, `T20b`):** Transposing $(g^{-1})^\top$ across the dot product via `Mat.dot_mv_left` yields $\langle (g^{-1})^\top w, g x \rangle = \langle w, g^{-1} g x \rangle = \langle w, x \rangle$ (`T19`). Similarly, translations $b$ cancel inside $x - \mu_w$ and $x - \mu_v$, and $g^\top (g^{-1})^\top M g^{-1} g = (g^{-1} g)^\top M (g^{-1} g) = M$ proves `T20`. Expanding $q_M(x - \mu)$ for symmetric $M^\top = M$ cancels $q_M(x)$ identically and proves `T20b`.
- **Universal separation & leaky certification (`T21`, `T22`):** Over any `OrdField R`, $x^* \neq x_w$ implies constructive existence of a nonzero coordinate (`normSq_pos_of_ne_zero`), giving $\Lambda(I, x^*, x_w, x^*) = \|x^* - x_w\|^2 > 0 > -\|x^* - x_w\|^2 = \Lambda(I, x^*, x_w, x_w)$. Along the `WBI` spiral, $\|X^+_{v+1} - x^*\|^2 \le \frac{1}{4}$ forces $(X^+_{v+1})_0 > 0$ (since $x_0 \le 0 \implies (x_0 - 1)^2 \ge 1 > \frac{1}{4}$), giving $W(X^+_{v+1}) > 0 > W(X^-_{v+1})$ for all $v \in \mathbb{N}$ (`T21`). Combining `T3` with $W(y_V) - W(P_V(x_V)) \le d_{Y_V}(y_V, P_V(x_V)) \le \mathrm{TC}_{\mathrm{leaky}}(V) < W(y_V)$ yields $W(P_V(x_V)) > 0$ (`T22`).
- **Dark-fiber boundary (`T23`, `T24`):** By linearity $\langle w, x^* - x_w \rangle = \langle w, x^* \rangle - \langle w, x_w \rangle$, equality $\langle w, x^* \rangle = \langle w, x_w \rangle$ holds iff $x^* - x_w \in \ker w$; combined with `T19` and `OrdCRing.le_total`, this proves both `T23` (with explicit witness $w_\perp = (0, 1)$) and the exact `iff` boundary `T24`.

---

## 4. Exact Counterexample Registry

| ID | Lean Theorem | Mechanism & Minimal Finite Witness |
| :--- | :--- | :--- |
| **`CE-O2`** | `T14` (`open_chart_mismatch_nonzero_witness`) | **Orthogonal open-chart holonomy corruption:** $H = \mathrm{diag}(2, 3)$, $g_0 = I_2$, $g_1 = R(\pi/2) \in \mathrm{SO}(2, \mathbb{Z})$ ($\det = +1$) or $g_1 = \bigl[\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\bigr] \in O(2, \mathbb{Z})$ ($\det = -1$): both are strictly orthogonal, yet $\mathrm{tr}(H') = 0 \neq 5 = \mathrm{tr}(H)$. |
| **`CE-WBI`** | `T17` (`wrong_basin_indistinguishability_impossibility`) | **Wrong-basin indistinguishability:** $A = \frac{1}{2} R(\pi/2)$, $x^* = (1, 0)$ (`RESOLVE`) vs $x_w = (-1, 0)$ (`REINFORCE_WRONG`), both initialized at $x_0 = (0, 0)$: strict inward-spiral contraction ($r^2 = \frac{1}{4}$), linked by $-I_2 \in \mathrm{SO}(2)$, indistinguishable under ALL $O(2)$-invariant observables and ALL trajectory Gram matrices. |
| **`CE-UL`** | `T18` (`unsigned_line_witness_insufficient`) | **Unsigned-line blindness:** Even given the exact separating axis $w = (1, 0)$ without sign, $|w^\top X^+_v| = |w^\top X^-_v|$ at every visit $v \in \mathbb{N}$ and $|w^\top x^*| = |w^\top x_w| = 1$. |
| **`CE-WBS-DF`** | `T23` (`witness_dark_fiber_failure_counterexample`) | **Semantic dark-fiber witness failure:** On `CE-WBI`, the nonzero contragredient witness $w_\perp = (0, 1) \neq 0$ satisfies $x^* - x_w = (2, 0) \in \ker(w_\perp)$, yielding $W_\perp(x^*) = 0 = W_\perp(x_w)$ in every $\mathrm{GL}(2)$ chart. |
