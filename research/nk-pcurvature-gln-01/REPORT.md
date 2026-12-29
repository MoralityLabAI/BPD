# NK-PCURVATURE-GLN-01 — Grothendieck–Katz $p$-Curvature & Anabelian Covering-Tower Obstructions for Perspectival Cohomology

**Status:** Complete (Pure Lean 4.35.0 formalization + deterministic CPU synthetic benchmark & test suite; `0.0 MiB` GPU VRAM; `6/6` sealed confirmation reserves `SEALED_UNTOUCHED`)  
**Scope & Claims Boundary:** Formal discrete $p$-curvature / covering-tower theory and synthetic 5-regime validation extending `COHOM-COV-SPEC/v1` with non-compensatory Gate `G5` ([`GATE_G5_SPEC.md`](GATE_G5_SPEC.md)). **NOT** a real-checkpoint empirical claim, **NOT** a standalone behavioral error predictor, and **NOT** a production safety claim (`production_safety_claim = false`, `confirmation_authorized = false`).

---

## 1. Mathematical Association: From `constantterm/gln` to Perspectival Cohomology

`NK-COHOMOLOGY-01` (`7bd48bdc`) and `NK-COHOMOLOGY-02` (`COHOM-COV-SPEC/v1`) proved that linear 1-cochain cohomology cleanly separates observer gauge drift (`P2`, `<= 3.60e-15`) and catches OOD support collapse (`G1`, `100%`), **but** real looped neural networks exhibit non-flat 2-cells (`0.30–0.93`), near-singular visit contractions ($\sigma_{\min} = 0.00099\text{--}0.00271$), and single-cycle coboundary blindness (`<= 1.28e-14`).

We bridge these limits to two formal theories in `constantterm/gln` (commit `9924a353b78b2920c20fdf585ae0e302d6206451`):

| `constantterm/gln` Formal Object (`9924a353`) | Discrete Looped-Model Counterpart (`NK-PCURVATURE-GLN-01`) | Lean 4.35.0 Verification |
| :--- | :--- | :--- |
| `GrothendieckKatz.Connection.pCurvature` (`(∇_D)^[p] - ∇_{D'}`) in `PCurvature/GrothendieckKatz/Statement.lean` | Discrete $p$-curvature $\Psi_p(\Phi, \Phi_{[p]}) = \Phi^p - \Phi_{[p]}$ & unital $\Psi_p^{(1)}(\Phi) = \Phi^p - I$ on visit transport $\Phi \in \mathrm{Mat}_n(R)$ | `T1`, `T2`, `T3`, `T4` |
| `GrothendieckKatz.Connection.PCurvaturesIn` & `BundleConnection.ZeroPCurvatures` / `IsTrivialOn` (`PCurvature/GrothendieckKatz/Statement.lean`, `Final.lean`) | Ring-hom functorial reduction $\mathbb{Z} \to \mathbb{Z}/p\mathbb{Z}$ (`modPHom`) & finite cyclic cover trivializability $\Phi^m = I \implies \Psi_p^{(1)}(\Phi) = 0$ for $m \mid p$ | `T5`, `T5b`, `T6`, `T7`, `T8` |
| `PCurvatureTheory.Conjugate.{has_iff,Has.map,exists_conjugate}` (`PCurvature/ConjugateConnections/{Defs,ParallelTransport,ConjugateMonodromy}.lean`) | Vertex-wise gauge conjugation $\Phi'_i = G_{i+1}\Phi_i G_i^{-1}$ & exact basepoint equivariance of cycle holonomy $H' = G_0 H G_0^{-1}$ | `T1`, `T2`, `T3`, `T7` |
| `MainClauses.AnabelianReciprocity.Tower.{firstCohomology,firstCohomologyMap,homologyTrace,Lift.Isomorphic}` (`AnabelianGeometry/CoveringTowers/{Statement,LiftingMain}.lean`) | `DiscreteH1 N R = Hom(N, (R,+))`, functorial conjugation action, finite-rank `DeckRep`, outer-conjugate `LiftIso` trace & $p$-curvature invariance, tower pullback compatibility | `T9`, `T10`, `T11`, `T12`, `T13` |
| Unipotent monodromy vs finite covers & characteristic-$p$ reduction (`gln` + `NK-COHOMOLOGY-02` `G4` limits) | Exact power law $(I+N)^k = I + kN$ ($N^2=0$), single-cycle coboundary & trace blindness vs infinite monodromy, resonant mod-$p$ collapse vs coprime preservation, singular dark-fiber projection separation | `T14`, `T15`, `T16`, `T16b`, `T17`, `T18` |

---

## 2. Pure Lean 4.35.0 Formalization & Axiom Audit

**File:** [`formal/NKPCurvature.lean`](formal/NKPCurvature.lean) (standalone `Init`-only core Lean 4; zero Mathlib dependency; SHA-256 recorded in [`receipts/nk_pcurvature_gln_01_receipt.json`](receipts/nk_pcurvature_gln_01_receipt.json))  
**Compiler:** `Lean (version 4.35.0, x86_64-w64-windows-gnu, commit eb6cafb7290e8bd5f2937522d8d804f58f02bafc, Release)`  
**Flags:** `-DwarningAsError=true` (`exit_code = 0`, `warnings_count = 0`)  
**Result:** **`20/20` kernel-verified theorems** (`18` core + `2` companions), **ZERO `sorry`**, **ZERO `admit`**, **ZERO custom axioms**, and **strictly constructive axioms only** (`Classical.choice` is not even used: `18` theorems use `[propext, Quot.sound]`, `T9` uses `[Quot.sound]`, and `T13` uses no axioms at all).

| ID | Lean Declaration (`NKPCurvature.*`) | Proved Statement Summary | Axioms |
| :---: | :--- | :--- | :--- |
| `T1` | `T1_cycle_holonomy_gauge_equivariance` | Vertex-wise gauge shift $\Phi'_i = g_{i+1}\Phi_i g_i^{-1}$ on any closed $k$-cycle maps holonomy $H \mapsto g_0 H g_0^{-1}$ | `propext`, `Quot.sound` |
| `T2` | `T2_pCurvature_gauge_equivariance` | $\Psi_p(G\Phi G^{-1}, G\Phi_{[p]}G^{-1}) = G \Psi_p(\Phi, \Phi_{[p]}) G^{-1}$ over any `CRing R` | `propext`, `Quot.sound` |
| `T3` | `T3_zero_pCurvature_gauge_invariant` | $\Psi_p(G\Phi G^{-1}, G\Phi_{[p]}G^{-1}) = 0 \iff \Psi_p(\Phi, \Phi_{[p]}) = 0$ | `propext`, `Quot.sound` |
| `T4` | `T4_pCurvature_trace_gauge_invariant` | $\mathrm{tr}(\Psi_p(G\Phi G^{-1}, G\Phi_{[p]}G^{-1})) = \mathrm{tr}(\Psi_p(\Phi, \Phi_{[p]}))$ | `propext`, `Quot.sound` |
| `T5` | `T5_pCurvature_map_hom` | $f(\Psi_p(\Phi, \Phi_{[p]})) = \Psi_p(f(\Phi), f(\Phi_{[p]}))$ for every `CRingHom R S` | `propext`, `Quot.sound` |
| `T5b` | `T5b_exact_zero_implies_modular_zero` | Exact $\Psi_p = 0$ over $\mathbb{Z}$ implies $\Psi_p = 0$ over $\mathbb{Z}/p\mathbb{Z}$ via `modPHom p` | `propext`, `Quot.sound` |
| `T6` | `T6_finite_cover_trivial_implies_zero_unital_pCurvature` | If $\exists G,\, (G\Phi G^{-1})^m = I$ and $m \mid p$, then $\Psi_p^{(1)}(\Phi) = \Phi^p - I = 0$ | `propext`, `Quot.sound` |
| `T7` | `T7_gauge_conjugate_finite_order_iff` | $(\exists G,\, (G\Phi G^{-1})^m = I) \iff \Phi^m = I$ | `propext`, `Quot.sound` |
| `T8` | `T8_frobenius_defect_zero_iff_orbit_stabilizes` | $\Delta_p(\Phi) = \Phi^p - \Phi = 0 \iff \forall k,\, \Phi^{p+k} = \Phi^{1+k}$ | `propext`, `Quot.sound` |
| `T9` | `DiscreteH1.T9_h1_conj_action_functorial` | Conjugation pullback on `DiscreteH1 E R` preserves identity and composes functorially | `Quot.sound` |
| `T10` | `DeckRep.T10_lift_iso_preserves_homology_trace` | Outer-conjugate `LiftIso` deck representations have identical `homologyTrace` on all $e \in E$ | `propext`, `Quot.sound` |
| `T11` | `DeckRep.T11_lift_iso_preserves_pCurvature` | `LiftIso` deck lifts have conjugate $\Psi_p^{(1)}$ and identical vanishing sets | `propext`, `Quot.sound` |
| `T12` | `DeckRep.T12_inner_conjugate_trace_and_pCurvature` | Inner-conjugate elements $h e h^{-1}$ share `homologyTrace` and $\Psi_p^{(1)} = 0$ | `propext`, `Quot.sound` |
| `T13` | `DeckRep.T13_tower_pullback_preserves_trace_and_pCurvature` | Pullback along a tower homomorphism $\pi: E_{k+1} \to E_k$ preserves trace and $\Psi_p^{(1)}$ | *(none)* |
| `T14` | `T14_unipotent_shear_power_formula` | $N^2 = 0 \implies (I + N)^k = I + k \cdot N$ over any `CRing R` | `propext`, `Quot.sound` |
| `T15` | `T15_single_cycle_blindness_vs_unipotent_pCurvature` | Closed-cycle 1-step coboundary $= 0$ AND $\mathrm{tr}(\Phi_{\mathrm{shear}}^p) = \mathrm{tr}(I_2)$, yet $\Psi_p^{(1)}(\Phi_{\mathrm{shear}}) \neq 0$ for all $p \ge 1$ | `propext`, `Quot.sound` |
| `T16` | `T16_modular_collapse_vs_coprime_preservation` | Over $\mathbb{Z}/p\mathbb{Z}$ ($p > 1$), $\Psi_p^{(1)}(\Phi_{\mathrm{shear}} \bmod p) = 0$ while $\Psi_q^{(1)}(\Phi_{\mathrm{shear}} \bmod p) = 0 \iff p \mid q$ | `propext`, `Quot.sound` |
| `T16b` | `T16b_char_p_unipotent_collapse_general` | In ANY dimension $n$ and modulus $p > 0$, $N^2 = 0 \implies \Psi_p^{(1)}(I + N) = 0$ in $\mathrm{Mat}_n(\mathbb{Z}/p\mathbb{Z})$ | `propext`, `Quot.sound` |
| `T17` | `T17_finite_order_rotation_cover_and_mod_reduction` | Order-4 rotation `rot4Int` trivializes iff $4 \mid p$ over $\mathbb{Z}$, collapses $4 \to 2$ mod $2$, preserves order $4$ mod $3$ | `propext`, `Quot.sound` |
| `T18` | `T18_singular_projection_stabilizes_but_nonunital` | Rank-1 projection stabilizes ($\Delta_p = 0$) yet never trivializes ($\Psi_p^{(1)} \neq 0$) for all $p \ge 1$ | `propext`, `Quot.sound` |

---

## 3. Deterministic 5-Regime Synthetic Benchmark & Covering-Tower Audit

Generated by [`src/run_nk_pcurvature_gln_01.py`](src/run_nk_pcurvature_gln_01.py) (`seed = 20261229`, CPU-only, `0.0 MiB` GPU VRAM) and archived in [`receipts/nk_pcurvature_gln_01_receipt.json`](receipts/nk_pcurvature_gln_01_receipt.json).

### 3.1 Five Synthetic Transport Complex Regimes

| Regime | Transport Construction | Key Quantitative Verification | Gate `G5` Verdict |
| :--- | :--- | :--- | :--- |
| **1. Flat / Gauge-Shifted Loop** | $n=8$, $L=4$ cycle, vertex gauge jumps `[1.0, 21.59, 1.05, 8.4]` (matching `Nanbeige` reset) | Cycle holonomy equivariance err `2.41e-15`; general $\Psi_p$ equivariance err `3.19e-15`; trace err `8.88e-16`; max $\psi_p$ `1.10e-14` | `PASS_FINITE_COVER_TRIVIALIZABLE` (`m* = 1`) |
| **2. Finite-Order Periodic Covers** | $n=8$, orders $m \in \{2, 3, 4\}$ conjugated by `10x` non-orthogonal gauge $G \in \mathrm{GL}_8(\mathbb{R})$ | Exact order recovery `m* = 2, 3, 4`; $\psi_m \in [9.81\mathrm{e-}16, 1.57\mathrm{e-}15]$; $\psi_{2m} \le 2.99\mathrm{e-}15$; non-divisor $\psi \in [1.334, 2.412]$ | `PASS_FINITE_COVER_TRIVIALIZABLE` (`m* = 2, 3, 4`) |
| **3. Non-Flat 2-Cell / Unipotent Shear** | $n=8$, $G(I + 0.05 N)G^{-1}$ ($N^2=0$, `7.38x` `Basil`-scale gauge) | Naive 1-step cycle sum `-2.22e-16` (blind); power trace diff `8.88e-15` (blind); 1-step wall non-flatness `0.031 < 0.25` vs `p=11` wall `0.269 > 0.25`; $\psi_p / \psi_1 = p$ to `3.55e-14` ($\psi_1 = 0.0523 \to \psi_{13} = 0.6793$, **13.000x**) | `FAIL_NONFINITE_MONODROMY_UNIPOTENT_OR_DRIFT` |
| **4. Near-Singular Contraction** | $n=8$, $\sigma_{\min}(\Phi) = 1.0 \times 10^{-3}$ (matching `Nanbeige` `0.00099` / `Dory` `0.00271`) | $\sigma_{\min}(\Phi^p)$ decays `1.00e-3 -> 1.00e-6 -> 1.00e-9 -> 9.09e-16` ($p=1,2,3,5$); $\delta_2 = 0.0319$ while $\psi_p \in [0.360, 0.467]$ | `FAIL_SINGULAR_CONTRACTION_DARK_FIBER` |
| **5. Quantized INT4 / INT8 Mod-$p$** | (5a) Exact `shear_int` mod $p \in \{3,5,7,11\}$; (5b) exact `rot4_int` mod $p \in \{2,3,5,7,13\}$; (5c) real $I_2 + 0.05 E_{01}$ under INT4 (`S=4`) vs INT8 (`S=64`) | (5a) Resonant $\Psi_p^{(1)} \equiv 0$, coprime $\Psi_2^{(1)} \neq 0$, exact $\mathrm{ord}_p = p$; (5b) mod `2` collapses `4 -> 2`, mod `3,5,7,13` preserves `4`; (5c) **INT4** rounds $\varepsilon \to 0$ (`ord = 1` at all primes — total quantization blindness), **INT8** collapses at `p=3` (`3 | 3`) but preserves coprime detection (`ord = p`, $\Psi_2^{(1)} \neq 0$) for `p in {5,7,11,13}` | `FAIL_NONFINITE_MONODROMY_UNIPOTENT_OR_DRIFT` + `modular_collapse_warning = true` |

### 3.2 Covering-Tower $H^1$ Outer-Conjugacy & Descent Audit

- **Isomorphic Deck Lifts (`T10`, `T11`):** On a 2-generator rank-4 representation and its `6x` gauge-conjugated lift $\rho_2 = G \rho_1 G^{-1}$, max $H^1$ trace mismatch across generator words is **`4.44e-16`** and max $p$-curvature equivariance error is **`7.67e-15`**.
- **Trace-Blind Unipotent Separation (`T15`):** Comparing $I_4$ vs $G(I_4 + 0.05 E_{01})G^{-1}$, max power trace difference across $k = 1 \dots 13$ is **`4.44e-15`**, whereas unital $7$-curvature separates them cleanly (`0.0` vs **`0.1786`**).
- **Two-Level Cyclic Covering Tower $C_{12} \twoheadrightarrow C_4 \twoheadrightarrow C_1$:** A level-1 order-4 transport trivializes at $C_4$ ($\psi_4 = 1.01\mathrm{e-}15$, $\psi_{12} = 3.02\mathrm{e-}15$), whereas a level-2 order-12 twist remains obstructed at $C_4$ ($\psi_4 = 1.7405$) and trivializes only after lifting to $C_{12}$ ($\psi_{12} = 3.12\mathrm{e-}15$).

---

## 4. Verification & Reproducibility

- **Lean 4.35.0 verification:**
  ```powershell
  elan run leanprover/lean4:v4.35.0 lean -DwarningAsError=true research/nk-pcurvature-gln-01/formal/NKPCurvature.lean
  ```
- **End-to-end receipt regeneration:**
  ```powershell
  python -u research/nk-pcurvature-gln-01/src/run_nk_pcurvature_gln_01.py
  ```
- **Unit & hygiene test suite (`9/9` PASS):**
  ```powershell
  pytest -v research/nk-pcurvature-gln-01/tests/test_nk_pcurvature_gln_01.py
  ```

### Honest Scope & Limitations

1. **Discrete finite-rank analog, not scheme-theoretic Grothendieck–Katz:** `NKPCurvature.lean` formalizes discrete matrix visit connections $\Phi \in \mathrm{Mat}_n(R)$ and finite-rank deck representations rather than differential connections on smooth schemes over characteristic-$0$ fields (which remain in `constantterm/gln`).
2. **Synthetic benchmarks only:** All five regimes evaluate deterministic synthetic transport operators calibrated to the scales and failure modes observed in `NK-COHOMOLOGY-02` (`21.59x` reset, `7.38x` gauge shift, $\sigma_{\min} \approx 10^{-3}$). Real-checkpoint estimation noise on $\hat{\Phi}_e^p$ (variance amplification of ridge-fitted operators raised to power $p$) must be empirically audited on authorized development splits before deploying Gate `G5` on live models.
3. **Zero sealed-cohort contact:** All `6/6` sealed confirmation reserves remain `SEALED_UNTOUCHED`; `production_safety_claim = false`; `confirmation_authorized = false`.
