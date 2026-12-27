# NK-COHOMOLOGY-01 Verdict — Local-to-Global Semantic Consistency (Centipede Local Observers)

**Formal & Fixture Verdict:** **`QUALIFIED_THEOREM_AND_PREDICTIONS_LOCKED`**  
**Prospective Native-Model Evaluation Status:** **`NOT_YET_RUN_AWAITING_PREREGISTERED_NATIVE_PROTOCOL`**  
**Confirmation Authorization:** **`false` (all `5/5` sealed confirmation reserves remain `SEALED_UNTOUCHED`)**  
**Wholesale Synthetic Transfer Claimed:** **`false`** · **Production Safety Claim:** **`false`**  
**Compute Envelope:** **`0.0 MiB` discrete GPU VRAM · `0` training · `0` paid compute** (standalone Lean 4.35.0 + deterministic CPU fixtures).  
**Primary Verdict Receipt:** [`receipts/nk_cohomology_01_verdict.json`](receipts/nk_cohomology_01_verdict.json)

---

## 1. Core Deliverable Summary

`NK-COHOMOLOGY-01` delivers a **constructive, kernel-verified local-to-global consistency theorem** for Centipede's visit- and rewrite/flip-indexed local observers, together with exact obstruction counterexamples, deterministic CPU/rational/Hodge verification fixtures, and five preregistered falsifiable empirical predictions ([`PREDICTIONS.md`](PREDICTIONS.md)):

| Verification Axis | Status | Primary Evidence |
| :--- | :---: | :--- |
| **Standalone Lean 4.35.0 Proofs (`-DwarningAsError=true`)** | **18/18 PASS** (`0` warnings, `0` `sorry`, standard axioms only) | [`lean/NkCohomology01/SemanticCohomology.lean`](lean/NkCohomology01/SemanticCohomology.lean), [`receipts/lean_verification.json`](receipts/lean_verification.json) |
| **Exact Cochain Boundary & Fake-Cohomology Audit (`T1`, `T2`, `F1`)** | **PASS** | `ω_naive` yields `‖ω_harm‖ = 4.89e-14` (`0`); `δ¹ ∘ δ⁰ = 0 ⇔` square flatness (`max err = 0.0`) |
| **3-Layer Coordinate Transport Invariance (`T3`, `T4`, `T5`, `F1`)** | **PASS** | Layer-1 `GL(4)` diff `5.33e-15`; Layer-2 sheaf iso harm-norm diff `0.0`; Layer-3 `9×` visit-drift harm-norm diff `7.11e-15` while `η_obs` drops `10.9×` (`0.319 → 0.029`) |
| **Centipede Prism $P_4 \times C_4$ Hodge & Bianchi Law (`T9`–`T11`, `F2`)** | **PASS** | Exact $\beta_1 = 13$, $\dim H^1(X_{\mathrm{cyl}}) = 1$, $\dim H^1(X_{\mathrm{full}}) = 0$, $\dim H^2 = 3$; Bianchi err `0.0`; genuine `RESOLVE` gives $\rho_{\mathrm{bianchi}} = 1.000$ |
| **Tree Vanishing & Monodromy Criterion (`T7`, `T8`, `F3`)** | **PASS** | `P_2, P_4, P_8` chains give `‖ω_harm‖ < 2.5e-14`; Möbius $C_4$ verifies `hol = 2` coboundary vs. `hol = 1` non-integer obstruction |
| **Six Exact Counterexamples (`T13`–`T16`, `F4`)** | **6/6 PASS** | `CE-1` (`η_obs = 1/2` on tree), `CE-2a/b/c`, `CE-3a/b`, `CE-4` (`-2`), `CE-5` (`32 = 24 + 8`, `η_obs = 1/4`), `CE-6` (ReLU non-transfer) |
| **Quantitative Gluing & Loewner $(1 \pm a)$ Stability (`F5`)** | **200/200 PASS** (`0` violations) | Harmonic noise drops out of reconstruction error (`0.948 ≤ 3.673 < 4.605`); `0/200` violations across $a \in [0.05, 0.70]$ |
| **Partial Support $X_{\mathrm{supp}}$ vs. Forced-Total (`F6`, `F7`)** | **PASS** | `0.0` sentinel drift on $X_{\mathrm{supp}}$ + explicit `UNDECIDABLE_ACYCLIC` at $\beta_1 = 0$ vs. `+6.22` to `+32.19` sentinel explosion on $X_{\mathrm{tot}}$ |

---

## 2. What Is Established — and What Is Explicitly NOT Claimed

1. **Established Mathematically (Conditional on Explicit Assumptions):**
   - **Why unbranched visit chains fail (`T7`):** For any invertible visit-wise transport along a single play $P_R$, $H^1(P_R; \mathcal{F}) = 0$ — every discrepancy is gauge-removable. Attaching verified rewrite and counterfactual-flip loops ($P_{R+1} \times C_4$, $\beta_1 = 4R + 1$) is mathematically required to create nontrivial cohomological obstructions.
   - **Why `RESOLVE` requires side-wall curvature (`T9`, `T10`):** On a flat Centipede prism, zero side-wall curvature enforces exact conservation $\mathrm{hol}(Q_R) = T_{\mathrm{vis}}^{\circ R}(\mathrm{hol}(Q_0))$. Resolving an initial quad inconsistency therefore requires side-wall discrepancy curvature, non-flatness, or rank-deficient forgetful erasure.
   - **Exact gluing = existence + anchored observability (`T8`, `T11`, `T12`):** Zero harmonic obstruction guarantees gluing existence, but recovering the true semantic trajectory requires both external anchoring ($\ker \delta^0 \cap \ker \mathrm{res}_{V_{\mathrm{anc}}} = \{0\}$) and zero target-relevant dark fiber (`CE-3a`).
   - **Exact coordinate invariance & metric stability (`T3`–`T6`, §5D):** Weighted harmonic norm $\|\omega_{\mathrm{harm}}\|_{W_1}$ is strictly invariant under latent coordinate changes, congruence-transported sheaf isomorphisms, and local observer affine shifts, and degrades smoothly under $(1 \pm a)$ Loewner metric estimation noise.
2. **Explicitly NOT Claimed (`CE-6` Non-Transfer Boundary):**
   - Synthetic arithmetic or linear-sheaf cohomology does **not** transfer wholesale to nonlinear neural checkpoints (ReLU/SwiGLU polytope switching, RMSNorm/softmax non-additivity, input-dependent dark fibers, and partial-support collapse).
   - Native model validation requires running the five preregistered tests `P1–P5` in [`PREDICTIONS.md`](PREDICTIONS.md) on fresh held-out dev cohorts with full `EvalMath` / `MAM-02` controls; all five sealed reserves remain untouched.
