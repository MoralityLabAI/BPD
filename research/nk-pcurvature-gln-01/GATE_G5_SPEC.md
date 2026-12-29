# `COHOM-COV-SPEC/v1` Extension — Gate `G5` (Iterated $p$-Curvature & Finite-Monodromy Gate)

**Study:** `NK-PCURVATURE-GLN-01`  
**Upstream Spec:** `COHOM-COV-SPEC/v1` (`NK-COHOMOLOGY-02/COVERAGE_SPEC.md`, Gates `G0` + `G1–G4`) and `NK-COHOMOLOGY-01` (`7bd48bdc`)  
**Mathematical Anchor:** `constantterm/gln` (`9924a353`) — `PCurvature/GrothendieckKatz/Statement.lean`, `PCurvature/ConjugateConnections/{Defs,ParallelTransport,ConjugateMonodromy}.lean`, `AnabelianGeometry/CoveringTowers/{Statement,LiftingMain}.lean`; discrete formalization in [`formal/NKPCurvature.lean`](formal/NKPCurvature.lean) (`20/20` sorry-free Lean 4.35.0 theorems)  
**Claims Boundary:** Non-compensatory **iterated holonomy, finite-cover trivializability, and quantized modular audit gate** extending `COHOM-COV-SPEC/v1` — **NOT** a standalone behavioral error predictor, **NOT** a production safety claim (`production_safety_claim = false`), and **NOT** confirmation authorization (`confirmation_authorized = false`; `6/6` sealed confirmation reserves remain `SEALED_UNTOUCHED`).

---

## 1. Why `G0–G4` Need Gate `G5`

`NK-COHOMOLOGY-02` established two failure modes in real looped neural networks that lie **strictly outside** 1-step linear cochain cohomology (`G0–G4`):

1. **Slow unipotent shear / non-flat multi-visit drift:** A visit transport operator $\Phi = G (I + \varepsilon N) G^{-1}$ ($N^2 = 0$, $\varepsilon = 0.05$) has:
   - zero naive 1-step cycle coboundary sum (`<= 2.22e-16`),
   - identical power traces to the identity ($\mathrm{tr}(\Phi^p) = \mathrm{tr}(I)$ to `<= 8.88e-15`), and
   - small 1-step 2-cell wall non-flatness (`0.031 < 0.25`, slipping underneath `G4`'s `0.25` 1-step wall threshold),
   - **yet** its unital $p$-curvature $\Psi_p^{(1)}(\Phi) = \Phi^p - I = p\,\varepsilon\,G N G^{-1}$ grows linearly without bound (`13.000x` at $p = 13$, iterated wall non-flatness `0.269 > 0.25` at $p = 11$) and **never trivializes on any finite cyclic cover** (Lean `T14`, `T15`).
2. **Near-singular visit contractions & quantized chart collapse:** Real looped models exhibit near-singular visit operators (`Nanbeige P_4 x C_4`: $\sigma_{\min} = 0.00099$; `Dory`: $\sigma_{\min} = 0.00271$), where the Frobenius orbit defect $\Delta_p(\Phi) = \Phi^p - \Phi$ shrinks on the surviving subspace while dark fibers collapse irreversibly ($\sigma_{\min}(\Phi^p) \to 0$, unital $p$-curvature $\Psi_p^{(1)}(\Phi) \neq 0$, Lean `T18`). Under INT4/INT8 quantized chart reduction modulo $p$, coarse quantization or resonant moduli ($p \mid q$) can falsely collapse non-trivial monodromy to $\Psi_p^{(1)} \equiv 0 \pmod p$ (Lean `T16`, `T16b`, `T17`).

Gate **`G5`** formalizes the discrete Grothendieck–Katz $p$-curvature test as a **strictly non-compensatory** sixth gate alongside `G0–G4`.

---

## 2. Formal Definition of Gate `G5`

Given a closed-loop or recurrent visit transport operator $\Phi \in \mathrm{Mat}_n(\mathbb{R})$ (or composed cycle holonomy $H = \Phi_{L-1}\cdots\Phi_0$ along a supported cycle in `X_supp` passing `G1`) and optional quantized fixed-point chart $(\hat{\Phi}_{\mathrm{int}}, S_b)$:

1. **Discrete $p$-Curvature & Frobenius Defect:**
   $$\Psi_p(\Phi, \Phi_{[p]}) := \Phi^p - \Phi_{[p]}, \qquad \Psi_p^{(1)}(\Phi) := \Phi^p - I_n, \qquad \Delta_p(\Phi) := \Phi^p - \Phi,$$
   with dimension-normalized Frobenius norms $\psi_p(\Phi) := \|\Psi_p^{(1)}(\Phi)\|_F / \sqrt{n}$ and $\delta_p(\Phi) := \|\Delta_p(\Phi)\|_F / \sqrt{n}$.
   By Lean **`T1`–`T4`**, $\Psi_p$ is **strictly gauge-equivariant** under arbitrary vertex-wise invertible chart re-parameterizations ($G_i \in \mathrm{GL}_n$), so $\Psi_p = 0$ and $\mathrm{tr}(\Psi_p)$ are exact invariants across `9x–21.6x` inter-loop scale resets.
2. **Pre-check `G5.1` — Singular Contraction Floor:**
   Require $\sigma_{\min}(\Phi) \ge \tau_{\sigma}$ (default $\tau_{\sigma} = 10^{-2}$).
   - If $\sigma_{\min}(\Phi) < \tau_{\sigma}$: fail closed immediately with **`FAIL_SINGULAR_CONTRACTION_DARK_FIBER`** (never certify finite-cover trivializability on a collapsing fiber, cf. Lean `T18`).
3. **Core Check `G5.2` — Finite Cyclic Cover Trivializability (`m <= m_max`):**
   Evaluate $\psi_m(\Phi)$ for $m \in \{1, \dots, m_{\max}\}$ (default $m_{\max} = 12$) and prime probes $p \in \{2, 3, 5, 7, 11, 13\}$.
   - If $\exists m \in [1, m_{\max}]$ such that $\psi_m(\Phi) \le \tau_{\mathrm{unital}}$ (default $\tau_{\mathrm{unital}} = 10^{-6}$): record minimal cover order $m^* = \min\{m : \psi_m(\Phi) \le \tau_{\mathrm{unital}}\}$ and return **`PASS_FINITE_COVER_TRIVIALIZABLE`** (supported by Lean **`T6`–`T7`**).
   - Otherwise: report shear growth ratio $\psi_{p_{\max}}(\Phi) / \max(\psi_1(\Phi), 10^{-12})$ and fail closed with **`FAIL_NONFINITE_MONODROMY_UNIPOTENT_OR_DRIFT`** (supported by Lean **`T14`–`T15`**).
4. **Companion Audit `G5.3` — Quantized Mod-$p$ Chart Integrity (when quantized charts are evaluated):**
   Map signed fixed-point chart $(\hat{\Phi}_{\mathrm{int}}, S_b = 2^{\mathrm{frac\_bits}})$ to $\mathrm{Mat}_n(\mathbb{Z}/p\mathbb{Z})$ via $\Phi_p = (S_b^{-1} \hat{\Phi}_{\mathrm{int}}) \bmod p$ for odd primes $p \in \{3, 5, 7, 11, 13\}$ ($\gcd(S_b, p) = 1$), and test BOTH resonant step $k = p$ AND coprime step $q = 2$ (Lean **`T5`**, **`T16`**, **`T16b`**, **`T17`**).
   - Flag `modular_collapse_warning = true` whenever the quantized mod-$p$ chart exhibits artificial vanishing ($\mathrm{ord}_p(\Phi_p) = 1$, resonant collapse $\Psi_p^{(1)}(\Phi_p) \equiv 0 \pmod p$ on a non-finite operator, or strict order drop $\mathrm{ord}_p(\Phi_p) < m^*$).
5. **Companion Audit `G5.4` — Covering-Tower $H^1$ Outer-Conjugacy Check (multi-lift comparison):**
   When comparing two candidate lifts / observer charts $\rho_1, \rho_2$ over a loop group $E$:
   - Isomorphic lifts ($\rho_2 = G \rho_1 G^{-1}$) MUST satisfy identical `homologyTrace` ($\mathrm{tr}(\rho_2(e)) = \mathrm{tr}(\rho_1(e))$, Lean **`T10`**) and conjugate $p$-curvature vanishing (Lean **`T11`**, **`T12`**).
   - Passing trace equality alone is **necessary but NOT sufficient**; unital $p$-curvature $\Psi_p^{(1)}$ MUST still be checked to separate trace-identical unipotent shears from flat covers (Lean **`T15`**).

---

## 3. Non-Compensatory Composition with `COHOM-COV-SPEC/v1` (`G0–G5`)

| Gate | Domain Checked | Fail-Closed Status | Compensatory? |
| :--- | :--- | :--- | :---: |
| **`G0`** | Bootstrap Loewner metric stability (`a_1^{p95} < 1`, `n_cal >= 48`, `n_eval >= 59`) | `PRECONDITION_UNDERCALIBRATED` | **No** |
| **`G1`** | Supported cyclic subcomplex (`beta_1(X_supp) >= 1`, no sentinel imputation) | `ABSTAIN_NO_SUPPORTED_EDGES` / `UNDECIDABLE_ACYCLIC` | **No** |
| **`G2`** | Intertwining 1-cochain Hodge harmonic obstruction `||omega_harm||_{W_1}` | `OBSTRUCTED_ON_XSUPP` / `GAUGE_DRIFT_DOMINATED` | **No** |
| **`G3`** | External semantic anchor conditioning (`sigma_min(L_anc) > 0`, `rho_anc <= tau`) | `UNANCHORED_MIRAGE_RISK` / `ANCHOR_RESIDUAL_EXCEEDED` | **No** |
| **`G4`** | 1-step linear dark-fiber leakage & 2-cell non-flatness (`<= 0.25`, `d - k`) | `DARK_FIBER_LEAKAGE_DETECTED` / `NONLINEAR_DARK_FIBER_UNBOUNDED` | **No** |
| **`G5`** | **Iterated $p$-curvature, singular floor $\sigma_{\min} \ge \tau_{\sigma}$, finite cyclic cover order $m^* \le m_{\max}$, & quantized mod-$p$ collapse audit** | `FAIL_SINGULAR_CONTRACTION_DARK_FIBER` / `FAIL_NONFINITE_MONODROMY_UNIPOTENT_OR_DRIFT` (+ `modular_collapse_warning`) | **No** |

**Strict non-compensatory rule:**
$$\mathrm{CERTIFIED}_{G0\text{--}G5} \iff \mathrm{PASS}_{G0} \land \mathrm{PASS}_{G1} \land \mathrm{PASS}_{G2} \land \mathrm{PASS}_{G3} \land \mathrm{PASS}_{G4} \land \mathrm{PASS}_{G5}.$$
Passing `G5` (e.g., $\Phi = I$) **never** overrides a failure in `G0–G4` (`combined_g0_g5_passed = false`), and passing linear `G0–G4` **never** overrides a `G5` failure on unipotent shear drift or singular contraction.

---

## 4. Calibration & Deployment Boundaries

1. All numerical validations in `NK-PCURVATURE-GLN-01` are **synthetic CPU benchmarks** (`src/pcurvature_holonomy.py`, `receipts/nk_pcurvature_gln_01_receipt.json`). Real-model activation calibration of $\tau_{\sigma}$, $\tau_{\mathrm{unital}}$, and finite-sample operator estimation variance on authorized development cohorts remains future work and requires a fresh preregistered `EvalMath` preflight before any confirmation split is ever considered.
2. When evaluating quantized models (INT4/INT8/W4A8), **never** test only resonant $k = p$ mod $p$ — always pair with coprime steps $q \nmid p$ and report quantization bit-width blindness (`INT4` rounds $\varepsilon = 0.05$ to $0$, whereas `INT8` retains detection at $p \in \{5, 7, 11, 13\}$).
3. All `6/6` sealed confirmation reserves (`confirm_seen_72`, `confirm_unseen_72`, `blc17_72_world_reserve`, `gauge05_conf_split_sealed`, `nk03_confirm_24`, `nb_ebr_pt_01_sealed_confirm_64`) remain **`SEALED_UNTOUCHED`**.
