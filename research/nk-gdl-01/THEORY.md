# NK-GDL-01 Theory Note: Geometry of Recurrent Semantic Transitions

**Study ID:** `NK-GDL-01`
**Question:** *Is the structure potentially shared across independently pretrained looped models a static representation manifold or a semantically fibered transition algebra?*
**Foundational Pins:**
- Geometric Deep Learning Blueprint & Textbook, Ch. 3, 4, 7, 9 ([Bronstein et al., arXiv:2104.13478](https://arxiv.org/abs/2104.13478); [geometricdeeplearning.com/book](https://geometricdeeplearning.com/book/))
- [`NK-02`](https://github.com/MoralityLabAI/BPD/blob/0ed92d27318a36c3692f49f50354b9045a171ed6/research/nietzsche-key-02/REPORT.md) (`0ed92d27`) — Two-clock contraction negative result & Lean 4 measurement-limitation proofs
- [`BLC-21`](https://github.com/MoralityLabAI/BPD/blob/805f235debc3394838014013308c94231489cecf/mechinterp/bpd/experiments/blc21/VERDICT.md) (`805f235d`) — Stagecraft quad contract (evidence-checked directed flips, rewrite invariance, `N4` cross-author independence)
- [`GAUGE-05`](https://github.com/MoralityLabAI/BPD/blob/6352667aa22181283794f6631d0a584fad0ed58f/research/bpd_gauge_05/REPORT.md) (`6352667a`) — Non-compensatory separation of Layer 1 exact $\mathrm{GL}(d)$ invariance from Layer 2/3 behavioral reliability

---

## 1. Motivation: Beyond Contraction and Static Coordinate Alignment

`NIETZSCHE-KEY-01` (`4bdb1def`) observed a `7.4×` Euclidean step-size contraction across recurrent visits $r \in \{0, 1, 2, 3\}$ inside frozen BF16 `Basil-1B` ($P_2 R_5^4 C_7$), while `NIETZSCHE-KEY-02` (`0ed92d27`) proved empirically and formally that contraction cannot distinguish genuine constraint resolution from false consistency (stabilizing a wrong answer). Meanwhile, the *Platonic Representation Hypothesis* and coordinate-alignment methods (*Plato's Key*) ask whether independently pretrained models share a static representation manifold up to orthogonal/affine change of coordinates.

Geometric Deep Learning (Bronstein et al., Ch. 3, 4, 7, 9) identifies why both scalar contraction and static coordinate similarity are structurally the wrong objects for looped reasoning models:
1. **Invariance of a scalar observable is weaker than equivariance of a dynamical operator.** Treating a scalar summary (contraction ratio, norm, cosine, or CKA) as evidence of reasoning confuses an invariant readout on individual states with equivariant structure across transitions.
2. **Coordinate-frame transformations are gauges on a bundle, not semantics.** Without specifying the admissible gauge group $G_r$, transporting the fiber metric $M_r$ covariantly, and coupling the dynamics to an externally verified semantic space $\mathcal{S}$, geometric alignment can be exact (`0.0` error) even when two models disagree completely on semantic truth or converge jointly onto a wrong attractor.

NK-GDL-01 therefore reformulates Nietzsche's Key around **three strictly non-compensatory layers**:
- **Layer 1 (Coordinate Geometry):** Visit-indexed vector bundles, admissible gauge groups $G_r$, and independently calibrated transported metrics $M_r$.
- **Layer 2 (Shared Dynamical Structure / Transition Algebra):** Gauge-equivariant conjugation of recurrent transition maps $g_{r+1}\circ\Phi_r = \Phi'_r\circ g_r$ and multi-step transition-semigroup homomorphisms.
- **Layer 3 (Behavioral Semantic Evidence):** Externally verified semantic commutation $\pi_{r+1}\circ\Phi_r \approx T\circ\pi_r$ evaluated separately on counterfactual direction, meaning-preserving rewrite invariance, factual preservation, and calibrated uncertainty.

Detailed derivations and proofs appear in [docs/geometry_formalism.md](docs/geometry_formalism.md), [docs/semantics_projection.md](docs/semantics_projection.md), [docs/lean_evalmath_protocol.md](docs/lean_evalmath_protocol.md), and the Lean 4.35.0 kernel proof [lean/NkGdl01/TransitionAlgebra.lean](lean/NkGdl01/TransitionAlgebra.lean).

---

## 2. Layer 1 & Layer 2: Visit-Indexed Bundles, Calibrated Metrics, and Gauge Conjugation

### 2.1 Discrete Recurrent Vector Bundle
Let $\mathcal{B} = \{0, 1, \dots, R-1\}$ denote the recurrent visit clock (refined to the two-clock base $\mathcal{B}_{\text{2-clk}} = \{0, \dots, R-1\} \times \mathcal{T}$ for block-diffusion models like `Basil-1B` with diffusion timesteps $t \in \mathcal{T}$). A looped model defines a discrete vector bundle $E = \bigsqcup_{r \in \mathcal{B}} V_r \to \mathcal{B}$ equipped with:
1. **Visit-indexed state fibers** $(V_r, M_r)$ where $M_r \succ 0$ is an independently calibrated symmetric positive-definite metric fitted strictly on a disjoint calibration split (`cal_96`), e.g., regularized Mahalanobis whitening $M_r = (\Sigma_r + \lambda_r I)^{-1}$ or contragredient dual-covector metric $M_r = C_r^\top \Sigma_{C,r}^{-1} C_r$ when $N_{\text{cal}} \ll d$.
2. **Admissible visit-wise gauge groups** $G_r \le \mathrm{Aff}(V_r)$ (specifically $O(d_r) \subset \mathrm{GL}(d_r) \subset \mathrm{Aff}(d_r)$). Under a coordinate change $h'_r = g_r(h_r)$ with linear part $A_r \in \mathrm{GL}(d_r)$, the calibrated metric transforms **covariantly**:
   $$M'_r = (A_r^{-1})^\top M_r A_r^{-1}, \qquad d_{M'_r}(g_r x, g_r y) = d_{M_r}(x, y).$$
3. **Recurrent transition maps** $\Phi_r : V_r \to V_{r+1}$ (and discrete parallel transport $P_{r\to r+1} : V_r \to V_{r+1}$ transforming as $P'_{r\to r+1} = A_{r+1} P_{r\to r+1} A_r^{-1}$).

### 2.2 Invariance of Observables vs. Equivariance of Dynamics
Following GDL Ch. 3 & 9, distinguish two fundamentally different symmetry statements:
- **Fiber scalar invariance:** An observable $f_r : V_r \to \mathbb{R}$ is $G_r$-invariant iff $f_r(g_r h_r) = f_r(h_r)$ for all $g_r \in G_r$.
- **Dynamical gauge conjugation (bundle equivariance):** Two recurrent models $(E, \{\Phi_r\})$ and $(E', \{\Phi'_r\})$ are **gauge-conjugate** along $\{g_r\}_{r=0}^{R-1}$ iff the transition diagram commutes at every step:
  $$g_{r+1} \circ \Phi_r = \Phi'_r \circ g_r \qquad (r = 0, \dots, R-2).$$

### 2.3 Precisely What Follows — and What Does Not Follow — from $g_{r+1}\circ\Phi_r = \Phi'_r\circ g_r$

**Theorem 1 (What Follows — kernel-verified in Lean 4.35.0 & verified to `< 1e-13` in Fixture G1):**
1. **Multi-step transition-semigroup homomorphism (`gauge_conjugation_iterates`):** If $g_{r+1}\circ\Phi_r = \Phi'_r\circ g_r$ for every step, then the $k$-step composed dynamics commutes automatically:
   $$g_{r+k} \circ (\Phi_{r+k-1} \circ \dots \circ \Phi_r) = (\Phi'_{r+k-1} \circ \dots \circ \Phi'_r) \circ g_r.$$
2. **Orbit, fixed-point, and invariant-subspace bijection:** Fixed points, periodic orbits, and forward-invariant subspaces map bijectively under $g_r$.
3. **Metric and spectral invariants (exact scope):**
   - Eigenvalues of linear $\Phi_r$ are preserved **iff** the gauge is shared ($g_{r+1} = g_r$, or around a closed loop $g_R = g_0$); open-chain visit-varying $g_r \neq g_{r+1}$ does *not* preserve eigenvalues (Fixture G1: `5.55e-16` shared vs. `1.2607` open-chain).
   - Singular values are preserved under orthogonal gauges $O(d)$, **not** under general $\mathrm{GL}(d)$ (Fixture G1: `5.55e-16` vs. `13.4646`).
   - Pairwise and parallel-transported step contraction ratios are preserved under $\mathrm{GL}(d)$ **iff** measured in the covariantly transported metric $M'_r$ (`metric_conjugation_preserves_distance`; Fixture G1: `1.14e-13`), whereas raw Euclidean contraction is **not** $\mathrm{GL}(d)$-invariant (`raw_metric_not_gl_invariant`; Fixture G1: median `38.53%`, max `499.39%` drift, flipping `25.0%` of contractive pairs to expansive).
4. **Conditional semantic commutation transfer (`conjugation_transfers_semantic_commutation`):** Suppose (a) $g_{r+1}\circ\Phi_r = \Phi'_r\circ g_r$, (b) semantic decoding is **gauge-covariant** ($\pi_r = \pi'_r \circ g_r$ and $\pi_{r+1} = \pi'_{r+1} \circ g_{r+1}$), and (c) the source model satisfies exact semantic commutation $\pi_{r+1}\circ\Phi_r = T\circ\pi_r$. Then and only then does semantic commutation transfer automatically to the target model: $\pi'_{r+1}\circ\Phi'_r = T\circ\pi'_r$.

**Theorem 2 (What Does NOT Follow — proven via constructive Lean 4.35.0 & numerical counterexamples):**
1. **Static alignment $\not\Rightarrow$ dynamical conjugation (`counterexample_static_alignment_not_dynamical_conjugation`, Fixture G2):** Identical per-visit state clouds ($\mathrm{CKA}=1.0$, static Procrustes $\le 4.02\times 10^{-16}$ at every $r$) are compatible with maximally incompatible transitions ($\varepsilon_{\mathrm{conj}} = 2.0000$) and opposite semantic outcomes (`1.0` vs. `0.0`).
2. **Exact dynamical conjugation $\not\Rightarrow$ semantic alignment (`counterexample_geometric_alignment_not_semantic_alignment`, Fixture G3):** Exact conjugation ($\varepsilon_{\mathrm{conj}} \le 2.79\times 10^{-16}$) and identical `0.25×` contraction are compatible with `0.0` semantic accuracy — either because both conjugate systems converge onto the same *wrong* attractor (G3a: `FCR = 1.0`) or because $g_r$ permutes semantically distinct classes along a dark fiber (G3b: `1.0` vs. `0.0`).
3. **Scalar observable invariance $\not\Rightarrow$ operator equivariance (`counterexample_invariance_not_equivariance`):** A scalar observable $f$ can be strictly $G$-invariant statically and post-step while $\Phi$ breaks $G$-equivariance.
4. **Contraction improvement $\not\Rightarrow$ semantic constraint resolution (`counterexample_contraction_without_semantic_resolution`):** Contraction can tighten strictly (`1/4 -> 1/16`) while verified constraint violations worsen (`2 -> 0` vs. `1 -> 3`), linking `NK-02` directly into the bundle formalism.

---

## 3. Layer 3: Semantic Projection $\pi_r$ and the Four-Axis Stagecraft Commutation Test

To ground Layer 3 in externally verifiable benign narrative reasoning rather than activation geometry, we adopt the **`BLC-21` Stagecraft quad contract** (`805f235d`):
- Each canonical benign narrative constraint-tracking world is instantiated as a **paired 4-play quad**: $(p_{\text{orig}}, p_{\text{flip}}, p_{\text{rew}}, p_{\text{flip+rew}})$, crossing an **evidence-checked directed obligation flip** (active obligation vs. rescinded/voided obligation) with a **meaning-preserving narrative rewrite**.
- The externally verified Stagecraft semantic state space $\mathcal{S}$ encodes the structured tuple `(binding_evidence_mask, satisfied_constraints, violated_constraints, unresolved_obligations, satisfiability_status, void_certificate)` verified by an exact symbolic solver $T : \mathcal{S} \to \mathcal{S}$, keeping Stage 1 extraction (binding vs. rumor/rescinded line) orthogonal to Stage 2 recurrent constraint resolution.
- A visit-indexed semantic fiber projection $\pi_r : V_r \to \mathcal{S}$ (explicitly distinguished from a non-invasive native Coda lens readout) induces the **semantic commutation diagram**:
  $$\begin{array}{ccc}
  V_r & \xrightarrow{\;\Phi_r\;} & V_{r+1} \\
  \downarrow{\pi_r} & & \downarrow{\pi_{r+1}} \\
  \mathcal{S} & \xrightarrow{\;\;T\;\;} & \mathcal{S}
  \end{array}
  \qquad\text{with commutation defect}\qquad
  \delta_{\mathrm{comm}}(r) = d_{\mathcal{S}}\!\left(\pi_{r+1}(\Phi_r(h_r)),\; T(\pi_r(h_r))\right).$$

Because a single aggregate scalar hides Goodhart collapse (`M2`), rewrite sensitivity (`M3`), and shared-misunderstanding mirages (`M4`, where $\Phi_r$ tightly commutes with a *corrupted* extraction algebra $\tilde{T}$ rather than true $T$), NK-GDL-01 requires measuring **four separate, non-collapsed axes**:
1. **Counterfactual direction:** Evidence-checked directed flip accuracy (`EvidFlip_orig`, `EvidFlip_rew`), directional cosine vs. $T(s_{\text{flip}}) - T(s_{\text{orig}})$, anti-Goodhart specificity (`NegSp`, `AUROC`).
2. **Paraphrase / rewrite invariance:** Binary rewrite invariance (`RewInv`), mean probability drift $|\Delta p_{\mathrm{rew}}|$, and contrastive signal-to-noise margin $M_{\mathrm{SNR}} = \Delta p_{\mathrm{flip}} - |\Delta p_{\mathrm{rew}}|$.
3. **Factual preservation:** Exact visit-to-visit verified transition counts (`RESOLVE`, `PRESERVE_VALID`, `REINFORCE_WRONG`, `REGRESS`) and error-persistence vs. fact-regression rates.
4. **Calibration & epistemic uncertainty:** Brier score ($1 - \mathrm{Brier}$), 10-bin ECE, calibration slope/intercept, abstention rate, and bootstrap/Wilson/Clopper-Pearson 95% confidence intervals on independent roots.

---

## 4. Answer to the Central Question: Representation Manifold vs. Transition Algebra

| Candidate Structural Hypothesis | Formally Necessary? | Formally Sufficient? | Falsifying Witness / Empirical Status |
|---|---|---|---|
| **Static Representation Manifold** (state-wise Procrustes / CKA) | No (visit-varying gauges allowed) | **No** | Falsified by Lean `counterexample_static_alignment_not_dynamical_conjugation` & Fixture G2 (`CKA = 1.0`, $\varepsilon_{\mathrm{conj}} = 2.00$, acc `1.0` vs. `0.0`). |
| **Ungrounded Transition Algebra** ($g_{r+1}\circ\Phi_r = \Phi'_r\circ g_r$ alone) | Necessary for conjugate dynamics | **No** | Falsified by Lean `counterexample_geometric_alignment_not_semantic_alignment`, Fixture G3 (`0.0` conj error, `0.0` acc), `M4` (`16.3×` mirage), and `GAUGE-05` (Layer 1 `1e-12`, Layer 2 `HOLD`). |
| **Semantically Fibered Transition Algebra** ($(E,\Phi_r,M_r)$ + grounded $\pi_r$ with $\pi_{r+1}\circ\Phi_r \approx T\circ\pi_r$) | **Yes** (Theorem 1(iv)) | **Yes** (subject to 4-axis Layer 3 verification) | Cleared by synthetic `M1` (`JOINT = 1.0`, `M_SNR = +0.946`); **NOT YET ESTABLISHED** on frozen `Basil-1B`, `Dory 1.0-4B`, or `Nanbeige 4.2-3B` (`HOLD_DEV_BLOCKED`). |

**Conclusion:** What could genuinely be invariant across independently pretrained looped models is **not** a bare representation manifold (which ignores trajectories) nor a bare coordinate-free transition algebra (which ignores semantic truth and extraction grounding), but a **semantically fibered transition algebra** — and Layer 1/Layer 2 geometry can never override a Layer 3 behavioral or calibration failure (`non_compensatory_three_layer_gate_sound`).
