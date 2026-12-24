# BPD–PKNT-GAUGE-03: Learned-Model Metric Qualification — Theory & Breakdown Limits

**Program:** `BPD–PKNT-GAUGE-03`
**Review Branch:** `MoralityLabAI/BPD` → `research/bpd-pknt-gauge-03`
**Starting Anchors (preserved untouched):**
- **BPD GAUGE-02:** `MoralityLabAI/BPD@0c948208545f6224abb8d35f57463b6675ba2a61` (`research/bpd_pknt_gauge_02`)
- **GAUGE-WHIR-01:** `MoralityLabAI/BPD@b3a2e8bacec7ade36e205012206180fdef679534` (`research/gauge_whir_01`)
- **Frozen GAUGE-01 Foundation:** `MoralityLabAI/BPD@a4ceeb5dd5639e7f2fd751b6f4f05304cfa6b88a` & `patrickdugan/stego-bench@2bf021f1b6f73db906fa05934c144d2a2e394296`

---

## 1. Central Scientific Question

`BPD–PKNT-GAUGE-02` proved that when a recurrent state space $\mathbb{R}^d$ carries an independently justified, strictly positive-definite metric $M \succ 0$ transforming by $M' = G^{-\top} M G^{-1}$, the generalized eigenvalues of $(W_{t,k}, M)$ are invariant to $\sim 10^{-13}$ under arbitrary $G \in \mathrm{GL}_d$.

On **genuinely learned recurrent models** (e.g., trained RNNs, GRUs, and mature looped transformers), three new geometric obstacles appear that synthetic full-rank fixtures hide:
1. **Natural rank deficiency & extreme ill-conditioning:** Learned hidden states $h_t \in \mathbb{R}^d$ on low-complexity symbolic tasks spontaneously concentrate onto a low-dimensional **excited subspace** of effective dimension $d_{\text{eff}}(t) \ll d$, with trailing covariance eigenvalues decaying over $10^{-4}\text{--}10^{-12}$. Inverting $\hat{\Sigma}_{h,t}$ blindly amplifies calibration noise catastrophically.
2. **Finite-sample readout-blind calibration uncertainty:** Estimating $\hat{\Sigma}_{h,t}$ or local reachability $\hat{\mathcal{C}}_{t,s}$ exclusively from $N_{\text{cal}}$ independent calibration roots (with zero access to readout weights or labels) introduces statistical estimation error $\Delta_{\Sigma}$ that must propagate into every spectral and decision-margin interval.
3. **Nonlinear curvature, gating, and shifted-horizon distribution shift:** At shifted horizons ($T > T_{\text{train}}$) or under gated GRU dynamics, trajectories can develop large local Hessian curvature $H_M$ or exit the calibration-supported subspace.

**Central question:** Can an intrinsic state metric fitted strictly on a frozen, readout-blind calibration set be **independently justified on genuinely learned recurrent states**, predict independently verified state-tracking correctness (not merely reproduce coordinate invariance), and honestly quantify **where and why it stops being informative**?

---

## 2. Exact Contravariant Geometry for Rank-Deficient Learned States

Let $\Sigma_t \in \mathbb{S}^d_{+}$ be any **contravariant $(2,0)$ calibration state tensor** fitted on a frozen, readout-blind calibration split $\mathcal{D}_{\text{cal}}$ at recurrent visit $t$:
- Empirical calibration covariance $\hat{\Sigma}_{h,t} := \frac{1}{N_{\text{cal}}} \sum_{i=1}^{N_{\text{cal}}} (h_t^{(i)} - \bar{h}_t)(h_t^{(i)} - \bar{h}_t)^\top$, or
- Empirical local input-reachability Gramian $\hat{\mathcal{C}}_{t,s} := \frac{1}{N_{\text{cal}}} \sum_{i=1}^{N_{\text{cal}}} \sum_{j=0}^{s-1} \Phi_{t-j,j}^{(i)} B_{\text{in},t-j}^{(i)} (B_{\text{in},t-j}^{(i)})^\top (\Phi_{t-j,j}^{(i)})^\top$.

Under any admissible coordinate change $h'_t = G h_t$ ($G \in \mathrm{GL}_d$), $\Sigma'_t = G \Sigma_t G^\top$ while the finite-horizon observability operator transforms covariantly as $\mathcal{O}'_{t,k} = \mathcal{O}_{t,k} G^{-1}$ and $W'_{t,k} = G^{-\top} W_{t,k} G^{-1}$.

### Theorem 1 (Contravariant Output-Space Invariance — No Matrix Inversion Needed; Lean: `contravariant_output_gramian_exact_invariant`)
For **every** $\Sigma_t \succeq 0$ (including rank-deficient $\mathrm{rank}(\Sigma_t) = r < d$) and **every** $G \in \mathrm{GL}_d(\mathbb{R})$, the output-space observability covariance
$$S_{t,k}(\Sigma_t) \;:=\; \mathcal{O}_{t,k} \, \Sigma_t \, \mathcal{O}_{t,k}^\top \;\in\; \mathbb{S}^{m_{\text{out}}}_{+}$$
is **entry-for-entry invariant**:
$$S'_{t,k}(\Sigma'_t) = (\mathcal{O}_{t,k} G^{-1})(G \Sigma_t G^\top)(G^{-\top} \mathcal{O}_{t,k}^\top) = \mathcal{O}_{t,k} \Sigma_t \mathcal{O}_{t,k}^\top = S_{t,k}(\Sigma_t).$$
When $\Sigma_t \succ 0$ with $M_t := \Sigma_t^{-1}$, the nonzero eigenvalues of $S_{t,k}(\Sigma_t)$ coincide **identically** with the generalized eigenvalues of GAUGE-02's pencil $(W_{t,k}, M_t)$. When $\mathrm{rank}(\Sigma_t) = r < d$ with factorization $\Sigma_t = E_t \Lambda_t E_t^\top$ ($\Lambda_t \in \mathbb{S}^r_{++}$, $\mathrm{im}(E_t) = \mathrm{im}(\Sigma_t)$), the nonzero eigenvalues of $S_{t,k}(\Sigma_t)$ equal the **exact supported-subspace generalized eigenvalues** of $(E_t^\top W_{t,k} E_t, \Lambda_t^{-1})$, which remain strictly $\mathrm{GL}_d$-invariant under $E'_t = G E_t$ (Lean: `supported_subspace_factor_transport`).

### Theorem 2 (Schur-Complement Dark-Fiber Conditional Covariance; Lean: `schur_conditional_cov_covariant`)
Let $C_t \in \mathbb{R}^{d_y \times d}$ be the instantaneous visible readout Jacobian ($C'_t = C_t G^{-1}$) with non-degenerate visible variance $V_t := C_t \Sigma_t C_t^\top \succ 0$. Define the **conditional (dark-fiber) state covariance**
$$\Sigma_{t \mid C_t} \;:=\; \Sigma_t - \Sigma_t C_t^\top (C_t \Sigma_t C_t^\top)^{-1} C_t \Sigma_t \;\in\; \mathbb{S}^d_{+}.$$
Then:
1. **Exact $\mathrm{GL}_d$-covariance:** $\Sigma'_{t \mid C'_t} = G \Sigma_{t \mid C_t} G^\top$.
2. **Exact dark-fiber support:** $C_t \Sigma_{t \mid C_t} = 0$, hence $\mathrm{im}(\Sigma_{t \mid C_t}) \subseteq \ker(C_t) = K_t$.
3. **Exact generalization of GAUGE-02:** Whenever $\Sigma_t \succ 0$ and $B$ is any basis of $K_t = \ker(C_t)$, $\Sigma_{t \mid C_t} = B (B^\top \Sigma_t^{-1} B)^{-1} B^\top$.
4. **Entry-for-entry invariant dark observability:** The delayed dark-to-visible operator $S_{t,k}^{\text{dark}} := \mathcal{O}_{t,k}^{\text{delayed}} \Sigma_{t \mid C_t} (\mathcal{O}_{t,k}^{\text{delayed}})^\top$ is strictly $\mathrm{GL}_d$-invariant even when $\mathrm{rank}(\Sigma_t) < d$!

*(If $C_t \Sigma_t C_t^\top$ is singular on a learned checkpoint, then the instantaneous readout itself has zero calibrated variance; the observer falls back to unconditioned $\Sigma_t$ restricted to $\ker C_t$ or emits `UNKNOWN_DEGENERATE_VISIBLE_COVARIANCE`.)*

---

## 3. Four Metric Strategies Under Rank Deficiency & Conditioning

We rigorously separate four ways of handling rank-deficient or ill-conditioned learned calibration covariance $\hat{\Sigma}_{h,t}$:

| Strategy | Formula | $\mathrm{GL}_d$-Invariant? | Behavior on Unexcited Directions $\ker(\hat{\Sigma}_{h,t})$ | Role in GAUGE-03 |
|---|---|---|---|---|
| **1. Exact Supported-Subspace Restriction** | Factor $\hat{\Sigma}_{h,t} = E_t \Lambda_t E_t^\top$ on calibrated excited modes; compute $S_{t,k} = \mathcal{O}_{t,k} \hat{\Sigma}_{h,t} \mathcal{O}_{t,k}^\top$ and check uncalibrated leakage | **YES** (exact on $\mathrm{im}(\hat{\Sigma}_{h,t})$) | Certifies ONLY $\mathrm{im}(\hat{\Sigma}_{h,t})$; flags `UNKNOWN_UNSUPPORTED_SUBSPACE` if test perturbation exits supported span or leakage $> 0$ | Primary supported-subspace observer |
| **2. Calibrated `UNKNOWN` (Strict Full-Space)** | Require full-space SPD $\hat{\Sigma}_{h,t} \succ 0$, well-conditioned $\kappa$, finite-sample CI + nonlinear enclosure strictly clearing threshold/margin | **YES** | Refuses to certify whenever $\kappa$ exceeds threshold, perturbation leaves calibrated tube, or CI straddles `0`/threshold | Conservative fail-closed baseline |
| **3. Covariant Regularization Control** | $\Sigma_{t,\alpha}^{\text{cov}} := (1 - \alpha)\hat{\Sigma}_{h,t} + \alpha \hat{\mathcal{C}}_{t,s}$ ($\alpha \in (0, 1)$, blending calibration covariance with local input-reachability Gramian $\hat{\mathcal{C}}_{t,s}$) | **YES** (Lean: `covariant_regularization_preserves_invariance`) | Stabilizes conditioning along input-reachable directions while explicitly preserving $\mathrm{GL}_d$ tensor law (with declared bias $\le \alpha \|\mathcal{O}(\hat{\mathcal{C}} - \hat{\Sigma})\mathcal{O}^\top\|$) | Legitimate covariant shrinkage control |
| **4. Ad Hoc Euclidean Ridge (REJECTED)** | $\hat{\Sigma}_{h,t} + \epsilon I_d$ or $M_t + \epsilon I_d$ | **NO** (breaks under $G \notin O(d)$) | Injects coordinate-frame artifact; eigenvalues drift arbitrarily under shear/scaling | **Explicitly rejected negative control** (`REJECT_AD_HOC_EUCLIDEAN_RIDGE`) |

### New Preserved Failed Conjecture FC-5 (Moore–Penrose Pseudoinverse Trap)
- **Conjecture FC-5 (FALSE):** On rank-deficient learned covariance $\Sigma \succeq 0$, setting $M := \Sigma^+$ (the Moore–Penrose pseudoinverse) yields a $\mathrm{GL}_d$-covariant metric ($(\Sigma')^+ = G^{-\top} \Sigma^+ G^{-1}$).
- **Why it fails:** Moore–Penrose defines its kernel via the **coordinate-dependent Euclidean orthogonal complement** $(\mathrm{im}\,\Sigma)^{\perp_{\text{Eucl}}}$, which is not preserved by non-orthogonal $G \in \mathrm{GL}_d$. Proved formally in Lean (`cx_fc5_moore_penrose_not_gl_covariant`) with an explicit rank-1 shear counterexample.
- **Correct resolution:** Never use $\Sigma^+$; use the contravariant output-space form $\mathcal{O}\Sigma\mathcal{O}^\top$, the Schur conditional covariance $\Sigma_{|C}$, or the intrinsic supported-subspace quadratic form $c^\top \Lambda_E^{-1} c$ on $v = E c \in \mathrm{im}(\Sigma)$.

### New Preserved Failed Conjecture FC-6 (Supported-Subspace Zero Implies Global Unobservability)
- **Conjecture FC-6 (FALSE):** If $\mathcal{O}_{t,k} \hat{\Sigma}_{h,t} \mathcal{O}_{t,k}^\top = 0$, then no hidden-state perturbation at visit $t$ can affect future readouts.
- **Why it fails:** Any direction $v \notin \mathrm{im}(\hat{\Sigma}_{h,t})$ has zero weight under $\hat{\Sigma}_{h,t}$, yet can have arbitrarily large $\|\mathcal{O}_{t,k} v\|_2$. Proved formally in Lean (`unsupported_direction_allows_arbitrary_hidden_gain`). Therefore, supported-subspace certification MUST ALWAYS verify that the queried state displacement lies within $\mathrm{im}(\hat{\Sigma}_{h,t})$ (measuring covariant residual/leakage) and emit `UNKNOWN_UNSUPPORTED_SUBSPACE` otherwise!

### New Preserved Failed Conjecture FC-7 (Euclidean Eigenvalue Support Truncation Trap)
- **Conjecture FC-7 (FALSE):** Defining the supported subspace by dropping eigenvalues of $\hat{\Sigma}_{h,t}$ below a Euclidean relative cutoff $\sigma_i(\hat{\Sigma}_{h,t}) \le \tau \sigma_1(\hat{\Sigma}_{h,t})$ produces a $\mathrm{GL}_d$-invariant supported subspace.
- **Why it fails:** Under non-orthogonal shear $G \notin O(d)$, the ordinary Euclidean eigenvalue ratio $\sigma_i / \sigma_1$ shifts by up to $\kappa(G)^2$, causing a weakly excited mode (such as PKNT III Seed 1's second mode under shear $G = \begin{pmatrix}1 & 2 \\ 0 & 1\end{pmatrix}$) to cross $\tau$ in one frame and survive in another (`100%` discontinuity!).
- **Covariant Resolution (Generalized Reachability-Whitened Support Truncation):** Given a contravariant input-reachability reference $\mathcal{C}_t \succ 0$, whiten $\widetilde{\Sigma}_t = \mathcal{C}_t^{-1/2} \hat{\Sigma}_{h,t} \mathcal{C}_t^{-1/2} = Q \Gamma Q^\top$. By polar decomposition $(\mathcal{C}'_t)^{-1/2} G \mathcal{C}_t^{1/2} \in O(d)$, every generalized eigenvalue $\gamma_i$ is **strictly $\mathrm{GL}_d$-invariant**, so truncating at $\gamma_i > \tau \gamma_1$ and forming $\Sigma_{\text{supp}}^{\text{cov}} = E_{\text{cov}} \Gamma_r E_{\text{cov}}^\top$ ($E_{\text{cov}} = \mathcal{C}_t^{1/2} Q_r$) preserves exact contravariant transport $G \Sigma_{\text{supp}}^{\text{cov}} G^\top$ and exact $\mathrm{GL}_d$-invariant leakage ratio!

---

## 4. Propagating Finite-Sample Calibration Uncertainty + Nonlinear Enclosures

Because $\hat{S}_{t,k} = \frac{1}{N_{\text{cal}}} \sum_{i=1}^{N_{\text{cal}}} y_i y_i^\top$ with $y_i = \mathcal{O}_{t,k}(h_t^{(i)} - \bar{h}_t)$ lives **entirely in invariant output space** (where $y'_i = y_i$ under every $G \in \mathrm{GL}_d$), BOTH statistical uncertainty and local nonlinear remainder are strictly coordinate-free:

1. **Finite-Sample Calibration Uncertainty (Independent Calibration Roots $N_{\text{cal}}$):**
   - **Analytical Matrix-Hoeffding / Weyl bound** (deterministic, distribution-free given calibration envelope $B_y = \max_i \|y_i\|_2$): at confidence $1 - \alpha$,
     $$\delta_{\text{cal}}^{\text{Weyl}}(\alpha) \;=\; B_y^2 \sqrt{\frac{2 \ln(2 m_{\text{out}} / \alpha)}{N_{\text{cal}}}},$$
     yielding the conservative spectral interval $[\max(0, \hat{\lambda} - \delta_{\text{cal}}),\, \hat{\lambda} + \delta_{\text{cal}}]$.
   - **Root-level nonparametric bootstrap CI** ($B = 400$ resamples of whole independent calibration roots): yields empirical 95% interval $[\hat{\lambda}_{\text{boot,lo}}, \hat{\lambda}_{\text{boot,hi}}]$ (exact invariant under $G \in \mathrm{GL}_d$).
   - We use the **envelope of both** (conservative interval) for `calibrated_unknown_strict` and report both separately!
2. **Nonlinear + Quantization Multi-Visit Enclosure:**
   For any perturbation of intrinsic calibration radius $\rho$ in the excited subspace, let $R_k(\rho)$ be the multi-visit Taylor + quantization remainder from GAUGE-02 Proposition 2 (evaluated with local intrinsic Lipschitz/curvature estimates $(L_{\Sigma}, H_{\Sigma})$ over the calibration-anchored ellipsoid $\mathcal{E}_{\Sigma}(h_t, \rho)$ and audited against exact nonlinear finite-displacement replay!).
3. **Combined Certified Spectral & Decision-Margin Intervals (Lean: `calibration_plus_nonlinear_ci_sound`, `calibration_plus_nonlinear_ci_insufficient_allows_zero`):**
   - Generalized spectral gain CI:
     $$\left[\max\!\left(0,\; \sqrt{\hat{\lambda}_{\text{lo}}} - \frac{R_k(\rho)}{\rho}\right),\;\; \sqrt{\hat{\lambda}_{\text{hi}}} + \frac{R_k(\rho)}{\rho}\right].$$
   - Decision-margin bound at visit $T$ for observed readout margin $\gamma(h_T) = |q(h_T)|$:
     $$\gamma_{\text{lo}}^{\text{intr}} \;=\; \gamma(h_T) - \Delta_{\text{nl}}(\rho) - \Delta_{\text{cal,margin}}(\alpha).$$
     If $\gamma_{\text{lo}}^{\text{intr}} \le 0$ OR the state exits the calibration-supported subspace (Mahalanobis / residual out-of-distribution flag on shifted horizons), the observer emits **`UNKNOWN`** rather than issuing an overconfident certification!

---

## 5. Effective Excited Dimension & Breakdown Diagnostics by Recurrent Visit

At each visit $t = 1, \dots, T$, we report from the frozen readout-blind calibration set $\mathcal{D}_{\text{cal}}$:
- **Exact rank** $\mathrm{rank}(\hat{\Sigma}_{h,t})$ (above numerical floor $10^{-12} \lambda_{\max}$),
- **Full eigenspectrum** $(\sigma_1 \ge \dots \ge \sigma_d)$ and **condition number** $\kappa(\hat{\Sigma}_{h,t}) = \sigma_1 / \sigma_d$ (and supported condition number $\kappa_{\text{supp}} = \sigma_1 / \sigma_r$),
- **Effective excited dimension (participation ratio):**
  $$d_{\text{eff}}(t) := \frac{\big(\mathrm{tr}(\hat{\Sigma}_{h,t})\big)^2}{\mathrm{tr}(\hat{\Sigma}_{h,t}^2)} = \frac{\big(\sum_i \sigma_i\big)^2}{\sum_i \sigma_i^2} \in [1, d]$$
  *(Note: $d_{\text{eff}}(t)$ is $O(d)$-invariant and tracks coordinate-basis energy concentration; its **$\mathrm{GL}_d$-invariant counterpart** is the **output-space effective observable dimension** $d_{\text{eff}}^{\text{obs}}(t) := \frac{(\mathrm{tr}\,S_{t,k})^2}{\mathrm{tr}(S_{t,k}^2)}$ and the **generalized participation ratio** relative to input reachability $\hat{\mathcal{C}}_{t,s}$, $d_{\text{eff}}^{\text{intr}}(t) := \frac{(\mathrm{tr}(\hat{\mathcal{C}}_{t,s}^{-1}\hat{\Sigma}_{h,t}))^2}{\mathrm{tr}((\hat{\mathcal{C}}_{t,s}^{-1}\hat{\Sigma}_{h,t})^2)}$! We report ALL three so the distinction between orthogonal-only vs. full $\mathrm{GL}_d$-invariant excited dimension is crystal clear!)*
- **Explicit breakdown boundary:** We explicitly quantify when and why intrinsic certification degrades on learned models:
  1. **Shifted-horizon state drift / subspace escape** ($T = 8, 10 > T_{\text{train}}$),
  2. **Gated GRU curvature / nonlinear enclosure dominance** ($R_k(\rho)/\rho$ exceeding $\sqrt{\hat{\lambda}_{\text{lo}}}$),
  3. **Finite-sample calibration floor** ($\delta_{\text{cal}}$ swallowing small dark eigenvalues), and
  4. **Scalar-only mature-model receipts** (Cohort C: `nanbeige-4.2-3b-npu` lacking calibration covariance tensors, forcing `UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR`).
