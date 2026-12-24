# BPD–PKNT-GAUGE-02: Intrinsic Geometry of Recurrent Observability

**Program:** `BPD–PKNT-GAUGE-02`
**Review Branch:** `MoralityLabAI/BPD` → `research/bpd-pknt-gauge-02` (branched from `f0b81303995b429b9d60b3f73bf88cec59145df2`)
**Preserved Frozen Foundation Branches (untouched):**
- **BPD GAUGE-01:** `MoralityLabAI/BPD@a4ceeb5dd5639e7f2fd751b6f4f05304cfa6b88a` (`research/bpd-pknt-gauge-01`)
- **PKNT III Gauge Audit:** `patrickdugan/stego-bench@2bf021f1b6f73db906fa05934c144d2a2e394296` (`research/pknt-gauge-01`)
- **LSA-02 Calculus:** `MoralityLabAI/LoopedTransformers@21296c4892fdb8daac9f43cb9f9eee53427f1217` (`docs/lsa_typed_architecture_calculus_v0.md`)

---

## 1. Central Question and Scope

`BPD–PKNT-GAUGE-01` established that under legitimate coordinate changes $h' = G h$ ($G \in \mathrm{GL}_d$), exact score traces, observable quotients, affine crossing certificates, and the rank of BPD's linearized observability Gramian $G_{t,k}$ are invariant, **whereas ordinary Euclidean Gramian eigenvalues, raw Euclidean norms, un-transported BPD shifts, and unnormalized PKNT secant ratios are not invariant**. Under a unimodular shear $G = \begin{pmatrix}1 & 2 \\ 0 & 1\end{pmatrix}$, PKNT III's dark-to-visible Gramian eigenvalues dropped by a factor of `0.2002–0.2227` even though the underlying function, quotient, and all five consequential opposite-cue state distinctions were completely unchanged.

**Central question:** Can we replace coordinate-dependent BPD geometry (ordinary Euclidean eigenvalues, raw coordinate norms, unnormalized secant ratios) with **task-conditioned, intrinsic quantities** that remain invariant across equivalent recurrent representations?

**Answer (conditional):** Yes — **if and only if** the observability Gramian $W_{t,k}$ is paired with an **independently justified, strictly positive-definite state metric** $M \succ 0$ that transforms consistently by contragredient congruence $M' = G^{-\top} M G^{-1}$, and — for nonlinear recurrences — local linearization is accompanied by explicit second-order + quantization error enclosures on a covariantly transported $M$-ellipsoid. When $M$ is rank-deficient, inconsistent, circularly defined, or insufficient to separate the nonlinear remainder from threshold/margin, an honest audit must either **reject** or return **`UNKNOWN`**.

**Strict scope boundaries:**
- No private weights, no model interventions, no GPU or QPU spend.
- No end-to-end WHIR/Rust proving claims here (`GAUGE_WHIR_01_INTERFACE.md` is a formal interface specification for `GAUGE-WHIR-01`).
- Do **not** reopen GAUGE-01's blocked wall-clock latency claim; evaluation here targets correctness, intrinsic invariance, uncertainty calibration (`UNKNOWN` abstention), and coverage.

---

## 2. Exact Transformation Laws Under Admissible Coordinate Changes

Consider a finite-horizon recurrent system on state space $\mathcal{X} = \mathbb{R}^d$ with step map $F_t : \mathbb{R}^d \times \mathcal{U} \to \mathbb{R}^d$ and observation (readout) map $q_t : \mathbb{R}^d \to \mathbb{R}^{d_y}$. Fix a nominal input $u$ and trajectory $(h_0, \dots, h_T)$ with local Jacobians
$$J_t := D_h F_t(h_t; u) \in \mathbb{R}^{d \times d}, \qquad C_t := D_h q_t(h_t) \in \mathbb{R}^{d_y \times d}.$$
For $j \ge 0$, let $\Phi_{t,j} := J_{t+j-1} \cdots J_t$ ($\Phi_{t,0} = I_d$) be the $j$-step state-transition Jacobian, and $A_{t,j} := C_{t+j} \Phi_{t,j} = D_h(q_{t+j} \circ F^{j})(h_t) \in \mathbb{R}^{d_y \times d}$. Stack the finite-horizon observability operator
$$\mathcal{O}_{t,k} := \begin{bmatrix} A_{t,s} \\ \vdots \\ A_{t,k} \end{bmatrix} \in \mathbb{R}^{(k-s+1)d_y \times d},$$
with $s = 0$ for full observability and $s = 1$ for **delayed** observability (used on the instantaneous dark fiber $K_h := \ker C_t \subseteq \mathbb{R}^d$). The associated symmetric positive-semidefinite **observability Gramian** is
$$W_{t,k} := \mathcal{O}_{t,k}^\top \mathcal{O}_{t,k} = \sum_{j=s}^{k} A_{t,j}^\top A_{t,j} \in \mathbb{S}^d_{+}.$$

### Proposition 1 (Tensorial Transformation Laws)
Let $G \in \mathrm{GL}_d(\mathbb{R})$ be an admissible tied (time-invariant) change of state coordinates $h'_t = G h_t$ preserving external inputs ($E'_{\text{in}} = G E_{\text{in}}$) and readouts ($q'_t(G h) = q_t(h)$). Then every local geometric object transforms according to its exact tensor variance:

| Object | Tensor Type | Transformation Law | Matrix Equivalence Class |
|---|---|---|---|
| State & tangent shift $h_t, \delta h_t$ | Contravariant $(1,0)$ | $h'_t = G h_t,\quad \delta h'_t = G\,\delta h_t$ | Vector pushforward |
| Step Jacobian $J_t$, transition $\Phi_{t,j}$ | Mixed $(1,1)$ | $J'_t = G J_t G^{-1},\quad \Phi'_{t,j} = G \Phi_{t,j} G^{-1}$ | **Similarity** (eigenvalues invariant) |
| Readout Jacobian $C_t$, sensitivity $A_{t,j}$ | Covariant $(0,1)$ | $C'_t = C_t G^{-1},\quad A'_{t,j} = A_{t,j} G^{-1}$ | Dual pullback |
| Finite-horizon operator $\mathcal{O}_{t,k}$ | Covariant operator | $\mathcal{O}'_{t,k} = \mathcal{O}_{t,k} G^{-1}$ | Right-multiplication by $G^{-1}$ |
| Full observability Gramian $W_{t,k}$ | Covariant $(0,2)$ | $W'_{t,k} = G^{-\top} W_{t,k} G^{-1}$ | **Congruence** (NOT similarity unless $G \in O(d)$!) |
| Instantaneous dark fiber $K_h = \ker C_t$ | Subspace | $K'_{h'} = G(K_h)$ | Linear isomorphism |
| Euclidean-orthonormal dark basis $P_K$ | Frame | $P'_{K'} = G P_K R$, where $R^\top(P_K^\top G^\top G P_K)R = I_r$ | Non-orthogonal re-orthonormalization |
| Raw Euclidean dark Gramian $G_{t,k} = P_K^\top W_{t,k} P_K$ | Frame-dependent $(0,2)$ | $G'_{t,k} = R^\top G_{t,k} R$ | **Congruence** (NOT similarity!) |
| Positive-definite state metric $M \in \mathbb{S}^d_{++}$ | Covariant $(0,2)$ | $M' = G^{-\top} M G^{-1}$ | **Congruence** matching $W_{t,k}$ |
| Intrinsic observability operator $T = M^{-1} W_{t,k}$ | Mixed $(1,1)$ | $T' = (M')^{-1} W'_{t,k} = G T G^{-1}$ | **Exact Similarity** (spectrum invariant!) |

### Corollary 1 (Rank Invariance vs. Failure of Ordinary Eigenvalues and Singular Values)
1. **Unconditional Rank Invariance:** Because $G^{-1}$ and $R$ are nonsingular, $\ker(\mathcal{O}'_{t,k}) = G(\ker \mathcal{O}_{t,k})$ and by Sylvester's law of inertia,
   $$\mathrm{rank}(W'_{t,k}) = \mathrm{rank}(W_{t,k}), \qquad \mathrm{rank}(G'_{t,k}) = \mathrm{rank}(G_{t,k})$$
   for **every** $G \in \mathrm{GL}_d(\mathbb{R})$.
2. **Coordinate-Dependence of Ordinary Eigenvalues and Singular Values:** Ordinary eigenvalues $\lambda_i(W_{t,k}) = \sigma_i(\mathcal{O}_{t,k})^2$ solve $W_{t,k} v = \lambda I_d v$, implicitly hardcoding the coordinate-dependent Euclidean metric $I_d$. Under non-orthogonal $G \notin O(d)$, $G^{-\top} W_{t,k} G^{-1}$ is merely congruent to $W_{t,k}$, and by Ostrowski's theorem its eigenvalues are distorted across the interval
   $$\sigma_{\min}(G^{-1})^2\,\lambda_i(W_{t,k}) \;\le\; \lambda_i(W'_{t,k}) \;\le\; \sigma_{\max}(G^{-1})^2\,\lambda_i(W_{t,k}).$$
   For a 1D dark fiber spanned by $u_{\text{dark}}$ under unimodular shear $G = \begin{pmatrix}1 & 2 \\ 0 & 1\end{pmatrix}$, $R = \|G u_{\text{dark}}\|_2^{-1}$, so the raw Euclidean dark eigenvalue scales by $\|G u_{\text{dark}}\|_2^{-2} \approx 1/5$ — reproducing GAUGE-01's empirical `0.2002–0.2227` drop exactly.

*(Note on visit-dependent gauges: If visit $t$ applies $G_t$ with $G_{t+1} \neq G_t$, then $A'_{t,j} = C_{t+j} G_{t+j}^{-1} G_{t+j} \Phi_{t,j} G_t^{-1} = A_{t,j} G_t^{-1}$, so $W'_{t,k} = G_t^{-\top} W_{t,k} G_t^{-1}$ depends on $G_t$ at the cut visit $t$, AND tied-parameter identity across visits is broken unless $G_t = G$ is constant across tied visits.)*

---

## 3. Generalized Eigenvalues Under an Independently Justified State Metric

### 3.1 Conditional Invariance Theorem

Let $M \in \mathbb{S}^d_{++}$ be a symmetric positive-definite state metric defining the intrinsic norm $\|v\|_M := \sqrt{v^\top M v}$. The **generalized eigenvalues** $\lambda_1 \ge \dots \ge \lambda_d \ge 0$ of the regular symmetric-definite pencil $(W_{t,k}, M)$ satisfy
$$W_{t,k} v_i = \lambda_i M v_i, \qquad v_i^\top M v_j = \delta_{ij},$$
and are the squared singular values of the whitened observability operator $\widetilde{\mathcal{O}}_{t,k} := \mathcal{O}_{t,k} M^{-1/2}$, with Courant–Fischer variational characterization
$$\lambda_i(W_{t,k}, M) = \max_{\dim U = i} \min_{v \in U \setminus \{0\}} \frac{v^\top W_{t,k} v}{v^\top M v} = \max_{\dim U = i} \min_{v \in U \setminus \{0\}} \frac{\|\mathcal{O}_{t,k} v\|_2^2}{\|v\|_M^2}.$$
Restricted to the instantaneous dark fiber $K_h = \ker C_t$ of dimension $r = \dim K_h$, let $B \in \mathbb{R}^{d \times r}$ be **any** full-column-rank basis of $K_h$ (not required to be Euclidean-orthonormal!). The **intrinsic dark-to-visible observability spectrum** is the generalized spectrum of the restricted pencil
$$\lambda_i^{\text{dark}}(h; M) := \lambda_i\!\big(B^\top W_{t,k}^{\text{delayed}} B,\; B^\top M B\big), \qquad i = 1, \dots, r.$$

**Theorem 1 (Conditional Invariance Under Consistent Metric Transport — Lean: `generalized_eigenvalue_invariant`, `dark_fiber_restricted_generalized_eigenvalue_invariant`).**
Suppose:
1. $G \in \mathrm{GL}_d(\mathbb{R})$ is an admissible coordinate change with $W'_{t,k} = G^{-\top} W_{t,k} G^{-1}$ and $K'_{h'} = G(K_h)$,
2. $M \in \mathbb{S}^d_{++}$ is strictly positive definite, and
3. $M'$ is obtained by **consistent metric transport**: $M' = G^{-\top} M G^{-1}$.

Then:
- **(a) Operator similarity:** $(M')^{-1} W'_{t,k} = G (M^{-1} W_{t,k}) G^{-1}$.
- **(b) Exact eigenpair bijection:** $(v, \lambda)$ satisfies $W_{t,k} v = \lambda M v$ if and only if $(G v, \lambda)$ satisfies $W'_{t,k} (G v) = \lambda M' (G v)$, with identical $M$-norm $\|G v\|_{M'} = \|v\|_M$.
- **(c) Full & dark-fiber spectral invariance:** Every full generalized eigenvalue $\lambda_i(W_{t,k}, M)$, every generalized singular value $\sigma_i(\mathcal{O}_{t,k} M^{-1/2})$, and every restricted dark-fiber generalized eigenvalue $\lambda_i^{\text{dark}}(h; M)$ is **strictly invariant** under $G$ and independent of the choice of basis $B$ for $K_h$.
- **(d) Intrinsic state separation invariance:** For any two states $h_A, h_B$, $\|G h_A - G h_B\|_{M'} = \|h_A - h_B\|_M$.

*Proof sketch.* $(M')^{-1} W' = (G M^{-1} G^\top)(G^{-\top} W G^{-1}) = G (M^{-1} W) G^{-1}$. For any basis $B'$ of $K'_{h'} = G(K_h)$, there exists $Q \in \mathrm{GL}_r$ with $B' = G B Q$; then $(B')^\top W' B' = Q^\top (B^\top W B) Q$ and $(B')^\top M' B' = Q^\top (B^\top M B) Q$, so $((B')^\top M' B')^{-1}((B')^\top W' B') = Q^{-1} (B^\top M B)^{-1}(B^\top W B) Q$, preserving all $r$ generalized eigenvalues identically. $\square$

### 3.2 Non-Circularity Rule: Three Independently Justified State Metrics

**Hard prohibition against circular metrics:** A metric $M$ **must NOT** be constructed from the readout $q$, the target observability Gramian $W_{t,k}$, or the desired audit verdict. Setting $M = W_{t,k}$ (or $W_{t,k} + \epsilon I$) is mathematically circular: it forces $\lambda_i(W, W) \equiv 1$ on $\mathrm{im}(W)$, erasing quantitative observability magnitude. Our verifier explicitly rejects circular metric provenance (`REJECT_CIRCULAR_METRIC`).

Instead, we admit three **externally or dynamically grounded** non-circular state metrics whose transport law $M' = G^{-\top} M G^{-1}$ follows automatically from the circuit specification:

1. **Input-Anchored Pushforward Metric ($M_{\text{in}}$):**
   External task inputs $u \in \mathcal{U}$ carry an objectively fixed canonical scale (e.g., binary task coordinates $\{\pm 1\}^{d_{\text{in}}}$ with covariance $\Sigma_u \succ 0$). When the initial encoder $E_{\text{in}} \in \mathbb{R}^{d \times d_{\text{in}}}$ has full row rank ($\mathrm{rank}(E_{\text{in}}) = d$, as in PKNT III where $E_{\text{in}} = I_2 \mapsto G E_{\text{in}}$), define
   $$M_{\text{in}} := (E_{\text{in}} \Sigma_u E_{\text{in}}^\top)^{-1} \in \mathbb{S}^d_{++}.$$
   Since $E'_{\text{in}} = G E_{\text{in}}$, consistent transport $M'_{\text{in}} = (G E_{\text{in}} \Sigma_u E_{\text{in}}^\top G^\top)^{-1} = G^{-\top} M_{\text{in}} G^{-1}$ holds **automatically**, with zero reference to $q$ or $W_{t,k}$.
2. **Task-Distribution State Covariance Precision Metric ($M_{\text{cov}}$):**
   For a frozen calibration input distribution $\mathcal{D}_{\text{cal}}$ independent of the evaluation readout/continuation cue, define the state covariance $\Sigma_h := \mathrm{Cov}_{u \sim \mathcal{D}_{\text{cal}}}(h_t(u))$. Whenever $\Sigma_h \succ 0$, $M_{\text{cov}} := \Sigma_h^{-1}$ transforms automatically as $M'_{\text{cov}} = G^{-\top} M_{\text{cov}} G^{-1}$, measuring observability gain in **intrinsic standard-deviation (Mahalanobis) units** of natural task variation.
3. **Controllability / Balanced-Realization Precision Metric ($M_{\text{ctrl}}$):**
   For forced recurrences $h_{t+1} = F(h_t; u_t)$ with input Jacobian $B_{\text{inp}} = D_u F$, the $s$-step local controllability Gramian $\mathcal{C}_s := \sum_{j=0}^{s-1} \Phi_j B_{\text{inp}} B_{\text{inp}}^\top \Phi_j^\top$ transforms contravariantly ($\mathcal{C}'_s = G \mathcal{C}_s G^\top$). When $\mathcal{C}_s \succ 0$, $M_{\text{ctrl}} := \mathcal{C}_s^{-1}$ yields the squared **Hankel singular values** $\lambda_i(\mathcal{C}_s W_{t,k})$ — classical coordinate-free invariants of input-to-output state sensitivity.

### 3.3 Explicit Handling of Rank Deficiency and Non-Identifiability

When a candidate state metric $M \succeq 0$ is **rank-deficient** ($\ker M \neq \{0\}$, e.g. unreachable state directions where $\mathrm{rank}(E_{\text{in}}) < d$ or $\mathrm{rank}(\Sigma_h) < d$), the generalized eigenvalue problem exhibits a strict dichotomy:

- **Case A — Unbounded Observability on Zero-Metric Subspace ($\ker M \not\subseteq \ker W_{t,k}$):**
  There exists $v \neq 0$ with $v^\top M v = 0$ yet $v^\top W_{t,k} v > 0$. The Rayleigh quotient diverges ($+\infty$), corresponding to an **infinite generalized eigenvalue**. No finite intrinsic observability scale exists along $v$; the verifier **must reject** (`REJECT_DEGENERATE_METRIC_UNBOUNDED`). (Lean: `cx_degenerate_metric_unbounded`.)
- **Case B — Singular Matrix Pencil / Non-Identifiable Subspace ($\ker M \subseteq \ker W_{t,k}$ with $\ker M \neq \{0\}$):**
  For any $v \in (\ker M \cap \ker W_{t,k}) \setminus \{0\}$, $(W_{t,k} - \lambda M) v = 0$ for **every** $\lambda \in \mathbb{R}$, so $\det(W_{t,k} - \lambda M) \equiv 0$ identically! The intrinsic magnitude on $\ker M \cap \ker W_{t,k}$ is fundamentally **non-identifiable**.
  - **Fail-closed rule:** Without an explicit quotient restriction certificate onto the reachable/identifiable subspace $V_{\text{id}} := (\ker M)^\perp$ (with declared identifiable dimension $\dim V_{\text{id}}$ and explicit report of the unidentifiable complement $\dim \ker M$), the verifier **must return `UNKNOWN_NON_IDENTIFIABLE_SUBSPACE`** (Lean: `cx_degenerate_metric_singular_pencil`).
  - **Prohibited workaround (Failed Conjecture FC-1):** Adding an un-transported Euclidean ridge $M_{\text{reg}} = M + \epsilon I_d$ destroys $\mathrm{GL}_d$ invariance because $G^{-\top} M G^{-1} + \epsilon I_d \neq G^{-\top}(M + \epsilon I_d) G^{-1}$ whenever $G \notin O(d)$!

---

## 4. Extension to Bounded Local Nonlinear Recurrence

Linear Gramians capture only first-order tangent behavior at a single point $h_0$. To make intrinsic observability defensible for **nonlinear** recurrent circuits (such as `odd_cubic` and `tanh` attention+MLP cells like PKNT III), we state explicit local regularity, domain, observation, and quantization hypotheses, propagate exact error enclosures across visits, and emit `UNKNOWN` whenever the enclosure fails to resolve the claim.

### 4.1 Explicit Hypotheses
1. **Coordinate-Free Domain ($M$-Ellipsoid):** Fix nominal state $h_0$, positive-definite metric $M \succ 0$, and intrinsic radius $\rho > 0$. Define the closed $M$-ellipsoid
   $$\mathcal{E}_M(h_0, \rho) := \{ h \in \mathbb{R}^d : \|h - h_0\|_M \le \rho \}.$$
   Unlike a coordinate $\ell_\infty$ box, $\mathcal{E}_M$ is **strictly gauge-covariant**: $G(\mathcal{E}_M(h_0, \rho)) = \mathcal{E}_{M'}(G h_0, \rho)$!
2. **Intrinsic Regularity Bounds on $\mathcal{E}_M(h_0, \rho)$:**
   - Local $M$-Lipschitz step bound: $\sup_{h \in \mathcal{E}_M} \|DF(h)\|_{M \to M} \le L_M$.
   - Local $M$-Hessian (Jacobian-Lipschitz) bound: $\forall h \in \mathcal{E}_M$, $\|DF(h) - DF(h_0)\|_{M \to M} \le H_M \|h - h_0\|_M$.
   - Readout Jacobian bound $\sup_{h \in \mathcal{E}_M} \|Dq(h)\|_{M \to 2} \le L_q$ and curvature bound $H_q$ (for affine readout $q(h) = r^\top h + r_b$, $H_q = 0$ identically and $L_q = \|M^{-1/2} r\|_2$ is strictly gauge-invariant!).
   - Per-visit numerical / quantization error bound $\varepsilon_{\text{quant}} \ge 0$ in the $M$-norm (plus readout quantization $\varepsilon_{q,\text{quant}} \ge 0$).
3. **Domain Containment (Reachable Tube):** For horizon $k$, the nominal trajectory and perturbed trajectory remain inside the certified domain radius $R_{\text{tube}}$ where $L_M, H_M$ hold. If the propagated state radius exits the certified domain, the verifier returns **`UNKNOWN_DOMAIN_EXITED`**.

### 4.2 Propagated Nonlinear + Quantization Enclosure Theorem

**Proposition 2 (Multi-Visit Intrinsic Nonlinear Remainder — Lean: `nonlinear_enclosure_certifies_lower_bound`, `recurrent_nonlinear_error_induction`).**
Let $\delta h_0$ satisfy $\|\delta h_0\|_M \le \rho$. Let $\tilde{h}_j$ be the quantized nonlinear trajectory from $h_0 + \delta h_0$, $h_j$ the exact nominal trajectory, and $\delta h_j^{\text{lin}} = \Phi_{0,j} \delta h_0$ the linearized tangent evolution. Then the $j$-visit state discrepancy $r_j := \|\tilde{h}_j - (h_j + \delta h_j^{\text{lin}})\|_M$ satisfies $r_0 = 0$ and
$$r_{j+1} \;\le\; L_M r_j + \frac{1}{2} H_M \, s_j^2 + \varepsilon_{\text{quant}}, \qquad s_{j+1} \le L_M s_j + \varepsilon_{\text{quant}},\quad s_0 = \rho.$$
Consequently, the stacked nonlinear $k$-step observable difference $\Delta_k q(h_0; \delta h_0)$ satisfies
$$\big\|\Delta_k q(h_0; \delta h_0) - \mathcal{O}_{0,k}(h_0) \delta h_0\big\|_2 \;\le\; R_k(\rho) := \sqrt{\sum_{j=1}^{k} \Big(L_q r_j + \frac{1}{2} H_q s_j^2 + \varepsilon_{q,\text{quant}}\Big)^2}.$$
Hence, for any unit-$M$-norm dark perturbation $v \in K_{h_0}$ ($\|v\|_M = 1$) at radius $\rho$ with linearized intrinsic gain $g_{\text{lin}} = \|\mathcal{O}_{0,k} v\|_2 = \sqrt{v^\top W_{0,k} v}$, the true quantized nonlinear observable gain $\frac{\|\Delta_k q(h_0; \rho v)\|_2}{\rho}$ lies strictly inside the **certified enclosure**:
$$\left[\max\!\left(0,\; g_{\text{lin}} - \frac{R_k(\rho)}{\rho}\right),\;\; g_{\text{lin}} + \frac{R_k(\rho)}{\rho}\right].$$

### 4.3 Fail-Closed `UNKNOWN` Decision Rules
- **Observability threshold $\tau_{\text{obs}} > 0$:** Certify positive intrinsic observability ONLY when $g_{\text{lin}} - R_k(\rho)/\rho - \delta_{\text{eig}} > \tau_{\text{obs}}$. If the enclosure straddles $\tau_{\text{obs}}$ (i.e., $g_{\text{lin}} + R_k(\rho)/\rho + \delta_{\text{eig}} > \tau_{\text{obs}}$ while $g_{\text{lin}} - R_k(\rho)/\rho - \delta_{\text{eig}} \le \tau_{\text{obs}}$), emit **`UNKNOWN_ENCLOSURE_AMBIGUOUS`**.
- **Decision-margin $\gamma > 0$:** For equivalence/stability certification at margin $\gamma$, require certified propagated readout error $\Delta_T^{\text{readout}} < \gamma$; otherwise emit **`UNKNOWN_MARGIN_UNRESOLVED`**.

---

## 5. Preserved Failed Conjectures

We preserve four natural conjectures that **fail** under formal analysis (all reproduced in Lean and/or Python fixtures):

| ID | Failed Conjecture | Why It Fails | Witness |
|---|---|---|---|
| **FC-1** | Adding a small Euclidean ridge $M_{\text{reg}} = M + \epsilon I_d$ cures rank deficiency while keeping generalized eigenvalues $\mathrm{GL}_d$-invariant. | $G^{-\top} M G^{-1} + \epsilon I_d \neq G^{-\top}(M + \epsilon I_d) G^{-1}$ for $G \notin O(d)$; eigenvalues drift under shear! | Lean `cx_fc1_naive_ridge_breaks_invariance`; fixture `neg_fc1_naive_euclidean_ridge`; PKNT III ridge audit. |
| **FC-2** | Positive linearized generalized eigenvalue $\lambda_{\text{dark}}(h_0; M) > 0$ certifies finite-radius nonlinear observability at arbitrary $\rho$. | Nonlinear saturation or cancellation makes $R_k(\rho)/\rho \ge \sqrt{\lambda_{\text{dark}}}$, so the certified lower bound hits $0$ and cannot exclude zero finite displacement. | Fixture `unknown_nonlinear_enclosure_straddles`; Lean `nonlinear_enclosure_insufficient_allows_zero`. |
| **FC-3** | Equal instantaneous readout $q(h_A) = q(h_B)$ and equal linearized rank imply identical later verified outcomes. | Dark-fiber differences invisible at $t$ can flip later decisions under a shared external cue even with identical instantaneous readout. | Lean `cx_equal_instant_obs_different_later_outcome`; PKNT III 5/192 opposite-cue conflicts. |
| **FC-4** | Rescaling an unnormalized secant distance $D$ without transporting the state/box metric preserves PKNT secant gain bounds. | Only replacing $(D, r)$ with intrinsic metric distance $D_M = \|z_A - z_B\|_M$ and covariant $M$-ball radius $\rho_M$ preserves the secant ratio under $(\alpha, \beta) \in (\mathbb{Q}^\times)^2$ and $G \in \mathrm{GL}_2$. | PKNT III intrinsic secant reproduction (`64/64` ratios stay $> 1.07$ even at $\alpha = 2^{36}, \beta = 2^{-36}$!). |

---

## 6. Intrinsic Recovery of PianoKeyNeckTie III

On the four frozen PKNT III checkpoints (`stego-bench@2bf021f1...`), the initial query encoder is $E_{\text{in}} = I_2 \mapsto G E_{\text{in}}$ and external cache projections scale as $(k_{\text{ext}}, v_{\text{ext}}) \mapsto (\alpha^{-1} k, \beta v)$. Therefore:
1. The **input-anchored query metric** $M_{\text{in}} = (E_{\text{in}} E_{\text{in}}^\top)^{-1} = G^{-\top} G^{-1}$ and **task-covariance precision metric** $M_{\text{cov}} = \mathrm{Cov}_{x \in \{\pm 1\}^4}(h_1(x))^{-1}$ both transport automatically by $M' = G^{-\top} M G^{-1}$.
2. Replacing the raw Euclidean dark Gramian eigenvalue with the **generalized dark eigenvalue** $\lambda_{\text{dark}}(W_{1,3}|_{K}, M|_{K})$ eliminates the `0.2002–0.2227` shear distortion and `0.0625–16.0` anisotropic scaling distortion completely (ratio = `1.000000000000` across all 4 seeds and all admissible gauges!).
3. Replacing the unnormalized $\ell_\infty$ cache gap $D$ with the **input-anchored cache metric** $M_{\text{cache}} = \mathrm{diag}(\alpha^2, \beta^{-2})$ eliminates GAUGE-01's secant-ratio collapse (`64/64` ratios stay strictly invariant and $> 1.07$ even at $\alpha = 2^{36}, \beta = 2^{-36}$!).
4. All 5 consequential opposite-cue state pairs retain strictly positive, 100% gauge-invariant intrinsic state separation $\|h_A - h_B\|_{M_{\text{in}}} > 0$ and intrinsic dark observability $\lambda_{\text{dark}} > 0$, cleanly separated from all harmless coordinate changes (`0` transport error, `0` conflicts).
