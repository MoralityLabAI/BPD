# NK-GDL-01 Geometry Formalism: Recurrent Vector Bundles, Gauge Conjugation, and Semantic Obstructions

**Study ID:** `NK-GDL-01` (*Nietzsche's Key: Geometry of Recurrent Semantic Transitions*)  
**Geometric Foundation:** Bronstein, Bruna, Cohen, & Veličković, *Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges* (arXiv:2104.13478; GDL Blueprint Ch. 3, 4, 7, 9)  
**Pinned BPD Receipts:**
- `NK-01` @ `MoralityLabAI/BPD@4bdb1def` (Basil-1B $P_2 R_5^4 C_7$ two-clock stability atlas, `7.4×` recurrent contraction, linear BAE retirement; `confirm_seen_72` / `confirm_unseen_72` strictly sealed)
- `NK-02` @ `MoralityLabAI/BPD@0ed92d27` (Two-clock contraction vs. verified correction, 5 counterexamples `CE-NK02-A..E`, Lean 4.35.0 7/7 theorems, `NEGATIVE_HOLD`)
- `GAUGE-05` @ `MoralityLabAI/BPD@6352667a` (Layer 1 $\mathrm{GL}_{3072}$ invariance $\le 1.30 \times 10^{-12}$ vs. `156%–167%` Euclidean drift and `18.4%–23.9%` ad-hoc ridge breakdown; non-compensatory Layer 2/3 behavioral `HOLD`; `conf_split_sealed.json` strictly unopened)
- `BLC-21` @ `MoralityLabAI/BPD@805f235d` (Meaning-preserving rewrite invariance $\mathrm{RewInv}$, directed evidence-checked flips, $M_{\mathrm{SNR}} = \Delta p_{\mathrm{flip}} - |\Delta p_{\mathrm{rewrite}}|$, proving trivial invariance without grounding scores `Joint = 0.000`; BLC-17 72-world reserve unopened)
- **Verified CPU Companion Artifact:** [`src/geometry_fixtures.py`](../src/geometry_fixtures.py) $\to$ [`receipts/geometry_fixtures_receipt.json`](../receipts/geometry_fixtures_receipt.json) (`0 MiB` GPU VRAM, `3/3` mathematical fixtures passed, `240` authorized dev roots audited zero-refit)

---

## 1. Discrete Recurrent Vector Bundle, Structure Groups, Metrics, and Transitions

### 1.1 Visit-Indexed State Spaces as a Discrete Vector Bundle

Following the Geometric Deep Learning blueprint on domains, signals, and gauge structures (Bronstein et al., Ch. 3, 7, 9), model a finite-horizon recurrent computation with $R$ visits as a **discrete vector bundle**
$$\pi_E : E \longrightarrow \mathcal{B}, \qquad \mathcal{B} = \{0, 1, \dots, R-1\}, \qquad E = \bigsqcup_{r=0}^{R-1} \{r\} \times V_r,$$
where each fiber $V_r \cong \mathbb{R}^{d_r}$ is the residual state space at visit $r$ (for frozen Basil-1B $P_2 R_5^4 C_7$, $R = 4$ visits `core_v0..core_v3` and $d_r = d = 2048$). For two-clock looped block-diffusion models, the base space refines to the product grid
$$\mathcal{B}_{\text{2-clk}} = \{0, \dots, R-1\} \times \{\text{prefill}, 0, \dots, T-1\},$$
with fiber $V_{r,t} \cong \mathbb{R}^{d}$ at recurrent visit $r$ and diffusion step $t$. A forward execution on input root $x \in \mathcal{X}$ defines a **section** (trajectory) $h(x) = (h_0(x), \dots, h_{R-1}(x)) \in \Gamma(E) := \prod_{r=0}^{R-1} V_r$ (or $h_{r,t}(x) \in V_{r,t}$).

### 1.2 Admissible Visit-Wise Gauge (Structure) Groups

Because internal coordinates on each fiber $V_r$ are arbitrary up to basis reparameterization (Bronstein Ch. 3 & Ch. 9), define the **bundle gauge group**
$$\mathcal{G} = \prod_{r=0}^{R-1} G_r, \qquad g = (g_0, \dots, g_{R-1}) \in \mathcal{G},$$
acting fiberwise on sections by $(g \cdot h)_r = g_r(h_r)$. Three nested structure groups govern representation analysis:

1. **Orthogonal gauge group $G_r = O(d_r)$:** Rigid rotations and reflections preserving the raw Euclidean inner product ($g_r^\top g_r = I_{d_r}$). Matches static orthogonal Procrustes alignment and $O(d)$-invariant similarity metrics (cosine, Linear CKA up to isotropic scaling).
2. **General linear gauge group $G_r = \mathrm{GL}(d_r)$:** Arbitrary invertible linear reparameterizations $h'_r = g_r h_r$. In residual-stream transformers and weight-shared recurrent blocks, inserting $g^{-1} g = I$ between linear projections ($W_{\text{out}} \mapsto W_{\text{out}} g^{-1}$, $W_{\text{in}} \mapsto g W_{\text{in}}$) preserves network I/O exactly while applying anisotropic shears and rescalings to hidden activations—precisely the $\mathrm{GL}_{3072}$ symmetry audited in `GAUGE-05` (`6352667a`).
3. **Affine / whitening gauges $G_r = \mathrm{Aff}(d_r) = \mathrm{GL}(d_r) \ltimes \mathbb{R}^{d_r}$:** Adds fiberwise centering $h'_r = g_r h_r + c_r$, encompassing calibration mean-centering and Mahalanobis whitening $g_r^{\text{wh}} = \Sigma_{\text{cal},r}^{-1/2}$.

A **global (visit-independent) gauge** restricts to the diagonal subgroup $g_0 = g_1 = \dots = g_{R-1} = g$; a **local (visit-indexed) gauge** permits $g_{r+1} \neq g_r$ across visits.

### 1.3 Independently Calibrated Fiber Metrics $M_r$ and Tensor Transport

Equip each fiber $V_r$ with a symmetric positive-definite inner-product metric tensor $M_r \in \mathrm{Sym}_+^{d_r}$, inducing $\langle u, v \rangle_{M_r} := u^\top M_r v$ and distance $d_{M_r}(u, v) := \|u - v\|_{M_r} = \sqrt{(u - v)^\top M_r (u - v)}$. Under a coordinate change $h'_r = g_r h_r$ ($g_r \in \mathrm{GL}(d_r)$), metric distances remain invariant **if and only if** $M_r$ transforms as a covariant $(0,2)$-tensor:
$$M'_r = (g_r^{-1})^\top M_r g_r^{-1} \qquad \Longrightarrow \qquad \langle g_r u, g_r v \rangle_{M'_r} = \langle u, v \rangle_{M_r}.$$

This immediately separates three metric choices (directly grounding `GAUGE-05` @ `6352667a`):

| Metric $M_r$ | Definition (fitted readout-blind on `cal`) | Exact Invariance Group | Failure Mode under $\mathrm{GL}(d)$ |
|---|---|---|---|
| **Raw Euclidean** | $M_r = I_{d}$ | $O(d)$ only | **Breaks catastrophically:** `165.8%–167.0%` drift in `GAUGE-05` BF16 (`155.9%–157.2%` NPU); `+20.7%` median contraction drift on Basil-1B `dev_seen_72`; `38.5%` median / `499.4%` max drift flipping `25%` of contractive pairs to expansive in **Fixture G1**. |
| **Full-rank calibrated Mahalanobis** ($N_{\text{cal}} > d$) | $M_r = \Sigma_{\text{cal}, r}^{-1}$ | **Exact $\mathrm{GL}(d)$** | Since $\Sigma'_{\text{cal}, r} = g_r \Sigma_{\text{cal}, r} g_r^\top$, refitting $\Sigma'^{-1}$ automatically obeys $M'_r = (g_r^{-1})^\top M_r g_r^{-1}$ (`1.59e-14` error in **Fixture G1**). |
| **Ad-hoc Euclidean ridge** ($N_{\text{cal}} \ll d$) | $M_r = (\Sigma_{\text{cal}, r} + \lambda I_d)^{-1}$ | $O(d)$ only | Adding $\lambda I_d$ injects the uncalibrated Euclidean metric: `18.4%` (BF16) and `23.9%` (NPU) drift in `GAUGE-05`; `1.72%` median contraction drift on Basil-1B under $\mathrm{GL}(2048)$. |
| **Dual-covector calibrated metric** ($N_{\text{cal}} \ll d$) | $M_r = C_r^\top \Sigma_{C,r}^{-1} C_r$ where $C_r : V_r \to \mathbb{R}^m$ ($m < N_{\text{cal}}$) transforms contragrediently $C'_r = C_r g_r^{-1}$ | **Exact $\mathrm{GL}(d)$** | Recovers exact $\mathrm{GL}(d)$ invariance when $N_{\text{cal}} \ll d$: $\le 1.30 \times 10^{-12}$ in `GAUGE-05` ($r_{\text{ans}} \mapsto (G^{-1})^\top r_{\text{ans}}$) and `3.96e-14` ($k=16$ dual covectors) on Basil-1B `dev_seen_72`. |

### 1.4 Recurrent Transitions and Discrete Parallel Transport

A recurrent model specifies **visit-indexed transition maps** along the directed chain $r \to r+1$ (Bronstein Ch. 4 & 7: transformers as latent-graph message passing; weight-shared recurrent cores as iterated fiber endomorphisms):
$$\Phi_r : V_r \longrightarrow V_{r+1} \qquad (r = 0, \dots, R-2),$$
or, on the two-clock grid (Basil-1B), prelude-conditioned transitions at fixed diffusion step $t$:
$$h_{r+1, t} = \Phi_{r, t}\!\left(h_{r, t};\, h_{\text{pre}, t}\right), \qquad r \in \{0, 1, 2\},$$
coupled to slow denoising updates $x^{(t+1)} = \Psi_t(x^{(t)}, \ell_t, \omega_t)$.

To compare states across distinct fibers $V_r$ and $V_{r+1}$ in a gauge-covariant manner (Bronstein Ch. 9: parallel transport and bundle connections), introduce a **discrete connection (parallel transport)** $P_{r \to r+1} : V_r \to V_{r+1}$ transforming as
$$P'_{r \to r+1} = g_{r+1} \circ P_{r \to r+1} \circ g_r^{-1}.$$
The **covariant step displacement** $\Delta_r := h_{r+1} - P_{r \to r+1} h_r \in V_{r+1}$ then transforms cleanly as $\Delta'_r = g_{r+1} \Delta_r$, making its calibrated norm $\|\Delta_r\|_{M_{r+1}}$ strictly invariant under arbitrary visit-indexed $g_r \in \mathrm{GL}(d_r)$ (`3.35e-13` error in **Fixture G1**). Crucially, computing raw Euclidean step differences $h_{r+1} - h_r$ implicitly fixes the **trivial flat connection** $P_{r \to r+1} = I$ in the raw basis—which is **not** preserved under visit-varying gauges $g_{r+1} \neq g_r$.

---

## 2. Invariance of Scalar Observables vs. Equivariance / Gauge Conjugation of Dynamics

Following Bronstein et al. (Ch. 3, 4, 9), we separate **two fundamentally distinct geometric properties**:

1. **Invariance of Scalar Observables (Ch. 3):** A fiberwise functional $f_r : V_r \to \mathbb{R}$ (or trajectory observable $F : \Gamma(E) \to \mathbb{R}$) is $G$-invariant iff
   $$f_r(g_r h_r) = f_r(h_r) \qquad \forall g_r \in G_r.$$
   - *Examples ($O(d)$-invariant only):* $\|h_r\|_2$, $\cos(h_r, h_{r+1})$, raw Euclidean contraction $\gamma_{\text{rec}} = d_{2\to 3}/d_{0\to 1}$, Linear CKA, static orthogonal Procrustes error $\varepsilon_{\text{stat}}(r) := \min_{Q_r \in O(d)} \|H_r Q_r^\top - H'_r\|_F / \|H'_r\|_F$.
   - *Examples ($\mathrm{GL}(d)$-invariant):* calibrated Mahalanobis norm $\|h_r\|_{M_r}$ (with transported $M'_r$), covariant step contraction $\|\Delta_2\|_{M_3}/\|\Delta_0\|_{M_1}$, GAUGE-05 dual-covector readout margins $r_{\text{ans}}^\top h_r$, and Schur dark-revision fraction $f_{\text{dark}}$.
   - *Task-level discrete invariance (`BLC-21` @ `805f235d`):* Meaning-preserving surface-rewrite invariance $\mathrm{RewInv}(Q)$ checks invariance of predicted outputs across syntactic/author rewrites $T(W_{\text{orig}}) \mapsto T(W_{\text{rew}})$.

2. **Equivariance / Gauge Conjugation of Dynamics (Ch. 3, 4, 9):** Two recurrent dynamical bundles $(E, \{\Phi_r\})$ and $(E', \{\Phi'_r\})$ are **gauge-conjugate** (dynamically equivariant) under a gauge section $g = (g_0, \dots, g_{R-1}) \in \prod_r G_r$ iff the transition diagram commutes at every visit $r \in \{0, \dots, R-2\}$:
   $$g_{r+1} \circ \Phi_r = \Phi'_r \circ g_r \qquad \Longleftrightarrow \qquad \Phi'_r = g_{r+1} \circ \Phi_r \circ g_r^{-1}.$$
   - When $g_{r+1} = g_r = g$ for all $r$, this specializes to **global group equivariance** $g \circ \Phi_r = \Phi'_r \circ g$ (Bronstein Ch. 3).
   - When $g_{r+1} \neq g_r$, it is **local bundle / gauge equivariance** (Bronstein Ch. 9).
   - Define the **dynamical conjugation residual** at visit $r$ (in calibrated metric $M'_{r+1}$):
     $$\varepsilon_{\text{conj}}(g; r) \;:=\; \frac{\|g_{r+1} \Phi_r(h_r) - \Phi'_r(g_r h_r)\|_{M'_{r+1}}}{\|\Phi'_r(g_r h_r)\|_{M'_{r+1}}}.$$

Static invariance/alignment ($\varepsilon_{\text{stat}}(r) = 0$ or $\text{CKA}(H_r, H'_r) = 1$) tests only marginal fiber geometry at fixed $r$ in isolation; dynamical gauge conjugation ($\varepsilon_{\text{conj}}(g; r) = 0$) constrains the **intertwining of operators across visits** $r \to r+1$.

---

## 3. Exact Scope of Gauge Conjugation: What Follows and What Does Not

### Theorem 1 (Necessary Consequences of Exact Gauge Conjugation)

Assume $g_{r+1} \circ \Phi_r = \Phi'_r \circ g_r$ holds for all $r \in \{0, \dots, R-2\}$ with $g_r \in \mathrm{GL}(d_r)$. Then:

1. **(Multi-step Semigroup / Algebra Homomorphism):** Defining the $k$-step composite transition $\Phi_{r \to r+k} := \Phi_{r+k-1} \circ \dots \circ \Phi_r$, telescoping induction yields
   $$g_{r+k} \circ \Phi_{r \to r+k} = \Phi'_{r \to r+k} \circ g_r \qquad \forall\, 0 \le r < r+k \le R-1.$$
   Equivalently, $\Psi_g(\Phi_{r \to s}) := g_s \circ \Phi_{r \to s} \circ g_r^{-1}$ is a functor / transition-semigroup homomorphism: $\Psi_g(\Phi_{s \to u} \circ \Phi_{r \to s}) = \Psi_g(\Phi_{s \to u}) \circ \Psi_g(\Phi_{r \to s})$. *(Verified in **Fixture G1**: `6.04e-16` under $O(4)$, `9.70e-15` under $\mathrm{GL}(4)$.)*
2. **(Bijective Transport of Orbits, Fixed Points, and Invariant Subspaces):**
   - Exact trajectories $(h_0, \dots, h_{R-1})$ of $\{\Phi_r\}$ map bijectively to trajectories $(g_0 h_0, \dots, g_{R-1} h_{R-1})$ of $\{\Phi'_r\}$, and parallel-transported fixed points $h_{r+1} = P_{r \to r+1} h_r$ map bijectively to $h'_{r+1} = P'_{r \to r+1} h'_r$.
   - Under a shared gauge $g_{r+1} = g_r = g$ (or a closed loop $g_{r+p} = g_r$), fixed points ($h^* = \Phi(h^*) \Leftrightarrow g h^* = \Phi'(g h^*)$), $p$-periodic orbits, and linear invariant subspaces ($U \mapsto g(U)$) map bijectively.
3. **(Spectral, Singular-Value, and Metric-Transport Preservation — with Exact Group Caveats):** Let $A_r = D\Phi_r$ and $A'_r = g_{r+1} A_r g_r^{-1}$ be linear/Jacobian steps.
   - *Eigenvalues:* Preserved iff $g_{r+1} = g_r = g \in \mathrm{GL}(d)$ (similarity $A'_r = g A_r g^{-1}$, or closed-loop holonomy $g_{r+p} = g_r$). Under open-chain visit-varying $g_{r+1} \neq g_r$, eigenvalues of individual steps are **not** preserved (`1.2607` max eigenvalue discrepancy in **Fixture G1** even for $g_r \in O(4)$, vs. `5.55e-16` for shared $Q$ and `4.48e-15` for shared $G \in \mathrm{GL}(4)$!).
   - *Singular values:* Preserved under orthogonal gauges $g_r \in O(d_r), g_{r+1} \in O(d_{r+1})$ even when $g_{r+1} \neq g_r$ (`5.55e-16` in **Fixture G1**), but **destroyed** under general $\mathrm{GL}(d)$ (`13.4646` max singular-value distortion in **Fixture G1**).
   - *Contraction ratios:* Under general $g_r \in \mathrm{GL}(d_r)$, raw Euclidean contraction $\|\Phi_r(x) - \Phi_r(y)\|_2 / \|x - y\|_2$ is **not** gauge-invariant; contraction is preserved **iff** measured in independently calibrated transported metrics $M'_r = (g_r^{-1})^\top M_r g_r^{-1}$:
     $$\frac{\|\Phi'_r(g_r x) - \Phi'_r(g_r y)\|_{M'_{r+1}}}{\|g_r x - g_r y\|_{M'_r}} \;=\; \frac{\|\Phi_r(x) - \Phi_r(y)\|_{M_{r+1}}}{\|x - y\|_{M_r}},$$
     and step-displacement contraction is preserved iff measured via covariant parallel transport $P'_{r \to r+1} = g_{r+1} P_{r \to r+1} g_r^{-1}$. *(Verified in **Fixture G1**: `1.14e-13` pairwise $M_r$-contraction drift and `3.35e-13` covariant step-ratio drift vs. `38.5%` median / `499.4%` max raw Euclidean drift.)*
4. **(Conditional Transfer of Semantic Commutation — The Exact Bridge Axiom):** Let $(\mathcal{S}, T)$ be an externally verified semantic transition system with grounded fiber projections $\pi_r : V_r \to \mathcal{S}$ and $\pi'_r : V'_r \to \mathcal{S}$. If **both** dynamical conjugation ($g_{r+1} \circ \Phi_r = \Phi'_r \circ g_r$) **and** gauge-covariant semantic decoding ($\pi_r = \pi'_r \circ g_r$ for all $r$) hold, then
   $$\pi_{r+1} \circ \Phi_r = T \circ \pi_r \quad \Longleftrightarrow \quad \pi'_{r+1} \circ \Phi'_r = T \circ \pi'_r.$$
   *Proof:* For any $h'_r \in V'_r$, set $h_r = g_r^{-1}(h'_r)$. Then $\pi'_{r+1}(\Phi'_r(h'_r)) = \pi'_{r+1}(\Phi'_r(g_r h_r)) = \pi'_{r+1}(g_{r+1} \Phi_r(h_r)) = \pi_{r+1}(\Phi_r(h_r)) = T(\pi_r(h_r)) = T(\pi'_r(g_r h_r)) = T(\pi'_r(h'_r))$; the converse follows identically via $g_r^{-1}$. $\square$ *(Verified to `7.84e-16` under $O(4)$ and `2.87e-14` under $\mathrm{GL}(4)$ in **Fixture G1**.)*

---

### Theorem 2 (Proven Non-Implications and Falsifying Obstructions)

Conversely, three sharp negative results bound what representation geometry can certify:

1. **(Static Alignment $\not\Rightarrow$ Dynamical Conjugation — `Fixture G2`):**
   Exact static visit-wise alignment—$\text{Linear CKA}(H_r, H'_r) = 1.0$ and $\min_{g_r \in O(d)} \|H_r g_r^\top - H'_r\|_F = 0.0$ at every visit $r$ independently—does **not** imply dynamical conjugation or shared semantic outcomes:
   - *G2a (Sign-Alternating Dynamics on Identical Clouds):* Paired CKA $= 1.0$, paired Procrustes $\le 4.02 \times 10^{-16}$, and unordered marginal cloud distance $= 0.0$ at every $r \in \{0..3\}$, yet $\min_{g \in O(4)} \|g A_r - B_r g\|_F / \|B_r\|_F = \mathbf{2.0000}$ and final semantic accuracy flips **`1.0` vs. `0.0`**.
   - *G2b (Nonlinear Cross-Cloud Trajectories):* Identical marginal point clouds at every $r$ (`CKA = 1.0`, `Procrustes <= 4.02e-16`), yet distinct cross-cloud trajectories yield best visit-indexed $O(4)^4$ paired residual **`1.2466`** (`> 1.0`) and degrade accuracy to `0.5`.
   - *G2c (Low-Rank Support Obstruction):* Exact `CKA = 1.0` and `Procrustes <= 4.08e-16` ($g_r = I$) on a seen 2D subspace, yet unseen orthogonal-complement conjugation residual under the seen gauge equals **`2.0000`** with unseen accuracy **`1.0` vs. `0.0`**—mirroring `NK-01`'s high static CKA (`0.9853`) coexisting with `2×` unseen PCA overlap drop and chance unseen readout (`0.42–0.54`).

2. **(Exact Dynamical Conjugation $\not\Rightarrow$ Semantic Alignment or Verified Correction — `Fixture G3`):**
   Without externally verified Basin Soundness (`NK-02` Theorem 2 H1) and gauge-covariant semantic grounding ($\pi_r = \pi'_r \circ g_r$), even **zero** conjugation residual ($\varepsilon_{\text{conj}} = 0$) guarantees **zero** semantic correctness:
   - *G3a (Wrong-Attractor Isomorphism):* Two models linked by exact shared and visit-indexed $O(4)$ conjugation ($\varepsilon_{\text{conj}} \le 2.79 \times 10^{-16}$) both contract at exact `0.25×` per visit onto a locally valid wrong attractor, giving **`0.0` semantic accuracy (`FCR = 1.0`)** on all models—directly modeling `NK-02` `S1` False Consistency (`41.7%–53.1%`, `FCR | high contraction = 100.0%`).
   - *G3b (Dark-Fiber Label-Permuting Gauge):* Model 1 achieves `1.0` semantic accuracy with `0.25×` contraction; an orthogonal dark-fiber gauge $G_{\text{dark}} = \operatorname{diag}(-1, Q_{\text{nuis}}) \in O(4)$ conjugates $\Phi_r \to \Phi'_r$ with residual $\le 7.49 \times 10^{-17}$ and preserves every norm and step displacement ($\le 8.88 \times 10^{-16}$), yet flips semantic labels relative to the fixed external readout ($\pi'_r \circ G_{\text{dark}} = -\pi_r$), crashing Model 2 to **`0.0` semantic accuracy**. This generalizes `NK-02` `CE-NK02-B` and directly explains **both** `GAUGE-05`'s non-compensatory split (Layer 1 $\mathrm{GL}_{3072}$ invariance `+1.000 READY_FOR_CONFIRMATION`, error $\le 1.30 \times 10^{-12}$, alongside Layer 2/3 behavioral `HOLD`) **and** `BLC-21`'s trivial invariance loophole (`goodhart_overconstrain`: $\mathrm{RewInv} = 1.000$, $\mathrm{Joint} = 0.000$).

3. **(Raw Scalar Contraction Is Neither $\mathrm{GL}(d)$-Invariant Nor Semantically Sufficient — `Fixture G1` + Empirical Audit):**
   Anisotropic $\mathrm{GL}(d)$ gauges arbitrarily inflate, deflate, or invert raw Euclidean contraction (`38.5%` median / `499.4%` max drift, flipping `25.0%` of contractive pairs to expansive in **Fixture G1**). Even in fixed coordinates, raw contraction depends strongly on the chosen calibration metric $M_r$ and does not imply semantic resolution (`NK-02` `NEGATIVE_HOLD`).

---

## 4. Empirical Frozen-Receipt Audit on Basil-1B Authorized Dev Splits & GAUGE-05 Synthesis

All empirical operators and metrics below were fitted **strictly readout-blind on `cal_96`** (`96` roots) and evaluated **zero-refit** on `dev_seen_72` (`72` roots) and `dev_unseen_72` (`72` roots; `240` disjoint roots total; `confirm_seen_72`, `confirm_unseen_72`, BLC-17 72-world reserve, and GAUGE-05 `conf_split_sealed.json` strictly unopened). Full numbers are banked in [`receipts/geometry_fixtures_receipt.json`](../receipts/geometry_fixtures_receipt.json).

### 4.1 Metric Dependence of Basil-1B's `7.4×` Contraction (`diff_t16`, Zero-Refit)

The `cal_96` pooled hidden-state covariance at `diff_t16` is severely anisotropic: **participation ratio `PR = 1.8186`** (top-5 eigenvalues `[141.90, 17.27, 11.42, 5.41, 3.13]`; top-8 PCs capture `95.01%` variance, top-16 capture `97.54%`), while mean Euclidean state norm inflates **`+21.87%`** from `core_v0` (`45.034`) to `core_v3` (`54.882`) on `dev_seen_72` (`+21.29%` on `dev_unseen_72`). Consequently, raw Euclidean contraction collapses up to **`4.25×`** under calibrated whitening:

| Split / Domain ($n$) | Exact Acc | Raw Eucl. Rel (`d01/d23`) | Raw Eucl. Abs | Visit-Spec. Cal. $M_r$ Abs | **Shared Cal. $M_{\text{shared}}$ Abs** | **Shared Cal. $M_{\text{shared}}$ Rel** |
|---|---:|---:|---:|---:|---:|---:|
| **`dev_seen_72` ALL (`72`)** | `50.0%` | **`7.3759×`** | `6.1434×` | `4.7848×` | **`2.0991×`** | **`1.7338×`** |
| `dev_seen_72` / `arithmetic` (`24`) | `87.5%` | `7.7114×` | `6.2849×` | `4.8475×` | `2.2026×` | `1.8332×` |
| `dev_seen_72` / `logic` (`24`) | **`16.7%`** | **`8.7105×`** *(highest!)* | `7.3071×` | `5.3604×` | `1.9240×` | `1.7041×` |
| `dev_seen_72` / `storyworld` (`24`) | `45.8%` | `6.3151×` | `5.1171×` | `4.3011×` | `2.1411×` | `1.6837×` |
| **`dev_unseen_72` ALL (`72`)** | `51.4%` | **`6.2275×`** | `5.2262×` | `3.9802×` | **`2.6777×`** | **`2.7678×`** |
| `dev_unseen_72` / `arithmetic` (`24`) | `91.7%` | `8.6903×` | `7.1955×` | `4.9578×` | `2.9443×` | `3.0021×` |
| `dev_unseen_72` / `logic` (`24`) | `0.0%` | `5.1155×` | `4.2907×` | `3.2947×` | `2.2311×` | `2.3334×` |
| `dev_unseen_72` / `storyworld` (`24`) | `62.5%` | `5.9114×` | `4.9424×` | `4.0620×` | `2.9820×` | **`3.1718×`** *(> arith!)* |

- **Monotonic decay across pure whitened top-$k$ `cal_96` PCs (no perpendicular ridge) on `dev_seen_72`:** `6.3873×` ($k=8$) $\to$ `3.5848×` ($k=16$) $\to$ `2.8031×` ($k=32$) $\to$ `1.9799×` ($k=64$). The headline `7.4×` contraction is heavily concentrated in the ultra-high-variance dominant modes plus `+21.9%` radial norm growth, and even reverses domain rankings once whitened (`logic` drops from #1 raw `8.71×` to `1.70×` on seen; `storyworld` overtakes `arithmetic` on unseen).
- **Live $\mathrm{GL}(2048)$ Gauge Audit on `dev_seen_72`:** Applying a GAUGE-05-style block-$\mathrm{GL}(2048)$ gauge jumps raw Euclidean mean contraction from `7.3759×` to `8.9008×` (`20.66%` median / `36.70%` max per-root drift) and induces `1.72%` drift in ad-hoc Euclidean ridge, whereas the transported metric $M' = (G^{-1})^\top M G^{-1}$ (`1.68e-14`) and contragredient $k=16$ dual-covector metric (`3.96e-14`) remain invariant to machine precision.

### 4.2 Transition Operators, Visit-to-Visit Gauge Drift, and Cross-Domain Non-Conjugation

1. **Global transition operators $\hat{\Phi}_r : V_r \to V_{r+1}$ (`cal_96` fit, $k = 16$ whitened):** Zero-refit `dev_seen_72` $R^2$ rises monotonically from `0.9577` ($r=0\to 1$) to `0.9893` ($r=2\to 3$) as $\hat{A}_r$ approaches identity ($\|A_r - I\|_F: 2.382 \to 1.616 \to 1.233$, spectral radius $\rho(A_r): 1.277 \to 1.063 \to 1.028$—reflecting convergence onto a prompt-conditioned fixed-point manifold driven by prelude injection, $\|B_r\|_F = 1.02\text{–}1.48$). On `dev_unseen_72`, step $r=0\to 1$ drops sharply to $R^2 = 0.7673$.
2. **Visit-to-visit parallel transport $Q_{r \to r+1} \in O(8)$ (`cal_96` whitened, `95.01%` variance):** The visit frame rotates substantially on $v_0 \to v_1$ ($\|Q_0 - I\|_F = 2.2806$, reducing seen error `0.8010 -> 0.5520`) before locking in by $v_2 \to v_3$ ($\|Q_2 - I\|_F = 0.1741$), with large transport drift across visits ($\|Q_1 - Q_0\|_F = 2.0459$, $\|Q_2 - Q_0\|_F = 2.2407$).
3. **Cross-domain and seen-vs-unseen operator Procrustes conjugation ($k = 8$ whitened, `95.01%` variance):**

| Operator Pair Compared | Identity ($g=I$) Rel Err | Optimal Shared $g \in O(8)$ | Visit-Specific $g_0..g_3 \in O(8)^4$ | Step Gauge Drifts $\|g_{r+1}-g_r\|_F$ |
|---|---:|---:|---:|---|
| `cal_96` vs. `dev_seen_72` *(same dist.)* | `0.1285` | `0.1075` ($\|g-I\|=0.47$) | `0.0840` | `[0.463, 0.159, 0.107]` |
| `cal_96` vs. `dev_unseen_72` | **`0.3724`** | `0.2573` ($\|g-I\|=4.96$) | `0.2078` | `[0.829, 0.418, 0.305]` |
| `cal` `arithmetic` vs. `logic` | **`0.7999`** | `0.4039` ($\|g-I\|=3.97$) | `0.2852` | `[1.491, 2.215, 0.532]` |
| `cal` `arithmetic` vs. `storyworld` | **`0.9535`** | `0.4930` ($\|g-I\|=3.71$) | `0.4359` | `[1.226, 2.138, 0.814]` |
| `cal` `logic` vs. `storyworld` | **`0.8893`** | `0.4812` ($\|g-I\|=4.02$) | `0.3221` | `[2.122, 2.116, 0.907]` |

- **Cross-domain zero-refit $R^2$ on `dev_seen_72` (`k=8` whitened):** Same-domain transitions achieve `0.920–0.991`, whereas **every** cross-domain pair collapses (`arithmetic -> logic: -4.61 to -4.46`, `storyworld -> logic: -8.84 to -5.67`, `logic -> storyworld: -1.26 to -0.03`). Seen-to-unseen same-domain transfer holds for `arithmetic` (`0.885–0.934`) but fails at $r=0\to 1$ for `logic` (`-0.956`) and `storyworld` (`-0.414`).
- **Cross-clock paired trajectory conjugation (`k=16` PCA, `cal_96` fit $\to$ dev zero-refit):** Late denoising (`diff_t16 -> diff_t31`) is moderately conjugate (`0.066–0.138` seen, `0.099–0.179` unseen), whereas `diff_t0 -> diff_t16` and `prefill_last -> diff_t16` suffer near-random visit gauge drift ($\|g_3 - g_0\|_F = 4.613$ and $4.897$ vs. random $O(16)$ expectation $5.657$), large shared-gauge conjugation error (`0.469–0.730`), and unseen static Procrustes collapse (`1.22–1.49`).

### 4.3 Unified Geometric Synthesis with `GAUGE-05`, `NK-02`, and `BLC-21`

| Study (Pinned Commit) | Layer 1 Geometric / Invariance Property | Layer 2 Semantic / Behavioral Outcome | Exact Obstruction Mechanism (Theorem 2) |
|---|---|---|---|
| `GAUGE-05` (`6352667a`) | $\mathrm{GL}_{3072}$ invariance $\le 1.30 \times 10^{-12}$ (BF16), $\le 6.01 \times 10^{-13}$ (NPU); EvalMath `+1.000 READY_FOR_CONFIRMATION` | **MAM-01 `HOLD`** on both checkpoints; output confidence beats all intrinsic predictors (`conf_split_sealed.json` unopened) | **Theorem 2(ii) / G3b:** Exact coordinate invariance is Layer-1 hygiene and cannot certify Layer-2 reliability or calibration. |
| `NK-01` / `NK-02` (`4bdb1def` / `0ed92d27`) | `7.4×` raw Euclidean contraction, static cross-visit CKA `0.9853` | **`NEGATIVE_HOLD`**; `S1` False Consistency `41.7%–53.1%` (`FCR \| high contraction = 100%`); `4.25×` drop under `cal_96` whitening; non-conjugate domain transitions | **Theorem 2(i)–(iii) / G1, G2, G3a:** Static CKA $\not\Rightarrow$ dynamical conjugation; raw contraction is metric-dependent and locks onto wrong attractors. |
| `BLC-21` (`805f235d`) | Trivial `goodhart_overconstrain` achieves $\mathrm{RewInv} = 1.000$ | **`Joint = 0.000`**; requires directed counterfactual flips + dual-side verbatim evidence + $M_{\mathrm{SNR}} > 0$ | **Theorem 2(ii) / G3a–b:** Invariance without external semantic grounding admits degenerate constant/wrong fixed points. |

**Bottom Line:** A recurrent "semantic key" requires **three independent, non-compensatory layers**: (1) **metric-calibrated gauge covariance** ($M'_r = (g_r^{-1})^\top M_r g_r^{-1}$ or contragredient dual covectors), (2) **dynamical operator conjugation** across visits and families ($\varepsilon_{\text{conj}}(g; r) \approx 0$ beyond static CKA), and (3) **externally grounded semantic fiber covariance & basin soundness** ($\pi_r = \pi'_r \circ g_r$ and verified constraint resolution). Passing Layer 1—or even Layers 1 and 2 simultaneously—never implies Layer 3.
