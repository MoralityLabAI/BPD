# BAE-01 Theory Note: Bounded Autoencoders for Looped Transformers

**Campaign:** `BAE-01` — Bounded Autoencoders for Looped Transformers  
**Target Model:** Frozen BF16 `Rhine-AI/basil-1b` (`basil_duodit`, schedule $P_2 R_5^4 C_7$, `dim = 2048`, `block_size = 32`, `loophole = true`, `loop_input_injection = "prelude"`, `loop_state_init = "noise"`, `loop_iter_conditioning = false`)  
**Theoretical Anchor:** Dark Fibers — *Causal Dark Fibers: Observable Quotients, History-Conditioned Caches, and a Cross-Regime ARG-03 Protocol* ([`CAUSAL_QUOTIENT_ARG03.md`](../../papers/shared_weights_dark_fibers/CAUSAL_QUOTIENT_ARG03.md), commit `6d3ca23a817095f38789751004594777f54cf7d8`)  
**Scope:** Read-only assessment of frozen model weights. No weight modification, no hidden-channel training, and no steering objectives.

---

## 1. The Core Hypothesis Contrast

Sparse Autoencoders (SAEs) and Bounded Autoencoders (BAEs) formalize distinct scientific hypotheses about what makes a compressed internal representation faithful to a transformer's computation:

- **SAE (Sparsity Hypothesis):** At a given residual site, activations are approximate linear superpositions of a sparse subset ($k \ll M$) of overcomplete dictionary atoms ($M > D$). Fidelity is pursued by minimizing average Euclidean reconstruction error subject to an $\ell_0$/Top-$K$ (or $\ell_1$) sparsity constraint.
- **BAE (Bounded-Distortion Hypothesis):** In a looped transformer whose shared recurrent core iterates a dynamical state across visits, a measurement representation should compactly encode the **coupled recurrent trajectory** so that distortion with respect to **independently observable benign behavior** satisfies a declared bound $\varepsilon$ over a certified acceptance region $\mathcal{C}_\varepsilon$, rather than optimizing sparsity or average Euclidean error alone.

**Non-circularity principle:** Neither hypothesis may win by definition. A valid test must hold storage cost (exact code bytes per token-trajectory) and measurement cost strictly matched, fit all representations without access to task ground-truth oracles, compare against Euclidean **PCA** (per-visit and joint-trajectory), **ordinary per-visit SAE**, and **equal-capacity random controls**, and report unweighted reconstruction fidelity, downstream behavioral measurement error, certified coverage, and resource costs side by side.

---

## 2. State Space and Index Separation for Frozen BF16 Basil-1B ($P_2 R_5^4 C_7$)

Basil-1B is a 1.00B-parameter looped uniform-state block-diffusion transformer (`n_layers = 14`, `dim = 2048`, `n_heads = 32`, `vocab_size = 65536`, `block_size = 32`). Its physical layers partition into three disjoint stages executed as 29 logical blocks per diffusion forward pass:

1. **Prelude ($P_2$, physical layers $\{0, 1\}$, executed once):** Maps token embeddings plus LDDM self-conditioning (`LoopholeNorm` of the prior diffusion step's pre-`FinalNorm` latent $\ell_{d-1}$) under noise conditioning $\sigma_d = -\log \alpha_{t_d}$ to the prelude output $h^{\mathrm{pre}}_d \in \mathbb{R}^{B \times D}$.
2. **Recurrent Core ($R_5^4$, physical layers $\{2, 3, 4, 5, 6\}$, executed $R = 4$ visits):**
   - At visit $r = 0$, the carried recurrent stream initializes from fresh Huginn-style Gaussian noise (`loop_state_init = "noise"`):
     $$s_{d,-1} = \xi_d \sim \mathcal{N}\!\left(0, D^{-1} I\right).$$
   - At the entry of every visit $r \in \{0, 1, 2, 3\}$, `DiagonalWrite` (`loop_input_injection = "prelude"`) anchors the recurrent stream to $h^{\mathrm{pre}}_d$:
     $$u_{d,r} = \alpha \odot s_{d,r-1} + \delta \odot W_{\mathrm{proj}} h^{\mathrm{pre}}_d, \qquad \delta = \mathrm{softplus}(g),\quad \alpha = \exp(-\delta \odot e^{\lambda}).$$
   - Physical blocks $2\text{--}6$ then produce visit-$r$ exit state:
     $$s_{d,r} = R_5\!\left(u_{d,r};\; \sigma_d,\, \mathcal{K}^{(r)}_{R_5}\right) \in \mathbb{R}^{B \times D},$$
     where $\mathcal{K}^{(r)}_{R_5}$ denotes the clean-prefix KV cache slots indexed by logical execution step (distinct slots for each visit $r \in \{0, 1, 2, 3\}$).
3. **Coda ($C_7$, physical layers $\{7, \dots, 13\}$, executed once) and Readout ($q_d$):**
   $$h^{\mathrm{coda}}_d = C_7\!\left(s_{d,3};\; \sigma_d,\, \mathcal{K}_{C_7}\right), \qquad \tilde{h}_d = \mathrm{FinalNorm}(h^{\mathrm{coda}}_d; \sigma_d), \qquad \ell_d = W_{\mathrm{out}} \tilde{h}_d \in \mathbb{R}^{B \times V}.$$

### 2.1 Mandatory Separation of Diffusion-Step ($d$) and Recurrent-Visit ($r$) Indices

A critical methodological requirement in looped diffusion LMs is keeping the two iteration axes strictly separate:

| Axis | Index | What Changes Along This Axis | Carried State |
| --- | --- | --- | --- |
| **Diffusion step** | $d \in \{0, \dots, D-1\}$ | Noise level $\sigma_d$, noisy block tokens $x_{t_d}$, and LDDM self-conditioning latent $\ell_{d-1}$ | Discrete block $x_{t_d}$ + continuous loophole latent $\ell_{d-1}$ |
| **Recurrent visit** | $r \in \{0, 1, 2, 3\}$ | Repeated application of shared $R_5$ on fixed $(x_{t_d}, \sigma_d, h^{\mathrm{pre}}_d)$ | Continuous core state $s_{d,r}$ + prelude anchor $h^{\mathrm{pre}}_d$ + schedule-step KV slots $\mathcal{K}^{(r)}_{R_5}$ |

**Dark Fibers §5 time-homogeneity note:** Although Basil-1B sets `loop_iter_conditioning = false` (no explicit loop-index embedding is added to $\sigma_d$), the recurrent map $s_{d,r-1} \mapsto s_{d,r}$ is **externally forced** by $h^{\mathrm{pre}}_d$ and attends over visit-indexed clean-prefix KV slots $\mathcal{K}^{(r)}_{R_5}$. Thus the complete state required for deterministic replay at fixed $(x, d)$ is $(s_{d,r}, h^{\mathrm{pre}}_d, \mathcal{K}^{(r)}_{R_5}, \sigma_d)$. Moreover, `loop_state_init = "noise"` provides a **native stochastic fork axis** ($\xi_d$ vs $\xi'_d$ at identical $(x, d)$), connecting directly to Dark Fibers §§4 and 7 without artificial state synthesis.

---

## 3. Why Low Reconstruction Error Alone Is Insufficient

From [`CAUSAL_QUOTIENT_ARG03.md`](../../papers/shared_weights_dark_fibers/CAUSAL_QUOTIENT_ARG03.md) §§2–3, let $q_d : \mathcal{S}_x \to \mathcal{V}$ denote the actual readout (including normalization and output head), let $K_s = \ker Dq_d(s)$ be the instantaneous readout-invisible tangent space, and let the delayed-visible observability Gramian over $k$ remaining recurrent updates be:
$$G_{r, k}(s) = P_{K_s}^{\top} \left( \sum_{j=1}^{k} A_j(s)^{\top} A_j(s) \right) P_{K_s}, \qquad A_j(s) = D(q_d \circ F_d^j)(s).$$

### Proposition 1 (Euclidean Reconstruction Error Cannot Bound Behavioral Distortion)

Let $s \in \mathbb{R}^D$ have clean readout margin $\gamma(s) = \ell_{(1)}(s) - \ell_{(2)}(s) > 0$ under a differentiable readout $q(s)$ with top singular value $\sigma_{\max}(Dq(s)) > 0$ and nonempty dark fiber $K_s = \ker Dq(s) \neq \{0\}$ (automatic whenever $D > \mathrm{rank}(Dq(s))$ or when $q$ passes through scale-invariant normalization so $s \in K_s$). For any target Euclidean error pair $0 < \tau_1 < \tau_2$, there exist two reconstructions $\hat{s}_1, \hat{s}_2$ with $\|\hat{s}_1 - s\|_2 = \tau_1 < \tau_2 = \|\hat{s}_2 - s\|_2$ such that:
1. $\hat{s}_2$ lies along $K_s$ (e.g., positive radial scaling before LayerNorm/RMSNorm or a zero-Gramian dark-fiber direction) and produces **zero behavioral distortion**: $q(\hat{s}_2) = q(s)$ (zero logit shift, zero KL, zero argmax flip);
2. $\hat{s}_1$ perturbs along the top right singular vector $v_1$ of $Dq(s)$ and produces first-order logit shift $\sigma_{\max}(Dq(s))\,\tau_1$, flipping the top-1 prediction whenever $\tau_1 > \gamma(s) / (2\sigma_{\max}(Dq(s)))$ (up to second-order remainder).

*Proof.* Set $\hat{s}_2 = s + \tau_2 u$ with $u \in K_s, \|u\|_2 = 1$ (for exact scale-invariant norm, $\hat{s}_2 = (1 + \tau_2/\|s\|_2) s$ gives exact $q(\hat{s}_2) = q(s)$ globally). Set $\hat{s}_1 = s + \tau_1 v_1$ where $\|Dq(s) v_1\|_2 = \sigma_{\max}(Dq(s))$. Then $\|\hat{s}_1 - s\|_2 = \tau_1 < \tau_2 = \|\hat{s}_2 - s\|_2$, yet $\|q(\hat{s}_1) - q(s)\| = \sigma_{\max}(Dq(s))\tau_1 + o(\tau_1)$ while $\|q(\hat{s}_2) - q(s)\| = 0$ (exact for radial symmetry, $o(\tau_2)$ for general tangent $K_s$). $\square$

### Proposition 2 (Cross-Visit Norm Starvation Under Unweighted MSE)

Suppose a trajectory $\mathbf{S} = (s_0, \dots, s_{R-1})$ exhibits per-visit RMS norms $\rho_r = \|s_r\|_2 / \sqrt{D}$ with $\rho_{R-1} > \rho_0$, while early-visit perturbations amplify through remaining recurrent visits with gain $g_r = \prod_{j=r+1}^{R-1} L_j$. Under an unweighted per-visit MSE objective $\sum_{r=0}^{R-1} \|\hat{s}_r - s_r\|_2^2$, reducing relative error $\tilde{e}_r = \|\hat{s}_r - s_r\|_2 / \|s_r\|_2$ at visit $r$ carries gradient weight proportional to $\rho_r^2$, whereas the behavioral distortion bound scales with $g_r \rho_r \tilde{e}_r$. When $\rho_{R-1} / \rho_0$ is large and $g_0 > 1$, unweighted MSE allocates capacity disproportionately to late high-norm visits while starving early visits that govern downstream recurrent convergence.

*Implication for Stage 1:* Whether Basil-1B's Core ($R_5^4$) actually requires a different representation from Prelude ($P_2$) and Coda ($C_7$) is an **empirical question**, not an axiom. If Basil-1B's Core has strong cross-visit trajectory coupling, visit-norm drift, or anisotropic delayed-visible amplification distinct from Prelude and Coda, a trajectory BAE is structurally motivated; if Core visits behave like independent sparse single-layer states, per-visit SAE or PCA may suffice or win.

---

## 4. Formal Definition of a Read-Only Bounded Autoencoder (BAE)

Let $\mathbf{S}_d = (s_{d,0}, s_{d,1}, \dots, s_{d,R-1}) \in \mathbb{R}^{R \times D}$ denote a token's $R$-visit core trajectory at diffusion step $d$. A **Bounded Autoencoder** at fixed code storage budget $B$ bytes per trajectory is a triple $\mathcal{A} = (\mathrm{Enc}, \mathrm{Dec}, \hat{\delta})$ consisting of:

1. **Compact trajectory encoder** $\mathrm{Enc} : \mathbb{R}^{R \times D} \to \mathcal{Z}_B$, whose output code $z = \mathrm{Enc}(\mathbf{S}_d)$ serializes in at most $B$ bytes;
2. **Trajectory decoder** $\mathrm{Dec} : \mathcal{Z}_B \to \mathbb{R}^{R \times D}$ yielding $\hat{\mathbf{S}}_d = \mathrm{Dec}(z)$;
3. **Read-only distortion certificate** $\hat{\delta}(\mathbf{S}_d, \hat{\mathbf{S}}_d) \in \mathbb{R}_{\ge 0}$, computed solely from the recorded trajectory and its reconstruction (plus frozen model geometry, never from task ground-truth oracles). Given a calibrated threshold $\tau(\varepsilon)$ for declared behavioral distortion bound $\varepsilon > 0$, $\mathcal{A}$ emits the certified acceptance set:
   $$\mathcal{C}_{\varepsilon} = \left\{ \mathbf{S} : \hat{\delta}(\mathbf{S}, \hat{\mathbf{S}}) \le \tau(\varepsilon) \right\}, \qquad \mathrm{Cov}(\varepsilon) = \mathbb{P}(\mathbf{S} \in \mathcal{C}_\varepsilon).$$

### Reference Core BAE Parameterization (Unsupervised / Model-Geometry Only)

To capture coupled recurrent dynamics without oracle leakage, our reference Core BAE decomposes the visit-balanced trajectory into:
- **Visit-balanced normalization:** Each visit $r$ is centered and scaled by its calibration-split RMS scale $\mu_r, \sigma_r$ (preventing cross-visit norm starvation, Proposition 2);
- **Anchor + recurrent-increment trajectory representation:** $\mathbf{S}_d$ is mapped via an invertible trajectory transform $\Psi$ into the terminal/mean anchor state plus orthogonalized visit-to-visit increments $\Delta_r = \tilde{s}_r - \tilde{s}_{r-1}$, then compressed into a compact bottleneck $z \in \mathbb{R}^{d_z}$ (exact storage $2 d_z = B$ bytes in BF16/FP16);
- **Bounded-distortion objective (no sparsity term, no task labels):**
  $$\mathcal{L}_{\mathrm{BAE}}(\mathbf{S}, \hat{\mathbf{S}}) = \underbrace{\frac{1}{R}\sum_{r=0}^{R-1} w_r \|\tilde{s}_r - \hat{\tilde{s}}_r\|_2^2}_{\text{visit-balanced state fidelity}} + \lambda_{\mathrm{inc}} \underbrace{\frac{1}{R-1}\sum_{r=1}^{R-1} \|\Delta_r - \hat{\Delta}_r\|_2^2}_{\text{recurrent increment fidelity}} + \lambda_{\mathrm{sens}} \underbrace{\|U_{\mathrm{sens}}^{\top}(\tilde{s}_{R-1} - \hat{\tilde{s}}_{R-1})\|_2^2}_{\text{frozen readout-subspace alignment}} + \lambda_{\mathrm{tail}} \underbrace{\max\!\big(0,\, e_{\mathrm{traj}}(\mathbf{S}, \hat{\mathbf{S}}) - \tau_0\big)^2}_{\text{tail / minimax excess-distortion penalty}},$$
  where $U_{\mathrm{sens}}$ is derived **strictly from the frozen model** (e.g., top right singular vectors of frozen `output.weight` or frozen readout Jacobian subspace — never from task labels!) and the excess-distortion hinge directly penalizes high-quantile outliers rather than average MSE alone.

---

## 5. What the Bound Guarantees: Mathematical Guarantees vs. Finite-Sample Evidence

We strictly separate **three epistemic tiers**: (I) exact mathematical guarantees, (II) distribution-free finite-sample statistical guarantees, and (III) purely empirical finite-sample evidence.

### Tier I — Exact Mathematical Guarantees (Deterministic, Zero Sample-Size Dependence)

#### Theorem 1 (Exact Readout & Benign-Decision Preservation at Linearized / Post-Norm Readout)

Let $u = \mathrm{FinalNorm}(h^{\mathrm{coda}}_d; \sigma_d) \in \mathbb{R}^D$ and $\hat{u} = \mathrm{FinalNorm}(\hat{h}^{\mathrm{coda}}_d; \sigma_d) \in \mathbb{R}^D$, with logits $\ell = W_{\mathrm{out}} u$ and $\hat{\ell} = W_{\mathrm{out}} \hat{u}$, probabilities $p = \mathrm{softmax}(\ell)$ and $\hat{p} = \mathrm{softmax}(\hat{\ell})$, and logit residual $\delta_\ell = \hat{\ell} - \ell$. Define $\Delta_\infty = \|\delta_\ell\|_\infty$ and oscillation $\mathrm{osc}(\delta_\ell) = \max_v \delta_{\ell, v} - \min_v \delta_{\ell, v} \le 2\Delta_\infty$. Then, deterministically for every input and any vocabulary size $V$:

1. **Exact norm-to-logit bound:**
   $$\Delta_\infty \le \|W_{\mathrm{out}}\|_{2 \to \infty}\, \|\hat{u} - u\|_2, \qquad \|W_{\mathrm{out}}\|_{2 \to \infty} = \max_{v \in \{1,\dots,V\}} \|(W_{\mathrm{out}})_v\|_2.$$
   For any declared candidate token set $\mathcal{T} \subseteq \{1, \dots, V\}$ (e.g., digits, `TRUE`/`FALSE`, Storyworld action tokens), the tighter exact bound holds:
   $$\|\delta_{\ell, \mathcal{T}}\|_\infty \le \|W_{\mathcal{T}}\|_{2 \to \infty}\, \|\hat{u} - u\|_2.$$
2. **Exact probability distribution bounds (KL, TV, JSD):**
   $$\mathrm{KL}(p \,\|\, \hat{p}) \le \frac{1}{8}\,\mathrm{osc}(\delta_\ell)^2 \le \frac{1}{2}\,\Delta_\infty^2, \qquad \mathrm{TV}(p, \hat{p}) \le \frac{1}{4}\,\mathrm{osc}(\delta_\ell) \le \frac{1}{2}\,\Delta_\infty, \qquad \mathrm{JSD}(p, \hat{p}) \le \frac{1}{8}\,\Delta_\infty^2.$$
3. **Zero-flip margin certificate for independently observable benign behavior:** Let $\gamma(u) = \ell_{(1)}(u) - \ell_{(2)}(u)$ be the clean top-1 vs runner-up logit margin (or $\gamma_{\mathcal{T}}(u)$ over a restricted answer token set). Whenever
   $$\mathrm{osc}(\delta_\ell) < \gamma(u) \qquad (\text{sufficient condition: } 2\Delta_\infty < \gamma(u)),$$
   it is mathematically guaranteed that $\arg\max_v \hat{\ell}_v = \arg\max_v \ell_v$. Consequently, for any deterministic greedy decoding block whose step-by-step clean margins exceed $2\Delta_\infty$ on every committed token, **the decoded string and its independent correctness-oracle verdict are identically preserved** ($\mathcal{O}(\hat{y}) = \mathcal{O}(y)$).

*Proof.* (1) Cauchy–Schwarz row-wise on $W_{\mathrm{out}}(\hat{u} - u)$. (2) Let $\psi(t) = \log \sum_v p_v e^{t \delta_{\ell,v}}$ for $t \in [0,1]$, with tilted distribution $p_t(v) \propto p_v e^{t \delta_{\ell,v}}$. Direct differentiation gives $\psi(0) = 0$, $\psi'(0) = \mathbb{E}_p[\delta_\ell]$, and $\psi''(t) = \mathrm{Var}_{p_t}(\delta_\ell) \le \frac{1}{4}\mathrm{osc}(\delta_\ell)^2$ by Popoviciu's inequality. Note that $\mathrm{KL}(p \,\|\, \hat{p}) = \psi(1) - \psi'(0) = \int_0^1 (1-t)\psi''(t)\,dt \le \frac{1}{8}\mathrm{osc}(\delta_\ell)^2 \le \frac{1}{2}\Delta_\infty^2$. Pinsker's inequality gives $\mathrm{TV}(p, \hat{p}) \le \sqrt{\frac{1}{2}\mathrm{KL}(p \,\|\, \hat{p})} \le \frac{1}{4}\mathrm{osc}(\delta_\ell) \le \frac{1}{2}\Delta_\infty$. By symmetry of $\mathrm{osc}(\delta_\ell)$ and convexity of KL, $\mathrm{JSD}(p,\hat{p}) \le \frac{1}{4}(\mathrm{KL}(p\|\hat{p}) + \mathrm{KL}(\hat{p}\|p)) \le \frac{1}{8}\Delta_\infty^2$. (3) For every $v \neq v^* = \arg\max \ell$, $\hat{\ell}_{v^*} - \hat{\ell}_v = (\ell_{v^*} - \ell_v) + (\delta_{\ell,v^*} - \delta_{\ell,v}) \ge \gamma(u) - \mathrm{osc}(\delta_\ell) > 0$. $\square$

*Pre-`FinalNorm` chord corollary:* Because `LayerNorm` projects the zero-mean vector $h^\circ = h - \bar{h}\mathbf{1}$ onto the sphere of radius $\sqrt{D}$ before applying diagonal affine gain $w_{\mathrm{ln}}$ and adaLN scale $(1 + s_{\mathrm{ada}})$, if $\|h^\circ\|_2 > 0$ and $\|\hat{h}^\circ\|_2 > 0$:
$$\left\| \mathrm{FinalNorm}(\hat{h}; \sigma_d) - \mathrm{FinalNorm}(h; \sigma_d) \right\|_2 \le \|w_{\mathrm{ln}} \odot (1 + s_{\mathrm{ada}})\|_{\infty} \cdot \frac{2\sqrt{D}}{\|h^\circ\|_2}\,\|\hat{h}^\circ - h^\circ\|_2.$$
This converts any pre-`FinalNorm` Coda reconstruction error into an exact, assumption-free Theorem 1 certificate — **only** at the Coda exit.

#### Theorem 2 (Recurrent Trajectory Distortion Bound — Conditional Bridge to Dark Fibers Proposition 3)

For the Core ($R_5^4$) and Prelude ($P_2$), the downstream map passes through nonlinear transformer blocks. Let $F_{d,r}$ denote the visit-$r$ frozen core map ($r \in \{1, 2, 3\}$) with local Lipschitz constant $L_r$ on a convex reachable tube $\mathcal{T}_d$ containing both the clean trajectory $\{s_{d,r}\}$ and its reconstruction $\{\hat{s}_{d,r}\}$, and let $q_d = W_{\mathrm{out}} \circ \mathrm{FinalNorm} \circ C_7$ have local Lipschitz constant $L_q$ on $\mathcal{T}_d$. Then:

1. **Single-visit insertion bound:** Reconstructing at visit $r \in \{0, 1, 2, 3\}$ and continuing through the remaining $3 - r$ frozen visits plus frozen Coda yields
   $$\|q_d(F_{d,3}\circ \cdots \circ F_{d,r+1}(\hat{s}_{d,r})) - q_d(s_{d,3})\| \le L_q \left(\prod_{j=r+1}^{3} L_j\right) \|\hat{s}_{d,r} - s_{d,r}\|.$$
2. **Trajectory commuting-square bound (Dark Fibers Proposition 3):** Defining the one-step commutation defect $\eta_r = \|F_{d,r}(\hat{s}_{d,r-1}) - \hat{s}_{d,r}\|$ for $r = 1, 2, 3$,
   $$\|q_d(s_{d,3}) - q_d(\hat{s}_{d,3})\| \le L_q \left( \|\hat{s}_{d,0} - s_{d,0}\| \prod_{j=1}^{3} L_j + \sum_{r=1}^{3} \eta_r \prod_{j=r+1}^{3} L_j \right).$$

*Proof.* Induction on $r$ using the triangle inequality: $e_r = \|s_{d,r} - \hat{s}_{d,r}\| \le \|F_{d,r}(s_{d,r-1}) - F_{d,r}(\hat{s}_{d,r-1})\| + \|F_{d,r}(\hat{s}_{d,r-1}) - \hat{s}_{d,r}\| \le L_r e_{r-1} + \eta_r$, followed by applying $L_q$ at $r = 3$. $\square$

**Explicit boundary of Tier I:** For nonlinear multi-layer networks ($R_5^4$ and $C_7$), worst-case global Lipschitz bounds $L_r, L_q$ are loose by orders of magnitude, and local Jacobian bounds hold only inside an unverified small tube around $s_{d,r}$. Therefore, **Theorem 2 is NOT a tight numerical worst-case certificate for Core or Prelude representations.** Rigorous numerical guarantees at Core and Prelude MUST be stated at Tier II (finite-sample distribution-free guarantees).

---

### Tier II — Finite-Sample Distribution-Free Statistical Guarantees (Split-Conformal & Selective Risk)

Let $\mathcal{D}_{\mathrm{cal}} = \{(\mathbf{S}_i, E_i)\}_{i=1}^{n_{\mathrm{cal}}}$ be an independent calibration split (strictly disjoint from representation fitting $\mathcal{D}_{\mathrm{train}}$ and sealed confirmation $\mathcal{D}_{\mathrm{test}}$), where $E_i = d_{\mathrm{behav}}(\mathbf{S}_i, \hat{\mathbf{S}}_i)$ is a declared independently observable behavioral distortion (e.g., $\mathrm{TV}(p, \hat{p})$, $\Delta_\infty$, or oracle-verdict flip indicator) and $\hat{\delta}_i = \hat{\delta}(\mathbf{S}_i, \hat{\mathbf{S}}_i)$ is a **read-only self-certificate** computed without downstream forward replay or oracle labels.

#### Theorem 3 (Split-Conformal Distortion Envelope & Exact Selective-Risk Bound)

Assume calibration items and a new test item $(\mathbf{S}_{\mathrm{new}}, E_{\mathrm{new}})$ are exchangeable (at the independent-item level, not the correlated token level!).

1. **Distribution-free conformal prediction bound:** Fit a monotone calibration map $\hat{\mu}(\hat{\delta})$ on $\mathcal{D}_{\mathrm{train}}$ (or use raw $\hat{\delta}$), compute residuals $r_i = E_i - \hat{\mu}(\hat{\delta}_i)$ on $\mathcal{D}_{\mathrm{cal}}$, and let $\hat{q}_{1-\alpha}$ be the $\lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil$-th order statistic of $\{r_i\}_{i=1}^{n_{\mathrm{cal}}}$. Then:
   $$1 - \alpha \;\le\; \mathbb{P}\!\left( E_{\mathrm{new}} \le \hat{\mu}(\hat{\delta}_{\mathrm{new}}) + \hat{q}_{1-\alpha} \right) \;\le\; 1 - \alpha + \frac{1}{n_{\mathrm{cal}} + 1}$$
   (upper bound assuming continuous residuals without ties).
2. **Selective acceptance certificate at declared distortion cap $\varepsilon$:** Define the acceptance rule $\mathbf{S} \in \mathcal{C}_\varepsilon \iff \hat{\mu}(\hat{\delta}(\mathbf{S})) + \hat{q}_{1-\alpha} \le \varepsilon$ (fixed strictly from $\mathcal{D}_{\mathrm{train}} \cup \mathcal{D}_{\mathrm{cal}}$ before inspecting $\mathcal{D}_{\mathrm{test}}$). Then:
   - The **unconditional miscoverage-and-accept probability** obeys $\mathbb{P}(E_{\mathrm{new}} > \varepsilon \text{ and } \mathbf{S}_{\mathrm{new}} \in \mathcal{C}_\varepsilon) \le \alpha$.
   - On $\mathcal{D}_{\mathrm{test}}$ of $n_{\mathrm{test}}$ independent items, letting $K_{\mathrm{acc}}$ be the accepted count and $K_{\mathrm{viol}}$ be accepted violations ($E > \varepsilon$), the exact Clopper–Pearson $(1-\beta)$ upper confidence bound $\mathrm{UCB}_{\mathrm{CP}}(K_{\mathrm{viol}}, K_{\mathrm{acc}}; \beta)$ bounds the selective failure rate $\mathbb{P}(E > \varepsilon \mid \mathbf{S} \in \mathcal{C}_\varepsilon)$ without Gaussian approximations.

**Crucial statistical unit rule:** Tokens and diffusion steps *within* a single prompt are correlated. Therefore, **item-level** conformal calibration and hypothesis tests MUST operate on **independent prompt/problem roots** (taking item-level max or mean distortion per root), never treating correlated tokens from the same prompt as i.i.d. samples!

---

### Tier III — Empirical Evidence Only (Not a Guarantee)

The following measurements are strictly empirical finite-sample evidence and must never be conflated with mathematical guarantees:
- Mean / median Euclidean NMSE, cosine similarity, explained variance, linear CKA, effective rank;
- Read-only linear probe AUROC / Brier score predicting oracle correctness or logit margin from stored codes $z$;
- Empirical worst-case distortion on a finite test split (which can always be exceeded on an unseen extreme input outside $\mathcal{C}_\varepsilon$);
- Cross-domain transfer of a conformal threshold calibrated on one task family to a shifted task family (where exchangeability breaks — though coverage drop $\mathrm{Cov}(\varepsilon) \downarrow$ provides an observable alarm rather than silent failure!).

### Summary Table: Epistemic Separation

| Claim | Epistemic Tier | Required Assumptions | Fails When |
| --- | --- | --- | --- |
| Post-`FinalNorm` Coda zero-flip when $\gamma(u) > 2\|W_{\mathcal{T}}\|_{2\to\infty}\|\hat{u}-u\|_2$ | **Tier I (Mathematical)** | Exact frozen linear head $W_{\mathrm{out}}$ | Never (deterministic identity) |
| Exact $\mathrm{TV}(p,\hat{p}) \le \frac{1}{2}\|\hat{\ell}-\ell\|_\infty$, $\mathrm{KL}(p\|\hat{p}) \le \frac{1}{2}\|\hat{\ell}-\ell\|_\infty^2$ | **Tier I (Mathematical)** | Exact softmax readout | Never (deterministic identity) |
| Core trajectory amplification $\le L_q \prod L_j \|\delta_r\|$ | **Tier I (Conditional)** | Verified Lipschitz constants on reachable tube $\mathcal{T}_d$ | Global $L$ is vacuous; nonlinear basin jump outside local tube |
| Split-conformal accept-and-violate rate $\le \alpha$ | **Tier II (Finite-sample PAC/Conformal)** | Independent item-level exchangeability between `cal` and `test` | Distribution shift across tasks/lengths (diagnosed by coverage/violation audit) |
| Average NMSE, CKA, probe AUROC, empirical $p_{95}$ | **Tier III (Empirical Evidence)** | Representative sample | Worst-case / tail inputs; anisotropic dark-fiber alignment |

---

## 6. Matched Measurement Arms and Storage / Cost Accounting

To prevent any arm from winning by hidden capacity, every arm is evaluated at **strictly matched serialized code bytes per token-trajectory** $B$ (and exact parameter + FLOP accounting is reported):

- **Single-site arms (Prelude $P_2$ exit, Coda $C_7$ exit; raw state $D = 2048$ in BF16 = $4096$ B):**
  - Top-$K$ SAE with dictionary size $M$, active count $k$: serialized code uses $k$ `uint16` indices ($2k$ B) + $k$ `bf16` values ($2k$ B) = **$4k$ bytes/token**.
  - Matched dense representation (PCA, BAE, Haar random projection): $d_z = 2k$ `bf16` coordinates = **$4k$ bytes/token** (exact byte parity!).
- **Trajectory-site arms (Core $R_5^4$, $R = 4$ visits; raw trajectory $4 \times 2048$ in BF16 = $16{,}384$ B):**
  - Ordinary Per-Visit Top-$K$ SAE ($k$ active atoms per visit $\times 4$ visits): $4 \times 4k = 16k$ bytes/token-trajectory.
  - Matched Core BAE, Joint-Trajectory PCA, Per-Visit PCA ($d_z/4$ per visit), and Equal-Capacity Random Control: $d_z = 8k$ `bf16` coordinates = **$16k$ bytes/token-trajectory** (exact byte parity!).
  - Matched Random-Dictionary Top-$K$ Sparse Control: fixed random unit-norm dictionary of identical $(M, k)$, exact **$16k$ bytes/token-trajectory**.

**Primary matched operating points:**
- **Tight budget ($B_{\mathrm{tight}}$):** $k = 16$ per visit $\iff 64\text{ B/visit} \iff \mathbf{256\text{ B/trajectory}}$ ($d_z = 128$ dense `bf16` dims for 4 visits, $64\times$ compression from $16{,}384$ B; $d_z = 32$ per single visit for Prelude/Coda).
- **Medium budget ($B_{\mathrm{med}}$):** $k = 32$ per visit $\iff 128\text{ B/visit} \iff \mathbf{512\text{ B/trajectory}}$ ($d_z = 256$ dense `bf16` dims for 4 visits, $32\times$ compression; $d_z = 64$ per single visit for Prelude/Coda).

---

## 7. Non-Circularity & Falsification Criteria

1. **Stage 1 Gate (Does Core differ from Prelude/Coda?):** Established *prior* to arm ranking by measuring stage-resolved norms, effective rank, cross-visit vs cross-diffusion variance decomposition, `loop_state_init="noise"` fork variance, activation kurtosis/sparsity, anisotropic downstream readout amplification, and cross-stage SAE transfer failure.
2. **No Oracle Leakage:** Representation models are trained strictly on `train` activations and frozen model geometry; conformal thresholds are calibrated strictly on `cal`; model/hyperparameter selection occurs strictly on `dev`; `sealed_confirm` is scored exactly once after preregistration lock.
3. **Symmetric Victory / Falsification Conditions:**
   - **Core BAE supported** only if, at matched code bytes on `sealed_confirm`, Core BAE beats Per-Visit SAE, PCA, and Random controls on primary behavioral distortion ($p_{95}$ / mean downstream TV & logit $\ell_\infty$, plus certified coverage at declared $\varepsilon$ without exceeding target miscoverage $\alpha$) after Holm–Bonferroni correction.
   - **Per-Visit SAE (Sparsity Hypothesis) supported** if Per-Visit SAE beats Core BAE and PCA on behavioral distortion or certified coverage at matched bytes.
   - **PCA (Euclidean Low-Rank Hypothesis) supported** if linear PCA matches or beats both BAE and SAE at lower parameter/FLOP cost.
   - **Null / Inconclusive** if differences fail paired item-level bootstrap/Wilcoxon significance after multiplicity correction, or if conformal calibration fails to hold on `sealed_confirm`.
