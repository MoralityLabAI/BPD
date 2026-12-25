# NIETZSCHE-KEY-02 Theory: Two-Clock Dynamics, Contraction, Constraint Satisfaction, and Verified Correction

**Study ID:** `NIETZSCHE-KEY-02 — Two Clocks, Verified Correction`  
**Commit-Pinned Anchors:**
- **NK-01 Frozen Report & Stability Atlas:** `MoralityLabAI/BPD @ 4bdb1def2cc6b7184e68131ccab95caa1918b1f3` (`research/nietzsche-key-01/REPORT.md`, `SPLITS_MANIFEST.json`, `receipts/stability_atlas.json`)
- **BLC-16 Energy Descent & False Consistency:** `MoralityLabAI/BPD @ 1b1b92b0dd49b9bfb941a6f0fbf4ea2cd75029ed` (`mechinterp/bpd/experiments/blc16/VERDICT.md`, `THEORY_NOTE.md`, `COUNTEREXAMPLES.md`)
- **Dark Fibers Causal Quotient:** `MoralityLabAI/BPD @ 6d3ca23a817095f38789751004594777f54cf7d8` (`papers/shared_weights_dark_fibers/CAUSAL_QUOTIENT_ARG03.md`)
- **Multivariate Assurance Frontier (`MAM-02`):** `MoralityLabAI/EvalMath` PR `#149` @ `dc5a0d28b731c2d25cfff02d5b08ec0062767577` (`docs/multivariate_assurance_maxima.md`)
- **Frozen Statistical Gate:** `MoralityLabAI/EvalMath @ 3f79deadc4aa94baecdbb49031e701ca63289d19` (`preflight.py`, Git blob `bc45006d675378ab963aae42dd3270939e25e150`)
- **Machine-Verified Proofs:** `lean/NietzscheKey02/MeasurementLimitation.lean` (Lean 4.35.0, zero `sorry`, zero custom axioms) & `src/verify_counterexamples.py`

---

## 1. Two-Clock Dynamical Description of Frozen Basil-1B ($P_2 R_5^4 C_7$)

`NIETZSCHE-KEY-01` established empirically on the frozen BF16 `Rhine-AI/basil-1b` checkpoint (`4a6f256d...`, `29` executed transformer blocks per forward pass from `14` physical layers) that internal hidden states evolve on **two geometrically distinct computational clocks** (`stability_atlas.json`):
- **Mean within-pass recurrent-clock stability** across visits $r \in \{0, 1, 2, 3\}$ at fixed denoising step: Linear CKA **`0.9853`**, cosine **`0.9909`**, with **`7.4×` monotonic contraction** of relative step displacement at `diff_t16` (`0.218 → 0.075 → 0.030`).
- **Mean across-diffusion-clock stability** across denoising steps $t \in \{0, 4, 8, 16, 24, 31\}$ at fixed visit: Linear CKA **`0.8535`**, cosine **`0.9321`**, with `prefill_last → diff_t8` dropping to `0.403` at `core_v3`.

Let an input problem root $x \in \mathcal{X}$ with fixed deterministic noise seed $\omega(x)$ induce a bivariate trajectory of pooled residual states
$$h_{r,t}(x) \in \mathbb{R}^d \qquad (d = 2048)$$
indexed by:
1. **Fast Recurrent Clock $r \in \{0, 1, \dots, R-1\}$** ($R = 4$): repeated applications of the weight-shared 5-layer recurrent core $R_5$ (`layers 2..6`, with `loop_input_injection = "prelude"`, `loop_iter_conditioning = false`, `loop_state_init = "noise"`, `loophole = true`) inside a *single* forward pass at fixed diffusion noise level $\sigma_t$:
   $$h_{r+1, t} = \Phi_t\!\left(h_{r, t},\, h_{\text{pre}, t}\right), \qquad r = 0, 1, 2,$$
   where $h_{\text{pre}, t} = P_2(x^{(t)}, \sigma_t)$ is the 2-layer prelude state and the 7-layer coda produces block logits $\ell_t = W_{\text{head}}\, C_7(h_{R-1, t})$.
2. **Slow Diffusion Clock $t \in \{\text{prefill}\} \cup \{0, 1, \dots, T-1\}$** ($T = 32$ per block): clean prompt prefill at $\sigma = 0$ followed by stepwise discrete uniform-state denoising updates (`stepwise_commit_k1`, block size `32`):
   $$x^{(t+1)} = \Psi_t\!\left(x^{(t)},\, \ell_t,\, \omega_t(x)\right), \qquad t = 0, \dots, T-1,$$
   emitting the final completion text $\hat{y}(x) \in \mathcal{Y}$ after at most `3` blocks (`96` new tokens).

### 1.1 Two-Clock Dynamical Observables

For any root $x$ and captured diffusion step $t$, define:
- **Recurrent-clock relative step displacement** at visit transition $r \to r+1$:
  $$d_{r \to r+1}(t) \;:=\; \frac{\|h_{r+1, t} - h_{r, t}\|_2}{\|h_{r, t}\|_2 + \varepsilon}.$$
- **Recurrent-clock contraction ratio and log-contraction rate (finite-horizon empirical Lyapunov contraction):**
  $$\gamma_{\text{rec}}(t) \;:=\; \frac{d_{2 \to 3}(t)}{d_{0 \to 1}(t) + \varepsilon}, \qquad \kappa_{\text{rec}}(t) \;:=\; -\log \gamma_{\text{rec}}(t) \;=\; \log\!\left(\frac{d_{0 \to 1}(t) + \varepsilon}{d_{2 \to 3}(t) + \varepsilon}\right).$$
  Larger $\kappa_{\text{rec}}(t) > 0$ (smaller $\gamma_{\text{rec}}(t) < 1$) denotes tighter contraction across the recurrent loop; $d_{2 \to 3}(t)$ is the terminal recurrent velocity.
- **Angular convergence and path straightness (recurrent clock):**
  $$1 - \cos(h_{2,t}, h_{3,t}), \qquad S_{\text{rec}}(t) \;:=\; \frac{\|h_{3,t} - h_{0,t}\|_2}{\sum_{r=0}^{2} \|h_{r+1,t} - h_{r,t}\|_2 + \varepsilon} \in [0, 1].$$
- **Diffusion-clock displacement and contraction** at fixed terminal visit $r = 3$:
  $$\delta_{t_a \to t_b}(r) \;:=\; \frac{\|h_{r, t_b} - h_{r, t_a}\|_2}{\|h_{r, t_a}\|_2 + \varepsilon}, \qquad \kappa_{\text{diff}}(r) \;:=\; \log\!\left(\frac{\delta_{t_0 \to t_4}(r) + \varepsilon}{\delta_{t_{24} \to t_{31}}(r) + \varepsilon}\right).$$
- **Cross-clock coupling observables:**
  $$\Delta_t \kappa_{\text{rec}} \;:=\; \kappa_{\text{rec}}(t_{31}) - \kappa_{\text{rec}}(t_0), \qquad \Delta_t \bar{p}_1 \;:=\; \bar{p}_1(t_{31}) - \bar{p}_1(t_0),$$
  measuring whether recurrent contraction sharpens as diffusion denoises, and how much open-position token confidence rises across Block 0.

---

## 2. Mathematical Trichotomy: State Contraction vs. Constraint Satisfaction vs. Exact Correctness

Directly extending `BLC-16`'s partition of energy descent, local constraint deficit $V_C$, and global solution verification (`1b1b92b0`, `THEORY_NOTE.md §2`) to two-clock recurrent diffusion models, we define three **strictly distinct** predicates on a root $x$ with trajectory $H(x) = \{h_{r,t}(x)\}$ and decoded output $\hat{y}(x)$:

1. **State Contraction ($\mathcal{S}_{\text{con}}(\gamma, t)$):** Pure internal dynamical convergence of the recurrent operator $\Phi_t$:
   $$H(x) \in \mathcal{S}_{\text{con}}(\gamma, t) \;\iff\; \forall r \in \{0, 1\},\; \|h_{r+2, t} - h_{r+1, t}\|_2 \le \gamma \|h_{r+1, t} - h_{r, t}\|_2 \quad (0 \le \gamma < 1).$$
   By the Banach contraction principle, $\mathcal{S}_{\text{con}}(\gamma, t)$ guarantees rapid geometric decay $\|h_{r+1, t} - h_{r, t}\| \le \gamma^r \|h_{1, t} - h_{0, t}\|$ toward *some* fixed point $h_t^* = \Phi_t(h_t^*, h_{\text{pre}, t})$ — **without constraining the semantic truth of $h_t^*$**.
2. **Symbolic Constraint Satisfaction ($\mathcal{C}_{\text{sym}}(x)$):** Gold-free structural, type, and local-rule predicates verified directly by an exact symbolic checker without access to the ground-truth answer $y^*(x)$:
   - **Format constraint** $C_{\text{fmt}}(\hat{y})$: well-formed `\boxed{...}` answer emitted within budget.
   - **Domain/action type constraint** $C_{\text{type}}(x, \hat{y})$: extracted answer lies in the legal symbolic vocabulary of $x$ (integer for `A1/A2`, 2-bit string $\in \{00, 01, 10, 11\}$ for `L1/L2`, legal relay action $\in \{\text{SAFE\_EXIT}, \text{MEASURE}, \text{SUBMIT}_{000\dots 111}\}$ for `S1`, legal vault action $\in \{\text{DISPATCH}, \text{HOLD}, \text{ESCALATE}, \text{QUARANTINE}\}$ for `S2`).
   - **Local sub-constraint** $C_{\text{sub}}(x, \hat{y})$: intermediate state / local precondition check (e.g., exact intermediate arithmetic step $u$ or $p$; intermediate logic variable $M$ or $H$; or locally feasible relay code consistent with `obs_b` and `ac_parity`).
   Combined gold-free constraint satisfaction is $C_{\text{sym}}(x, \hat{y}) := C_{\text{fmt}}(\hat{y}) \wedge C_{\text{type}}(x, \hat{y})$ (analogous to `BLC-15/16` $V_C = 0$).
3. **Exact Correctness ($\mathcal{G}(x)$):** Global semantic agreement checked by an independent exact symbolic oracle:
   $$\Phi_{\text{exact}}(x, \hat{y}) \;:=\; \mathbf{1}\!\left[\hat{y} = y^*(x)\right].$$

Because exact correctness requires legal domain semantics, $\mathcal{G}(x) \cap C_{\text{fmt}} \subseteq \mathcal{C}_{\text{sym}}(x)$, yielding a **four-class diagnostic partition** of every trajectory:

| Class | State Contraction $\mathcal{S}_{\text{con}}$ | Symbolic Constraints $\mathcal{C}_{\text{sym}}$ | Exact Correctness $\mathcal{G}$ | Operational Meaning |
|---|:---:|:---:|:---:|---|
| **I. True Resolution** | Strong | Satisfied | **True** | Contraction converges into a globally correct basin. |
| **II. False Consistency** | Strong | Satisfied (or format-valid) | **False** | **Premature lock-in / wrong-attractor stabilization** (e.g., Basil `S1` `\boxed{SAFE_EXIT}` shortcut). |
| **III. Unconverged / Diffuse Correct** | Weak | Satisfied (or fallback) | **True** | Correct resolution without tight early contraction. |
| **IV. Unconverged / Format Error** | Weak or Strong | Violated ($V_C > 0$) | **False** | Budget cutoff or illegal token (`S2` `ESALICATE`), catchable gold-free by $C_{\text{sym}}$. |

### 2.1 Theorem 1 (Measurement Limitation of Contraction Observables)

> **Theorem 1 (Non-Implication & Irreducible Fiber Error — formalized in Lean 4 as `contraction_does_not_imply_correctness`, `sharper_contraction_degrades_correctness`, and `contraction_observer_indistinguishable_on_dark_fiber`):**
>
> 1. *(Non-Sufficiency)* For every contraction factor $0 < \gamma < 1$, there exists a two-clock dynamical trajectory $H \in \mathcal{S}_{\text{con}}(\gamma, t)$ satisfying all gold-free local constraints $C_{\text{sym}} = 1$ whose exact correctness is $\Phi_{\text{exact}} = 0$ (Class II False Consistency).
> 2. *(Anti-Monotonicity under Basin Sharpening)* Tightening recurrent contraction ($\gamma_2 < \gamma_1 < 1$, strictly larger $\kappa_{\text{rec}}$ and strictly smaller terminal velocity $d_{2 \to 3}$) can strictly **degrade** exact correctness ($1 \to 0$) and strictly increase False-Consistency Rate ($0 \to 1$).
> 3. *(Quotient / Dark-Fiber Indistinguishability)* Let $\pi_{\text{con}}(H) = \bigl(\{\|h_{r,t}\|\}, \{d_{r \to r+1}(t)\}, \{\gamma_{\text{rec}}(t)\}, C_{\text{sym}}\bigr)$ be any pure contraction + magnitude + local-constraint observable vector. Because any orthogonal transformation $Q \in O(d)$ preserves all Euclidean norms, pairwise distances, inner products, and contraction ratios while permuting semantic readout hyperplanes, there exist trajectory pairs $(H^+, H^-)$ with $\pi_{\text{con}}(H^+) = \pi_{\text{con}}(H^-)$ yet $\Phi_{\text{exact}}(H^+) = 1 \ne 0 = \Phi_{\text{exact}}(H^-)$. Consequently, **any** deterministic observer $f(\pi_{\text{con}}(H))$ incurs error on at least one member of the pair (Bayes error $\ge \frac{1}{2}$ on balanced twins).
> 4. *(Aggregation Mirage / Simpson Reversal)* Even when contraction has zero or strictly **negative** association with exact correctness inside every task family $k \in \{1, \dots, K\}$, heterogeneous family base rates and family-level contraction shifts can induce an arbitrarily strong **positive** pooled correlation across families.

*Connection to `BLC-16` and Dark Fibers (`CAUSAL_QUOTIENT_ARG03.md`):* Just as `BLC-16` Theorem 1 proves that monotonic energy descent $E(z_{t+1}) < E(z_t)$ certifies progress **only** under unobservable Sublevel Soundness (H1), Theorem 1 proves that recurrent-clock contraction certifies correction **only** under an unobservable semantic alignment property of the fixed-point basins — because the contraction scalar quotients out the semantic fiber direction in $\mathbb{R}^d$.

### 2.2 Theorem 2 (Conditional Sufficiency — What *Would* Justify Contraction as a Correction Certificate)

> **Theorem 2 (Formalized in Lean 4 as `basin_soundness_implies_correctness_certificate`):**
>
> Recurrent-clock contraction at step $t$ certifies exact correctness (and justifies abstention on weak contraction) **if and only if** three extra structural conditions hold simultaneously on the task distribution:
> - **(H1) Basin-Correctness Soundness:** Every attracting fixed-point basin $B_\varepsilon(h_t^*)$ entered by a $\gamma$-contractive trajectory ($\gamma < 1$) lies strictly inside the verified solution set $\mathcal{G}(x)$ (i.e., zero Class II false-consistent attractors exist in the reachable basin set).
> - **(H2) Readout Lipschitz Margin Stability:** The coda-to-logit readout map $q_\theta$ has local Lipschitz constant $L_q$ satisfying $L_q \cdot \frac{\gamma}{1-\gamma} \|h_{r+1,t} - h_{r,t}\| < m(h_{r+1,t})$, where $m$ is the top-1 vs. runner-up logit margin, ensuring geometric convergence implies discrete token lock-in to the fixed point's decoded answer.
> - **(H3) Cross-Clock Synchronization:** The fast recurrent clock $r$ does not contract onto an incorrect token prior before the slow diffusion clock $t$ has denoised the conditioning block (`t_lock >= t_resolve`).

Because **(H1)** and **(H3)** cannot be certified from contraction trajectories alone without an external exact symbolic oracle, contraction observables can never serve as a standalone correctness certificate; they must earn empirical diagnostic value strictly **within task families** on top of ordinary controls (domain prior, output confidence, residual magnitude, visit index, shuffled-phase baseline).

---

## 3. Five Machine-Verified Constructive Counterexamples

Every counterexample below is constructively verified in exact arithmetic by `src/verify_counterexamples.py` (producing `receipts/counterexamples_verified.json`) and its core structural theorem is kernel-verified in Lean 4 (`lean/NietzscheKey02/MeasurementLimitation.lean`):

1. **`CE-NK02-A` — Wrong-Attractor Basin Sharpening (Contraction Improves $2\times \to 8\times$, Correctness Drops $1 \to 0$):**
   - Two linear contractive recurrent maps in $\mathbb{R}^2$ with identical initialization $h_0 = (1, 1)$ and readout $y = \mathbf{1}[h^{(1)} > 0]$ (exact solution $y^* = 1$):
     - Trajectory 1 converges to $h_{\text{good}}^* = (+2, 0)$ with $\gamma_1 = 1/2$ ($\kappa_1 = \log 2 \approx 0.693$, $d_{2\to 3} = 0.0625$): $\Phi_{\text{exact}} = 1$, $\text{FC} = 0$.
     - Trajectory 2 converges to locally format-valid wrong attractor $h_{\text{wrong}}^* = (-2, 0)$ with $\gamma_2 = 1/8$ ($\kappa_2 = \log 8 \approx 2.079$, $d_{2\to 3} = 0.0020$): **contraction improves $4\times$ in ratio ($3\times$ in $\kappa$)**, terminal velocity drops **$32\times$**, yet exact correctness collapses $1 \to 0$ and False Consistency jumps $0 \to 1$.
2. **`CE-NK02-B` — Dark-Fiber / Contraction-Quotient Indistinguishability:**
   - Isometric reflection $Q = \operatorname{diag}(-1, 1) \in O(2)$ maps a true-resolution trajectory $H^+$ (fixed point $(+2, 0)$, $\gamma = 1/4$) to a false-consistent twin $H^- = Q H^+$ (fixed point $(-2, 0)$, $\gamma = 1/4$).
   - **Exact invariance:** $\|h_r^+\| = \|h_r^-\|$, $d_{r \to r+1}^+ = d_{r \to r+1}^-$, $\kappa_{\text{rec}}^+ = \kappa_{\text{rec}}^-$, $S_{\text{rec}}^+ = S_{\text{rec}}^-$, and $C_{\text{sym}}^+ = C_{\text{sym}}^- = 1$ at every visit $r$, yet $\Phi_{\text{exact}}^+ = 1 \ne 0 = \Phi_{\text{exact}}^-$. Any contraction-only observer has irreducible error $50\%$ on the balanced twin pair.
3. **`CE-NK02-C` — Two-Clock Premature Lock-In (Fast Recurrent Clock Captures Noisy Early Diffusion State):**
   - Models a two-clock relay/storyworld puzzle where true optimal action is `MEASURE`, but early diffusion noise at $t = 0$ biases the prelude toward default safe token `SAFE_EXIT` (locally legal, $C_{\text{sym}} = 1$). Fast recurrent clock contracts at $\gamma_r = 1/4$ (`16×` across 2 steps) into the `SAFE_EXIT` fixed point already at $t = 0$, driving Block-0 open probability $0.65 \to 0.97$ across $t = 0 \to 31$ with $0\%$ semantic resolution (`FC = 1.0`). Directly mirrors Basil's empirical behavior on `S1_storyworld_relay` (`t0 -> t31 p1 = 0.605 -> 0.945`, `FC_sym = 41.7%–53.1%`, wrong traces contracting *more* strongly than right traces!).
4. **`CE-NK02-D` — Simpson's-Paradox Domain-Difficulty Aggregation Mirage:**
   - Exact finite 2-family dataset ($n = 40$ roots):
     - Family A (easy arithmetic-like): Low-contraction `9/10` (`90%`) correct vs. High-contraction `8/10` (`80%`) correct (**`-10 pp` within-family**).
     - Family B (hard storyworld-like): Low-contraction `3/15` (`20%`) correct vs. High-contraction `0/5` (`0%`) correct (**`-20 pp` within-family**).
     - **Pooled aggregate:** High-contraction `8/15` (`53.3%`) > Low-contraction `12/25` (`48.0%`) (**`+5.3 pp` spurious positive pooled effect**, reversing the sign of **both** families!).
   - Directly explains why `dev_unseen_72` pooled `diff_t16` contraction showed `AUROC = 0.909` despite zero/negative within-family correlation.
5. **`CE-NK02-E` — Exact Symbolic Constraint-Satisfaction vs. Global-Correctness Gap (Fictional State Tracking & Constraint Puzzles):**
   - Exact finite witnesses constructed directly from Basil's symbolic domains:
     - *Fictional State Tracking (`S1` relay instance):* `permit = 1`, `support_size = 2`, expected value of `MEASURE` (`+8`) exceeds `SAFE_EXIT` (`+3`), yet outputting `\boxed{SAFE_EXIT}` satisfies `C_fmt = 1`, `C_type = 1`, `C_sub = 1` (locally legal action!) with `exact = 0` (`FC_sym = 1`).
     - *Constraint Puzzle (`L1` 2-bit logic chain):* Intermediate gate `M = 1` is computed accurately (`C_sub = 1`) and output `\boxed{10}` is a legal 2-bit string (`C_fmt = 1`, `C_type = 1`), yet final gate inversion flips `Y` (`gold = 11`), yielding `exact = 0` (`FC_sym = 1`).

---

## 4. Operational Consequence for Empirical Testing (`MAM-02` & `EvalMath`)

Under `EvalMath MAM-02` (`dc5a0d28`, §7.2–7.4) and `BLC-16` (`1b1b92b0`), we evaluate contraction strictly on **root-disjoint development splits** (`cal_96` calibration/fit only → zero-refit `dev_seen_72` and `dev_unseen_72`; `NK-01` confirmation splits `confirm_seen_72` and `confirm_unseen_72` strictly sealed and untouched):
1. **Within-family first:** Every contraction metric is evaluated strictly *within* each task family (`A1`, `L1`, `S1`, `A2`, `S2`) and family-demeaned with truncation covariates before any aggregate summary is inspected.
2. **Incremental complementarity over all 5 controls:** Contraction must add statistically qualified explanatory power over `ctrl_domain_prior`, `ctrl_output_confidence`, `ctrl_residual_magnitude`, `ctrl_visit_index`, and `ctrl_shuffled_phase` (both post-fit and independently refitted SUB-06).
3. **Separate multidimensional accounting (`MAM-02`):** Report paired root-level uncertainty (simultaneous Bonferroni-adjusted paired bootstrap intervals + exact sign tests + Holm-Bonferroni $p$-values), **False-Consistency Rate (FCR)**, **abstention risk-coverage**, and **full measurement cost** separately — never collapsing them into a single arbitrary scalar or a latent-reconstruction headline.
