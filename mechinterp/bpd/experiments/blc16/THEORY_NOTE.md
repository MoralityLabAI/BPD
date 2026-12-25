# BLC-16 Theory Note: Energy Descent, Constraint Deficit, and False Consistency

**Study ID:** `BLC-16`  
**Workstream:** Bidirectional Latent Compactification (`MoralityLabAI/BPD`)  
**Commit-Pinned Foundations:**
- **BLC-15 Starting Point:** `MoralityLabAI/BPD @ 31e5f577ef8c9a106d24741989dbd93d6536c25f` (`mechinterp/bpd/experiments/blc15/THEORY_NOTE.md`, `VERDICT.md`)
- **Energy-Based Reasoners (EBR):** Chen, Gladstone, Li, Ji & Du, *Energy-Based Reasoners: Your Recurrent Reasoner Should Be an Energy-Based Model*, `arXiv:2611.08977v1` (2026-11-06), `energy-based-reasoners.github.io`, reference codebase `wwillchen/ebr @ 5036bda850a3db12f0db381935d1a4cbbfda9c30`, Hugging Face checkpoints `wxingxu/ebr` (`sudoku-extreme/sudoku.pth`, `graph-coloring/gc10.pth`)
- **Multi-Objective Frontier Standard (`MAM-02`):** `MoralityLabAI/EvalMath` PR `#149` @ `dc5a0d28b731c2d25cfff02d5b08ec0062767577` (`docs/multivariate_assurance_maxima.md`)
- **Statistical Gate:** Pinned `EvalMath` (`preflight.py`, Git blob `bc45006d675378ab963aae42dd3270939e25e150`)
- **Scope Boundary:** Strictly non-overlapping with *Nietzsche's Key* (BLC studies *computational consistency, progress certification, and diagnostic complementarity*; Nietzsche's Key studies *cross-visit representation stability*). Preserves all `BLC-15` negative results intact.

---

## 1. Central Question

`BLC-15` established that a frozen model's step-$t$ error partitions exhaustively into missing-constraint error $V_C(t)$ (externalizable by exact indicator projection $\Pi_C$) and locally consistent yet globally incorrect **dark sub-fiber error** $\Delta_{\text{FC}}(t)$ (unreachable by local $C$), explaining why `BLC-14`'s `m1` projection aided a weak CPU RNN (`V_{m1} = 27.7%`) yet yielded `+0.0000` on mature frozen 7M Attention-TRMs (`V_{m1} = 0.0%`).

**Energy-Based Reasoners (EBR)** (`arXiv:2611.08977`) propose a distinct recurrent paradigm: instead of predicting $z_{t+1} = f_\theta(z_t, x)$ directly, EBR learns a scalar energy $E_\theta(z; x) = \sum_{i=1}^N \phi(e_i(h_i))$ over latent states $z \in \mathcal{M} = \{z \in \mathbb{R}^{N \times d} : \mathrm{RMS}(z) = 1\}$ and updates via projected Riemannian (Langevin) descent:
$$z_{t+1} = \Pi_{\mathcal{M}}\!\left(z_t - \alpha \nabla_z E_\theta(z_t; x) + \sigma_t \xi_t\right),$$
using the tangential gradient norm $\|\nabla_{\mathcal{M}} E_\theta(z_t; x)\| < \tau$ (and relative state move residual $r_n = \frac{1}{H}\sum \|z_t - z_{t-1}\| / \|z_{t-1}\|$ during training) for adaptive stopping and the terminal energy $E_\theta(z_T; x)$ for best-of-$N$ candidate selection without an external verifier.

`BLC-16` asks:

> **When does decreasing a learned scalar energy $E_\theta(z_t; x)$ certify progress toward an independently verified solution $\mathcal{Y}^*(x)$, when does it merely produce a stable incorrect attractor (false consistency), and does learned energy / energy descent supply complementary diagnostic information beyond `BLC-15`'s constraint deficit $V_C$, output confidence, simple residual norms, and visit index?**

---

## 2. Formal Distinction: Energy Descent, Constraint Satisfaction, and Correctness

Let $x \in \mathcal{X}$ be a public combinatorial/logic instance (Sudoku, Latin square, or Graph Coloring) with:
- Discrete output space $\mathcal{Y}$, readout map $q_\theta : \mathcal{M} \to \Delta(\mathcal{Y})$, $p_t = q_\theta(z_t)$, decoded assignment $\hat{y}_t = \arg\max q_\theta(z_t)$;
- Independently verified **sound local constraint** $C$: $x \mapsto S_C(x) \subseteq \mathcal{Y}$ (e.g., 1-hop given peer exclusion `m1` or anchor-neighbor exclusion), with gold-free violation deficit $V_C(z_t) = \mathbb{P}_{\text{cells}}(\hat{y}_t \notin S_C(x))$ and soft illegal mass $\mu_{\text{viol}}(z_t) = 1 - p_t(S_C(x))$;
- Independently verified **exact global solution set** $\mathcal{Y}^*(x) \subseteq S_C(x)$ checked by a sound exact symbolic verifier $\Phi_{\text{exact}}(x, \hat{y}) = \mathbf{1}[\hat{y} \in \mathcal{Y}^*(x)]$ (unique solution for Sudoku/Latin squares; all proper 3-colorings for multi-solution Graph Coloring).

Define three **strictly distinct** regions of the latent manifold $\mathcal{M}$:

1. **Learned Low-Energy Stationary Set (Attractor Set):**
   $$\mathcal{A}_\theta(\eta, \tau; x) \;\equiv\; \bigl\{z \in \mathcal{M} : E_\theta(z; x) \le \eta \;\wedge\; \|\nabla_{\mathcal{M}} E_\theta(z; x)\| \le \tau\bigr\}.$$
2. **Locally Constraint-Consistent Set (`BLC-15` Zero-Deficit Fiber):**
   $$\mathcal{C}_C(x) \;\equiv\; \bigl\{z \in \mathcal{M} : V_C(z) = 0\bigr\}.$$
3. **Independently Verified Global Solution Set:**
   $$\mathcal{G}(x) \;\equiv\; \bigl\{z \in \mathcal{M} : \Phi_{\text{exact}}(x, \hat{y}(z)) = 1\bigr\} \;\subseteq\; \mathcal{C}_C(x).$$

### Definition 1 (Four-Way Partition of Latent Reasoning States)

Every latent state $z_t \in \mathcal{M}$ belongs to exactly one of four mutually exclusive classes:

| Class | Formal Condition | Observable via $E_\theta$ / $r_t$? | Observable via Local $V_C$? | Ground Truth $\Phi_{\text{exact}}$ |
|---|---|---|---|---|
| **I. Genuine Solution Attractor** | $z_t \in \mathcal{G}(x) \cap \mathcal{A}_\theta$ | Low $E_\theta$, small $\|\nabla_{\mathcal{M}} E_\theta\|, r_t$ | $V_C = 0$ | **Solved (`1`)** |
| **II. Spurious Consistent Attractor (False-Consistency Trap)** | $z_t \in (\mathcal{C}_C(x) \setminus \mathcal{G}(x)) \cap \mathcal{A}_\theta$ | **Low $E_\theta$, small $\|\nabla_{\mathcal{M}} E_\theta\|, r_t$** | **$V_C = 0$** | **Wrong (`0`), $\Delta_{\text{FC}} > 0$** |
| **III. Spurious Violating Attractor** | $z_t \in (\mathcal{M} \setminus \mathcal{C}_C(x)) \cap \mathcal{A}_\theta$ | Low $E_\theta$, small $\|\nabla_{\mathcal{M}} E_\theta\|, r_t$ | **$V_C > 0$ (refuted!)** | **Wrong (`0`)** |
| **IV. Unconverged / Transient State** | $z_t \notin \mathcal{A}_\theta$ | Large $\|\nabla_{\mathcal{M}} E_\theta\|$ or $r_t$ | $V_C \ge 0$ | Unsettled (`0` or `1`) |

Notice the structural asymmetry: **Class III** (low-energy attractors that violate local constraints) is **100% refutable without gold labels** by `BLC-15`'s $V_C > 0$, whereas **Class II** (low-energy attractors inside $\mathcal{C}_C \setminus \mathcal{G}$) deceives **both** local $V_C$ and stationary-gradient stopping ($\|\nabla_{\mathcal{M}} E_\theta\| < \tau$), and can only be separated from Class I if either (a) the learned energy $E_\theta$ satisfies a strict sublevel separation gap below every Class II basin, or (b) an exact global symbolic verifier $\Phi_{\text{exact}}$ checks the complete board/graph!

---

## 3. Main Theoretical Results

### Theorem 1 (Non-Identifiability of Solution Progress from Monotonic Energy Descent Alone)

Let $E_\theta(\cdot; x) : \mathcal{M} \to \mathbb{R}$ be $C^2$ and $L$-smooth on compact $\mathcal{M}$, updated by deterministic Riemannian projected gradient descent $z_{t+1} = \Pi_{\mathcal{M}}(z_t - \alpha \nabla_z E_\theta(z_t; x))$ with step size $\alpha \in (0, 1/L]$. Then:

1. **Descent guarantees stationarity, not correctness:** For every initialization $z_0 \in \mathcal{M}$, $E_\theta(z_{t+1}; x) \le E_\theta(z_t; x) - \frac{\alpha}{2}\|\nabla_{\mathcal{M}} E_\theta(z_t; x)\|^2$ and $\lim_{t \to \infty} \|\nabla_{\mathcal{M}} E_\theta(z_t; x)\| = 0$. However, whenever $E_\theta(\cdot; x)$ possesses any strict local minimum $z_{\text{bad}} \in \mathcal{C}_C(x) \setminus \mathcal{G}(x)$ (i.e., $\nabla_{\mathcal{M}} E_\theta(z_{\text{bad}}; x) = 0$ and $\nabla_{\mathcal{M}}^2 E_\theta(z_{\text{bad}}; x) \succ 0$), there exists an open basin of attraction $\mathcal{B}(z_{\text{bad}}) \subset \mathcal{M}$ of positive measure such that every trajectory initialized in $\mathcal{B}(z_{\text{bad}})$ exhibits **strictly monotonic energy descent** ($E_\theta(z_{t+1}; x) < E_\theta(z_t; x)$), **exponentially vanishing gradient norm and step residual** ($\|\nabla_{\mathcal{M}} E_\theta(z_t; x)\| \to 0$, $r_t \to 0$), **local constraint satisfaction** ($V_C(z_t) = 0$), and **persistent false consistency** ($\Phi_{\text{exact}}(x, \hat{y}_t) = 0$ for all $t \ge 0$).
2. **Invariance to arbitrary cross-instance energy shifts:** Replacing $E_\theta(z; x)$ by $\tilde{E}_\theta(z; x) = E_\theta(z; x) + c(x)$ for any function $c : \mathcal{X} \to \mathbb{R}$ leaves $\nabla_z E_\theta$, all descent trajectories $\{z_t\}$, all gradient norms $\|\nabla_{\mathcal{M}} E_\theta\|$, and all within-instance best-of-$N$ rankings **byte-identical**, while scrambling cross-instance energy ordering arbitrarily. Hence no global scalar energy threshold $\eta$ is identifiable from descent dynamics alone.
3. **Training-objective limit of convergence supervision:** EBR's convergence loss $\mathcal{L}_{\text{conv}} = \mathrm{BCE}(\sigma((\delta - r_n)/\kappa), \mathbf{1}[\hat{y}_n = y^*])$ (`arXiv:2611.08977` Eq. 5) penalizes observed incorrect fixed points on the training distribution, but imposes **zero structural guarantee** against unvisited Class II basins on harder/stalled test instances or multi-solution/OOD inputs.

*Proof.* Compactness of $\mathcal{M}$ and $L$-smoothness yield the standard descent lemma; strict positive-definiteness of the Riemannian Hessian $\nabla_{\mathcal{M}}^2 E_\theta(z_{\text{bad}}; x) \succ 0$ implies local exponential asymptotic stability of $z_{\text{bad}}$ under projected gradient descent for $\alpha \in (0, 1/L]$, giving a nonempty open basin $\mathcal{B}(z_{\text{bad}})$ on which $E_\theta$ decreases strictly along every non-stationary iterate while $\hat{y}(z_t) \to \hat{y}(z_{\text{bad}}) \in S_C(x) \setminus \mathcal{Y}^*(x)$ (continuity of $q_\theta$ on the open decoding cell of $\hat{y}(z_{\text{bad}})$). Part (2) follows directly from $\nabla_z(E_\theta(z; x) + c(x)) \equiv \nabla_z E_\theta(z; x)$. $\square$

---

### Theorem 2 (Sufficient Conditions for a Valid Energy Progress Certificate — and Explicit Epistemic Limits)

Suppose $E_\theta(\cdot; x) : \mathcal{M} \to \mathbb{R}$ is $L$-smooth on compact $\mathcal{M}$ and satisfies three explicit conditions on the reachable sublevel set $\Omega_0(x) = \{z \in \mathcal{M} : E_\theta(z; x) \le E_\theta(z_0; x)\}$:

- **(H1 — Sublevel Soundness / Positive Separation Gap):** There exists a threshold $E^*(x)$ and strict gap $\gamma_{\text{sep}}(x) > 0$ such that
  $$\sup_{z \in \mathcal{G}_{\text{min}}(x)} E_\theta(z; x) \;\le\; E^*(x) \;<\; E^*(x) + \gamma_{\text{sep}}(x) \;\le\; \inf_{z \in \Omega_0(x) \setminus \mathcal{G}(x)} E_\theta(z; x).$$
- **(H2 — Riemannian Polyak–Łojasiewicz (PL) Condition Outside $\mathcal{G}(x)$):** There exists $\mu(x) > 0$ such that for all $z \in \Omega_0(x) \setminus \mathcal{G}(x)$,
  $$\frac{1}{2}\,\|\nabla_{\mathcal{M}} E_\theta(z; x)\|^2 \;\ge\; \mu(x)\,\bigl(E_\theta(z; x) - E_{\min}(x)\bigr),$$
  where $E_{\min}(x) = \inf_{z \in \mathcal{M}} E_\theta(z; x) \le E^*(x)$. (In particular, $\Omega_0(x) \setminus \mathcal{G}(x)$ contains **no** stationary points—ruling out all Class II and Class III spurious attractors!)
- **(H3 — Sufficient-Decrease Descent Step):** The update obeys $E_\theta(z_{t+1}; x) \le E_\theta(z_t; x) - \frac{\alpha}{2}\|\nabla_{\mathcal{M}} E_\theta(z_t; x)\|^2$ with $0 < \alpha \le 1/L$ (note: Langevin noise $\sigma_t > 0$ breaks deterministic monotonicity and requires expected-descent / escape-time bounds instead).

**Conclusion (Valid Progress Certificate):** Under **(H1)+(H2)+(H3)**, every energy drop $\Delta E_t = E_\theta(z_t; x) - E_\theta(z_{t+1}; x) > 0$ strictly contracts the energy excess above $E_{\min}(x)$:
$$E_\theta(z_t; x) - E_{\min}(x) \;\le\; \bigl(1 - \alpha \mu(x)\bigr)^t \bigl(E_\theta(z_0; x) - E_{\min}(x)\bigr),$$
and the trajectory is **certified to enter the verified solution set $\mathcal{G}(x)$** in at most
$$T^*(x) \;\le\; \left\lceil \frac{1}{\alpha \mu(x)} \log\!\frac{E_\theta(z_0; x) - E_{\min}(x)}{\gamma_{\text{sep}}(x)} \right\rceil$$
steps. Moreover, the observable stopping rule $\|\nabla_{\mathcal{M}} E_\theta(z_t; x)\| < \sqrt{2 \mu(x) \gamma_{\text{sep}}(x)}$ becomes a **sound certificate of correctness** ($\hat{y}(z_t) \in \mathcal{Y}^*(x)$)!

*Proof.* By (H2) and (H3), as long as $z_t \notin \mathcal{G}(x)$,
$$E_\theta(z_{t+1}; x) - E_{\min}(x) \le \bigl(E_\theta(z_t; x) - E_{\min}(x)\bigr) - \frac{\alpha}{2}\|\nabla_{\mathcal{M}} E_\theta(z_t; x)\|^2 \le (1 - \alpha\mu(x))\bigl(E_\theta(z_t; x) - E_{\min}(x)\bigr).$$
Once $E_\theta(z_t; x) - E_{\min}(x) < \gamma_{\text{sep}}(x)$, we have $E_\theta(z_t; x) < E_{\min}(x) + \gamma_{\text{sep}}(x) \le E^*(x) + \gamma_{\text{sep}}(x)$, which by (H1) forces $z_t \in \mathcal{G}(x)$. Likewise, if $\|\nabla_{\mathcal{M}} E_\theta(z_t; x)\| < \sqrt{2\mu(x)\gamma_{\text{sep}}(x)}$ and $z_t \notin \mathcal{G}(x)$, (H2) gives $E_\theta(z_t; x) - E_{\min}(x) < \gamma_{\text{sep}}(x)$, contradicting (H1). $\square$

**Explicit Assumptions and Epistemic Limits (Why Learned Energies Alone Cannot Certify):**
1. **Uncheckability of (H1) & (H2) on unseen $x$:** For any neural $E_\theta$ on a fresh test puzzle $x$, neither $E^*(x)$, $\gamma_{\text{sep}}(x) > 0$, nor $\mu(x) > 0$ can be verified from $E_\theta$ alone without checking all critical points on $\mathcal{M}$.
2. **Failure under non-positive energy heads:** As EBR Appendix A.1 itself reports on Maze-Hard, an unconstrained linear per-cell energy head (`energy_cell_activation: linear`) can assign lower energy to longer wrong detours than shortest valid paths—directly violating **(H1)** ($\gamma_{\text{sep}}(x) < 0$)!
3. **Failure under stochastic Langevin updates ($\sigma_t > 0$):** EBR uses cosine-scheduled noise $\sigma_t > 0$ during inference (`noise_scale = 0.05`) specifically to escape spurious basins (when (H2) fails), which trades deterministic descent (H3) for stochastic exploration.
4. **Role of Independent Exact Symbolic Verification ($\Phi_{\text{exact}}$):** On NP-verifiable CSPs (Sudoku, Latin squares, Graph Coloring), checking $\Phi_{\text{exact}}(x, \hat{y}_t) = 1$ requires $O(|E|)$ operations (`< 0.1 ms` cold!) and provides a **strictly sound, assumption-free certificate** with `0.0%` false-consistency error—eliminating reliance on uncheckable (H1)/(H2) for final acceptance/selection whenever an exact verifier exists!

---

### Corollary 2.1 (Testable Empirical Question: Diagnostic Complementarity Inside Unverified Trajectories)

Where exact global verification is either withheld (testing internal representation fidelity) or evaluated *mid-trajectory* before a complete solution is achieved, `BLC-16` isolates the clean empirical question:

> **Does learned energy / energy change $(E_t, \Delta E_t, \|\nabla_{\mathcal{M}} E_t\|)$ and/or `BLC-15` constraint deficit $(V_C(t), \mu_{\text{viol}}(t))$ add out-of-sample diagnostic value for separating genuinely solved / correct states from low-energy wrong states *beyond* the ordinary baseline observables $\mathbf{b}_t = (\text{output confidence: top1, margin, entropy};\; \text{step residual norm } r_t;\; \text{visit index } t)$?**

To prevent leakage and p-hacking, we evaluate strictly out-of-sample (fit diagnostic logistic probes ONLY on development roots, freeze weights, evaluate on unseen independent roots — **zero refitting on evaluation/confirmation roots!**) and compare:
- `base`: output confidence + simple step residual norm + visit index $\mathbf{b}_t$
- `base + blc15`: $\mathbf{b}_t$ + gold-free `BLC-15` constraint deficit $(V_C, \mu_{\text{viol}}, \Delta \mathrm{NLL}_{\text{th}})$
- `base + energy`: $\mathbf{b}_t$ + learned energy observables $(E_t, \Delta E_t, \|\nabla_{\mathcal{M}} E_t\|)$
- `base + blc15 + energy` (joint diagnostic)
- **`base + shuffled_energy`** (instance-permuted energy control preserving exact marginal energy distribution)
- **`base + matched_random`** (dimension-matched Gaussian random control)

---

## 4. `MAM-02` Multi-Objective Frontier & `EvalMath` Protocol

Applying **`MAM-02`** (`MoralityLabAI/EvalMath` PR `#149` @ `dc5a0d28b731c2d25cfff02d5b08ec0062767577`, §7.1–§7.5), `BLC-16` rejects single-scalar or binary winner tables and reports every reasoning/selection/halting policy $m$ as a **3D frontier vector** oriented upward:
$$F(m) \;=\; \Bigl(\underbrace{U(m)}_{\text{Verified Solution Rate } \uparrow},\;\; \underbrace{1 - \Delta_{\text{FC}}(m)}_{\text{1 - False-Consistency Error } \uparrow},\;\; \underbrace{-C_{\text{complete}}(m)}_{\text{Neg. Complete Compute Cost (ms) } \uparrow}\Bigr),$$
paired with:
1. **Explicit Complete Cost Accounting:** Both **cold ($Q = 1$)** and **amortized ($Q \in \{1, 16, 64, 1024\}$)** complete costs, explicitly separating model inference runtime from external verifier build & lookup cost (`MAM-02` §7.4).
2. **Simultaneous Paired Difference Intervals across Independent Roots:** For every neighbor pair $(y, x)$ in declared admissible neighborhood $N(x)$ (one-step recipe change: e.g., switching selection/halting/verifier rule or model class at declared budgets), compute simultaneous Bonferroni-adjusted root-bootstrap intervals $[L_j(y, x), H_j(y, x)]$ for $F_j(y) - F_j(x)$ across $N \ge 59$ independent roots (`MAM-02` §7.3):
   - **Certified dominance ($y \succ_{\text{cert}} x$):** $\forall j,\, L_j(y, x) \ge 0$ and $\exists j,\, L_j(y, x) > 0$ (never inferring equivalence from overlapping intervals!).
   - **Local vs. global Pareto nondominance:** Explicitly distinguish observed neighborhood nondominance from global nondominance over the full declared candidate set.
3. **Hard Feasibility Floors & Calibration:** Report ECE (Expected Calibration Error), Brier score, independent-root count $N$, and hard validity flags alongside the frontier.
4. **Frozen `EvalMath` Preflight & `CLV-01` Claim-Local Ledger:** Run pinned `evalmath_preflight.py --strict --report` on all diagnostic complementarity contrasts (`base + energy` vs. `base`, `base + blc15` vs. `base`, `base + blc15 + energy` vs. `base + blc15`, each against `shuffled_energy` and `matched_random` sham distributions), keeping `confirmation_authorized = false` and sealed cohorts strictly untouched.
