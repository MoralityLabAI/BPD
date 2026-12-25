# BLC-15 Theory Note: Conditional Value of Bidirectional Constraints

**Study ID:** `BLC-15`  
**Starting Point:** `BLC-14 @ 28c3622bd5fbab79b78f80a9215fdf10e9624dba` (`mechinterp/bpd/experiments/blc14`)  
**Observability Foundation:** Dark Fibers (`papers/shared_weights_dark_fibers/CAUSAL_QUOTIENT_ARG03.md`)  
**Statistical Gate:** Frozen `EvalMath` (`MoralityLabAI/EvalMath`, pinned `preflight.py` Git blob `bc45006d675378ab963aae42dd3270939e25e150`)  
**Scope Boundary:** Strictly non-overlapping with *Nietzsche's Key* (BLC studies *computational consistency and conditional constraint invocation*; Nietzsche's Key studies *cross-visit representation stability*).

---

## 1. Problem Reframing: From Universal BLC to Missing-Constraint Correction

`BLC-14` established a sharp empirical split on benign 9×9 Sudoku:
- On a weak frozen recurrent network (`TiedSudoku9RNN`, `27.6%` competence, `27.7%` 1-hop given-peer violations), exact sub-fiber projection onto the 1-hop peer-legal mask (`m1`) delivered `+11.77 pp` over `forward_only` (`39.36%` vs. `27.59%`), `+4.08 pp` over `backward_only` (`35.28%`), and `+20.03 pp` over `shuffled`, clearing EvalMath's calibrated 95/95 sham floor (`9.80 pp`).
- On two mature frozen 7M Attention-TRMs (`gaoxin492`, `yagizdevre`), the exact same `m1` projection delivered **`+0.0000`** (`0/72` wins) at the same step and **lost** by `-0.40 pp` to `-12.04 pp` against spending one additional native forward ACT step—because both mature TRMs already satisfied 1-hop given peer legality on `99.97%–100.00%` of empty cells by outer step `1`.

`BLC-15` resolves this split theoretically and operationally. Rather than treating bidirectional constraints as a universal upgrade to recurrent reasoning, we formalize BLC as a **conditional mechanism for correcting missing constraints** and derive an exact, **gold-free** mathematical criterion for when invoking an external constraint $C$ adds value beyond the frozen model's observable state and outperforms simpler methods (`forward_only`, `backward_only`, and `exact_symbolic_verifier`) at identical total computation.

---

## 2. Exact Mathematical Conditions for Conditional Constraint Value

Let $M$ be a **frozen** recurrent model operating on public task instance $x \in \mathcal{X}$ with unique ground-truth answer $y^*(x) \in \mathcal{Y}$ (finite discrete output space). At recurrent step $s$, $M$ produces an observable probability distribution $p_s(\cdot \mid x) \in \Delta(\mathcal{Y})$ and top-1 prediction $\hat{y}_s = \arg\max_{y \in \mathcal{Y}} p_s(y \mid x)$.

### Definition 1 (Sound Verified Constraint and Exact Sub-Fiber Projection)

An independently verified constraint $C$ is a deterministic, gold-free map $x \mapsto S_C(x) \subseteq \mathcal{Y}$ (or consistency predicate $\Phi_C(x, y) = \mathbf{1}[y \in S_C(x)]$) satisfying **soundness**:
$$y^*(x) \in S_C(x) \quad \text{for every valid instance } x, \qquad m_C(x) \equiv |S_C(x)| \ge 1.$$
The **exact indicator sub-fiber projection** $\Pi_C$ maps $p_s(\cdot \mid x)$ to the constraint-conditioned distribution
$$\tilde{p}_s(y \mid x) = \begin{cases}
\dfrac{p_s(y \mid x)\,\mathbf{1}[y \in S_C(x)]}{p_s(S_C(x) \mid x)}, & p_s(S_C(x) \mid x) > 0, \\[8pt]
\dfrac{\mathbf{1}[y \in S_C(x)]}{|S_C(x)|}, & p_s(S_C(x) \mid x) = 0,
\end{cases}$$
with top-1 projected prediction $\hat{y}_s^C = \arg\max_{y \in S_C(x)} \tilde{p}_s(y \mid x)$.

### Definition 2 (Gold-Free Missing-Constraint Observables and Error Decomposition)

At step $s$, define three **strictly gold-free** observables (computable from $x$, $p_s$, and $S_C(x)$ alone):
1. **Hard constraint violation rate (missing-constraint deficit):** $V_C(s) \equiv \mathbb{P}(\hat{y}_s \notin S_C(x))$.
2. **Soft illegal probability mass:** $\mu_{\text{viol}}(x, s) \equiv 1 - p_s(S_C(x) \mid x) \in [0, 1]$, with mean $\mu_{\text{viol}}(s) = \mathbb{E}[\mu_{\text{viol}}(x, s)]$.
3. **Symbolic uniform-legal baseline accuracy:** $U_C \equiv \mathbb{E}[1 / |S_C(x)|]$ (exact expectation of uniform random choice inside $S_C(x)$).

Every frozen model's step-$s$ error partitions **exhaustively and disjointly** into two components:
$$\underbrace{1 - \mathrm{Acc}(\hat{y}_s)}_{\text{total step-}s\text{ error}} \;=\; \underbrace{V_C(s)}_{\text{locally violating (externalizable by } C\text{)}} \;+\; \underbrace{\Delta_{\text{FC}}(s)}_{\text{locally consistent yet globally wrong (dark sub-fiber)}},$$
where $\Delta_{\text{FC}}(s) \equiv \mathbb{P}(\hat{y}_s \in S_C(x) \wedge \hat{y}_s \neq y^*(x)) = (1 - V_C(s)) - \mathrm{Acc}(\hat{y}_s) \ge 0$ is the **false-consistency gap**.

---

### Theorem 1 (Exact Missing-Constraint Information and Accuracy Identities)

For any frozen model $M$ and sound constraint $C$ ($y^*(x) \in S_C(x)$ a.s., $p_s(S_C(x) \mid x) > 0$ a.s.):

1. **Exact Gold-Free Log-Loss / KL Information Gain Identity:**
   $$\Delta \mathrm{NLL}_C(s) \;\equiv\; \mathbb{E}\!\left[-\log p_s(y^* \mid x)\right] - \mathbb{E}\!\left[-\log \tilde{p}_s(y^* \mid x)\right] \;=\; \mathbb{E}\!\left[-\log p_s(S_C(x) \mid x)\right] \;=\; \mathbb{E}\!\left[-\log\!\bigl(1 - \mu_{\text{viol}}(x, s)\bigr)\right] \;\ge\; \mu_{\text{viol}}(s) \;\ge\; 0.$$
   *Proof.* Because $y^*(x) \in S_C(x)$, $\tilde{p}_s(y^* \mid x) = p_s(y^* \mid x) / p_s(S_C(x) \mid x)$ pointwise for every $x$, hence
   $$-\log p_s(y^* \mid x) - \bigl(-\log \tilde{p}_s(y^* \mid x)\bigr) = -\log p_s(S_C(x) \mid x) = -\log(1 - \mu_{\text{viol}}(x, s))$$
   **independently of which element $y^* \in S_C(x)$ is true**. Taking expectations yields exact equality; $-\log(1 - u) \ge u$ for all $u \in [0, 1)$. $\square$

2. **Pointwise Zero-Harm Monotonicity and Exact Top-1 Accuracy Gain Identity:**
   For every instance $x$, $\mathbf{1}[\hat{y}_s^C = y^*(x)] \ge \mathbf{1}[\hat{y}_s = y^*(x)]$. Defining the conditional recovery accuracy on violated instances $A_{\text{rec}}(s) \equiv \mathbb{P}(\hat{y}_s^C = y^*(x) \mid \hat{y}_s \notin S_C(x))$,
   $$\Delta_{\text{same}}(s) \;\equiv\; \mathrm{Acc}(\hat{y}_s^C) - \mathrm{Acc}(\hat{y}_s) \;=\; V_C(s) \cdot A_{\text{rec}}(s), \qquad 0 \;\le\; \Delta_{\text{same}}(s) \;\le\; V_C(s).$$
   *Proof.* If $\hat{y}_s \in S_C(x)$, then $\hat{y}_s$ remains the maximizer over $S_C(x) \subseteq \mathcal{Y}$, so $\hat{y}_s^C = \hat{y}_s$ and zero correct predictions can be harmed. If $\hat{y}_s \notin S_C(x)$, soundness ($y^* \in S_C$) guarantees $\hat{y}_s \neq y^*$, so $\mathbf{1}[\hat{y}_s^C = y^*] - \mathbf{1}[\hat{y}_s = y^*] = \mathbf{1}[\hat{y}_s^C = y^*]$. Taking expectations by the law of total probability yields $V_C(s) A_{\text{rec}}(s) \in [0, V_C(s)]$. $\square$

3. **Exact Redundancy Condition (Necessary & Sufficient Condition for Information Gain):**
   $$\Delta \mathrm{NLL}_C(s) > 0 \;\iff\; \mu_{\text{viol}}(s) > 0, \qquad\text{and}\qquad V_C(s) = 0 \implies \Delta_{\text{same}}(s) = 0.$$
   In particular, **every error inside $\Delta_{\text{FC}}(s)$ is provably unreachable by $\Pi_C$**. Once a mature model internalizes $C$ ($V_C(s) = 0$, $\mu_{\text{viol}}(s) \approx 0$), constraint $C$ is **informationally redundant** at step $s$.

---

### Theorem 2 (The Double-Sided BLC Invocation Window at Matched Total Compute)

Fix a total compute budget $T_{\text{tot}}$ per query, comparing five arms at matched total computation:
- `forward_only` ($\hat{y}_{s + \delta}$): spends the constraint budget $T_C$ on extra native forward step(s) gaining $\Delta_{\text{fwd}}(s, T_C) = \mathrm{Acc}(\hat{y}_{s+\delta}) - \mathrm{Acc}(\hat{y}_s)$;
- `backward_only`: uses verified constraint $C$ alone (accuracy $U_C$);
- `joint` ($\hat{y}_s^C$): runs $M$ to step $s$ and applies $\Pi_C$ (accuracy $A_{\text{in}}(s) = \mathrm{Acc}(\hat{y}_s) + V_C(s) A_{\text{rec}}(s)$);
- `shuffled_constraint`: applies $\Pi_{C_{\text{shuf}}}$ from a deranged instance (accuracy $A_{\text{shuf}}(s)$);
- `exact_symbolic_verifier`: spends $T_{\text{tot}}$ directly on an exact symbolic solver / indexed verifier (accuracy $A_{\text{sym}}(T_{\text{tot}})$).

Then `joint` is **strictly optimal** over all four alternatives at compute budget $T_{\text{tot}}$ **if and only if** it lies inside the double-sided competence sandwich:

$$\underbrace{\max\!\bigl(U_C,\; A_{\text{sym}}(T_{\text{tot}}),\; A_{\text{shuf}}(s)\bigr)}_{\text{Lower bound: neural in-fiber skill must beat pure symbolic \& sham}} \;<\; A_{\text{in}}(s) \qquad\text{AND}\qquad \underbrace{V_C(s) \cdot A_{\text{rec}}(s) \;>\; \Delta_{\text{fwd}}(s, T_C)}_{\text{Upper bound: missing-constraint rescue must beat extra forward compute}}.$$

**Four operational regimes follow immediately:**
1. **Regime I — Redundant Constraint ($V_C(s) \le \Delta_{\text{fwd}}(s, T_C)$):** Mature models (e.g., frozen 7M TRMs on `m1`) already internalized $C$. **Bank `forward_only`.**
2. **Regime II — Weak-Model / Strong-Symbolic Substitution ($A_{\text{in}}(s) \le \max(U_C, A_{\text{sym}}(T_{\text{tot}}))$):** The neural model adds noise to a stronger symbolic constraint or the problem falls to exact symbolic solving within budget $T_{\text{tot}}$ (e.g., 4×4 Sudoku, `WB-Prop` 9×9 Sudoku, amortized bijective permutation lookup). **Bank `exact_symbolic_verifier` or `backward_only`.**
3. **Regime III — Consistent-but-Wrong Dark Sub-Fiber ($V_C(s) \approx 0$ while $\Delta_{\text{FC}}(s) \gg 0$):** Local constraint consistency holds ($\Phi_C = 1$), yet global error remains large (e.g., `S4_stalled` Sudoku, non-bijective Horn-SAT/DAG clauses). Local $C$ cannot diagnose or repair these errors. **Bank stronger forward search or global verifier.**
4. **Regime IV — Conditional BLC Invocation Window ($V_C(s) A_{\text{rec}}(s) > \Delta_{\text{fwd}}$ AND $A_{\text{in}}(s) > \max(U_C, A_{\text{sym}}(T_{\text{tot}}))$):** Model has genuine in-fiber discrimination above pure symbolic solving *yet* still leaves substantial probability mass outside $S_C(x)$, and exact symbolic solving fails within budget $T_{\text{tot}}$. **Invoke `joint` conditionally.**

---

### Theorem 3 (Soft / Weighted Constraint Harm Criterion)

If $\Pi_C$ is replaced by a non-indicator positive heuristic prior $w(y \mid x) \ge 0$ supported on $S_C(x)$ (such as `BLC-14`'s 1-hop unit scarcity `sc * m1`), pointwise zero-harm monotonicity **fails**:
$$\Delta_{\text{same}}^{(w)}(s) \;=\; V_C(s)\,A_{\text{rec}}^{(w)}(s) \;+\; \mathbb{P}(\hat{y}_s \in S_C \setminus \{y^*\},\,\hat{y}_s^w = y^*) \;-\; \mathbb{P}(\hat{y}_s = y^*,\,\hat{y}_s^w \neq y^*).$$
A correct legal prediction $\hat{y}_s = y^*$ is flipped to an incorrect legal digit $y' \in S_C$ whenever $w(y') / w(y^*) > p_s(y^*) / p_s(y')$. Furthermore, when the neural model's log-odds inside $S_C$ are noisier than $w$ (as on weak `TiedSudoku9RNN` under `sc * m1`), `backward_only` ($\arg\max_y w(y)$) strictly beats `joint` ($\arg\max_y p_s(y) w(y)$).

---

### Theorem 4 (External Inverse-Table & Verifier Amortization Break-Even)

Let an external verifier or inverse-table index (such as `BLC-09B`'s inverted permutation lookup or a Horn-clause reverse-obligation index) incur one-time construction cost $T_{\text{build}} > 0$ and per-query lookup cost $T_{\text{lookup}} > 0$, reused across $Q \ge 1$ independent queries on the same structure, against native forward evaluation cost $T_{\text{fwd}}$ per query. The amortized cost per query is
$$T_{\text{amort}}(Q) \;=\; \frac{T_{\text{build}}}{Q} + T_{\text{lookup}}.$$
1. **Cold penalty ($Q = 1$):** Whenever $T_{\text{build}} + T_{\text{lookup}} > T_{\text{fwd}}$, cold external indexing is **strictly more expensive** than native forward execution.
2. **Amortized break-even:** Whenever $T_{\text{lookup}} < T_{\text{fwd}}$, external indexing achieves lower cost per query than `forward_only` **if and only if**
   $$Q \;\ge\; Q^* \;\equiv\; \left\lceil \frac{T_{\text{build}}}{T_{\text{fwd}} - T_{\text{lookup}}} \right\rceil.$$
3. **Matched-compute implication:** Any claim comparing indexed backward/symbolic methods against forward inference must report **both** cold ($Q = 1$) and amortized ($Q \ge Q^*$) total wall-clock and operation budgets.

---

### Theorem 5 (Strict Gauge-Invariance Orthogonality to *Nietzsche's Key*)

Under any sequence of invertible per-visit internal gauge transformations $\tilde{s}_t = G_t(s_t)$, $\tilde{F}_{x,t} = G_{t+1} \circ F_x \circ G_t^{-1}$, $\tilde{q}_t = q \circ G_t^{-1}$, every BLC-15 observable ($p_s$, $V_C(s)$, $\mu_{\text{viol}}(s)$, $\Delta \mathrm{NLL}_C(s)$, $\Delta_{\text{same}}(s)$, $\Delta_{\text{FC}}(s)$, $A_{\text{in}}(s)$, and $Q^*$) is **strictly invariant**, whereas cross-visit representation stability metrics studied in *Nietzsche's Key* vary arbitrarily with $\{G_t\}$. BLC-15 makes zero claims about cross-visit representation stability.

---

## 3. Preregistered Out-of-Sample Competence-Deficit Prediction & Frozen EvalMath Gate

**Frozen prior to running any BLC-15 experiment:**

1. **Discovery vs. Unseen Roots vs. Held-Out Task Families:**
   - **Discovery families** (used to fit/calibrate the gold-free invocation predictor $\hat{g}$): `sudoku9_spectrum` (64 discovery roots spanning weak/mid/strong frozen checkpoints), `logic_horn_sat_spectrum` (64 discovery roots), and `logic_perm_amort` (64 roots for bijective permutation cold-vs-amortized accounting).
   - **Unseen same-family evaluation roots** (fresh seeds, zero hash overlap): `sudoku9_unseen` (`N = 64`), `logic_horn_sat_unseen` (`N = 64`).
   - **Held-out task families** (completely distinct puzzle/logic structures never seen during predictor fitting):
     - `heldout_latin6_csp` (`N = 64` fresh roots, 6×6 2×3-block Latin CSP);
     - `heldout_graph_3color` (`N = 64` fresh roots, 10-node anchored Graph 3-Coloring symbolic CSP);
     - `heldout_trm_sudoku9_fresh` (`N = 72` brand-new full-automorphism-disjoint 9×9 Sudoku boards from `test_hard.csv` `row >= 15000`, disjoint from `BLC-14`'s `12000..14999`, evaluated on both frozen 7M Attention-TRMs `gaoxin492` and `yagizdevre` across both 1-hop `m1` and 1-round `G_prop` constraints).
2. **Gold-Free Predictor & Conditional Routing Policy:**
   - **Analytical (0-parameter) predictors:** $\widehat{\Delta \mathrm{NLL}} = \mathbb{E}[-\log(1 - \mu_{\text{viol}})]$ (Theorem 1.1) and analytical accuracy envelope $\widehat{\Delta}_{\text{same}}^{\text{lb}} = V_C \cdot U_C$, $\widehat{\Delta}_{\text{same}}^{\text{ub}} = V_C$ (Theorem 1.2).
   - **Calibrated discovery predictor ($\hat{g}$):** Regularized linear predictor fit strictly on discovery roots mapping gold-free observables $\mathbf{z}(r) = [V_C, \mu_{\text{viol}}, \widehat{\Delta \mathrm{NLL}}, U_C, H_{\text{in}}, \text{margin}_{\text{in}}]$ to $\widehat{\Delta}_{\text{joint-fwd}}(r)$ and $\widehat{\Delta}_{\text{joint-bwd}}(r)$.
   - **Conditional Routing Policy $\pi_{\text{BLC}}(r)$:** Given a compute budget $T_{\text{tot}}$, if an exact symbolic verifier solves the query within $T_{\text{tot}}$ (gold-free certificate: unique assignment returned with zero conflicts!), bank `exact_symbolic_verifier`; else invoke `joint` iff $\widehat{\Delta}_{\text{joint-fwd}}(r) > \tau_{\text{fwd}}$ AND $\widehat{\Delta}_{\text{joint-bwd}}(r) > \tau_{\text{bwd}}$ (with $\tau_{\text{fwd}} = 0.01$, $\tau_{\text{bwd}} = 0.005$ frozen a priori); otherwise bank `forward_only` (or `backward_only` if $\widehat{\Delta}_{\text{joint-bwd}} < -0.02$).
3. **Frozen EvalMath Gate (`preflight.py` blob `bc45006d...`, $N \ge 59$ per family, `confirmation_authorized = false`):**
   - **GO for the Conditional Invocation Criterion (routing/abstention rule)** iff:
     - **(G1)** On unseen same-family roots AND held-out task families, gold-free $V_C / \mu_{\text{viol}}$ predicts actual $\Delta_{\text{same}}$ and $\Delta_{\text{joint-fwd}}$ with Spearman $\rho > 0.70$ (Holm $p < 10^{-4}$), and Theorem 1.1's exact $\Delta \mathrm{NLL}$ identity holds to `< 1e-6` MAE.
     - **(G2)** Zero-shot transfer of the frozen criterion to fresh held-out 7M TRM boards (`gaoxin492` & `yagizdevre`) achieves `>= 95%` correct abstention on redundant `m1` (banking `forward_only` / `exact_symbolic_verifier`) and correctly separates `WB-Prop` (bank `exact_symbolic_verifier`) from stalled regimes.
     - **(G3)** On mixed-competence unseen roots and held-out families, conditional routing $\pi_{\text{BLC}}$ clears EvalMath's calibrated 95/95 sham floor (`PILOT_SIGNAL_ABOVE_FLOOR`) where missing-constraint deficits exist, AND never suffers significant negative regression vs. `always_forward` on high-competence regimes (strictly dominating `always_joint`).
   - **HOLD for Universal BLC / Adapter Training / Basil Logic Reopening:** Maintained unless a mature frozen model exhibits an independently replicated, EvalMath-clearing `joint` win over *all four* baselines (`forward_only`, `backward_only`, `shuffled`, and `exact_symbolic_verifier`) at matched total computation.
