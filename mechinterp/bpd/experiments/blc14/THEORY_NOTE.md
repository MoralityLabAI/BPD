# BLC-14 Theory Note: Bidirectional Latent Compactification as Resource-Bounded Computational Consistency

**Study ID:** `BLC-14`  
**Workstream:** Bidirectional Latent Compactification (`MoralityLabAI/BPD`)  
**Observability Foundation:** Dark Fibers (`papers/shared_weights_dark_fibers/CAUSAL_QUOTIENT_ARG03.md`, Propositions 1–4)  
**Statistical Foundation:** EvalMath (`MoralityLabAI/EvalMath`, pinned `preflight.py` Git blob `bc45006d675378ab963aae42dd3270939e25e150`)  
**Scope Boundary:** Strictly non-overlapping with *Nietzsche's Key* (BLC studies *computational consistency*; Nietzsche's Key studies *representation stability across recurrent visits*).

---

## 1. Research Question and Motivation

Across `BLC-01` through `BLC-09` (and the post-`BLC-09` matched-path lineage), three empirical constraints have hardened into facts that any viable bidirectional compactification theory must preserve:

1. **Negative prompting result (`BLC-07`, `BLC-08`):** Asking a frozen language model to reason bidirectionally or run unindexed inverse checks under a matched token ceiling *hurts* accuracy and consumes *more* tokens (`BLC-07` depth 5–6: `16/64` vs. `28/64`, `-18.8 pp` `[-34.4, -3.1]`, `-167.5` tokens saved; depth 2–4: `-34.4 pp`, `-265.3` tokens saved; `BLC-08` main grid: `chunk_inverse` `18/128` vs. `full` `84/128`; checker cap 512: `1/8` vs. `8/8` forward repeat).
2. **Representation-interface recovery (`BLC-09B`):** Externally inverting and reversing permutation rows converts reverse search into forward indexed lookup, recovering `+45.31 pp` (`64/64` vs. `35/64`, `95% CI [32.81, 57.81]`) at depth 4 cap 512 and cutting tokens per exact answer by `2.61×` (`1,197.2 -> 459.3`). That gain is external representation normalization, not evidence of a native learned adjoint.
3. **Symbolic consistency does not certify neural competence (`BLC-09A`):** Training a tied lookup model with cycle consistency underperformed teacher-forced inverse supervision (`-0.952 pp`), missed both competence gates, and produced `218/4,096` (`5.3%`) *wrong-but-consistent* depth-6 roundtrips (an identity map is perfectly cycle-consistent while ignoring the task).

`BLC-14` asks the sharpened, non-prompting, frozen-model question:

> **On benign Sudoku and logic fixtures, do independently verified backward constraints add predictive value to forward recurrent-state observations—at matched computation and without changing the frozen model—beyond forward-only, backward-only, and shuffled-constraint baselines?**

---

## 2. Dark Fibers Observability Theory Extended to Bidirectional Constraints

Let $\mathcal{S}_x$ be the reachable recurrent state space of a **frozen** model $M$ on input $x \in \mathcal{X}$, evolving under its unmodified transition map $F_x : \mathcal{S}_x \to \mathcal{S}_x$ with per-step readout $q : \mathcal{S}_x \to \mathcal{V}$, $v_t = q(s_t)$. Following `CAUSAL_QUOTIENT_ARG03.md` §2–§4:

- The **forward observational fiber** at visible state $v \in \mathcal{V}$ is
  $$\mathcal{F}_{x,v} = \{s \in \mathcal{S}_x : q(s) = v\}.$$
- When exact quotient closure ($q \circ F_x = T_x \circ q$) fails—as empirically established on stalled 9×9 Sudoku search (`LOOPSCOPE-04` `WB-Stall`) and multi-step algebraic continuation (`ARG-03-N`)—two states $s, s' \in \mathcal{F}_{x,v}$ can share $q(s) = q(s') = v$ while diverging at future steps by $\Delta = \|q(F_x^k(s)) - q(F_x^k(s'))\| > 0$, forcing any forward-visible predictor to incur error at least $\Delta/2$ (Dark Fibers Proposition 2).
- Meanwhile, the local dark-to-visible observability Gramian
  $$G_{t,k}(s) = P_{K_s}^\top \left(\sum_{j=1}^{k} A_j(s)^\top A_j(s)\right) P_{K_s}, \qquad K_s = \ker Dq(s),\; A_j(s) = D(q \circ F_x^j)(s),$$
  measures which head-orthogonal directions become visible within $k$ further forward passes, and observer-relative cache monotonicity (Dark Fibers Proposition 4) shows that expanding the observer $\sigma$-algebra from $\mathcal{O}_t^{\text{now}} = \sigma(x, t, V_t)$ to $\mathcal{O}_t^{\text{trace}} = \sigma(x, t, V_{0:t})$ cannot increase optimal $L^2$ reconstruction error.

### Definition 1 (Independently Verified Backward Constraint)

An **independently verified backward constraint** at observation boundary $t$ is a deterministic map
$$\beta_t : \mathcal{X} \times \mathcal{V}_{0:t} \to \mathcal{B}$$
computed by an external verifier with bounded computational cost $c_B$ using **only** public task specification $x$ (including any queried target/goal $v_{\text{query}}$ or axiom system such as Sudoku unit rules or propositional implication clauses) and, when auditing consistency, the frozen model's observable state $V_t$—**never** the held-out gold answer $y^*$ and **never** altering $F_x$ or model weights $\theta$.

Three canonical classes arise across benign fixtures:
1. **Bijective suffix pullback (exact meet-in-the-middle, e.g. `blc05` permutation reachability):** Given queried terminal $v_{\text{query}}$ in $x = (P_1, \dots, P_D, u_0, v_{\text{query}})$, a $k_b$-step verified pullback computes $b_{D-k_b} = P_{D-k_b+1}^{-1} \cdots P_D^{-1}(v_{\text{query}})$ at cost $c_B = k_b$.
2. **Relational backward obligation cone (non-bijective Horn / Boolean-DAG logic):** Given queried goal literal $q$, bounded reverse resolution / unit-support propagation computes the set of clauses and intermediate variables that *must* or *can* support $q$, plus any backward-forced truth bounds. Because AND/OR gates are many-to-one, even full-depth backward propagation from $q$ alone cannot invert the circuit without forward evaluation from $x_0$.
3. **Local CSP adjoint / arc-consistency pullback (benign 4×4 and 9×9 Sudoku):** Given givens $x$ and optional step-$t$ visible proposal $V_t$, bounded 1-step backward constraint checks compute per-cell legal candidate masks, hidden-single dual indicators, unit-conflict adjoints $\partial \mathcal{E}_{\text{unit}} / \partial V_t$, and 1-step empty-peer contradiction certificates—with zero backtracking search and zero access to the true solution board $y^*$.

### Proposition 1 (Bidirectional Fiber Refinement and $L^2$ Monotonicity)

Let $\mathcal{O}_t^{\to}$ be the $\sigma$-algebra of a forward recurrent-state observer (e.g., $\sigma(x, t, \phi_F(s_t))$), and let $\mathcal{O}_t^{\leftrightarrow} = \sigma(\mathcal{O}_t^{\to}, \beta_t)$ be the joint bidirectional observer algebra. Then:

1. **Fiber refinement:** Conditioning on $\beta_t = b$ partitions each forward observational fiber into constraint-consistent sub-fibers:
   $$\mathcal{F}_{x,v,b}^{\leftrightarrow} = \mathcal{F}_{x,v} \cap \{s \in \mathcal{S}_x : \beta_t(x, q(s)) = b\} \subseteq \mathcal{F}_{x,v}.$$
2. **Optimal-predictor monotonicity:** For any square-integrable task target $Z$ (e.g., ground-truth cell digit, terminal reachability bit, or frozen-model step-$t$ correctness indicator $\mathbf{1}[\hat{y}_t = y^*]$),
   $$\mathbb{E}\!\left[\|Z - \mathbb{E}[Z \mid \mathcal{O}_t^{\leftrightarrow}]\|^2\right] \;\le\; \mathbb{E}\!\left[\|Z - \mathbb{E}[Z \mid \mathcal{O}_t^{\to}]\|^2\right],$$
   with **strict inequality if and only if** $\mathbb{E}[Z \mid \mathcal{O}_t^{\leftrightarrow}] \neq \mathbb{E}[Z \mid \mathcal{O}_t^{\to}]$ with positive probability—equivalently, iff $\beta_t$ carries target-predictive information not measurable in $\mathcal{O}_t^{\to}$.

*Proof.* Since $\mathcal{O}_t^{\to} \subseteq \mathcal{O}_t^{\leftrightarrow}$ are closed subspaces of $L^2$, conditional expectation is orthogonal projection; by Pythagoras,
$$\mathbb{E}\|Z - \mathbb{E}[Z \mid \mathcal{O}_t^{\to}]\|^2 - \mathbb{E}\|Z - \mathbb{E}[Z \mid \mathcal{O}_t^{\leftrightarrow}]\|^2 = \mathbb{E}\|\mathbb{E}[Z \mid \mathcal{O}_t^{\leftrightarrow}] - \mathbb{E}[Z \mid \mathcal{O}_t^{\to}]\|^2 \ge 0,$$
vanishing iff the two conditional expectations agree almost surely. $\square$

### Proposition 2 (Resource-Bounded Limit and Matched-Computation Identifiability)

In a deterministic frozen model with complete puzzle/circuit input $x$, an *unbounded* observer could recompute both $s_t = F_x^t(s_0)$ and the exact solution $y^*(x)$ from $x$ alone, making unconditional $I(\beta_t; Z \mid x) = 0$ (extending Dark Fibers §4's deterministic limit). Consequently:

1. Predictive value from $\beta_t$ is strictly a **resource-bounded observer property** relative to a fixed compute budget $C$ and fixed observer hypothesis class $\mathcal{H}_{D_{\text{obs}}}$.
2. Comparing an unconstrained `joint` observer (dimension $d_F + d_B$, compute $c_F + c_B$) against a smaller `forward_only` observer (dimension $d_F$, compute $c_F$) confounds **computational consistency** with **extra capacity and extra compute**.
3. Valid identification therefore enforces **matched computation** ($c_F^{\text{joint}} + c_B^{\text{joint}} = C = c_F^{\text{fwd-only}} = c_B^{\text{bwd-only}}$) and **matched observer capacity** ($\dim(\phi_{\text{joint}}) = \dim(\phi_{\text{fwd}}) = \dim(\phi_{\text{bwd}}) = \dim(\phi_{\text{shuf}}) = D_{\text{obs}}$, identical model class, identical regularization grid, identical training split).

### Proposition 3 (Symbolic Consistency vs. Neural Competence and the Three-Way Synergy Criterion)

Let $\Phi(x, \hat{y}) \in \{0, 1\}$ denote an independently verifiable symbolic consistency predicate (such as zero Sudoku unit violations or roundtrip cycle satisfaction), and let $\mathcal{C}_{\text{sym}}(x) = \{\hat{y} \in \mathcal{Y} : \Phi(x, \hat{y}) = 1\}$ with unique gold solution $y^*(x) \in \mathcal{C}_{\text{sym}}(x)$.

1. **False-consistency gap:** Whenever $|\mathcal{C}_{\text{sym}}(x)| > 1$, symbolic consistency strictly over-estimates neural competence by the mass placed on consistent-but-wrong outputs:
   $$\Delta_{\text{FC}} \;\equiv\; \mathbb{P}(\Phi(x, \hat{y}) = 1) - \mathbb{P}(\hat{y} = y^*(x)) \;=\; \mathbb{P}\!\left(\hat{y} \in \mathcal{C}_{\text{sym}}(x) \setminus \{y^*(x)\}\right) \;\ge\; 0.$$
   In `BLC-09A`, $\Delta_{\text{FC}} \ge 218/4{,}096 = 5.32\%$ on depth-6 cycle models; in stalled Sudoku, every locally conflict-free wrong candidate contributes to $\Delta_{\text{FC}}$.
2. **Why `forward_only`, `backward_only`, `joint`, and `shuffled_constraint` are all mandatory:**
   - **External symbolic substitution failure:** If $\text{Score}(\text{joint}) > \text{Score}(\text{forward\_only})$ while $\text{Score}(\text{backward\_only}) \ge \text{Score}(\text{joint})$, then the frozen neural forward state contributed nothing beyond the external symbolic verifier (`backward_only`). For example, full-depth symbolic inversion on a bijective `blc05` permutation chain achieves `100%` without any neural network—measuring symbolic algebra, not neural competence.
   - **Dimensionality / variance artifact failure:** If $\text{Score}(\text{joint}) > \text{Score}(\text{forward\_only})$ only because adding noisy coordinates alters effective ridge shrinkage or optimization, `shuffled_constraint` (matching marginal distributions and parameter count while breaking per-instance alignment) will match `joint`.
   - **Three-Way Bidirectional Synergy Criterion:** Genuine bidirectional compactification value on a frozen model requires **all three** at matched computation and observer capacity:
     $$\text{(S1)}\;\; \text{Score}(\text{joint}) > \text{Score}(\text{forward\_only}), \qquad \text{(S2)}\;\; \text{Score}(\text{joint}) > \text{Score}(\text{backward\_only}), \qquad \text{(S3)}\;\; \text{Score}(\text{joint}) > \text{Score}(\text{shuffled\_constraint}),$$
     with the paired `joint - forward_only` and `joint - shuffled_constraint` effects clearing EvalMath's calibrated independent-root sham floor.

### Proposition 4 (Prompting Representation Barrier — Reconciling `BLC-07`/`08` with `BLC-09B`)

Under a fixed completion budget $B$, prompting an unmodified forward-trained model to execute an unindexed reverse search incurs an internal inversion overhead $\Delta B_{\text{inv}}(D)$ per layer. Whenever the forward-plus-inversion cost exceeds $B$, the model truncates before reaching the meet point—reproducing `BLC-07`'s `-18.8 pp` / `-34.4 pp` drop and `BLC-08`'s `110/128` truncations on `chunk_inverse`. External representation inversion (`BLC-09B`) or external verified backward constraint computation (`BLC-14`) sets $\Delta B_{\text{inv}}^{\text{neural}} = 0$ without modifying model weights, isolating computational consistency from prompting-interface failure.

### Proposition 5 (Strict Non-Overlap with Nietzsche's Key — Gauge Invariance)

Let $\{G_t\}_{t=0}^T \subset \mathrm{GL}(d)$ be any sequence of invertible per-visit linear (or diffeomorphic) gauge transformations acting on internal recurrent states:
$$\tilde{s}_t = G_t(s_t), \qquad \tilde{F}_{x,t} = G_{t+1} \circ F_x \circ G_t^{-1}, \qquad \tilde{q}_t = q \circ G_t^{-1}.$$
Then:
1. **BLC invariants are strictly gauge-invariant:** Every visible rollout $\tilde{v}_t = \tilde{q}_t(\tilde{s}_t) = q(s_t) = v_t$, every backward constraint $\beta_t(x, \tilde{v}_{0:t}) = \beta_t(x, v_{0:t})$, every consistency predicate $\Phi(x, \hat{y})$, and every bidirectional fiber prediction error in Proposition 1 are **identical** under $\{G_t\}$.
2. **Nietzsche's Key invariants are explicitly gauge-sensitive:** Visit-to-visit representation stability metrics ($\|s_{t+1} - s_t\|$, $\cos(s_{t+1}, s_t)$, cross-visit transport operators) vary arbitrarily under non-constant $\{G_t\}$.
3. **Double dissociation:**
   - *Visit-unstable, computationally consistent:* A two-pass multiplexed pipeline ($G_2 \neq G_1$, e.g., `Nanbeige` SVD role switching or time-varying basis coding) whose outputs satisfy exact constraint closure.
   - *Visit-stable, computationally inconsistent:* A stagnant fixed point ($s_{t+1} = s_t$, zero visit drift—perfect representation stability) stuck on an invalid or wrong-but-cycle-consistent output (e.g., `BLC-09A` identity roundtrips or `LOOPSCOPE-03` `V_only` periodic limit cycles).

BLC-14 therefore measures **only computational consistency and bidirectional predictive observability**; it makes zero claims about cross-visit representation stability.

---

## 3. EvalMath Independent-Root Uncertainty Protocol

Following `MoralityLabAI/EvalMath` (`preflight.py`, Git blob `bc45006d675378ab963aae42dd3270939e25e150`):

- **Independent sampling unit:** One independent **root** (independent neural model initialization + disjoint puzzle/graph train, observer-fit, and evaluation partitions with zero cross-root and zero cross-split puzzle/graph hash overlap). Repeated cells, visits, tokens, or puzzles *within* a root are aggregated into a single scalar per-root score and **never** counted as additional independent worlds.
- **Root count ($N = 64 \ge 59$):** Across each CPU fixture family, we instantiate $N = 64$ strictly independent roots, exceeding the exact binomial threshold $N \ge 59$ required for a calibrated nonparametric 95th-percentile / 95%-confidence upper sham tolerance bound (`order_statistic_rank = 64`).
- **Matched sham calibration:** Every root evaluates two independent matched shuffled-constraint shams (`sham_1`, `sham_2`), computing per-root sham contrasts $\Delta_{\text{sham},k}^{(r)} = \text{Score}(\text{shuffled}_k^{(r)}) - \text{Score}(\text{forward\_only}^{(r)})$ (and for pure constraint-alignment audits, paired sham-vs-sham differences $\Delta_{\text{sham12}}^{(r)} = \text{Score}(\text{shuffled}_1^{(r)}) - \text{Score}(\text{shuffled}_2^{(r)})$). Both sham definitions are audited explicitly so neither optimistic under-calibration nor pessimistic confounding is hidden.
- **Multiplicity & descriptive intervals:** Exact two-sided paired sign tests with Holm–Bonferroni correction across the registered family of contrasts, paired root bootstrap 95% intervals (`20,000` draws over roots), plus strict `evalmath_preflight.py --strict --report` receipts (`confirmation_authorized = false` on all development splits; historical sealed cohorts remain 100% untouched).

---

## 4. Preregistered Phase 2 Frozen-Model Pilot Qualification Gate

**Frozen before running any CPU or Phase 2 experiment:** A small frozen real-model pilot (frozen 7M Attention-TRM `gaoxin492/TinyRecursiveModels-Sudoku-Extreme-att` `step_21700` and/or replication `yagizdevre/trm-sudoku-extreme-att` on benign 9×9 Sudoku, or frozen `Rhine-AI/basil-1b` BF16 on benign logic fixtures—with zero weight modifications) is **qualified to run** if and only if the CPU-only fixture suite satisfies **all four** gates on at least one benign Sudoku family **and** at least one benign logic family:

| Gate | Requirement | Criterion |
|---|---|---|
| **Q1 — Audit & Compute Parity** | Zero gold leakage into $\beta_t$; exact matched $D_{\text{obs}}$, parameter count, and step/compute budget across all 4 arms; deterministic replay | `100%` unit tests PASS; `0` split/root hash collisions |
| **Q2 — Three-Way Synergy** | On $N = 64$ independent roots, `joint` strictly beats `forward_only`, `backward_only` (matched partial/local), AND `shuffled_constraint` | Paired mean `joint - forward_only > 0`, `joint - backward_only > 0`, `joint - shuffled_constraint > 0`, Holm-adjusted two-sided sign $p < 0.01$ |
| **Q3 — EvalMath Calibrated Sham Clearance** | On the primary contrast across $N = 64$ ($\ge 59$) roots, `mean_pilot_effect` strictly exceeds EvalMath's calibrated 95/95 upper sham tolerance bound AND declared scientific minimum (`0.05` accuracy / `0.03` verification AUC or Brier) | `pilot_observation == "PILOT_SIGNAL_ABOVE_FLOOR"` and `upper_sham_quantile is not None` (`rank = 64`) |
| **Q4 — Symbolic vs. Neural Separation** | Frozen neural model exhibits non-trivial competence above uniform chance while local symbolic consistency exhibits a non-zero false-consistency gap $\Delta_{\text{FC}} > 0$ (or strictly incomplete `< 1.0` `backward_only`) | Both `neural_competence > chance + 0.10` and `backward_only < 0.95` (ruling out both trivial symbolic solving and zero-competence models) |

If any gate fails on CPU fixtures, Phase 2 is **NOT** executed and BLC-14 closes with an honest negative/bounded verdict. If all four gates pass, Phase 2 executes a bounded, read-only, weight-frozen pilot (zero fine-tuning, zero prompting edits, zero historical sealed-cohort access) and subjects it to the same four-arm matched-computation and EvalMath uncertainty audit.
