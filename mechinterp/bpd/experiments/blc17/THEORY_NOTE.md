# BLC-17 Theory & Design Note — Stagecraft: Temporally Structured Narrative CSPs Beyond Sudoku

**Study:** `BLC-17 — Stagecraft: Constraint Reasoning Beyond Sudoku`  
**Foundation Pins:**
- `BLC-16` Verdict & Theory @ `1b1b92b0dd49b9bfb941a6f0fbf4ea2cd75029ed` (`mechinterp/bpd/experiments/blc16/`)
- `BLC-15` Conditional BLC Criterion @ `31e5f577ef8c9a106d24741989dbd93d6536c25f` (`mechinterp/bpd/experiments/blc15/`)
- `GPTStoryworld` PR `#29` @ `93a6ec9c62dd99178bca2baa3a300102ee9eac93` (canonical state hashing, `CommitmentLedger`, phase/spool gating, deterministic trace replay, strict provisional-annotation provenance boundary)
- `EvalMath` `MAM-02` PR `#149` @ `dc5a0d28b731c2d25cfff02d5b08ec0062767577` & frozen `preflight.py` (`git blob bc45006d675378ab963aae42dd3270939e25e150`)

**Scope Boundary (Zero Overlap with *Nietzsche's Key*):** `BLC-17` studies computational constraint discovery, temporal backward reachability, false-consistency attractors, and multi-objective `MAM-02` operational frontiers on narrative-rendered finite CSPs. It makes no claims about cross-visit representation stability.

---

## 1. Why Sudoku Saturated BLC-14 through BLC-16

`BLC-14`, `BLC-15`, and `BLC-16` established three hard limits of grid benchmarks like 9×9 Sudoku:
1. **Static peer-geometry saturation:** A mature recurrent model (`TRM`, `EBR sudoku.pth`) internalizes Sudoku's fixed 20-peer 1-hop constraint geometry by Segment 1 ($V_{m_1} = 0.0000$), rendering static 1-hop BLC projection redundant (`+0.00000`).
2. **Collapsing search frontier:** Fixed grid treewidth allows exact MRV backtracking to solve hard 9×9 Sudoku in `20.6 ms` CPU, dominating all neural variants on the global `MAM-02` 3D frontier.
3. **Missing temporal discovery structure:** Static grids expose all clues simultaneously at $t = 0$. They never require an agent to *discover* and *maintain* stateful constraints across sequential scenes (prop custody, corridor movement, epistemic knowledge propagation, and future spool commitments) rendered through variable natural language.

**Stagecraft** replaces static grids with a procedurally generated theatrical storyworld CSP parameterized by four orthogonal structural axes $(G, T, K, W)$.

---

## 2. Formal Definition of a Stagecraft World

A Stagecraft instance $\mathcal{W} = (G, T, K, W;\; \mathcal{C}, \mathcal{L}, E_{\text{corr}}, \mathcal{P}, \mathcal{F}, \mathcal{S}, \mathcal{E}, \mathcal{R}, \Gamma_{\text{goal}})$ consists of:
- **$G$ encounters** $e_0, \dots, e_{G-1}$ partitioned monotonically across **$T$ sequential acts (turns)** $t(e_g) \in \{0, \dots, T-1\}$ ($2 \le T \le G$), forming a temporal causal DAG of exact depth $T$.
- **$K$ staging choices** $a \in \{0, \dots, K-1\}$ per encounter (raw assignment space $K^G$). Each choice specifies an atomic theatrical staging tuple:
  $$\text{opt}(g, a) = (\text{lead}, \text{support}, \text{loc}, \text{prop}, \text{handoff}, \text{sec\_req}, \text{sec\_rev}, \text{sec\_to}, \text{req\_spool}, \text{forb\_spool}, \text{emit\_spool}, \text{spool\_tag}).$$
- **Five exact domain constraint families** evaluated turn-by-turn on deterministic state $s_t = (\text{prop\_holder}_t, \text{actor\_loc}_t, \text{actor\_know}_t, \text{active\_spools}_t, \text{ledger}_t)$:
  1. **Cast ($\mathcal{C}_{\text{cast}}$):** $\text{lead} \neq \text{support}$, no actor double-booked within the same turn $t$, plus cross-scene `StageCommitmentLedger` bindings (`cast_bind` / `cast_forbid`) triggered by spool tags.
  2. **Props ($\mathcal{C}_{\text{prop}}$):** A prop used at turn $t$ must be held by either $\text{lead}$ or $\text{support}$ in $s_{t-1}$, cannot be used twice on turn $t$, and updates custody atomically at turn end.
  3. **Scene Order / Spool Gates ($\mathcal{C}_{\text{order}}$):** `req_spool` must be active in $s_{t-1}$; `forb_spool` must be inactive in $s_{t-1}$; `emit_spool` activates at turn end.
  4. **Location ($\mathcal{C}_{\text{loc}}$):** No stage double-occupancy within turn $t$, and for every appearing actor $a$, $(\text{actor\_loc}_{t-1}[a], \text{loc}) \in E_{\text{corr}} \cup \{(l, l)\}$.
  5. **Character Knowledge ($\mathcal{C}_{\text{know}}$):** Epistemic monotonicity — $\text{lead}$ may act on (`sec_req`) or privately reveal (`sec_rev`, unless marked a discovery) only secrets present in $\text{actor\_know}_{t-1}[\text{lead}]$.
- **Cross-Scene Width Parameter $W \in \{1, 2, 3\}$:** Jointly controls the cross-scene rule budget $n_{\text{rules}}(G, W)$ and maximum temporal span $\Delta t_{\max}(W) \in \{1, 2, \max(3, T-1)\}$ of explicit cross-scene constraints $\mathcal{R}$ (`pair_forbid`, `cast_bind_commitment`, `cast_forbid_commitment`), scaling constraint-graph treewidth independently of encounter count $G$.
- **Terminal Curtain Goal ($\Gamma_{\text{goal}}$):** Exact ending condition on $s_T$ requiring specified prop custody, actor knowledge, active/forbidden spools, and (for $W \ge 2$) actor stage locations.

### Canonical Isomorphism & Style Invariance
Define $\Phi_{\text{iso}}(\mathcal{W})$ (`canonical_csp_signature`) as the canonical hash over structural invariants modulo entity relabeling $(\pi_{\mathcal{C}}, \pi_{\mathcal{L}}, \pi_{\mathcal{P}}, \pi_{\mathcal{F}}, \pi_{\mathcal{S}})$ and per-encounter option permutations $\sigma_g \in S_K$. Rendering $\mathcal{W}$ into four distinct theatrical styles (`elizabethan`, `noir`, `promptbook`, `comedy`) under random entity relabelings produces:
$$\Phi_{\text{iso}}(\mathcal{W}') = \Phi_{\text{iso}}(\mathcal{W}), \qquad |\text{Sol}(\mathcal{W}')| = |\text{Sol}(\mathcal{W})|,$$
while surface token length varies by $\sim 1.5\times$. This cleanly decouples latent constraint difficulty from text length.

---

## 3. Temporal False Consistency & Conditional Value of Multi-Hop BLC

Let $\mathcal{V}_{\text{local}}(x; t) \in \{0, 1\}$ denote whether choices up to turn $t$ obey all forward causal preconditions at turns $0 \dots t$, and let $\Phi_{\text{exact}}(x) \in \{0, 1\}$ denote independent global verification via `StagecraftReplayEngine` (including all cross-scene commitments and $\Gamma_{\text{goal}}$).

**Definition (Temporal False Consistency, Class II):** An assignment $x \in \{0, \dots, K-1\}^G$ is *temporally false-consistent* if $\mathcal{V}_{\text{local}}(x; T-1) = 1$ (every encounter obeys causal preconditions in forward order) yet $\Phi_{\text{exact}}(x) = 0$ (violating a downstream cross-scene constraint or $\Gamma_{\text{goal}}$).

**Proposition 1 (Why 1-Hop Local BLC Fails Under Temporal Depth $T$ and Width $W$):**
On a temporal CSP of depth $T \ge 4$, 1-hop backward compaction (`blc_bwd_1pass`) only constrains turn $T-1$ options touching $\Gamma_{\text{goal}}$ directly and single-step binary incompatibilities. Early encounters $t \in \{0, \dots, T-3\}$ remain uncompacted whenever required props, secrets, or corridors must traverse $\ge 2$ intermediate handoffs/scenes, so 1-hop BLC leaves dead-end branching intact and can underperform equal-cost repeated forward refinement.

**Proposition 2 (Multi-Hop BLC Phase Boundary — Gain vs. Overhead vs. Cyclic Limit):**
Let $\Pi_{\text{BLC}}$ denote polynomial fixed-point multi-hop backward compaction (`blc_bidirectional`, complexity $O(G \cdot K^2 \cdot T)$ per pass) propagating full binary arc-support AC-3, commitment refutation, backward corridor envelopes, and unique-producer causal chains from $T-1 \to 0$:
1. **Regime of Genuine Gain (High $K$, High $W$, Tight `UNIQUE` Feasibility):** When valid solution density $|\text{Sol}(\mathcal{W})| / K^G$ is tiny (`UNIQUE` or $K = 4, G = 10, W \in \{2, 3\}$), equal-cost forward resampling succeeds with probability $1 - (1 - p_{\text{hit}})^R \approx R \cdot p_{\text{hit}} \ll 1$, whereas $\Pi_{\text{BLC}}$ contracts early domains before forward rollout, boosting verified completion at polynomial cost well below exponential exact search.
2. **Regime of Pure Overhead (Small/Easy, Narrow $W=1$, Abundant `MULTIPLE`):** When $|\text{Sol}(\mathcal{W})| / K^G$ is non-negligible (`MULTIPLE`) or $W=1$ / small $G, K$, cheap forward restarts hit valid solutions immediately and exact symbolic search finishes in $< 0.3\text{ ms}$, so multi-hop compaction adds latency without improving utility.
3. **Cyclic False-Consistency Trap on Unchecked `UNSAT` (Extension of BLC-16 Theorem 1):** On cyclic `UNSAT` cores with treewidth $\ge 2$ where polynomial AC-3 does not empty any domain, backward pruning removes mid-play local dead ends — inadvertently *increasing* the probability that an unverified forward rollout survives cleanly to turn $T-1$ and outputs a Class II false-consistent staging unless gated by an independent exact symbolic check (`0.04 ms`).

---

## 4. `MAM-02` 3D Operational Frontier & `EvalMath` Protocol

Per `MAM-02` (`dc5a0d28`), Stagecraft never evaluates methods by a single pass rate. Every policy $m$ is evaluated on the 3D upward vector across strictly unseen independent world roots:
$$F(m) = \bigl(\text{Verified Completion } U(m),\;\; 1 - \text{False-Consistency Error } \text{FC}(m),\;\; -\text{Complete Cost}_{Q}(m)\bigr)$$
evaluated at **cold ($Q = 1$)** and **amortized ($Q \in \{16, 64, 1024\}$)** table/constraint-compilation horizons, with Bonferroni simultaneous paired root-bootstrap intervals ($\alpha = 0.05$), explicit declared neighborhoods $N(m)$ separating local vs. global Pareto maximality, Platt-calibrated ECE/Brier uncertainty scoring fitted strictly on disjoint `dev` roots, and frozen `EvalMath` `preflight.py` (`bc45006d`, `confirmation_authorized = false`, sealed cohort untouched).
