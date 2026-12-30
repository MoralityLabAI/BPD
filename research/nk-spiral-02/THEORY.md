# NK-SPIRAL-02 Theory — Semantic Transport and Wrong-Basin Separation

**Study ID:** `NK-SPIRAL-02-SEMANTIC-TRANSPORT-AND-WRONG-BASIN-SEPARATION`  
**Central Question:** *Can Nietzsche's Key be represented as a transport-invariant semantic coordinate of latent reasoning, rather than merely a contracting geometric trajectory?*

**Pinned Upstream Lineage:**
- `NK-SPIRAL-01` (`MoralityLabAI/BPD@0532eada0a438c835772fe9a0c4141a7af1585b6`) — Piecewise rotation–contraction dynamics, exact semiconjugacy, closed vs. open cycle holonomy, and wrong-attractor witness.
- `NK-SPIRAL-BEHOLDER-GPU-01` (`MoralityLabAI/BPD@7d04cd3ab0756078dcca36edac6db9e91196d061`) — Empirical falsification of $\Omega/\zeta$ weighting against 30 matched random Kraft shams (`0/9` splits) and `CanonSpiral` 36D $O(d)$-invariant geometry baseline.
- `NK-RIVER-01` (`MoralityLabAI/BPD@01866ef391e4165ff7431f982b7d8fb559db9db3`) & `BEHOLDER-RIVER-01` (`MoralityLabAI/BPD@bf93bf39ab5ca2f20a873626cd0f2b4c3340fa44`) — Root-disjoint paired causal trajectories (clock-matched Type-A and outcome-equivalent Type-B).
- `NK-COHOMOLOGY-01` (`MoralityLabAI/BPD@7bd48bdcb2b7ac72e173397463c00539a191b477`) & `NK-COHOMOLOGY-02` (`MoralityLabAI/BPD@f9ffdc8c83d5c131e264b980160619ea2230761c`) — Local-to-global cohomological gluing, dark-fiber ghosts, and gauge covariance.
- **Machine-Checked Formalization:** [`formal/NkSpiral02/SemanticTransport.lean`](formal/NkSpiral02/SemanticTransport.lean) (pure Init-only Lean 4.35.0, zero Mathlib, `25` headline theorems + `2` ordered-field corollaries = `27` kernel-verified declarations, zero `sorry`, zero `admit`, zero custom axioms; see [`PROOFS.md`](PROOFS.md) and [`receipts/lean_audit_receipt.json`](receipts/lean_audit_receipt.json)).

> **Scope Discipline & Exclusions:**
> - Every theorem below is conditional on explicitly stated algebraic, Lipschitz, support, and observability hypotheses. Finite-dimensional linear/metric guarantees do **not** transfer wholesale to nonlinear neural checkpoints without empirical support-envelope validation (`production_safety_claim = false`, `confirmation_authorized = false`, `cryptanalytic_content = false`).
> - **$\Omega/\zeta$ weighting is strictly excluded** (`omega_zeta_weighting_revisited = false`): it was empirically falsified against 30 matched random Kraft shams (`0/9` splits) in `7d04cd3a` and plays no role in this theory.

---

## Executive Answer to the Central Question

**Conditional YES — with an exact geometric impossibility barrier and an exact dark-fiber boundary:**

1. **Why pure contracting geometry cannot be Nietzsche's Key (Pillar 3, `WBI`):** Any representation built purely from ambient Euclidean geometry — including all three trajectory Gram matrices $(G^{\mathrm{state}}, G^{\mathrm{delta}}, G^{\mathrm{sd}})$, `CanonSpiral`'s 36D $O(d)$-invariant block, contraction rates, closed-loop holonomy trace powers, and zero-defect semiconjugacy — is **provably blind** to wrong-basin convergence (`T15`–`T17`). Two contracting inward spirals starting from the identical origin $x_0 = 0$, one converging to the valid attractor $x^*$ (`RESOLVE`) and the other to the wrong attractor $x_w = -x^*$ (`REINFORCE_WRONG`), are linked by $-I_2 \in \mathrm{SO}(2) \subset O(2)$ and assign **identical values** to every $O(d)$-invariant observable. Even an *unsigned* 1D distance $|w^\top x|$ along the exact separating line fails identically (`T18`).
2. **What makes Nietzsche's Key a transport-invariant semantic coordinate (Pillar 4, `NK-WBS`):** Augmenting trajectory geometry with a **1D signed contragredient semantic witness** $w \in X^*$ (transforming via $w' = (g^{-1})^\top w$) — concretely realized by the affine-invariant Mahalanobis basin log-likelihood ratio $\Lambda(x) = q_M(x - \mu_w) - q_M(x - \mu_v)$ (`NK_WBS_aff`) — upgrades invariance from $O(d)$ to the full general linear / affine chart group $\mathrm{GL}(d) \ltimes \mathbb{R}^d$ (`T19`–`T20b`), strictly separates arbitrary distinct attractors $x^* \neq x_w$ and every post-initial spiral iterate (`T21`), and certifies true latent basin membership whenever the compressed witness clears the leaky transport error (`T22`).
3. **Exact necessary-and-sufficient boundary (`WBS-DF`):** A signed contragredient witness $w$ separates $x^*$ from $x_w$ **if and only if** $x^* - x_w \notin \ker(w)$ (`T24`). Whenever $x^* - x_w \in \ker(w)$ (a semantic dark fiber), even a signed $\mathrm{GL}(d)$-invariant witness fails identically in every chart (`T23`).
4. **Why exact semiconjugacy must be generalized to leaky transport + chart-drift accounting (Pillars 1–2):** In finite-dimensional compressions where dark-fiber invariance $F_v(\ker P_v) \subseteq \ker P_{v+1}$ holds only approximately, single-visit error splits cleanly into **horizontal section mismatch** $\delta_v^{\parallel}$ and **tangent-kernel (dark-fiber) leakage** $\eta_v^{\ker}$ (`T1`–`T2`), telescoping sharply across visits (`T3`–`T7`). Under successive open-chart changes $g_v$, exact gauge-covariant observers preserve both terms with zero condition-number loss (`T8`), while imperfect observer re-anchoring drift $\gamma_v$ inflates step-wise certificates by $\gamma_{v+1} + L_v \gamma_v$ (`T9`–`T10`) even though interior drifts cancel in the true endpoint error (`T11`), and open end-mismatch $h = g_V g_0^{-1} \neq I$ corrupts holonomy traces by the exact algebraic law $\mathrm{tr}(H') - \mathrm{tr}(H) = \mathrm{tr}((g_0^{-1} g_V - I) H)$ even when $h \in O(d)$ (`T12`–`T14`).

---

## Pillar 1 — Approximate Semiconjugacy with Controlled Tangent-Kernel Leakage

### 1.1 Visit-Indexed Compression and Horizontal/Kernel Splitting

Let $v \in \{0, 1, \dots, V\}$ index recurrent reasoning visits, with latent state spaces $X_v$, compressed semantic spaces $Y_v$ equipped with semimetrics $d_{Y_v}$ valued in an ordered commutative ring $R$ (e.g. $\mathbb{Q}$ or $\mathbb{R}$), recurrent latent transitions $F_v : X_v \to X_{v+1}$, compressed observers $P_v : X_v \to Y_v$, and compressed semantic transitions $G_v : Y_v \to Y_{v+1}$.

Equip each latent chart $X_v$ with a horizontal/kernel splitting:
$$x = \Pi_v^{\parallel}(x) + \Pi_v^{\ker}(x), \qquad P_v\bigl(\Pi_v^{\ker}(x)\bigr) = 0, \qquad P_v\bigl(\Pi_v^{\parallel}(x)\bigr) = P_v(x). \tag{1.1}$$
In the linear case ($P_v \in \mathrm{Mat}_{k_v \times d_v}(R)$ with metric-orthogonal right-inverse section $s_v$, $\Pi_v^{\parallel} = s_v P_v$, $\Pi_v^{\ker} = I - s_v P_v$), the second identity $P_v(\Pi_v^{\parallel} x) = P_v(x)$ follows algebraically from $x = \Pi_v^{\parallel} x + \Pi_v^{\ker} x$ and $P_v(\Pi_v^{\ker} x) = 0$ (`T2`).

### 1.2 Decomposition of Single-Visit Commutation Defect

Define the **total single-visit commutation defect**, **horizontal section mismatch**, and **tangent-kernel (dark-fiber) leakage** at state $x \in X_v$:
$$\delta_v(x) := d_{Y_{v+1}}\bigl(P_{v+1}(F_v(x)),\; G_v(P_v(x))\bigr), \tag{1.2}$$
$$\delta_v^{\parallel}(x) := d_{Y_{v+1}}\bigl(P_{v+1}(F_v(\Pi_v^{\parallel} x)),\; G_v(P_v(x))\bigr), \tag{1.3}$$
$$\eta_v^{\ker}(x) := d_{Y_{v+1}}\bigl(P_{v+1}(F_v(x)),\; P_{v+1}(F_v(\Pi_v^{\parallel} x))\bigr). \tag{1.4}$$

- **Theorem 1 (`T1: defect_decomp_bound`).** For every visit $v$ and state $x \in X_v$,
  $$\delta_v(x) \;\le\; \delta_v^{\parallel}(x) + \eta_v^{\ker}(x). \tag{1.5}$$
- **Theorem 2 (`T2: linear_defect_exact_decomp`).** When $P_v, P_{v+1}, F_v, G_v$ are linear maps over any commutative ring $R$ and $x = \Pi_v^{\parallel} x + \Pi_v^{\ker} x$ with $P_v(\Pi_v^{\ker} x) = 0$, the commutation residual decomposes **additively without loss**:
  $$P_{v+1} F_v(x) - G_v P_v(x) \;=\; \underbrace{\bigl(P_{v+1} F_v(\Pi_v^{\parallel} x) - G_v P_v(x)\bigr)}_{\text{horizontal section mismatch}} \;+\; \underbrace{P_{v+1} F_v(\Pi_v^{\ker} x)}_{\text{dark-fiber leakage}}. \tag{1.6}$$
  In `NK-SPIRAL-01`, exact dark-fiber invariance $F_v(\ker P_v) \subseteq \ker P_{v+1}$ forced the second term to vanish identically. Eq. (1.6) quantifies the exact dynamical price of imperfect dark-fiber closure (`NK_WBS_leaky` arm).

### 1.3 Multi-Visit Leaky Telescope, Sharpness, and Contraction/Expansion Regimes

Let $x_v = F_{v-1} \circ \cdots \circ F_0(x_0)$ be the latent trajectory, $y_v = G_{v-1} \circ \cdots \circ G_0(P_0(x_0))$ the compressed semantic rollout, and $e_V := d_{Y_V}(P_V(x_V), y_V)$ the multi-visit tracking error. Suppose each $G_v$ is $L_v$-Lipschitz ($L_v \ge 0$), with per-visit bounds $\delta_v^{\parallel}(x_v) \le \bar{\delta}_v^{\parallel}$ and $\eta_v^{\ker}(x_v) \le \bar{\eta}_v^{\ker}$. Define the **leaky transport certificate**:
$$\mathrm{TC}_{\mathrm{leaky}}(V;\, \bar{\delta}^{\parallel}, \bar{\eta}^{\ker}, L) \;:=\; \sum_{v=0}^{V-1} \bigl(\bar{\delta}_v^{\parallel} + \bar{\eta}_v^{\ker}\bigr) \prod_{j=v+1}^{V-1} L_j. \tag{1.7}$$

- **Theorem 3 (`T3: leaky_semiconjugacy_telescope`).** For every horizon $V \in \mathbb{N}$,
  $$e_V \;\le\; \mathrm{TC}_{\mathrm{leaky}}(V;\, \bar{\delta}^{\parallel}, \bar{\eta}^{\ker}, L) \;=\; \sum_{v=0}^{V-1} \bigl(\bar{\delta}_v^{\parallel} + \bar{\eta}_v^{\ker}\bigr) \prod_{j=v+1}^{V-1} L_j. \tag{1.8}$$
- **Theorem 4 (`T4: leaky_telescope_tight_witness`).** Bound (1.8) is **globally sharp for all $V \in \mathbb{N}$**: on the explicit 2D-to-1D affine system $F(x_0, x_1) = (\frac{1}{2} x_0 + 1 + x_1,\; x_1)$, $P(x_0, x_1) = x_0$, $\Pi^{\parallel}(x_0, x_1) = (x_0, 0)$, $G(y) = \frac{1}{2} y$, initialized at $x_0 = (0, 2)$, we have $\delta_v^{\parallel} = 1 > 0$, $\eta_v^{\ker} = 2 > 0$, $L_v = \frac{1}{2}$, and **exact equality** $e_V = \mathrm{TC}_{\mathrm{leaky}}(V) = 6(1 - 2^{-V})$ at every visit $V \in \mathbb{N}$.
- **Theorem 5 (`T5: zero_leakage_reduces_to_section`).** Whenever $\bar{\eta}_v^{\ker} = 0$ for all $v < V$, Eq. (1.7) reduces identically to the horizontal section certificate $\mathrm{TC}_{\mathrm{sec}}(V) = \sum_{v=0}^{V-1} \bar{\delta}_v^{\parallel} \prod_{j=v+1}^{V-1} L_j$ (recovering `NK-SPIRAL-01` Theorem 5 as the zero-leakage specialization).
- **Theorem 6 (`T6: contraction_geometric_sum_bound` & `T6b: _field`).** If $0 \le L_j \le \rho < 1$ and $0 \le \bar{\delta}_v^{\parallel} + \bar{\eta}_v^{\ker} \le d_{\max}$ ($d_{\max} \ge 0$), then over any ordered commutative ring $R$,
  $$(1 - \rho)\,\mathrm{TC}_{\mathrm{leaky}}(V) \;\le\; d_{\max}(1 - \rho^V) \;\le\; d_{\max}, \tag{1.9}$$
  and over any ordered field $R$ (e.g. $\mathbb{Q}, \mathbb{R}$), the error is uniformly bounded for all horizons $V$:
  $$e_V \;\le\; \mathrm{TC}_{\mathrm{leaky}}(V) \;\le\; \frac{d_{\max}(1 - \rho^V)}{1 - \rho} \;\le\; \frac{d_{\max}}{1 - \rho}. \tag{1.10}$$
- **Theorem 7 (`T7: expansion_amplification_bound` & `T7b: _field`).** If $0 \le L_j \le \kappa$ with $\kappa > 1$ and $0 \le \bar{\delta}_v^{\parallel} + \bar{\eta}_v^{\ker} \le d_{\max}$, then over any ordered commutative ring $R$,
  $$(\kappa - 1)\,\mathrm{TC}_{\mathrm{leaky}}(V) \;\le\; d_{\max}(\kappa^V - 1), \tag{1.11}$$
  and over any ordered field $R$, $\mathrm{TC}_{\mathrm{leaky}}(V) \le d_{\max}\frac{\kappa^V - 1}{\kappa - 1}$, exhibiting exponential amplification of any nonzero horizontal or dark-fiber defect across visits.

---

## Pillar 2 — Successive Open-Chart Changes & Closed Holonomy Invariants

### 2.1 Transported Dynamics and Imperfect Observer Re-Anchoring

Let $g_v : X_v \xrightarrow{\sim} X'_v$ be visit-indexed invertible chart changes (bijections in the metric setting; $g_v \in \mathrm{GL}(d_v, R)$ in the linear setting), with transported transitions and covariant horizontal projectors:
$$F'_v := g_{v+1} \circ F_v \circ g_v^{-1}, \qquad \Pi'^{\parallel}_v := g_v \circ \Pi_v^{\parallel} \circ g_v^{-1}. \tag{2.1}$$
Let $P'_v : X'_v \to Y_v$ be a re-anchored observer in chart $X'_v$ with **observer-transport drift** bounded by $\gamma_v \ge 0$:
$$d_{Y_v}\bigl(P'_v(g_v x),\; P_v(x)\bigr) \;\le\; \gamma_v. \tag{2.2}$$

- **Theorem 8 (`T8: covariant_chart_defect_invariance`).** When observer re-anchoring is exact ($\gamma_v = 0$, i.e. $P'_v = P_v \circ g_v^{-1}$), **all three** per-visit quantities — total defect $\delta_v$, horizontal section mismatch $\delta_v^{\parallel}$, and tangent-kernel leakage $\eta_v^{\ker}$ — are **identically invariant** under arbitrary invertible chart changes (zero condition-number blowup):
  $$\delta'_v(g_v x) = \delta_v(x), \qquad \delta'^{\parallel}_v(g_v x) = \delta_v^{\parallel}(x), \qquad \eta'^{\ker}_v(g_v x) = \eta_v^{\ker}(x). \tag{2.3}$$
- **Theorem 9 (`T9: single_step_chart_change_defect_bound`).** Under imperfect observer re-anchoring with drift bounds $\gamma_v, \gamma_{v+1}$ and $L_v$-Lipschitz $G_v$, the observed single-visit defect in the new charts satisfies
  $$d_{Y_{v+1}}\bigl(P'_{v+1}(F'_v(g_v x)),\; G_v(P'_v(g_v x))\bigr) \;\le\; \delta_v^{\parallel}(x) + \eta_v^{\ker}(x) + \gamma_{v+1} + L_v \gamma_v. \tag{2.4}$$

### 2.2 Explicit Multi-Visit Bounds Across Successive Chart Changes

Let $x'_v = F'_{v-1} \circ \cdots \circ F'_0(g_0 x_0) = g_v(x_v)$ be the transported latent trajectory and $y'_v = G_{v-1} \circ \cdots \circ G_0(P'_0(g_0 x_0))$ the transported semantic rollout.

- **Theorem 10 (`T10: successive_chart_change_telescope_bound` — Step-Wise Certificate).** Aggregating local per-visit defects across successive chart changes yields the explicit multi-visit error bound:
  $$e'_V := d_{Y_V}\bigl(P'_V(x'_V),\; y'_V\bigr) \;\le\; \sum_{v=0}^{V-1} \bigl(\bar{\delta}_v^{\parallel} + \bar{\eta}_v^{\ker} + \gamma_{v+1} + L_v \gamma_v\bigr) \prod_{j=v+1}^{V-1} L_j. \tag{2.5}$$
- **Theorem 11 (`T11: successive_chart_change_endpoint_bound` — Sharp Interior Cancellation).** Because exact dynamical transport telescopes ($x'_V = g_V x_V$), all interior observer drifts $\gamma_1, \dots, \gamma_{V-1}$ **cancel identically** in the true endpoint comparison:
  $$d_{Y_V}\bigl(P'_V(x'_V),\; y_V\bigr) \;\le\; \gamma_V + \mathrm{TC}_{\mathrm{leaky}}(V), \tag{2.6}$$
  $$d_{Y_V}\bigl(P'_V(x'_V),\; y'_V\bigr) \;\le\; \gamma_V + \Bigl(\prod_{j=0}^{V-1} L_j\Bigr)\gamma_0 + \mathrm{TC}_{\mathrm{leaky}}(V). \tag{2.7}$$
  *Diagnostic contrast:* Eq. (2.5) explains why naive per-visit empirical certificates inflate when intermediate probes suffer chart-change mismatch $\gamma_v > 0$, whereas Eqs. (2.6)–(2.7) prove that true semantic drift depends only on endpoint anchoring $(\gamma_0, \gamma_V)$ and intrinsic leaky dynamics.

### 2.3 Closed Holonomy Invariance vs. Exact Open-Chain Mismatch Law

For linear visit transports $\Phi_v \in \mathrm{Mat}_n(R)$ and vertex gauges $g_v \in \mathrm{GL}_n(R)$ over any commutative ring $R$, let $H = \Phi_{V-1}\cdots\Phi_0$, $\Phi'_v = g_{v+1}\Phi_v g_v^{-1}$, and $H' = \Phi'_{V-1}\cdots\Phi'_0 = g_V H g_0^{-1}$.

- **Theorem 12 (`T12: closed_holonomy_trace_power_invariance`).** If the chart sequence closes ($g_V = g_0$), then $H' = g_0 H g_0^{-1}$ and every trace power is identically invariant:
  $$\mathrm{tr}\bigl((H')^m\bigr) \;=\; \mathrm{tr}(H^m) \qquad (\forall m \in \mathbb{N}). \tag{2.8}$$
- **Theorem 13 (`T13: open_holonomy_trace_mismatch_identity`).** For any open chart sequence ($g_V \neq g_0$ in general), over any commutative ring $R$, writing $h_{\mathrm{base}} := g_0^{-1} g_V$ and $h_{\mathrm{end}} := g_V g_0^{-1}$,
  $$\mathrm{tr}(H') - \mathrm{tr}(H) \;=\; \mathrm{tr}\bigl((h_{\mathrm{base}} - I) H\bigr) \;=\; \mathrm{tr}\bigl((h_{\mathrm{end}} - I)(g_0 H g_0^{-1})\bigr), \tag{2.9}$$
  and whenever the initial chart is anchored ($g_0 = I$, so $h := g_V g_0^{-1} = g_V$),
  $$\mathrm{tr}(H') - \mathrm{tr}(H) \;=\; \mathrm{tr}\bigl((h - I) H\bigr). \tag{2.10}$$
- **Theorem 14 (`T14: open_chart_mismatch_nonzero_witness` — Counterexample `CE-O2`).** Even when the open-chain end-mismatch $h = g_1 g_0^{-1}$ is **strictly orthogonal** ($h^\top h = I_2 \in O(2, \mathbb{Z})$) with either $\det(h) = +1$ ($R(\pi/2) = \bigl[\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\bigr]$) or $\det(h) = -1$ (swap reflection $\bigl[\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\bigr]$) acting on $H = \mathrm{diag}(2, 3)$, we have $\mathrm{tr}(H') = 0 \neq 5 = \mathrm{tr}(H)$. Orthogonality and volume preservation do not protect holonomy invariants when the chart loop fails to close (`chi_chart` diagnostic in `NK_WBS_leaky`).

---

## Pillar 3 — Wrong-Basin Indistinguishability (`WBI`) Impossibility Theorem

### 3.1 Euclidean Isometry Invariance of Trajectory Gram Representations

For a $(V+1)$-visit trajectory $X : \mathrm{Fin}(V+1) \to R^d$ over an ordered field $R$, define the trajectory mean $\bar{x} = \frac{1}{V+1}\sum_{t=0}^{V} x_t$, centered states $\tilde{x}_u = x_u - \bar{x}$, step displacements $\Delta_u = x_{u+1} - x_u$, and the three trajectory Gram matrices:
$$G^{\mathrm{state}}_{u,v}(X) = \langle \tilde{x}_u, \tilde{x}_v \rangle, \qquad G^{\mathrm{delta}}_{u,v}(X) = \langle \Delta_u, \Delta_v \rangle, \qquad G^{\mathrm{sd}}_{u,v}(X) = \langle \tilde{x}_u, \Delta_v \rangle. \tag{3.1}$$
Let $(Q, b) \in O(d, R) \ltimes R^d$ act by Euclidean affine isometry $x \mapsto Q x + b$ ($Q^\top Q = Q Q^\top = I_d$).

- **Theorem 15 (`T15: isometry_preserves_gram_invariants`).** Under every Euclidean isometry $(Q, b) \in O(d, R) \ltimes R^d$, letting $X'_t = Q X_t + b$, all three Gram matrices are identically invariant:
  $$G^{\mathrm{state}}(X') = G^{\mathrm{state}}(X), \qquad G^{\mathrm{delta}}(X') = G^{\mathrm{delta}}(X), \qquad G^{\mathrm{sd}}(X') = G^{\mathrm{sd}}(X), \tag{3.2}$$
  and therefore **every functional $\Phi(G^{\mathrm{state}}, G^{\mathrm{delta}}, G^{\mathrm{sd}})$ factoring through them** — including `CanonSpiral`'s 36D $O(d)$-invariant representation (`CTRL_canon36_clock_conf`), pairwise distances, step norms, turning angles, and Gram spectra — takes identically the same value on $X'$ and $X$.
- **Theorem 16 (`T16: isometry_preserves_contraction_and_holonomy`).** Transporting a recurrent map $F$ by $(Q, b)$ via $\tilde{F}(y) = Q F(Q^\top(y - b)) + b$ with transported attractor $\tilde{x}^* = Q x^* + b$ and covariant observer $\tilde{P}(y) = P(Q^\top(y - b))$ identically preserves: (i) squared contraction distance $\|\tilde{F}(Q x + b) - \tilde{x}^*\|^2 = \|F(x) - x^*\|^2$, (ii) all closed holonomy trace powers $\mathrm{tr}((Q H Q^\top)^m) = \mathrm{tr}(H^m)$, (iii) zero commutation defect, and (iv) zero tangent-kernel leakage.

### 3.2 The Wrong-Basin Indistinguishability (`WBI`) Impossibility Theorem

Consider the exact rational 2D contracting inward spiral over $\mathbb{Q}$ with linear part
$$A := \frac{1}{2}\begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}, \qquad \|A u\|^2 = \frac{1}{4}\|u\|^2, \qquad A^2 = -\frac{1}{4} I_2, \tag{3.3}$$
and the paired recurrent systems initialized from the **exact same neutral origin** $x_0 = (0, 0)$:
- **`RESOLVE` system:** $x^* = (1, 0)$ (semantic label $+1$), $F_+(x) = A(x - x^*) + x^*$, trajectory $X^+_v = F_+^v(0)$;
- **`REINFORCE_WRONG` system:** $x_w = -x^* = (-1, 0)$ (semantic label $-1$), $F_-(x) = A(x - x_w) + x_w$, trajectory $X^-_v = F_-^v(0)$.

- **Theorem 17 (`T17: wrong_basin_indistinguishability_impossibility` — `WBI`).** For every visit horizon $V \in \mathbb{N}$:
  1. $x^* \neq x_w$, both are attracting fixed points, and both trajectories contract strictly as $\|X^+_{v+1} - x^*\|^2 = \frac{1}{4}\|X^+_v - x^*\|^2$ and $\|X^-_{v+1} - x_w\|^2 = \frac{1}{4}\|X^-_v - x_w\|^2$ with genuine $\pi/2$ spiral rotation.
  2. The trajectories are linked by the orientation-preserving orthogonal isometry $Q = -I_2 \in \mathrm{SO}(2) \subset O(2)$: $X^-_v = Q X^+_v$ for all $v$, yielding identical $G^{\mathrm{state}}$, $G^{\mathrm{delta}}$, $G^{\mathrm{sd}}$, uncentered $G^{\mathrm{raw}}$, identical contraction rate, identical closed holonomy trace powers, and (by `T16`) identical zero commutation defect and zero kernel leakage under covariant observation.
  3. **Impossibility:** For **any** codomain $\Omega$ and **any** $O(2)$-invariant trajectory observable $\mathcal{O}$ (in particular any functional of $(G^{\mathrm{state}}, G^{\mathrm{delta}}, G^{\mathrm{sd}})$ or `CanonSpiral` 36D),
     $$\mathcal{O}(X^-) \;=\; \mathcal{O}(X^+). \tag{3.4}$$
  No purely $O(d)$-invariant geometric trajectory descriptor can separate `RESOLVE` from `REINFORCE_WRONG`.
- **Theorem 18 (`T18: unsigned_line_witness_insufficient`).** Even supplying an observer with the **exact separating semantic line** $w \in \mathbb{Q}^2$ *without sign/orientation* — i.e., the unsigned 1D axis distance $|w^\top x|$ — still fails identically at both attractors and every visit $v \in \mathbb{N}$:
  $$|\langle w, x^* \rangle| = |\langle w, x_w \rangle|, \qquad |\langle w, X^+_v \rangle| = |\langle w, X^-_v \rangle|. \tag{3.5}$$
  Orientation (sign) is strictly irreducible.

---

## Pillar 4 — Minimal Extra Observable (`NK-WBS`: Signed Contragredient Semantic Witness)

### 4.1 $\mathrm{GL}(d)$-Invariant Contragredient Witness and Affine-Invariant Mahalanobis Basin LLR

To break the `WBI` impossibility barrier without surrendering coordinate-transport invariance, equip the observer with a **1D signed contragredient semantic witness** $w \in X^*$ transforming under any invertible chart change $g \in \mathrm{GL}(d, R)$ by the contragredient (dual-space) law:
$$w' := (g^{-1})^\top w \qquad \bigl((w')^\top = w^\top g^{-1}\bigr). \tag{4.1}$$
In empirical calibrated latent spaces equipped with a calibrated precision matrix $M \succ 0$ (e.g. regularized inverse covariance $M_v = (\Sigma_v + \lambda_v I)^{-1}$ fitted on disjoint calibration data) and valid/wrong basin anchors $(\mu_v, \mu_w)$, define the **Mahalanobis basin log-likelihood ratio (`NK_WBS_aff`)**:
$$\Lambda(M, \mu_v, \mu_w, x) \;:=\; q_M(x - \mu_w) - q_M(x - \mu_v), \qquad q_M(u) := \langle u, M u \rangle, \tag{4.2}$$
with covariant anchor transport $\mu'_v = g \mu_v + b$, $\mu'_w = g \mu_w + b$ and contragredient metric transport $M' = (g^{-1})^\top M g^{-1}$.

- **Theorem 19 (`T19: signed_witness_gl_invariant`).** For **every** invertible linear chart change $g \in \mathrm{GL}(d, R)$ (strictly stronger than $O(d)$ — invariant under arbitrary non-orthogonal shears and anisotropic rescalings):
  $$\langle (g^{-1})^\top w,\; g x \rangle \;=\; \langle w, x \rangle. \tag{4.3}$$
- **Theorem 20 (`T20: mahalanobis_basin_llr_aff_invariant`).** For **every** invertible affine chart change $(g, b) \in \mathrm{GL}(d, R) \ltimes R^d$,
  $$\Lambda\bigl((g^{-1})^\top M g^{-1},\; g \mu_v + b,\; g \mu_w + b,\; g x + b\bigr) \;=\; \Lambda(M, \mu_v, \mu_w, x). \tag{4.4}$$
- **Theorem 20b (`T20b: mahalanobis_llr_affine_witness_form`).** Whenever $M^\top = M$, the quadratic term $q_M(x)$ cancels identically and $\Lambda$ reduces algebraically to a **1D signed affine contragredient witness**:
  $$\Lambda(M, \mu_v, \mu_w, x) \;=\; \langle w_{\mathrm{aff}}, x \rangle + \bigl(q_M(\mu_w) - q_M(\mu_v)\bigr), \qquad w_{\mathrm{aff}} := 2 M(\mu_v - \mu_w). \tag{4.5}$$
  Thus `NK_WBS_aff` ($\Lambda_v$, its velocity $\Delta \Lambda_v = \Lambda_{v+1} - \Lambda_v$, and basin-transport residual $\delta_{\mathrm{basin}}$) is literally the minimal 1D signed contragredient coordinate upgraded to full affine invariance.

### 4.2 Universal Separation, Leaky Basin Certification, and the Dark-Fiber Boundary

- **Theorem 21 (`T21: minimal_signed_witness_separates_basins`).**
  1. *Universal separation:* For **any** two distinct attractors $x^* \neq x_w$ in $R^d$ over any ordered field $R$, the Euclidean Mahalanobis LLR strictly separates them: $\Lambda(I, x^*, x_w, x^*) > 0 > \Lambda(I, x^*, x_w, x_w)$.
  2. *Concrete `WBI` separation:* On the `WBI` inward-spiral pair (`T17`), $w = (1, 0)$ and $\Lambda(I_2, x^*, x_w, \cdot)$ strictly separate both the attractors ($W(x^*) = 1 > 0 > -1 = W(x_w)$; $\Lambda(x^*) = 4 > 0 > -4 = \Lambda(x_w)$) and **every post-initial spiral iterate** ($W(X^+_{v+1}) > 0 > W(X^-_{v+1})$ for all $v \in \mathbb{N}$).
- **Theorem 22 (`T22: leaky_witness_basin_certification`).** Combining Pillar 1 (`T3`) with a 1-Lipschitz signed witness $W : Y_V \to R$ ($W(y_1) - W(y_2) \le d_{Y_V}(y_1, y_2)$): whenever the compressed semantic rollout witness strictly clears the leaky transport certificate,
  $$W(y_V) \;>\; \mathrm{TC}_{\mathrm{leaky}}(V;\, \bar{\delta}^{\parallel}, \bar{\eta}^{\ker}, L) \implies W\bigl(P_V(x_V)\bigr) \;>\; 0, \tag{4.6}$$
  certifying that the true latent state $x_V$ lies strictly inside the positive semantic basin despite nonzero section mismatch and nonzero dark-fiber leakage.
- **Theorem 23 (`T23: witness_dark_fiber_failure_counterexample` — `WBS-DF`).** If the basin displacement lies in the witness kernel ($x^* - x_w \in \ker w$, i.e. $\langle w, x^* - x_w \rangle = 0$), then **even a signed contragredient witness fails identically in every $\mathrm{GL}(d)$ chart**: $\langle w', g x^* \rangle = \langle w', g x_w \rangle$. Concretely, on the `WBI` pair, the nonzero witness $w_\perp = (0, 1) \neq 0$ satisfies $x^* - x_w = (2, 0) \in \ker(w_\perp)$ and $W_\perp(x^*) = 0 = W_\perp(x_w)$.
- **Theorem 24 (`T24: signed_witness_separation_iff`).** **Exact Necessity-and-Sufficiency Boundary:** Over any ordered commutative ring $R$, a linear signed contragredient witness $w$ distinguishes $x^*$ from $x_w$ (and up to sign $\pm w$ strictly orders $x^*$ above $x_w$) **if and only if** the basin difference avoids the witness dark fiber:
  $$\langle w, x^* \rangle \neq \langle w, x_w \rangle \;\Longleftrightarrow\; \bigl(\langle w, x_w \rangle < \langle w, x^* \rangle \;\lor\; \langle -w, x_w \rangle < \langle -w, x^* \rangle\bigr) \;\Longleftrightarrow\; x^* - x_w \notin \ker(w). \tag{4.7}$$

---

## Summary Map to Empirical Arms (`PREREGISTRATION.json`)

| Theoretical Construct | Equation / Lean Theorems | Empirical Operationalization |
| :--- | :--- | :--- |
| $O(d)$-invariant trajectory Gram block $(G^{\mathrm{state}}, G^{\mathrm{delta}}, G^{\mathrm{sd}})$ | Eqs. (3.1)–(3.4), `T15`–`T18` | `CTRL_canon36_clock_conf` (`CanonSpiral` 36D baseline — proven insufficient alone for wrong-basin separation) |
| Leaky semiconjugacy decomposition $(\delta_v^{\parallel}, \eta_v^{\ker})$ & chart mismatch $\chi_{\mathrm{chart}}$ | Eqs. (1.5)–(1.11), (2.4)–(2.10), `T1`–`T14` | `NK_WBS_leaky` ($\delta_{\mathrm{par}}$, $\eta_{\mathrm{ker}}$, $\chi_{\mathrm{chart}}$) |
| 1D signed affine contragredient witness / Mahalanobis basin LLR $\Lambda_v$ | Eqs. (4.1)–(4.7), `T19`–`T24` | `NK_WBS_aff` ($\Lambda_v$, $\Delta \Lambda_v$, $\delta_{\mathrm{basin}}$) and `NK_WBS_full` |
| Width-free counterfactual-flip vs. rewrite metric asymmetry | Eq. (4.4) congruence $M' = (g^{-1})^\top M g^{-1}$, `T20` | `NK_WBS_pair` (zero target labels) |
