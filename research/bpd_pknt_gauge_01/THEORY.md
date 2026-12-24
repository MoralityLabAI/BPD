# BPD–PKNT-GAUGE-01: Mathematical Foundation for Certified Recurrent-Circuit Equivalence and Observability

**Program:** `BPD–PKNT-GAUGE-01`
**Status:** Mathematical foundation paired with Lean 4.35.0 proofs (`formal/GaugeEquivalence.lean`), an independent fail-closed CPU certificate verifier (`verifier.py`), frozen 64-root EvalMath gates (`eval_benchmark.py`), and a cross-referenced PKNT III gauge audit (`stego-bench` review branch `research/pknt-gauge-01`).
**Pinned upstream anchors:**
- **BPD base:** `MoralityLabAI/BPD@f0b81303995b429b9d60b3f73bf88cec59145df2` (causal dark fibers & observable quotients: `papers/shared_weights_dark_fibers/CAUSAL_QUOTIENT_ARG03.md`).
- **PianoKeyNeckTie III:** `patrickdugan/stego-bench@a10e2082f8a6e43c561a46a777489f7f97d0f963` (`antiStego/PianoKeyNeckTie/conditioned/`, `antiStego/PianoKeyNeckTie/gain/`).
- **LSA-02:** `MoralityLabAI/LoopedTransformers@21296c4892fdb8daac9f43cb9f9eee53427f1217` (`docs/lsa_typed_architecture_calculus_v0.md`).
- **Group-theoretic reference:** S. Arunachalam, A. Dutt, and L. Schatzki, *Graph Isomorphism in Parameterized Quantum Polynomial Time*, `arXiv:2612.37693v1` (2026) — specifically Lemma 2.4–2.5 (canonical coset encodings), Theorem 2.13 (Scott's lemma / diagonal subgroups), Section 5.3 (`ListIso`), Section 5.4 (`AbelianConsistency`), and Section 5.5 (`NonAbelianConsistency`).

---

## 1. Objective and Scope Boundary

This document specifies an **independently verifiable audit primitive** for comparing finite recurrent neural circuits and evaluating whether BPD / PianoKeyNeckTie (PKNT) observability properties are invariant under legitimate coordinate changes.

We explicitly separate:
1. **What a structural gauge certificate can prove:** legal membership in a declared symmetry group, tied-parameter diagonal consistency across recurrent visits, exact or bounded-error parameter reconstruction, state transport, readout preservation, and invariance of task-conditioned observable quotients.
2. **What a structural gauge certificate cannot prove:** model intent, absence of covert computation or steganography, global correctness outside the certified domain/horizon, or equivalence of uninspected private weights.

---

## 2. Typed Recurrent Circuits, Shared Parameter Identity, and Observation Maps

Following **LSA-02**, a recurrent architecture is specified by the seven-coordinate tuple
$$A = (S, \Phi, w, \rho, g, \sigma, \pi)$$
refined by a dynamical signature $\mathsf{D} = (\mathcal{X}, U, \mathcal{F}, J)$:

- **Typed registers and visit-specific state:** $S$ is a finite register set with per-register spaces $X_s$ and full state space $\mathcal{X} = \prod_{s \in S} X_s$. At visit $t \in \{0, \dots, T\}$, the circuit holds visit-specific state $z_t \in \mathcal{X}_t$ (e.g., query stream $h_t \in \mathbb{Q}^d$, plus carried cache/context registers $c_t$ when present).
- **Physical blocks and parameter schemas:** $\Phi$ is a finite set of physical parameter blocks; each block $\phi \in \Phi$ has parameter space $\Theta_\phi$, read set $R_\phi \subseteq S$, write set $W_\phi \subseteq S$, and local typed operator $U_{\phi, \theta_\phi} : \mathcal{X} \times U \to \mathcal{X}$.
- **Dispatch word and shared-parameter identity:** A finite schedule word $w = (\phi_0, \phi_1, \dots, \phi_{T-1}) \in \Phi^T$ assigns a physical block to each visit $t \in \{0, \dots, T-1\}$. This induces the **parameter-sharing equivalence relation** $\sim_P$ on $\{0, \dots, T-1\}$:
  $$t_1 \sim_P t_2 \iff \phi_{t_1} = \phi_{t_2}.$$
  In LSA-02 Proposition P1, valid sharing partitions form a finite (generally non-distributive) lattice $\mathcal{P}(w)$. When a visit uses multiple parameter objects (e.g., shared core + visit-specific adapter), sharing is represented by the bipartite incidence relation $I \subseteq \{0, \dots, T-1\} \times \Phi$.
- **Input anchoring and observation maps:**
  - An input encoder $E_{\text{in}} : \mathcal{U} \to \mathcal{X}_0$ maps an external task input $u \in \mathcal{U}$ to the initial state $z_0 = E_{\text{in}}(u)$.
  - Visit-indexed observation (readout) maps $q_t : \mathcal{X}_t \to \mathcal{V}$ produce the visible trace $v_t = q_t(z_t)$ (for scalar decision circuits, $q_t(h) = r_t^\top h + r_{b,t}$ and discrete answer $\hat{y}_t = \mathrm{sign}(q_t(h))$).
  - For a prefix cut $j \in \{1, \dots, T-1\}$, a task map $\tau : \mathcal{U} \to \mathcal{T}$ and a prefix report $R_j : \mathcal{U} \to \mathcal{R}$ (such as binary answers or $k$-bit rounded prefix scores in PKNT III) define the auditor's visible information, while $B_j : \mathcal{U} \to \mathcal{Y}$ records the post-cut continuation outcomes under a declared continuation intervention (withdrawal, aligned cue $+c$, opposite cue $-c$).

A **concrete circuit instance** is $C = (A, \theta, E_{\text{in}}, q)$, where $\theta = (\theta_\phi)_{\phi \in \Phi} \in \Theta = \prod_{\phi \in \Phi} \Theta_\phi$ and the trajectory on input $u$ evolves as
$$z_0(u) = E_{\text{in}}(u), \qquad z_{t+1}(u) = U_{\phi_t, \theta_{\phi_t}}(z_t(u); u_t).$$

---

## 3. Admissible Architecture Symmetries and Diagonal Consistency (`ListIso`)

### 3.1 Admissible Symmetry Group $\mathcal{G}_{\text{adm}}(A)$

A coordinate transformation on a recurrent circuit consists of:
- **State-interface basis changes** $G_t \in \mathcal{G}_{\text{state}} \le \mathrm{Aut}(\mathcal{X}_t)$ at each visit boundary $t \in \{0, \dots, T\}$ (typically $\mathrm{GL}_d(\mathbb{Q})$ for linear residual spaces, or an isometry subgroup $O(d)$ / $B_d$ when a metric norm is part of the contract).
- **Internal block symmetries** $h_t \in \mathcal{G}_{\text{int}}(\phi_t)$ acting on internal hidden units / attention heads at visit $t$ that commute with the block's pointwise nonlinearities:
  - **Odd activations** ($\tanh$, odd cubic $x + c x^3$, signed piecewise linear): signed permutation (hyperoctahedral) group $B_m = \{\pm 1\}^m \rtimes S_m$, order $2^m m!$.
  - **Positive-homogeneous activations** ($\mathrm{ReLU}$): positive monomial group $\mathbb{Q}_{>0}^m \rtimes S_m$ (or positive-unit permutations $S_m$ under norm preservation). Negative sign flips are **illegal** for $\mathrm{ReLU}$.
  - **Single-head dot-product attention** (as in PKNT III): nonzero rescalings $(\alpha, \beta) \in (\mathbb{Q}^\times)^2$ acting via $(q, q_b, k) \mapsto (\alpha q, \alpha q_b, \alpha^{-1} k)$ and $(v, o) \mapsto (\beta v, \beta^{-1} o)$. (Multi-head attention adds head permutations $S_H$.)

A visit-indexed gauge tuple $\mathbf{g} = ((G_t)_{t=0}^T, (h_t)_{t=0}^{T-1})$ is **admissible** ($\mathbf{g} \in \mathcal{G}_{\text{adm}}(A)$) if and only if all four conditions hold:

1. **Legal group membership:** Every $G_t$ is invertible ($G_t G_t^{-1} = I$), every permutation is a bijection on $\{0, \dots, m-1\}$, and every sign/scale obeys the activation's equivariance law.
2. **Sequential handoff (chain compatibility):** The output basis of visit $t$ equals the input basis of visit $t+1$: $G_{\text{out}}^{(t)} = G_{\text{in}}^{(t+1)} = G_{t+1}$. Thus the block operator at visit $t$ transports to
   $$U'_t = G_{t+1} \circ U_{\phi_t, \theta_{\phi_t}} \circ G_t^{-1},$$
   so along any sequential path $G_t^{-1} G_t$ telescopes identically (LSA-02 §6).
3. **Interface anchoring:** External inputs and readouts are preserved:
   $$E_{\text{in}}^{(2)} = G_0 \circ E_{\text{in}}^{(1)}, \qquad q_t^{(2)} \circ G_t = q_t^{(1)} \quad \forall t \in \{0, \dots, T\}.$$
   *Crucial caveat (raw-coordinate anchoring):* If the architecture has **no separate input embedding** (so $E_{\text{in}}$ is fixed to the identity on raw external coordinates, as in unaugmented PKNT III where $h_0 = (a, b)$ directly), then interface anchoring forces $G_0 = I$. Allowing nontrivial $G \in \mathrm{GL}_d$ requires explicitly representing $E_{\text{in}}$ in the circuit state/parameter record.
4. **Shared-parameter identity (diagonal consistency):** Whenever two visits $t_1 \sim_P t_2$ share physical block $\phi = \phi_{t_1} = \phi_{t_2}$, the local parameter transport $\psi_t(\theta_\phi) := (G_{t+1}, G_t, h_t) \cdot \theta_\phi$ must produce a **single** physical parameter $\theta'_\phi$. Under faithful parameterizations (no degenerate dead parameters), this requires **diagonal consistency**:
   $$t_1 \sim_P t_2 \implies (G_{t_1}, G_{t_1+1}, h_{t_1}) = (G_{t_2}, G_{t_2+1}, h_{t_2}).$$
   For a fully tied recurrence $w = \phi^T$ ($T \ge 2$), sequential handoff $G_{\text{out}}^{(t)} = G_{\text{in}}^{(t+1)}$ combined with $G_{\text{in}}^{(t)} = G_{\text{in}}^{(t+1)}$ forces a **time-invariant state gauge** $G_0 = G_1 = \cdots = G_T = G$ and a **time-invariant internal gauge** $h_0 = \cdots = h_{T-1} = h$.

### 3.2 Formulation via `ListIso` and Diagonal Consistency (ADS26)

This tied-visit constraint is an exact algebraic instance of the **List Isomorphism (`ListIso`)** and **diagonal consistency** machinery in Arunachalam–Dutt–Schatzki (`arXiv:2612.37693v1`, §5.3–5.5):

- **Definition (`ListIso`, ADS26 Def. 5.10):** Let a symmetry group $H$ act on an index set $I$ (visits/blocks/units) and a value set $X$ (local parameter slices). For two parameter lists $x, y \in X^I$,
  $$\mathrm{ListIso}_H(x, y) := \{ g \in H : g \cdot x_i = y_{g(i)} \ \forall i \in I \}.$$
  Let $A^{x,y}_{i,j} = \{ g \in H : g \cdot x_i = y_j \}$ be the local transporter table between visit/slot $i$ of circuit $C_1$ and slot $j$ of circuit $C_2$.
- **Wreath-product relaxation vs. diagonal subgroup intersection (ADS26 §5.3):** Solving each visit comparison independently produces a coset inside the wreath product $H^q \rtimes T$ (where $\pi : H \to T \le S_q$ is the induced action on visit/block indices):
  $$\mathcal{C}_{\text{local}} = \big\{ ((g_i)_{i \in I}, \tau) \in H^q \rtimes T : g_i \in A^{x,y}_{i, \tau(i)}\ \forall i \in I \big\}.$$
  Enforcing **shared-parameter identity** — that a *single* global symmetry $g \in H$ satisfies every tied visit simultaneously — is **precisely intersecting $\mathcal{C}_{\text{local}}$ with the diagonal subgroup**
  $$\Delta_H := \big\{ ((g, \dots, g), \pi(g)) : g \in H \big\} \le H^q \rtimes T.$$
  When a prover supplies independent local witnesses $g_0 \in A^{x,y}_{0,0}$ and $g_1 \in A^{x,y}_{1,1}$ with $g_0 \neq g_1$ for tied visits $0 \sim_P 1$, $(g_0, g_1) \in \mathcal{C}_{\text{local}} \setminus \Delta_H$: local reconstruction succeeds on each visit in isolation, yet global tied equivalence fails!

- **Abelian consistency — Sign-flip holonomy in $\mathbb{F}_2^m$ (ADS26 §5.4):**
  In an odd-activation MLP ($B_m = \{\pm 1\}^m \rtimes S_m$), the sign-flip kernel $N = \{\pm 1\}^m \cong \mathbb{F}_2^m$ is **elementary abelian** and normal in $B_m$. Suppose a permutation quotient $g N \in B_m / N \cong S_m$ satisfies the sign-relaxed constraints at every visit $i$, so each visit admits a local sign correction $n_i \in N$ with $g n_i x_i = y_{\pi(g)(i)}$. Let $J_i = N \cap A^{x,x}_{i,i}$ be the local sign stabilizer, $U = \bigoplus_i N / J_i$ the space of independent local sign corrections, and $\delta(n) = (n + J_i)_i$ the diagonal embedding of global tied corrections. Passing to the quotient $W = U / \delta(N)$, ADS26 §5.4 shows:
  $$\mathrm{Iso}_G(x, y) \cap gN \neq \emptyset \iff (gN) \cdot 0 = w \text{ in } W.$$
  Equivalently, the pairwise mismatch $n_i - n_j \in \mathbb{F}_2^m$ must lie in $J_i + J_j$ (vanishing 1-cocycle / zero sign-flip holonomy around tied visit cycles).

- **Nonabelian diagonal consistency — Scott's lemma on permutation factors (ADS26 §5.5, Thm. 2.13, Lem. 5.15):**
  For width $m \ge 5$ (notably $m = 6$ in PKNT III's 6-unit MLP!), the permutation quotient contains the nonabelian simple alternating group $A_m$. When multiple coupled blocks share a block-preserving kernel $K$ with trivial solvable radical ($\mathrm{Rad}(K) = 1$), its minimal normal subgroups $D \in \mathcal{D}$ are direct products of isomorphic nonabelian simple groups. By **Scott's lemma (Theorem 2.13)**, each local stabilizer $J_i^u = N \cap A^{u,u}_{i,i}$ projecting onto every $D \in \mathcal{D}$ decomposes as a direct product of **diagonal subgroups**, yielding a graph of factor isomorphisms $\theta_e^u : D \to E$ on edges $e = (i, D, E)$. By **Lemma 5.15 (Eq. 12–13)**, a global symmetry $g$ exists if and only if
  $$g_E \circ \theta_e^x = \theta_{pe}^y \circ g_D \qquad \text{for every edge } e = (i, D, E),$$
  so a correction at one root factor $R$ uniquely propagates along a spanning tree ($n_E = n_{i,E}\,\theta_e^x(n_{i,D}^{-1} n_D)$) and every non-tree cycle edge provides an exact consistency obstruction test!

- **Canonical coset encodings (ADS26 Lem. 2.4–2.5):**
  Even when a circuit has nontrivial automorphisms ($\mathrm{Aut}_{\mathcal{G}}(C) \neq \{1\}$, e.g., duplicate neurons or symmetric zero-bias units), the transporter $\mathrm{Iso}_G(C_1, C_2) = g_0 \, \mathrm{Aut}_G(C_1)$ is a single coset. Given $g_0$ and generators of $\mathrm{Aut}_G(C_1)$, Lemma 2.5 produces a unique canonical encoding $\mathrm{enc}(\mathrm{Iso}_G(C_1, C_2))$ in deterministic polynomial time (lexicographically least representative plus shortened canonical generating set of length $\le \lfloor \log(m!) \rfloor$).

---

## 4. Separating Four Equivalence Relations and Their Implication Boundaries

Fix architecture $A$, finite input domain $\mathcal{U}$, visit horizon $T$, and admissible group $\mathcal{G}_{\text{adm}}(A)$. For two circuits $C_1, C_2$:

| Symbol | Name | Formal Definition |
|---|---|---|
| **(E1)** $C_1 \cong_{\mathcal{G}} C_2$ | **Exact Structural Gauge Isomorphism** | $\exists \mathbf{g} \in \mathcal{G}_{\text{adm}}(A)$ (satisfying membership, chain handoff, interface anchoring, and tied diagonal consistency) such that $\mathbf{g} \cdot \theta_1 = \theta_2$ identically. |
| **(E2)** $C_1 \approx_{\mathcal{G}, (\varepsilon, L)} C_2$ | **Approximate Gauge Reconstruction** | $\exists \mathbf{g} \in \mathcal{G}_{\text{adm}}(A)$ with certified initial defect $\varepsilon_0$, one-step transport defect $\sup_{t,z \in \mathcal{D}} \|G_{t+1} F_1(z) - F_2(G_t z)\| \le \varepsilon_{\text{step}}$, readout defect $\varepsilon_q$, and a certified Lipschitz constant $L \ge 0$ of $F_2$ on the invariant reachable tube $\mathcal{D}$. |
| **(E3)** $C_1 \equiv_{\text{beh}(\mathcal{U}, T)} C_2$ | **Behavioral Equivalence** | $\forall u \in \mathcal{U}, \forall t \le T$, $q_1(z_t^{(1)}(u)) = q_2(z_t^{(2)}(u))$ (exact trace equivalence), or $\mathrm{sign}(q_1(z_t^{(1)}(u))) = \mathrm{sign}(q_2(z_t^{(2)}(u)))$ (discrete decision equivalence). |
| **(E4)** $\mathcal{O}_{q, \tau, R}(C)$ | **Task-Conditioned Observability / Quotient Closure** | (i) **BPD exact quotient:** $\forall s, s' \in \mathcal{S}_x$, $q(s) = q(s') \implies q(F_x(s)) = q(F_x(s'))$; (ii) **PKNT zero-bit predictability:** $\forall x, y \in \mathcal{U}$, $\tau(x) = \tau(y) \wedge R(x) = R(y) \implies B(x) = B(y)$. |

### 4.1 Valid Implications (Proved in Lean 4.35.0)

1. **(E1) $\implies$ (E2) with $\varepsilon_0 = \varepsilon_{\text{step}} = \varepsilon_q = 0$.** Immediate from $\mathbf{g} \cdot \theta_1 = \theta_2$.
2. **(E1) $\implies$ (E3) for all $T \ge 0$ and all $u \in \mathcal{U}$.** By induction on visit $t$, $z_t^{(2)}(u) = G_t z_t^{(1)}(u)$, hence $q_t^{(2)}(z_t^{(2)}(u)) = q_t^{(1)}(z_t^{(1)}(u))$. (Lean: `exact_gauge_implies_behavioral_equiv`.)
3. **(E1) preserves (E4) bidirectionally (iff).** Under $\mathbf{g} \in \mathcal{G}_{\text{adm}}(A)$, BPD exact quotient closure holds on $C_1 \iff$ it holds on $C_2$; matched-fiber successor divergence $\Delta = \|q(F(s)) - q(F(s'))\|$ is identically preserved; and PKNT `Predictable task report result bits` holds on $C_1 \iff$ it holds on $C_2$ for every bit budget $b \in \mathbb{N}$. (Lean: `gauge_preserves_quotient_lumpability`, `gauge_preserves_pknt_predictability`, `gauge_preserves_dark_fiber_obstruction`.)
4. **(E2) + Margin Clearance $\implies$ Discrete Decision (E3) on $(\mathcal{U}, T)$.**
   By induction on recurrent visits $t$ (BPD `CAUSAL_QUOTIENT_ARG03.md` Prop. 3; Lean: `recurrent_error_geometric_sum`):
   $$e_t := \|G_t z_t^{(1)}(u) - z_t^{(2)}(u)\| \le L^t \varepsilon_0 + \varepsilon_{\text{step}} \sum_{j=0}^{t-1} L^j.$$
   Three sharply distinct numerical regimes govern recurrent composition:
   - **Contractive ($0 \le L < 1$):** $\sum_{j=0}^{t-1} L^j = \frac{1 - L^t}{1 - L} < \frac{1}{1 - L}$, giving a uniform horizon-independent ceiling $e_t \le L^t \varepsilon_0 + \frac{\varepsilon_{\text{step}}}{1 - L}$ (Lean: `contractive_uniform_bound`).
   - **Neutral ($L = 1$):** $e_t \le \varepsilon_0 + t\,\varepsilon_{\text{step}}$, linear accumulation in visit depth (Lean: `neutral_linear_growth`).
   - **Expansive ($L > 1$):** $e_t \le L^t \varepsilon_0 + \varepsilon_{\text{step}} \frac{L^t - 1}{L - 1}$, exponential amplification (Lean: `expansive_amplification_witness`).

   Readout discrepancy is bounded by $\Delta_t^{\text{readout}} := \|r_2\|_\ast e_t + \varepsilon_q$. Whenever every visit's decision margin satisfies $|q_1(z_t^{(1)}(u))| \ge \gamma > \Delta_t^{\text{readout}}$, discrete decisions are **guaranteed identical**: $\mathrm{sign}(q_1) = \mathrm{sign}(q_2)$ (Lean: `margin_preservation_sufficient`). When $\Delta_t^{\text{readout}} \ge \gamma$, **no decision equivalence follows** — the verifier MUST return `UNKNOWN` (or `REJECT` if tolerance is exceeded).

### 4.2 Invalid Implications and Small Counterexamples (Proved in Lean + Executed as Fixtures)

| ID | False Implication | Small Counterexample Construction | Lean Theorem & Fixture |
|---|---|---|---|
| **CX-1** | (E3) $\not\implies$ (E1) | Two 2-unit circuits with identical I/O traces on all inputs: $C_2$ adds a cancelled pair of hidden units ($+u\phi(w^\top h) - u\phi(w^\top h)$) or a readout-invisible orthogonal dark-fiber rotation. Behaviorally identical for all $t$, yet no $g \in \mathcal{G}_{\text{adm}}$ maps $\theta_1$ to $\theta_2$. | `behavioral_equiv_not_implies_structural_iso`; `neg_behaviorally_equal_not_isomorphic` |
| **CX-2** | (E2) $\not\implies$ (E3) | Expansive tied recurrence $z_{t+1} = 2 z_t$ ($L = 2$) with tiny step defect $\varepsilon_{\text{step}} = 1$ ($z'_{t+1} = 2 z'_t + 1$): at $t = 3$, error reaches $2^3 - 1 = 7$, crossing a decision margin of $5$ and flipping $\mathrm{sign}(q_3)$. | `small_step_error_can_flip_decision`; `neg_structurally_similar_behaviorally_different` |
| **CX-3** | Uncut (E3) $\not\implies$ Intervened (E3) / (E4) | Two 2D states $(h_1, h_2) = (1, +1)$ and $(1, -1)$ share identical linear readout $q(h) = h_1 = 1$ and identical uncut/query-only transitions, yet diverge under a common external cue intervention (exact formalization of PKNT III's 5/192 opposite-cue conflicts and BPD dark fibers). | `uncut_agreement_not_implies_intervened_agreement`; PKNT III 5/192 conflicts |
| **CX-4** | Local visit iso $\not\implies$ Global tied (E1) | Two 2-visit tied circuits where Visit 0 admits symmetry $g_0$ and Visit 1 admits symmetry $g_1$, yet $g_0 \neq g_1$ (empty diagonal intersection $\Delta_H \cap \mathcal{C}_{\text{local}} = \emptyset$). Instantiated for both **Abelian** sign-flip cocycle ($\mathbb{F}_2^m$) and **Nonabelian** Scott cycle ($S_6$). | `local_visit_iso_not_implies_tied_iso`; `neg_inconsistent_visit_assignment`, `neg_abelian_sign_cocycle`, `neg_nonabelian_scott_cycle` |
| **CX-5** | Admissible $\mathrm{GL}_d$ gauge $\not\implies$ norm / box / raw-patch invariance | Unimodular shear $G = \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix} \in \mathrm{SL}_2(\mathbb{Z})$ preserves every score trace, affine separator, and quotient fiber, yet changes $\ell_\infty$ distance ($\|G(0,1)\|_\infty = 2 \neq 1$), changes $\ell_2$ Gramian eigenvalues, and turns raw coordinate BPD shifts into readout-corrupting perturbations unless transported by $G$. | `non_isometric_basis_breaks_linf_norm`; PKNT III shear/anisotropic audit |
| **CX-6** | Commitment integrity $\not\implies$ Semantic validity | Honest BLAKE3/WHIR commitment to an explicit invalid witness (e.g., non-bijective permutation or mismatched tied visits): commitment verification passes 100%, semantic verification fails 100%. | `neg_valid_commitment_invalid_semantics` |

---

## 5. Connecting BPD to PianoKeyNeckTie III

In **PKNT III** (`stego-bench@a10e2082`), four frozen 44-parameter tied attention+MLP transformers evolve a 2D query $h_t \in \mathbb{R}^2$ across visits $t = 0, 1, 2, 3, 4$ with parameters
$$\theta = (q \in \mathbb{Q}^2,\ q_b \in \mathbb{Q},\ k \in \mathbb{Q}^2,\ v \in \mathbb{Q}^2,\ o \in \mathbb{Q}^2,\ W \in \mathbb{Q}^{2 \times 6},\ b \in \mathbb{Q}^6,\ U \in \mathbb{Q}^{6 \times 2},\ d \in \mathbb{Q}^2,\ r \in \mathbb{Q}^2,\ r_b \in \mathbb{Q}),$$
using `tanh` in the 6-unit MLP and a single dot-product attention head over self, optional frozen cache $(k_{\text{cache}}, v_{\text{cache}}) = ((c, d)\cdot k, (c, d)\cdot v)$, and optional fresh prompt $(p k_0, p v_0)$.

### 5.1 Full Exact Gauge Group of the PKNT III Cell

When external input embeddings $(E_{\text{in}}, k_{\text{ext}}, v_{\text{ext}})$ are explicitly recorded alongside the recurrent block, the admissible symmetry group of the tied PKNT III cell is
$$\mathcal{G}_{\text{PKNT}} = B_6 \times (\mathbb{Q}^\times)^2 \times \mathrm{GL}_2(\mathbb{Q}),$$
where:
1. **Hidden MLP signed permutations** $(P, \sigma) \in B_6 = \{\pm 1\}^6 \rtimes S_6$ ($|B_6| = 46{,}080$):
   $$W'_{\cdot j} = \sigma_j W_{\cdot P(j)}, \quad b'_j = \sigma_j b_{P(j)}, \quad U'_{j \cdot} = \sigma_j U_{P(j) \cdot}.$$
2. **Attention dyadic/rational rescalings** $(\alpha, \beta) \in (\mathbb{Q}^\times)^2$:
   $$(q', q'_b, k') = (\alpha q, \alpha q_b, \alpha^{-1} k), \qquad (v', o') = (\beta v, \beta^{-1} o).$$
3. **Recurrent state basis change** $G \in \mathrm{GL}_2(\mathbb{Q})$ (acting identically at every visit $t = 0, \dots, 4$ by tied diagonal consistency):
   $$h'_t = G h_t, \quad E'_{\text{in}} = G E_{\text{in}}, \quad q' = G^{-\top} q, \quad k'_{\text{self}} = G^{-\top} k_{\text{self}}, \quad v'_{\text{self}} = G^{-\top} v_{\text{self}},$$
   $$o' = G o, \quad W' = G^{-\top} W, \quad U' = U G^\top, \quad d' = G d, \quad r' = G^{-\top} r.$$
   *(External cache/prompt vectors $(c, d)$ and $(p, 0)$ continue to be projected through $k_{\text{ext}}, v_{\text{ext}}$ in the external input basis, while self-attention uses $k'_{\text{self}}, v'_{\text{self}}$ in the transported state basis.)*

### 5.2 Basis-Invariance Classification of BPD & PKNT III Observables

| Observable / Diagnostic | Under $B_6$ (MLP) | Under $(\alpha, \beta)$ (Attn) | Under $O(2)$ / $B_2$ | Under General $\mathrm{GL}_2(\mathbb{Q})$ | Notes |
|---|---|---|---|---|---|
| Scalar score traces $s_t = r^\top h_t + r_b$ | **Invariant** | **Invariant** | **Invariant** | **Invariant** | Exact identity $r'^\top h'_t + r_b = r^\top h_t + r_b$ |
| Binary answers $\mathrm{sign}(s_t)$, withdrawal & cue suffixes | **Invariant** | **Invariant** | **Invariant** | **Invariant** | 0/192 withdrawal & 5/192 opposite-cue conflicts preserved exactly |
| Prefix-rounding ambiguity counts (6 fractional bits) | **Invariant** | **Invariant** | **Invariant** | **Invariant** | Depends only on prefix score ticks |
| `score_runs` boundary counts | **Invariant** | **Invariant** | **Invariant** | **Invariant** | Exact order-preserving readout |
| Affine separability & segment crossings (`geometry.affine`) | **Invariant** | **Invariant** | **Invariant** | **Invariant** | Normal transforms covariantly as $n' = G^{-\top} n$; orientation product is $\det(G)^2 > 0$-invariant |
| BPD readout fiber $\mathcal{F}_{t,v}$ & exact quotient closure | **Invariant** | **Invariant** | **Invariant** | **Invariant** | $G(\mathcal{F}_{t,v}) = \mathcal{F}'_{t,v}$; matched-fiber successor gap $\Delta$ invariant |
| BPD Observability Gramian $G_{t,k}$ **rank** | **Invariant** | **Invariant** | **Invariant** | **Invariant** | Nullspace/range dimension preserved by invertible $G$ |
| BPD Observability Gramian $G_{t,k}$ **eigenvalues** & $\ell_2$ norms | **Invariant** | **Invariant** | **Invariant** ($O(2)$) | **NOT invariant** | Requires metric-tensor transport $G^{-\top} G^{-1}$ |
| PKNT III secant $\ell_\infty$ distance $D$, gain $\alpha$, box prior $P = D + 2r$ | **Invariant** | **NOT invariant!** | **Invariant** ($B_2$ only) | **NOT invariant** | $(\alpha, \beta)$ rescales cache coords $(k_1, v_1) \mapsto (\alpha^{-1} k_1, \beta v_1)$; $\mathrm{GL}_2$ distorts coordinatewise $\ell_\infty$ boxes |
| Un-transported raw BPD shift $\Delta h$ copied across basis | **Invariant** | **Invariant** | **BROKEN** | **BROKEN** | Breaks readout equality ($r'^\top \Delta h \neq 0$); gauge-transported $G \Delta h$ restores exact fiber preservation |

### 5.3 Distinguishing Functionally Significant State Differences from Harmless Coordinate Changes

An independent audit cleanly separates the two regimes:
- **Harmless coordinate change** $(C_1, h_t) \mapsto (\mathbf{g} \cdot C_1, G h_t)$: admits a verified certificate $\mathbf{g} \in \mathcal{G}_{\text{adm}}(A)$ (checked in $O(\text{size}(\theta))$ time with zero alignment search), preserves **all** score traces and continuation answers across every cut and cue (0/192 disagreements), and preserves the BPD observable quotient identically across all visits.
- **Functionally significant state difference** (PKNT III's 5/192 opposite-cue pairs $(x, y)$ with identical task $(a, b, c)$, identical binary prefix, and for Seed 0 Cache cuts identical 4-bit rounded prefix): occurs **within a single fixed circuit** ($g = \mathrm{id}$), differs in readout-invisible query coordinates at cut $j$, and produces a certified **decision sign flip** under the common opposite-cue continuation $-c$. Because the continuation sign flip is strictly $\mathcal{G}_{\text{PKNT}}$-invariant, **no legitimate change of basis can remove or mimic it**, and no structural equivalence witness can explain it away as a coordinate reparameterization.

---

## 6. Complexity of Canonicalization (Avoiding Unfounded co-NP Hardness Claims)

A common error in neural-network auditing is to assert loosely that "canonicalizing neural circuits is co-NP-hard." That conflates **three distinct computational problems** with fundamentally different complexity classes:

| Problem | Formal Statement | Actual Complexity Class | Why It Differs |
|---|---|---|---|
| **1. Certificate Verification** | Given $(C_1, C_2, \mathbf{g})$, check $\mathbf{g} \in \mathcal{G}_{\text{adm}}$, diagonal consistency, and $\mathbf{g} \cdot \theta_1 = \theta_2$ (or explicit error bound). | **Deterministic $\mathsf{P}$** ($O(T \cdot \text{size}(\theta))$ arithmetic ops). | Independent of alignment search; forms the basis of our CPU verifier. |
| **2. Generic Structural Canonicalization** | Compute a canonical representative of $C$ under $B_m$ / $S_H$ when hidden units have distinct gauge-invariant signatures (e.g., distinct sorted row/column norms or distinct projections, as in generic trained weights). | **Deterministic $\mathsf{P}$** ($O(m \log m)$ sorting + canonical sign convention per unit). | Every stabilizer is trivial ($\mathrm{Aut}(C) = \{1\}$); canonical form is unique and immediate. |
| **3. Worst-Case Exact Discrete Structural Isomorphism / Canonicalization** | Given arbitrary finite circuits $C_1, C_2$ (possibly with adversarial clones/symmetries) and permutation/monomial symmetry group $G$, decide $\exists g \in G : g \cdot \theta_1 = \theta_2$ or compute $\mathrm{Canon}_G(C)$. | **Graph/String Isomorphism equivalent:** in **$\mathsf{NP} \cap \mathsf{coAM}$**; **quasipolynomial time** $2^{O((\log n)^c)}$ classically (Babai 2016/2019); for bounded fan-in/degree $d$, classical $n^{O(\log d)}$ (HJ26) and **quantum FPT** $\mathrm{poly}(n) d^{O(\log d)}$ (ADS26). | **Not believed NP-hard or co-NP-hard!** By Boppana–Håstad–Zachos (1987), GI $\in \mathsf{coNP}\text{-hard}$ (or $\mathsf{NP}\text{-hard}$) collapses the polynomial hierarchy to $\Sigma_2^p = \Pi_2^p$. |
| **4. Arbitrary External List-Restricted Isomorphism** | `ListIso` where arbitrary non-orbit-derived candidate lists $L(u) \subseteq V(H)$ are imposed externally. | **$\mathsf{NP}$-complete** in general (Lubiw 1981; Klavík–Knop–Zeman 2021). | External list constraints break group-theoretic orbit homogeneity; ADS26 §5.3 avoids NP-completeness because its lists come from block-system group orbits. |
| **5. Approximate Structural Alignment** | Given $C_1, C_2$ and $\varepsilon > 0$, find $g \in S_m$ minimizing $\|g \cdot \theta_1 - \theta_2\|_F$ (weight matching / Git Re-Basin). | **$\mathsf{NP}$-hard** (reduction from Quadratic Assignment Problem / QAP). | Optimization over permutations with quadratic coupling is NP-hard even when exact isomorphism is tractable. |
| **6. Behavioral / Functional Equivalence** | Given two arbitrary circuits $C_1, C_2$, decide $\forall u \in \mathcal{U},\, C_1(u) = C_2(u)$. | **$\mathsf{coNP}$-complete** (for Boolean / bounded-bit ReLU / finite-horizon circuits, reduction from Circuit TAUT / UNSAT). | Universal quantification over exponentially many inputs $u \in \mathcal{U}$ — completely separate from structural canonicalization! |

**Audit implication:** Because exact certificate verification is in $\mathsf{P}$ (and generic canonicalization is $O(m \log m)$), an auditor **never** needs to solve a co-NP-complete behavioral equivalence problem or an NP-hard QAP search inside the trusted verifier. Search (untrusted prover) is cleanly decoupled from certification (deterministic polynomial-time verifier).

---

## 7. Proof-System Interface: WHIR / LogUp / BLAKE3

To evaluate compiling the independent verifier into a transparent succinct proof system (using **WHIR** multilinear polynomial commitments, **LogUp** fractional-sumcheck lookup arguments, and **BLAKE3** Merkle hashing & Fiat–Shamir transcripts) over a finite field $\mathbb{F}_p$ (e.g., 64-bit Goldilocks $p = 2^{64} - 2^{32} + 1$ or BabyBear extension), we enforce a strict **three-layer trust separation**:

1. **Layer 1 — Commitment Integrity (BLAKE3 Merkle + WHIR PCS):**
   Binds the prover to fixed committed witness polynomials $\hat{w}$ and public circuit digests $h(C_1), h(C_2)$ before Fiat–Shamir challenges are drawn. **Establishes binding and opening consistency ONLY — zero semantic validity.**
2. **Layer 2 — Arithmetized Constraint Satisfaction (LogUp + Sumcheck / R1CS):**
   Proves the committed finite-field witness satisfies the algebraic encoding of:
   - *Permutation bijectivity* ($P \in S_m$) via LogUp multiset equality:
     $$\sum_{i=0}^{m-1} \frac{1}{\beta - P(i)} = \sum_{i=0}^{m-1} \frac{1}{\beta - i} \quad \text{in } \mathbb{F}_{p^e}.$$
   - *Sign / scale legality:* $\sigma_j^2 - 1 = 0$ for odd activations; LogUp range lookup $\sigma_j \in [1, 2^k)$ for positive ReLU scales.
   - *State-gauge invertibility:* $G_t G_t^{-1} = I_d$ ($d^2$ multiplicative constraints per boundary).
   - *Tied diagonal consistency:* copy constraints (or LogUp table lookup keyed by `block_id[t]`) enforcing $(G_t, G_{t+1}, h_t) = (G_{t'}, G_{t'+1}, h_{t'})$ whenever $t \sim_P t'$.
   - *Exact or bounded parameter transport:* $\theta_2 - \mathbf{g} \cdot \theta_1 = \Delta$ with $\Delta = 0$ (exact) or LogUp range check $|\Delta_i| \le \varepsilon_{\text{ticks}}$ (approximate), plus fixed-point overflow guards preventing modular wrap-around modulo $p$.
3. **Layer 3 — Semantic Validity (External to the Proof System):**
   Requires verifying: (a) that the public digests $h(C_1), h(C_2)$ correspond to the actual executed binaries/checkpoints (not uninspected private weights), (b) that fixed-point quantization + nonlinear LUT approximation error ($\delta_{\text{lut}}$ for $\tanh$ / $\exp$) is folded into the recurrent error bound $\varepsilon_{\text{step}}$ and cleared against the decision margin $\gamma$, and (c) that scope limits (finite domain $\mathcal{U}$, finite horizon $T$, declared intervention family) are explicitly preserved.

In this first qualification, **no production commitments or private model weights** are used; all measurements are performed on public synthetic fixtures and the four frozen public PKNT III checkpoints.

---

## 8. Non-Claims and Epistemic Discipline

- A passing structural certificate proves equivalence **relative to the declared architecture, symmetry group, domain, horizon, and error tolerance**. It does not prove task accuracy, alignment, benign intent, or absence of unmodeled side channels.
- An `UNKNOWN` outcome (e.g., when a recurrent error bound crosses the readout margin) is a **correct conservative abstention**, not a nuisance to be rounded away; false acceptance, false rejection, unknown rate, verifier latency, and coverage are always reported separately.
- Exact finite Lean theorems, synthetic 64-root EvalMath evaluations, and pinned PKNT III audits belong to distinct evidence classes and are never conflated with general neural correctness or global canonicality claims.
