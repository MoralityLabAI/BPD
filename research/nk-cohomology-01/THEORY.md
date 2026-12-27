# NK-COHOMOLOGY-01 Theory — Local-to-Global Semantic Consistency for Centipede Local Observers

**Study ID:** `NK-COHOMOLOGY-01-LOCAL-TO-GLOBAL-SEMANTIC-CONSISTENCY`  
**Lineage & Pinned Anchors:**
- [`NK-GDL-01`](https://github.com/MoralityLabAI/BPD/blob/f39f184cbb54cb77f74df74ab194dffe2a032f67/research/nk-gdl-01/THEORY.md) (`f39f184c`) — Coordinate-gauge sensitivity and semantically fibered transition algebras (`12/12` Lean 4.35.0 theorems)
- [`NK-GDL-02`](https://github.com/MoralityLabAI/BPD/blob/0dc455be74a8a232a8225463a12544913caee9eb/research/nk-gdl-02/THEORY.md) (`0dc455be`) — Perspectival Transition Atlas with explicit partial observers (`Option S`), five-level similarity lattice, and `COMMON_ERROR_MIRAGE` separation (`10/10` Lean 4.35.0 theorems)
- [`POSITRON-01/02`](https://github.com/MoralityLabAI/BPD/blob/be90b2fb10050a9a1693ae4078c79274c176976d/mechinterp/bpd/experiments/positron02/THEORY_AND_PROTOCOL.md) (`be90b2fb`) — Dark fiber $K_s = \ker Dq(s)$, delayed-visible observability Gramian, and calibrated `UNKNOWN` abstention
- [`BAE-CONFORMAL-01`](https://github.com/MoralityLabAI/BPD/blob/e6d14ff7424ce52bf536dfdc4594f32d00cc1c4f/research/bae-conformal-01/THEORY.md) (`e6d14ff7`) — Loewner metric perturbation bounds and falsifiable geometric forecasts
- [`BLC-21`](https://github.com/MoralityLabAI/BPD/blob/805f235debc3394838014013308c94231489cecf/mechinterp/bpd/experiments/blc21/VERDICT.md) (`805f235d`) & [`BLC-24`](https://github.com/MoralityLabAI/BPD/blob/b7d6575c4cf7d3e3f6e49e8a8120bf5f22688fd0/mechinterp/bpd/experiments/blc24/VERDICT.md) (`b7d6575c`) — Verified Stagecraft counterfactual-flip and meaning-preserving rewrite quad contracts
- **Formal Lean 4.35.0 Kernel Proofs:** [`lean/NkCohomology01/SemanticCohomology.lean`](lean/NkCohomology01/SemanticCohomology.lean) (`18/18` kernel-verified `sorry`-free theorems, SHA-256 `1a60c5a4f924e632691efa37d283066fe3d17f355824d679a6f3f975516173e4`)

> **Scope Discipline (No Wholesale Synthetic Transfer):** Every theorem below is conditional on explicitly stated algebraic, flatness, observability, and support-boundary hypotheses. Synthetic arithmetic or linear-sheaf cohomology does **not** transfer wholesale to nonlinear neural checkpoints (see Counterexample `CE-6`). The scientific deliverable is a **useful characterization theorem** separating gauge-removable local drift from irreducible cohomological obstructions, together with exact counterexamples and falsifiable empirical predictions ([`PREDICTIONS.md`](PREDICTIONS.md)).

---

## 1. Finite Mathematical Model of Centipede's Local Observers

### 1.1 Base Graph $G$ and the Centipede Quad Prism $P_{R+1} \times C_4$

Let $G = (V, E, \mathrm{src}, \mathrm{tgt})$ be a finite oriented graph (parallel edges and self-loops permitted). Each vertex $u \in V$ models an observation site of a looped architecture equipped with:
- a latent state space $H_u$,
- a calibrated partial support domain $U_u \subseteq H_u$ (connecting to `NK-GDL-02`'s partial observer $\pi_u : H_u \to \mathrm{Option}\,S_u$),
- a local semantic stalk $\mathcal{F}(u)$ (an abelian group or finite-dimensional real vector space when linear/additive structure is justified), and
- a local observer map $\pi_u : U_u \to \mathcal{F}(u)$.

Each directed edge $e = (u \to w) \in E$ models a verified transition or overlap pairing carrying:
- a latent map $\Phi_e : H_u \to H_w$ or edge-specific overlap distribution $\mu_e$ on $U_e \subseteq U_u \times U_w$,
- an edge comparison stalk $\mathcal{F}(e)$ with additive restriction maps $\rho_e^- : \mathcal{F}(u) \to \mathcal{F}(e)$ and $\rho_e^+ : \mathcal{F}(w) \to \mathcal{F}(e)$ (defining a **cellular sheaf** $\mathcal{F}$ on $G$), and
- an externally verified edge semantic contract $c_e \in \mathcal{F}(e)$.

A **local-transport sheaf** specializes to uniform stalks $\mathcal{F}(u) = \mathcal{F}(e) = A$, $\rho_e^+ = \mathrm{id}_A$, and $\rho_e^- = T_e \in \mathrm{End}_{\mathrm{Ab}}(A)$ (possibly non-invertible).

**Canonical Model — Centipede Quad Prism $P_{R+1} \times C_4$ ($R \ge 1$ recurrent transition slices, $R+1$ visits):**
- **Vertices ($4(R+1)$):** $(r, p_i)$ with recurrent visit $r \in \{0, \dots, R\}$ and Stagecraft quad play $p_0 = (\text{orig}, \text{sat})$, $p_1 = (\text{orig}, \text{unsat})$, $p_2 = (\text{rew}, \text{unsat})$, $p_3 = (\text{rew}, \text{sat})$.
- **Within-visit quad edges ($4(R+1)$):** At each visit $r$, oriented as a commutative diamond $Q_r$:
  $e_{r,0} : (r, p_0) \xrightarrow{\text{flip}} (r, p_1)$,
  $e_{r,1} : (r, p_1) \xrightarrow{\text{rew}} (r, p_2)$,
  $e_{r,3} : (r, p_0) \xrightarrow{\text{rew}} (r, p_3)$,
  $e_{r,2} : (r, p_3) \xrightarrow{\text{flip}} (r, p_2)$.
- **Recurrent visit edges ($4R$):** $v_{r,i} : (r, p_i) \to (r+1, p_i)$ for $r \in \{0, \dots, R-1\}$, $i \in \{0,1,2,3\}$.
- **Topology of 1-skeleton & 2-complexes:**
  - $|V| = 4(R+1)$, $|E| = 8R + 4$, $b_0 = 1$, **first Betti number $\beta_1(G) = 4R + 1$** (for $4$ visits, $R=3$, $\beta_1 = 13$).
  - Elementary 2-cells: $R+1$ within-visit quad faces $F_{\mathrm{quad}} = \{Q_r\}$ and $4R$ visit $\times$ quad side walls $F_{\mathrm{wall}} = \{W_{r,k}\}$.
  - **Hollow cylinder** $X_{\mathrm{cyl}} = (V, E, F_{\mathrm{wall}})$: $\chi = 0$, $H_1(X_{\mathrm{cyl}}; \mathbb{Z}) \cong \mathbb{Z}$ (persistent quad-loop class!).
  - **Filled prism** $X_{\mathrm{full}} = (V, E, F_{\mathrm{wall}} \cup F_{\mathrm{quad}})$: $\beta_1 = 0$, $\beta_2 = R$.

---

## 2. Genuine Cochain Complexes vs. Trivial/Fake Cohomology

Define the 0- and 1-cochain groups $C^0(G; \mathcal{F}) = \prod_{u \in V} \mathcal{F}(u)$, $C^1(G; \mathcal{F}) = \prod_{e \in E} \mathcal{F}(e)$, and the cellular sheaf coboundary
$$(\delta^0 s)(e) := \rho_e^+(s(\mathrm{tgt}(e))) - \rho_e^-(s(\mathrm{src}(e))).$$
For a local-transport sheaf, $(\delta^0 s)(e) = s(\mathrm{tgt}(e)) - T_e(s(\mathrm{src}(e)))$.

### 2.1 Fake-Cohomology Audit Rule (`T1: naive_cochain_is_coboundary`)

If a 1-cochain is constructed naively from a single vertex tuple $(h_u)_{u \in V}$ as
$$\omega_{\mathrm{naive}}(e) := \rho_e^+(\pi_{\mathrm{tgt}(e)}(h_{\mathrm{tgt}(e)})) - \rho_e^-(\pi_{\mathrm{src}(e)}(h_{\mathrm{src}(e)}))$$
(or averaged over an edge-independent distribution $\mathcal{D}$ by linearity), then **$\omega_{\mathrm{naive}} = \delta^0(\pi \circ h) \in B^1(G; \mathcal{F})$ identically**. Consequently $[\omega_{\mathrm{naive}}] = 0 \in H^1$, $\omega_{\mathrm{harm}} = 0$, and $\delta^1 \omega_{\mathrm{naive}} = 0$ on every flat 2-cell for *every* model and input. Any pipeline computing naive vertex differences produces fake zero cohomology!

### 2.2 Three Genuine Non-Trivial Constructions of $\omega \in C^1(X; \mathcal{F})$

1. **Edge-specific overlap affine offset ($\omega_{\mathrm{offset}}$):** Each supported edge $e \in E_{\mathrm{supp}}$ carries its own overlap distribution $\mu_e$ on $U_e \subseteq U_u \times U_w$ (with non-identical marginals across incident edges, e.g., partial-support intersections $U_e = \mathrm{supp}(\pi_u) \cap \Phi_e^{-1}(\mathrm{supp}(\pi_w))$ under `NK-GDL-02` abstention). Setting $\hat{\tau}_e := \mathbb{E}_{\mu_e}[\pi_w(h_w) - T_e(\pi_u(h_u))]$ and subtracting the verified edge contract $c_e$ yields $\omega_{\mathrm{offset}}(e) := \hat{\tau}_e - c_e$.
2. **Intertwining / counterfactual-patching discrepancy ($\omega_{\mathrm{int}}$):** Given vertex states $h_u \in U_u$ and latent transition maps $\Phi_e : H_u \to H_w$ (where $\Phi_e(h_u) \neq h_w$ in general along cycle-closing or patched counterfactual paths),
   $$\omega_{\mathrm{int}}(e) := \pi_w(\Phi_e(h_u)) - T_e(\pi_u(h_u)) - c_e.$$
   When states are pushed forward from $h_0$ along a spanning tree and $c \in \ker(\delta^1)$, $(\delta^1 \omega_{\mathrm{int}})(f) = \pi_{v_2}(\Phi_{e_2}\Phi_{e_1}(h_0)) - \pi_{v_2}(\Phi_{e_3}\Phi_{e_4}(h_0))$ isolates the exact **observed latent path-holonomy defect**.
3. **Non-factorizable pairwise overlap comparator ($\omega_{\mathrm{pair}}$):** A calibrated pairwise relation probe $\psi_e : U_e \to \mathcal{F}(e)$ compared against $c_e$ via $\omega_{\mathrm{pair}}(e) := \psi_e(h_{u \triangleleft e}, h_{w \triangleleft e}) - c_e$.

### 2.3 Twisted 2-Cell Coboundary and Exact Justification Boundary (`T2: cochain_complex_iff_flat`)

For any oriented diamond square $f$: $v_0 \xrightarrow{e_1} v_1 \xrightarrow{e_2} v_2 \xleftarrow{e_3} v_3 \xleftarrow{e_4} v_0$, define the twisted 1-coboundary (requiring **no invertibility** of $T_e$):
$$(\delta^1 \omega)(f) := \big[\omega(e_2) + T_{e_2}(\omega(e_1))\big] - \big[\omega(e_3) + T_{e_3}(\omega(e_4))\big] \in A.$$
Expanding $\delta^1(\delta^0 s)(f)$ yields the exact identity
$$(\delta^1(\delta^0 s))(f) = (T_{e_3} \circ T_{e_4} - T_{e_2} \circ T_{e_1})(s(v_0)).$$
Hence **(Theorem T2)** $(C^\bullet(X; \mathcal{F}), \delta^\bullet)$ is a genuine 3-term cochain complex ($\delta^1 \circ \delta^0 = 0$) **if and only if** every 2-cell $f \in F$ is **flat**: $T_{e_2} \circ T_{e_1} = T_{e_3} \circ T_{e_4}$.

**Explicit Justification Boundaries:**
- **1-skeleton $0 \to C^0(G_{\mathrm{supp}}; \mathcal{F}) \xrightarrow{\delta^0} C^1(G_{\mathrm{supp}}; \mathcal{F}) \to 0$:** Justified whenever stalks are abelian groups/modules, restriction maps are additive, and $G$ is restricted to the **supported subgraph** $G_{\mathrm{supp}}$ (no invertibility or flatness needed).
- **2-complex $0 \to C^0(X_{\mathrm{supp}}; \mathcal{F}) \xrightarrow{\delta^0} C^1(X_{\mathrm{supp}}; \mathcal{F}) \xrightarrow{\delta^1} C^2(X_{\mathrm{supp}}; \mathcal{F}) \to 0$:** Justified **only** when every 2-cell in $F_{\mathrm{supp}}$ is flat ($R_f := T_{e_2} T_{e_1} - T_{e_3} T_{e_4} = 0$).
- **NOT justified when:** (i) transport is curved ($R_f \neq 0$, breaking $\delta^1 \delta^0 = 0$; see `CE-4`), (ii) observers or spaces are nonlinear/non-abelian (ReLU/softmax/RMSNorm/non-abelian $\mathrm{GL}(d)$ bundles; see `CE-6`), or (iii) unsupported `UNKNOWN` vertices are forcibly imputed to a sentinel value instead of restricted to $X_{\mathrm{supp}}$.

---

## 3. Gauge-Removable Discrepancies, Discrete Hodge Split & Bianchi Conservation

### 3.1 Weighted Discrete Hodge Decomposition (`T6: hodge_pythagoras_optimality_unique`)

Equip finite-dimensional real stalks with calibrated SPD metric tensors $W_0 \succ 0$ on $C^0$ and $W_1 \succ 0$ on $C^1$ (e.g., inverse-covariance Mahalanobis precision). With metric adjoint $\delta^{0*} = W_0^{-1} \delta^{0\top} W_1$ and weighted sheaf Laplacian $L_0 = \delta^{0*} \delta^0$, every edge discrepancy $\omega \in C^1(G; \mathcal{F})$ splits uniquely as
$$\omega = \underbrace{\delta^0 b^*}_{\substack{\text{gauge-removable} \\ \in B^1 = \mathrm{im}(\delta^0)}} \;+\; \underbrace{\omega_{\mathrm{harm}}}_{\substack{\text{nontrivial obstruction} \\ \in \ker(\delta^{0*}) \cong H^1(G; \mathcal{F})}}, \qquad \|\omega\|_{W_1}^2 = \|\delta^0 b^*\|_{W_1}^2 + \|\omega_{\mathrm{harm}}\|_{W_1}^2,$$
with global least-squares optimality $\min_{b \in C^0} \|\omega - \delta^0 b\|_{W_1} = \|\omega_{\mathrm{harm}}\|_{W_1}$ (`T6`). For $\omega \neq 0$, define the **obstruction ratio** $\eta_{\mathrm{obs}}(\omega) := \|\omega_{\mathrm{harm}}\|_{W_1}^2 / \|\omega\|_{W_1}^2 \in [0, 1]$ (with $\eta_{\mathrm{obs}}(0) := 0$, always audited alongside observability). On a flat 2-complex with SPD $W_2 \succ 0$, $\omega_{\mathrm{harm}, G}$ further decomposes orthogonally into **topological harmonic** $\omega_{\mathrm{harm}, X} \in \ker(L_1)$ and **coexact 2-cell curvature** $\delta^{1*}\kappa^* \in \mathrm{im}(\delta^{1*})$, so $\eta_{\mathrm{obs}} = \eta_{\mathrm{top}} + \eta_{\mathrm{curv}}$.

### 3.2 Centipede Prism Discrete Bianchi Identity & `RESOLVE` Curvature Law (`T9`, `T10`)

On slice $r$ of the Centipede prism $P_{R+1} \times C_4$, let $\mathrm{hol}(Q_r) := (\delta^1 \omega)(Q_r)$ and $W_{r,k} := (\delta^1 \omega)(W_{r,k})$ ($k \in \{0,1,2,3\}$). Whenever $W_{r,1}, W_{r,2}, Q_{r+1}$ are flat (**no invertibility required!**), **Theorem `T9`** proves the exact Discrete Bianchi Identity:
$$T_{v_{r,2}}(\mathrm{hol}(Q_r)) - \mathrm{hol}(Q_{r+1}) = T_{e'_{r+1,1}}(W_{r,0}) + W_{r,1} - W_{r,2} - T_{e'_{r+1,2}}(W_{r,3}).$$
**Corollary (`T10: quad_holonomy_conservation`):**
1. If all side walls have zero curvature ($W_{r,k} = 0$), quad holonomy propagates strictly by visit transport: $\mathrm{hol}(Q_R) = (T_{v_{R-1,2}} \circ \cdots \circ T_{v_{0,2}})(\mathrm{hol}(Q_0))$.
2. **Curvature requirement for `RESOLVE`:** If an initial quad inconsistency ($\mathrm{hol}(Q_0) \neq 0$) resolves to $\mathrm{hol}(Q_R) = 0$ under injective visit transport, **at least one side wall must have nonzero discrepancy curvature** ($W_{r,k} \neq 0$). Otherwise, apparent resolution on flat walls can only occur by **non-injective forgetful erasure** ($\ker T_v \neq 0$).
3. **Normed curvature lower bound:**
   $$\|T_{e'_{r+1,1}}\|_{\mathrm{op}}\|W_{r,0}\| + \|W_{r,1}\| + \|W_{r,2}\| + \|T_{e'_{r+1,2}}\|_{\mathrm{op}}\|W_{r,3}\| \;\ge\; \sigma_{\min}(T_{v_{r,2}})\|\mathrm{hol}(Q_r)\| - \|\mathrm{hol}(Q_{r+1})\|.$$

---

## 4. Invariance Under Admissible Coordinate Transport (`T3`, `T4`, `T5`)

The admissible gauge group is $\mathcal{G} = \big(\prod_u \mathrm{Bij}(H_u)\big) \times \big(C^0(X; \mathcal{F}) \rtimes \mathrm{Aut}(\mathcal{F})\big)$:

1. **Layer 1 — Latent Coordinate Transport (`T3`):** Under arbitrary vertex bijections $g_u : H_u \xrightarrow{\sim} H'_u$ transporting $\Phi'_e = g_w \Phi_e g_u^{-1}$, $\pi'_u = \pi_u g_u^{-1}$, $h'_u = g_u(h_u)$, and overlap pairs $(g_u, g_w)_*$, **both** $\omega_{\mathrm{int}}$ and $\omega_{\mathrm{offset}}$ are **strictly identical** as 1-cochains ($\omega' = \omega$).
2. **Layer 2 — Semantic Stalk / Sheaf Isomorphism (`T4`):** Under additive isomorphisms $\alpha_u \in \mathrm{Aut}(\mathcal{F}(u))$, $\alpha_e \in \mathrm{Aut}(\mathcal{F}(e))$ intertwining restrictions, $\alpha^\bullet$ is a cochain isomorphism commuting with $\delta^0$ (and $\delta^1$ on local systems), preserving 2-cell flatness and exactness ($\omega \in \mathrm{im}\,\delta^0 \iff \alpha^1 \omega \in \mathrm{im}\,\delta'^0$). Under metric congruence $W'_k = ((\alpha^k)^{-1})^\top W_k (\alpha^k)^{-1}$ (automatic for Mahalanobis $W = \Sigma^{-1}$), $\|\omega_{\mathrm{harm}}\|_{W_1}$ and $\eta_{\mathrm{obs}}(\omega)$ are **strictly invariant**.
3. **Layer 3 — Local Observer Affine Shift (`T5`):** Shifting $\pi'_u = \pi_u + b_u$ maps $\omega \mapsto \omega + \delta^0 b$, leaving $[\omega] \in H^1$, flat $\delta^1 \omega$, and the harmonic obstruction $\omega_{\mathrm{harm}}$ (and $\|\omega_{\mathrm{harm}}\|_{W_1}$) **strictly invariant**. *(Subtle distinction: the ratio $\eta_{\mathrm{obs}}(\omega)$ is NOT Layer-3 shift-invariant because gauge drift inflates the denominator $\|\omega\|_{W_1}^2$, which is precisely why $\eta_{\mathrm{obs}} \ll 1$ flags gauge-dominated visit drift.)*

---

## 5. Main Theorem — Characterization of Local-to-Global Semantic Consistency

### Part A — Exact Existence Under Invertible Transports (`T7`, `T8`)
Let $G$ be finite connected with spanning tree $\mathcal{T}$ and invertible transports $T_e \in \mathrm{Aut}(A)$. For each non-tree edge $e \notin \mathcal{T}$, let $\mathrm{cycleLin}_e \in \mathrm{Aut}(A)$ and $\mathrm{cycleHol}_e(\omega) \in A$ be the fundamental-cycle monodromy and twisted holonomy back to the tree root.
- **General invertible case (`T8`):** $\omega \in \mathrm{im}(\delta^0) \iff \exists x \in A$ such that $\forall e \notin \mathcal{T},\; x - \mathrm{cycleLin}_e(x) = \mathrm{cycleHol}_e(\omega)$.
- **Monodromy-free case ($\mathrm{cycleLin}_e = \mathrm{id}_A$):** $\omega \in \mathrm{im}(\delta^0) \iff \forall e \notin \mathcal{T},\; \mathrm{cycleHol}_e(\omega) = 0$.
- **Tree / Unbranched Visit-Chain Corollary (`T7`):** If $G$ is a tree ($\beta_1(G) = 0$, e.g., a single visit chain $P_R$), **$H^1(G; \mathcal{F}) = 0$ unconditionally** for all invertible $T_e$: every discrepancy is gauge-removable, so unbranched visit chains *cannot* detect cohomological obstructions without rewrite/flip loops.

### Part B — General Existence Without Invertibility (`T11` + Fredholm)
- **Centipede Prism Gluing (`T11`):** On $P_{R+1} \times C_4$ with flat $Q_0$ and flat walls $W_{r,k}$ (**no invertibility required!**), $\omega \in \mathrm{im}(\delta^0) \iff \mathrm{hol}(Q_0)(\omega) = 0 \land \forall r,k,\; W_{r,k}(\omega) = 0$.
- **General Cellular Sheaf (Finite-Dimensional Real):** $\omega \in \mathrm{im}(\delta^0) \iff \omega \perp_{W_1} \ker(\delta^{0*}) \iff \omega_{\mathrm{harm}} = 0$.

### Part C — Uniqueness & Latent-to-Semantic Observability (`T12`)
Let $V_{\mathrm{anc}} \subseteq V$ be an externally anchored vertex subset with $\delta^0_{\mathrm{anc}} = (\delta^0, \mathrm{res}_{V_{\mathrm{anc}}})$.
1. The glued semantic section $s \in C^0$ is **unique** iff $\ker(\delta^0) \cap \ker(\mathrm{res}_{V_{\mathrm{anc}}}) = \{0\}$ (automatic for any $V_{\mathrm{anc}} \neq \emptyset$ on connected invertible graphs, `anchored_kernel_trivial_connected_inv`).
2. Unique recovery of the true latent semantic trajectory $q(h)$ additionally requires **zero target-relevant dark fiber** on reachable states: $\forall u,\; h_1, h_2 \in \mathcal{R}_u,\; \pi_u(h_1) = \pi_u(h_2) \implies q_u(h_1) = q_u(h_2)$ (`T12`).

### Part D — Quantitative Approximate Gluing & Loewner $(1 \pm a)$ Metric Stability
Assume $\ker(\delta^0_{\mathrm{anc}}) = \{0\}$, so $\sigma_{\min}(\delta^0_{\mathrm{anc}}) = \sqrt{\lambda_{\min}(L_{\mathrm{anc}})} > 0$. Observing $(\omega, y_{\mathrm{anc}}) = \delta^0_{\mathrm{anc}} s_{\mathrm{true}} + (\varepsilon_E, \varepsilon_{\mathrm{anc}})$ with $\eta := \|\omega_{\mathrm{harm}}\|_{W_1} \le \|\varepsilon_E\|_{W_1}$, the optimal anchored least-squares trajectory $s^* = L_{\mathrm{anc}}^{-1}(\delta^{0*}\omega + \mathrm{res}_{V_{\mathrm{anc}}}^* y_{\mathrm{anc}})$ satisfies:
1. **Irreducible residual floor:** $\|\delta^0 s^* - \omega\|_{W_1} \ge \eta$.
2. **Exact reconstruction error (harmonic noise drops out of $s^* - s_{\mathrm{true}}$ since $\delta^{0*}(\varepsilon_E)_{\mathrm{harm}} = 0$!):**
   $$\|s^* - s_{\mathrm{true}}\|_{W_0} \le \frac{\sqrt{\|\varepsilon_E\|_{W_1}^2 - \eta^2 + \|\varepsilon_{\mathrm{anc}}\|_{W_{\mathrm{anc}}}^2}}{\sigma_{\min}(\delta^0_{\mathrm{anc}})}.$$
3. **Loewner $(1 \pm a)$ metric perturbation bounds:** For SPD $\widetilde{W}_k$ with $(1-a_k) W_k \preceq \widetilde{W}_k \preceq (1+a_k) W_k$ ($a_k \in [0, 1)$, $a_E = \max(a_1, a_{\mathrm{anc}})$):
   - $(1 - a_1)\|\omega_{\mathrm{harm}}\|_{W_1}^2 \le \|\widetilde{\omega}_{\mathrm{harm}}\|_{\widetilde{W}_1}^2 \le (1 + a_1)\|\omega_{\mathrm{harm}}\|_{W_1}^2$,
   - $\|\widetilde{\omega}_{\mathrm{harm}} - \omega_{\mathrm{harm}}\|_{W_1} \le \frac{a_1}{1 - a_1}\|\omega_{\mathrm{harm}}\|_{W_1}$,
   - $\frac{1-a_1}{1+a_1}\,\eta_{\mathrm{obs}}(\omega) \le \widetilde{\eta}_{\mathrm{obs}}(\omega) \le \frac{1+a_1}{1-a_1}\,\eta_{\mathrm{obs}}(\omega)$,
   - $\sqrt{\frac{1-a_E}{1+a_0}}\,\sigma_{\min}(\delta^0_{\mathrm{anc}}) \le \widetilde{\sigma}_{\min}(\delta^0_{\mathrm{anc}}) \le \sqrt{\frac{1+a_E}{1-a_0}}\,\sigma_{\min}(\delta^0_{\mathrm{anc}})$,
   - $\|\widetilde{s}^* - s^*\|_{W_0} \le \frac{a_E}{(1-a_E)\sigma_{\min}(\delta^0_{\mathrm{anc}})}\|r\|_{\mathrm{tot}}$.

---

## 6. Six Exact Counterexamples (`T13`–`T16`)

| ID | Lean Theorem | Mechanism & Minimal Finite Witness |
| :--- | :--- | :--- |
| **`CE-1`** | `T13` | **Non-invertible tree obstruction ($\beta_1 = 0$):** 3-vertex convergent fork ($u_1 \to w \leftarrow u_2$), $T = (0, 0)$, $\omega = (0, 1) \notin \mathrm{im}(\delta^0)$ ($\eta_{\mathrm{obs}} = \frac{1}{2}$ despite zero cycles). |
| **`CE-2a/b/c`** | `T14` | **Non-invertible directed 3-cycle dichotomy ($T_3 T_2 T_1 = 0$):** (a) general sheaf false negative ($\mathrm{hol}_{\mathrm{fwd}} = 0$, unsolvable); (b) surjectivity lemma on $\rho^+ = \mathrm{id}$ + false positive ($\mathrm{hol}_{\mathrm{fwd}} = 1$, solvable by $(1,1,1)$); (c) anchored local-transport false negative ($s_1 = 0$, $\mathrm{hol}_{\mathrm{fwd}} = 0$, unsolvable). |
| **`CE-3a/b`** | `T15` | **Insufficient observability / dark-fiber ghost on $P_2 \times C_4$:** (a) $H = \mathbb{Z}^2$, $\pi = \mathrm{fst}$, $q = \mathrm{snd}$, anchored at $(0,0)$: $h^\pm \equiv (0, \pm 1)$ give identical $\pi = 0, \omega_{\mathrm{int}} = 0$ yet opposite true semantics $q = \pm 1$; (b) unanchored $H^0$ ghost ($s^\pm \equiv \pm 1$, `COMMON_ERROR_MIRAGE`). |
| **`CE-4`** | `T15` | **Curved invertible transport breaks $\delta^1 \delta^0 = 0$:** Diamond square with $T = (+1, +1, -1, +1)$, $b = (1,0,0,0) \implies (\delta^1 \delta^0 b)(f) = -2 \neq 0$. |
| **`CE-5`** | `T16` | **Locally flat on every 2-cell yet globally un-gluable:** Hollow cylinder $X_{\mathrm{cyl}}$ ($R=1$, 8 vertices, 12 edges, 4 flat walls), $\omega^{(4)} = 4$ on $e_2, e'_2$: $\delta^1_{\mathrm{wall}} \omega^{(4)} = 0$, yet $\omega^{(4)} \notin \mathrm{im}(\delta^0)$ with exact `Int` Hodge split $32 = 24 + 8$ ($\eta_{\mathrm{obs}} = \eta_{\mathrm{top}} = \frac{1}{4}$, $\eta_{\mathrm{curv}} = 0$). |
| **`CE-6`** | `T16` | **Non-transfer of synthetic linear cohomology to nonlinear ReLU transitions:** Diamond square with $\Phi_1(x)=x$, $\Phi_2(x)=\mathrm{relu}(x)$, $\Phi_4(x)=x+2$, $\Phi_3(x)=\mathrm{relu}(x)-2$: exact flat $\omega_{\mathrm{int}} = 0$ for all calibration $x_0 \ge 1$, yet at held-out $x_0 = -1$ (away from kinks!), $\delta^1 \omega_{\mathrm{int}} = 1 \neq 0$, Jacobian flatness breaks ($0 \neq 1$), and downstream sign readout flips to opposite poles ($+1 \neq -1$). |
