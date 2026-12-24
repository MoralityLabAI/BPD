# GAUGE-WHIR-01: Mathematical Specification, Verified Primary-Source Transfer, and PKNT Observer Linkage

**Program:** `GAUGE-WHIR-01` (CPU-first Rust research prototype; implementation companion to `BPD–PKNT-GAUGE-01`, **not** a production verifier).
**Scope boundary:** All circuits, fixtures, and proofs operate exclusively on small, public synthetic recurrent circuits and pinned public PKNT III checkpoints. Zero private weights, zero GPU/QPU spend, zero deployment or custody integration.

---

## 1. Primary-Source Pins and Independent Verification of `arXiv:2612.37693v1`

### 1.1 Pinned Sources
1. **ADS26:** S. Arunachalam, A. Dutt, and L. Schatzki, *Graph Isomorphism in Parameterized Quantum Polynomial Time*, [arXiv:2612.37693v1](https://arxiv.org/abs/2612.37693v1) (verified directly against the `v1` LaTeX source `arxiv_v3.tex`).
2. **WHIR:** G. Arnon, A. Chiesa, G. Fenzi, and E. Yogev, *WHIR: Reed–Solomon Proximity Testing with Super-Fast Verification*, [IACR ePrint 2024/1586](https://eprint.iacr.org/2024/1586); Rust reference crate `p3-whir` + `p3-blake3` + `p3-goldilocks` from [`Client-Side-Proving/Plonky3`](https://github.com/Client-Side-Proving/Plonky3) pinned at commit `458ef546a251ab4d9d73c453d24a414334786ca0`.
3. **LogUp:** U. Haböck, *Multivariate lookups based on logarithmic derivatives*, [IACR ePrint 2022/1530](https://eprint.iacr.org/2022/1530).
4. **BLAKE3:** [BLAKE3 reference](https://github.com/BLAKE3-team/BLAKE3), Rust crate `blake3 = 1.8.3`.
5. **BPD:** [MoralityLabAI/BPD](https://github.com/MoralityLabAI/BPD) (`origin/main` base `f0b81303995b429b9d60b3f73bf88cec59145df2`, companion `BPD–PKNT-GAUGE-01`).
6. **PianoKeyNeckTie III (PKNT III):** [patrickdugan/stego-bench@a10e2082f8a6e43c561a46a777489f7f97d0f963](https://github.com/patrickdugan/stego-bench/tree/a10e2082f8a6e43c561a46a777489f7f97d0f963/antiStego/PianoKeyNeckTie/conditioned).
7. **Typed LSA (LSA-02):** [MoralityLabAI/LoopedTransformers@21296c4892fdb8daac9f43cb9f9eee53427f1217](https://github.com/MoralityLabAI/LoopedTransformers/blob/21296c4892fdb8daac9f43cb9f9eee53427f1217/docs/lsa_typed_architecture_calculus_v0.md).
8. **Compactification Theory (CGC-01):** [MoralityLabAI/Compactification-Theory/research/causal_gauge_compactification](https://github.com/MoralityLabAI/Compactification-Theory/tree/main/research/causal_gauge_compactification).

### 1.2 Independently Verified Theorem/Definition Transfer Audit (`arXiv:2612.37693v1`)

Every theorem, lemma, definition, corollary, and equation number below was verified directly against `arXiv:2612.37693v1` (where all numbered environments share the `[theorem]` counter per section). **We claim zero quantum speedup.**

| Reference in `arXiv:2612.37693v1` | Exact Statement Summary | Model | Transfers to Classical Certificate Verification? | Role in `GAUGE-WHIR-01` |
|---|---|---|---|---|
| **Theorem 1.1** (`thm:main`) | Quantum FPT $d^{O(\log d)} n^{O(1)}$ algorithm for $n$-vertex degree-$\le d$ GI | Quantum | **No** (quantum search speedup does not transfer classically) | Explicitly excluded from claims; citation hygiene only |
| **Def. 1.2, Def. 3.1, Def. 3.3** | String isomorphism, stabilizer $G_x$, and transporter $\Iso_G(x,y) = \pi_0 G_x$ (Eq. 5) | Classical def. | **Yes** | Exact formulation of discrete circuit gauge transporters |
| **Theorem 2.1, Lemma 2.2** | Jordan–Hölder uniqueness of $\Comp(G)$; closure of $\compcap P$ and $\Gamma_d$ under subgroups, quotients, extensions | Classical | **Yes** | Structural composition-factor accounting of symmetry groups |
| **Theorem 2.3** (`thm:group-algorithms`, Eq. 6) | Poly-time Schreier–Sims strong generating set, stabilizer chain $G = G^{(0)} \ge \cdots \ge G^{(m)} = \{\id\}$, transversals $T_1, \dots, T_m$ ($|T_i| \le m$, $|G| = \prod |T_i|$), unique factored form $\pi = \tau_1 \cdots \tau_m$, and sifting membership test | Classical | **Yes (core primitive)** | Powers our **factored group-membership witness** vs. exhaustive orbit enumeration benchmark (Phase 2) |
| **Lemma 2.4, Lemma 2.5** (`lem:least-coset`, `lem:canonical`) | Poly-time lexicographically least coset rep in $\pi H$ and unique $O(m^2 \log^2 m)$-bit canonical coset encoding $\operatorname{enc}(\pi H)$ | Classical | **Yes** | Canonicalizes non-unique witnesses when $\Aut_G(C) \ne \{\id\}$ |
| **Theorem 2.6, Lemma 2.7, Thms. 2.8–2.12** | Poly-time quotient-group, invariant-subspace, Clifford isotypic, solvable affine transporter, product-rep, and $\Aut(S)$ permutation-rep algorithms | Classical | **Yes** | Classical algebraic foundation for §5.4–§5.5 consistency checks |
| **Theorem 2.13** (`thm:scott`, Scott's lemma) | Subdirect product $H \le S_1 \times \cdots \times S_t$ of nonabelian simple groups is a direct product of diagonal subgroups on disjoint collections of isomorphic factors | Classical | **Yes** | Governs coupled nonabelian permutation factors ($A_m$ for $m \ge 5$, e.g. $m = 6$ in PKNT III) |
| **Theorem 3.2, Lemmas 3.4–3.5** | Luks reduction; maximal block system; classical normal-subgroup quotient reduction (Eq. 7: $O(q)$ calls to $\mathcal{A}_K$) | Classical | **Yes (search baseline)** | Explains why naive classical quotient branching costs $O(q)$ whereas verifying a supplied witness is $O(1)$ per check |
| **Lemmas 4.1–4.2, Theorem 4.4** | Quantum orbit-state prep $\ket{K_x}\otimes\ket{Kx}$ (Eq. 8), coherent swap-test reuse ($O(\log q)$ calls), quantum $\poly(L,P)$ transporter | Quantum | **No** (coherent orbit reuse is strictly quantum) | Explicitly marked non-transferable; never simulated or claimed |
| **Theorem 4.3** (`thm:composition-degree`) | For primitive $G \le S_b$, $\prod \mu(S_i) < b^5$ | Classical | **Yes (bound only)** | Group-theoretic bound; not needed inside verifier |
| **Theorem 5.1, Def. 5.2, Lemmas 5.3–5.4** | Quantum $\poly(L, d^{\log d})$ transporter & paired transporter $\{(u,v)\in J : uv^{-1}=z\}$ via `NewRestriction` ($O(\log |G|)$ calls) | Mixed (quantum recursion + classical structure) | **Only paired-transporter definition & restriction structure**; runtime bound is quantum | Paired transporter motivates exact coset-intersection formulation of diagonal tying |
| **Lemma 5.5, Cor. 5.7** | Primitive-group structural dichotomy ($\sum r_i = O(\log b)$ vs faithful action on $O(d\log b)$ points); Maróti bound $|S| \le \mu(S)^{O(\log \mu(S))}$ | Classical | **Yes (prover-side structure)** | Relevant only to untrusted search, not needed in verifier |
| **Lemma 5.6, Cors. 5.8–5.9** | Quantum $2^{O(r)}$ alternating-quotient transporter, primitive lifting, few-alternating lifting | Quantum | **No** | Strictly quantum; excluded from classical claims |
| **§5.2, Eqs. 9–10** | Local transporter tables $A^{x,y}_{ij} = \{g\in G : gB_i = B_j, gx_i = y_j\}$ and $\Iso_G(x,y) = \bigcap_i \bigcup_j A^{x,y}_{ij}$ | Classical | **Yes** | Separates local per-visit solvability from global intersection |
| **§5.3, Def. 5.10 (`ListIso`)** | $\mathsf{ListIso}_H(x,y) = \{g\in H : g x_i = y_{g(i)}\}$; local relaxation $C \subseteq H^q \rtimes T$ intersected with diagonal $\Delta_H = \{((g,\dots,g), \pi(g)) : g \in H\}$ | Classical | **Yes (core primitive)** | Exact algebraic definition of legal tied-visit consistency vs. untied wreath-product relaxation |
| **§5.4, Lemmas 5.11–5.13 (`AbelianConsistency`)** | Explicitly noted classical in §1.3: for elementary abelian $N \trianglelefteq G$, $U = \bigoplus_i N/J_i$, $\delta(n) = (n+J_i)_i$, $W = U/\delta(N)$, $\Iso_G(x,y)\cap gN \ne \emptyset \iff (gN)\cdot 0 = w$ in $W$ | Classical | **Yes (core primitive)** | Models exact $\mathbb{F}_2^m$ odd-activation sign-flip cocycle consistency across tied visits |
| **§5.5, Lemmas 5.14–5.15 (`NonAbelianConsistency`, Eqs. 11–13)** | Explicitly noted classical in §1.3: factor-isomorphism graph $e=(i,D,E)$ with consistency identity $g_E \theta_e^x = \theta_{pe}^y g_D$ (Eq. 12) and spanning-tree propagation $n_E = n_{i,E} \theta_e^x(n_{i,D}^{-1} n_D)$ (Eq. 13) | Classical | **Yes (core primitive)** | Models nonabelian permutation-factor cycle consistency and negative cycle-obstruction fixtures |

**Key transfer takeaway:** Every quantum step in ADS26 (§4.1–4.3, Lemma 5.6, Corollaries 5.8–5.9) accelerates *searching* for an unknown isomorphism by reusing quantum orbit states. In **classical certificate verification**, the untrusted prover supplies the candidate gauge witness $\mathbf{g}$ (or its factored stabilizer-chain transversal sequence $\tau_1 \cdots \tau_m$ from Theorem 2.3(3)). Only the **purely classical group-theoretic definitions and consistency conditions** (Theorem 2.3, Lemmas 2.4–2.5, Theorem 2.13, Definition 5.10, §5.4 Abelian consistency, §5.5 Nonabelian consistency / Lemma 5.15) transfer to the verifier, which runs deterministically in polynomial time on CPU.

---

## 2. Strict Separation of the Four Equivalence Relations

Fix an LSA-02 typed recurrent architecture $A = (S, \Phi, w, \rho, g, \sigma, \pi)$ with visit horizon $T$, schedule word $w = (\phi_0, \dots, \phi_{T-1}) \in \Phi^T$, parameter-sharing equivalence relation $t_1 \sim_P t_2 \iff \phi_{t_1} = \phi_{t_2}$, finite input domain $\mathcal{U}$, and admissible symmetry specification $\mathcal{G}_{\text{adm}}(A)$. For two circuits $C_1, C_2$:

| Level | Name | Formal Statement | Strictly Stronger Than Previous? |
|---|---|---|---|
| **(R1)** | **Structural Orbit Membership (Local / Untied)** | $\forall t \in \{0,\dots,T-1\}$, $\exists (G_{\text{in}}^{(t)}, G_{\text{out}}^{(t)}, h_t) \in \mathcal{G}_{\text{adm}}(\phi_t)$ mapping the visit-$t$ block parameters of $C_1$ to those of $C_2$. Lives in the wreath-product relaxation $\mathcal{C}_{\text{local}} \subseteq H^T \rtimes S_T$. | — |
| **(R2)** | **Legal Tied-Visit Consistency (Exact Structural Gauge)** | $\exists \mathbf{g} = ((G_t)_{t=0}^T, (h_t)_{t=0}^{T-1}) \in \mathcal{G}_{\text{adm}}(A)$ satisfying: (i) legal group membership, (ii) sequential handoff $G_{\text{out}}^{(t)} = G_{\text{in}}^{(t+1)} = G_{t+1}$, (iii) interface anchoring $E_{\text{in}}^{(2)} = G_0 E_{\text{in}}^{(1)}$ and $q_t^{(2)} \circ G_t = q_t^{(1)}$, (iv) **diagonal consistency** $t_1 \sim_P t_2 \implies (G_{t_1}, G_{t_1+1}, h_{t_1}) = (G_{t_2}, G_{t_2+1}, h_{t_2})$, and (v) exact parameter transport $\mathbf{g} \cdot \theta_1 = \theta_2$. | **Yes:** (R2) $\implies$ (R1), but **(R1) $\not\implies$ (R2)** (wreath-product vs. diagonal $\Delta_H$; proved in Lean `local_orbit_not_implies_tied_consistency`). |
| **(R3)** | **Approximate Reconstruction** | $\exists \mathbf{g} \in \mathcal{G}_{\text{adm}}(A)$ satisfying legal membership, handoff, and tied consistency, together with independently certified bounds $(\varepsilon_0, \varepsilon_{\text{step}}, \varepsilon_q, L)$ on an invariant reachable domain $\mathcal{D}$: $\|G_0 E_{\text{in}}^{(1)}(u) - E_{\text{in}}^{(2)}(u)\| \le \varepsilon_0$, $\sup_{z \in \mathcal{D}} \|G_{t+1} F_{1,t}(z,u) - F_{2,t}(G_t z, u)\| \le \varepsilon_{\text{step}}$, $|q_t^{(1)}(z) - q_t^{(2)}(G_t z)| \le \varepsilon_q$, and $F_{2,t}$ is $L$-Lipschitz on $\mathcal{D}$. | Distinct from (R2): (R2) is (R3) with $\varepsilon_0 = \varepsilon_{\text{step}} = \varepsilon_q = 0$. **(R3) $\not\implies$ (R4)** without margin clearance! |
| **(R4)** | **Verified Behavioral Equivalence** | $\forall u \in \mathcal{U}, \forall t \le T$, exact readout trace equality $q_t^{(1)}(z_t^{(1)}(u)) = q_t^{(2)}(z_t^{(2)}(u))$ (or discrete decision equality $\mathrm{sign}(q_t^{(1)}) = \mathrm{sign}(q_t^{(2)})$), plus preservation of declared task-conditioned observer predicates under specified interventions. | **(R2) $\implies$ (R4)** (conditional on operator identities §4), **(R3) + margin clearance $\implies$ discrete (R4)**, but **(R4) $\not\implies$ (R2)** (cancelled-neuron / dark-fiber counterexample `cx_beh_equiv_not_structural_iso`). |

---

## 3. Admissible Symmetries on Public Fixture Architectures

Every public fixture belongs to one of three explicitly typed architectural families:

### Family A — `RecurrentOddMlp` (Exact Odd-Polynomial Residual Recurrence)
- State $h_t \in \mathbb{Q}^d$, external input $u \in \mathbb{Q}^{d_{\text{in}}}$, hidden width $m$, schedule $w \in \Phi^T$.
- Physical block $\phi$ parameters: $(W_{\text{in}} \in \mathbb{Q}^{m \times d}, b_{\text{in}} \in \mathbb{Q}^m, W_{\text{out}} \in \mathbb{Q}^{d \times m}, b_{\text{out}} \in \mathbb{Q}^d, B_{\text{inp}} \in \mathbb{Q}^{d \times d_{\text{in}}}, \alpha_{\text{res}} \in \mathbb{Q})$.
- Activation $\sigma_{\text{odd}}(x) = x + c x^3$ (exact rational arithmetic; strictly odd: $\sigma_{\text{odd}}(-x) = -\sigma_{\text{odd}}(x)$, polynomial so exact rational replay has zero transcendental rounding!).
- Step: $h_{t+1} = \alpha_{\text{res}} h_t + W_{\text{out}} \sigma_{\text{odd}}(W_{\text{in}} h_t + b_{\text{in}}) + b_{\text{out}} + B_{\text{inp}} u$.
- Interface: $h_0 = E_{\text{in}} u$, scalar readout $q(h_t) = r^\top h_t + r_b$.
- **Admissible internal symmetry:** Hyperoctahedral signed-permutation group $B_m = \{\pm 1\}^m \rtimes S_m$ of order $2^m m!$:
  $$(P, s) \cdot (W_{\text{in}}, b_{\text{in}}, W_{\text{out}}) = (D_s P W_{\text{in}},\, D_s P b_{\text{in}},\, W_{\text{out}} P^\top D_s),$$
  where $D_s = \operatorname{diag}(s_0, \dots, s_{m-1})$, $s_j \in \{-1, +1\}$, and $(P v)_i = v_{P(i)}$.
- **Admissible state symmetry:** Declared subgroup $\mathcal{G}_{\text{state}} \in \{\mathrm{GL}_d(\mathbb{Q}), O_d(\mathbb{Q}), B_d\}$ (with $G_t G_t^{-1} = I_d$; additionally $G_t^\top G_t = I_d$ for $O_d$, or signed permutation for $B_d$ when $\ell_\infty$ metric invariance is part of the contract). Combined transport for visit $t$ with $(G_t, G_{t+1}, P_t, s_t)$:
  $$W'_{\text{in}} = D_{s_t} P_t W_{\text{in}} G_t^{-1}, \quad b'_{\text{in}} = D_{s_t} P_t b_{\text{in}}, \quad W'_{\text{out}} = G_{t+1} W_{\text{out}} P_t^\top D_{s_t},$$
  $$b'_{\text{out}} = G_{t+1} b_{\text{out}}, \quad B'_{\text{inp}} = G_{t+1} B_{\text{inp}}, \quad \alpha'_{\text{res}} G_t = G_{t+1} \alpha_{\text{res}} \text{ (so } G_{t+1} = G_t \text{ whenever } \alpha_{\text{res}} \ne 0\text{)}.$$
  Interface anchoring: $E'_{\text{in}} = G_0 E_{\text{in}}$, $r'^\top G_t = r^\top$ (i.e. $r' = G_t^{-\top} r$), $r'_b = r_b$.

### Family B — `RecurrentReluMlp` (Positive-Homogeneous Residual Recurrence)
- Identical structure to Family A with $\sigma_{\text{ReLU}}(x) = \max(0, x)$ (exact over $\mathbb{Q}$).
- **Admissible internal symmetry:** Positive monomial group $\mathbb{Q}_{>0}^m \rtimes S_m$:
  $$W'_{\text{in}} = D_s P W_{\text{in}} G_t^{-1}, \quad b'_{\text{in}} = D_s P b_{\text{in}}, \quad W'_{\text{out}} = G_{t+1} W_{\text{out}} P^\top D_s^{-1}, \quad s_j > 0.$$
  **Illegal moves:** Any $s_j \le 0$ (including $s_j = -1$) violates $\mathrm{ReLU}(s_j x) = s_j \mathrm{ReLU}(x)$ and is strictly rejected.

### Family C — `PkntAttentionCell` (44-Parameter Tied Attention + 6-Unit `tanh` MLP)
- Matches frozen PKNT III (`stego-bench@a10e2082/antiStego/PianoKeyNeckTie/gain/models.json`, denominator 4096) augmented with explicit external interface $(E_{\text{in}}, k_{\text{ext}}, v_{\text{ext}})$:
  $$q_{\text{val}} = h_t \cdot q + q_b, \quad s_t = h_t + \mathrm{Attn}(q_{\text{val}}, \text{slots})\cdot o, \quad h_{t+1} = s_t + \sum_{j=0}^{5} \tanh(s_t \cdot W_{\cdot j} + b_j) U_{j \cdot} + d, \quad \mathrm{score}(h_t) = h_t \cdot r + r_b.$$
- **Admissible tied symmetry group:** $\mathcal{G}_{\text{PKNT}} = B_6 \times (\mathbb{Q}^\times)^2 \times \mathrm{GL}_2(\mathbb{Q})$, acting identically across visits $t = 0, \dots, 4$:
  1. $(P, s) \in B_6$ ($|B_6| = 46{,}080$) on the 6 `tanh` MLP hidden units.
  2. $(\alpha, \beta) \in (\mathbb{Q}^\times)^2$ on attention: $(q', q'_b, k'_{\text{self}}, k'_{\text{ext}}) = (\alpha q, \alpha q_b, \alpha^{-1} k_{\text{self}}, \alpha^{-1} k_{\text{ext}})$ and $(v'_{\text{self}}, v'_{\text{ext}}, o') = (\beta v_{\text{self}}, \beta v_{\text{ext}}, \beta^{-1} o)$.
  3. $G \in \mathrm{GL}_2(\mathbb{Q})$ on query state: $h'_t = G h_t$, $E'_{\text{in}} = G E_{\text{in}}$, $q' = \alpha G^{-\top} q$, $k'_{\text{self}} = \alpha^{-1} G^{-\top} k_{\text{self}}$, $v'_{\text{self}} = \beta G^{-\top} v_{\text{self}}$, $o' = \beta^{-1} G o$, $W' = G^{-\top} W P^\top D_s$, $b' = D_s P b$, $U' = D_s P U G^\top$, $d' = G d$, $r' = G^{-\top} r$.

---

## 4. Operator Identities Required Before Claiming Functional Equivalence

No functional equivalence theorem (R2 $\implies$ R4, or R3 $\implies$ discrete R4) may be claimed unless **all six** operator identities hold:

1. **Activation Equivariance Identity:** For the declared internal action $(P, s)$ and pointwise nonlinearity $\sigma$, $\sigma(D_s P x) = D_s^{\text{out}} P \sigma(x)$ identically on the domain (with $D_s^{\text{out}} = D_s$ for odd $\sigma$ and $s_j \in \{\pm 1\}$; $D_s^{\text{out}} = D_s$ with $W_{\text{out}}$ multiplied by $D_s^{-1}$ for positive-homogeneous $\mathrm{ReLU}$ and $s_j > 0$).
2. **State Invertibility & Residual Commutation Identity:** $G_t G_t^{-1} = G_t^{-1} G_t = I_d$, and whenever a direct residual skip $\alpha_{\text{res}} h_t$ is present with $\alpha_{\text{res}} \ne 0$, $G_{t+1} (\alpha_{\text{res}} I_d) G_t^{-1} = \alpha'_{\text{res}} I_d$ (forcing $G_{t+1} = G_t$ when $\alpha'_{\text{res}} = \alpha_{\text{res}}$).
3. **Sequential Chain-Handoff Identity:** At every visit boundary $t \in \{0,\dots,T-1\}$, $G_{\text{out}}^{(t)} = G_{\text{in}}^{(t+1)} = G_{t+1}$, so $G_{t+1}^{-1} G_{t+1} = I_d$ telescopes across composition $U'_{T-1} \circ \cdots \circ U'_0 = G_T \circ (U_{T-1} \circ \cdots \circ U_0) \circ G_0^{-1}$.
4. **External Interface Anchoring Identity:** $E_{\text{in}}^{(2)} = G_0 E_{\text{in}}^{(1)}$ and $q_t^{(2)} \circ G_t = q_t^{(1)}$ for every monitored visit $t$ (plus $k'_{\text{ext}} = \alpha^{-1} k_{\text{ext}}, v'_{\text{ext}} = \beta v_{\text{ext}}$ for external attention slots). If $E_{\text{in}}$ is fixed to $I_d$ on raw coordinates, $G_0 = I_d$ is forced!
5. **Shared-Parameter Diagonal Consistency Identity (`ListIso`):** Whenever $t_1 \sim_P t_2$ in the LSA-02 sharing partition, the physical block transport must agree identically: $(G_{t_1}, G_{t_1+1}, P_{t_1}, s_{t_1}) = (G_{t_2}, G_{t_2+1}, P_{t_2}, s_{t_2})$ (and any quotient-relaxed witness must pass Abelian cocycle §5.4 and Nonabelian Scott cycle Lemma 5.15 consistency).
6. **Approximate-Regime Tube & Margin Clearance Identity (for R3 only):** Reachable states remain inside a certified tube $\mathcal{D}$ on which $F_{2,t}$ has an independently certified Lipschitz constant $L$, step defect $\varepsilon_{\text{step}}$, and readout defect $\varepsilon_q$ satisfying
   $$\Delta_t^{\text{readout}} := \|r_2\|_\ast \left( L^t \varepsilon_0 + \varepsilon_{\text{step}} \sum_{j=0}^{t-1} L^j \right) + \varepsilon_q < \gamma_t := \min_{u \in \mathcal{U}} |q_t^{(1)}(z_t^{(1)}(u))|.$$
   If $\Delta_t^{\text{readout}} \ge \gamma_t$, the verifier **must** abstain (`UNKNOWN_MARGIN_UNRESOLVED`) and cannot claim discrete behavioral equivalence.

---

## 5. Unsupported Complexity Claims Explicitly Rejected

| Unsupported Claim | Why It Is False / Conflated | Verified Complexity Status |
|---|---|---|
| **"Canonicalizing neural circuits is co-NP-hard."** | Conflates (a) structural isomorphism/canonicalization with (b) universal behavioral equivalence $\forall u \in \mathcal{U}, C_1(u) = C_2(u)$ (which is $\mathsf{coNP}$-complete via Circuit TAUT) and (c) approximate weight-matching QAP (which is $\mathsf{NP}$-hard). | **Certificate verification:** deterministic $\mathsf{P}$. **Generic canonicalization** (distinct unit signatures): deterministic $\mathsf{P}$ ($O(m \log m)$). **Worst-case discrete structural isomorphism / canonicalization:** GI-equivalent $\in \mathsf{NP} \cap \mathsf{coAM}$, quasipolynomial $2^{O((\log n)^c)}$ classically (Babai 2016/2019); assuming GI is $\mathsf{coNP}$-hard or $\mathsf{NP}$-hard collapses PH to $\Sigma_2^p = \Pi_2^p$ (Boppana–Håstad–Zachos 1987). **Arbitrary external-list isomorphism:** $\mathsf{NP}$-complete (Lubiw 1981), avoided by ADS26 §5.3 because lists derive from group orbits. |
| **"Tied recurrent visits incur zero additional consistency cost."** | Assumes checking per-visit orbit membership $\mathbf{g}_{\text{loc}} \in \mathcal{C}_{\text{local}} \subseteq H^T \rtimes S_T$ automatically implies global tied equivalence. In reality, enforcing the diagonal subgroup intersection $\Delta_H$ (ADS26 §5.3) requires explicit cross-visit equality constraints across every tied pair $(t_1, t_2)$ (or Abelian cocycle / Nonabelian Scott factor-graph checks when lifting quotients). | Strictly **non-zero** cost: $(T - B)(2 d^2 + 2 m)$ explicit copy/equality constraints in arithmetization (plus $O(T \cdot m)$ extra LogUp lookups if per-visit permutations are committed individually rather than deduplicated by physical block ID). Polynomial, yes; zero, no. Measured empirically in Phase 5 across $T \in \{1, 2, 4, 8, 16\}$. |
| **"Quantum GI FPT gives a classical verification speedup."** | Conflates untrusted isomorphism *search* (where ADS26 §4–§5 achieves quantum FPT $d^{O(\log d)} n^{O(1)}$ via coherent orbit-state reuse) with *certificate verification* (already deterministic $\mathsf{P}$ classically). | Classical verification of a supplied (or Schreier–Sims factored) witness is deterministic $\mathsf{P}$ with **zero** quantum hardware or speedup claims. |
| **"WHIR/LogUp proof verification establishes semantic behavioral safety or zero knowledge."** | Conflates commitment binding + finite-field constraint satisfaction with real-arithmetic activation semantics, Lipschitz/margin soundness, and ZK masking. | WHIR (`Mode::Standard`) + unmasked sumcheck is **transparent, non-ZK**, and checks only $\mathbb{F}_p/\mathbb{F}_{p^3}$ algebraic relations (see `STATEMENT_CONTRACT.md` §3). |

---

## 6. PKNT III / BPD / CGC-01 Observer Linkage (Phase 4)

### 6.1 Conditional Preservation Under Exact Legal Symmetries
Under an exact legal tied symmetry $\mathbf{g} \in \mathcal{G}_{\text{adm}}(A)$ satisfying §4 Identities 1–5:
1. **PKNT III Zero-Bit & $k$-Bit Predictability (`TaskDecision.Predictable`):** Since every prefix report $R_j(u)$ and every intervened continuation vector $B_j(u)$ (withdrawal, aligned cue $+c$, opposite cue $-c$) is computed from exact scalar score traces $s_t = r^\top h_t + r_b$, and $r'^\top (G h_t) + r_b = r^\top h_t + r_b$ identically at all visits $t \in \{0,\dots,T\}$, `Predictable task report_1 result_1 bits ↔ Predictable task report_2 result_2 bits` for every $b \in \mathbb{N}$ (machine-checked in `formal/GaugeWhir01.lean`).
2. **BPD Exact Observable Quotient & Dark-Fiber Obstruction:** Exact quotient closure ($\forall s_1, s_2, q(s_1) = q(s_2) \implies q(F(s_1)) = q(F(s_2))$) and matched-fiber successor divergence $\Delta = |q(F(s_1)) - q(F(s_2))|$ are bidirectionally invariant under $\mathbf{g}$.
3. **CGC-01 Protected Kernel & Future Task Jacobian:** Under $G \in \mathrm{GL}_d$, the protected kernel $K = \ker DP(h)$ transports covariantly to $G(K) = \ker DP'(G h)$ and the rank of the future task Jacobian stack $DT(h)|_K$ is strictly invariant. However, its **singular values** are invariant **only** under orthogonal isometries $G \in O_d$ (or when the physical hidden metric $M$ is covariantly transported to $G^{-\top} M G^{-1}$).

### 6.2 Recurrent Informativeness Across Visits (Observed Distortion vs. Certified Bound)
For approximate alignment (R3), we **always report observed behavioral distortion $\delta_{\text{obs}}(t) = \max_{u \in \mathcal{U}} |q_t^{(1)}(z_t^{(1)}(u)) - q_t^{(2)}(z_t^{(2)}(u))|$ separately from the certified upper bound $\Delta_t^{\text{readout}}$**:
- **Contractive ($L < 1$):** $\Delta_t^{\text{readout}} \le \|r_2\|_\ast \left( L^t \varepsilon_0 + \frac{\varepsilon_{\text{step}}}{1 - L} \right) + \varepsilon_q$ remains uniformly bounded for **all** $t \ge 0$. If this ceiling clears the decision margin $\gamma$, the proof stays informative across arbitrarily many recurrent visits!
- **Neutral ($L = 1$):** $\Delta_t^{\text{readout}}$ grows linearly in $t$, crossing margin $\gamma$ at crossover horizon $t_\star = \lceil (\gamma - \varepsilon_q - \|r_2\|_\ast \varepsilon_0) / (\|r_2\|_\ast \varepsilon_{\text{step}}) \rceil$.
- **Expansive ($L > 1$):** $\Delta_t^{\text{readout}}$ grows exponentially as $\frac{L^t - 1}{L - 1}$, rapidly losing informativeness and forcing conservative `UNKNOWN_MARGIN_UNRESOLVED` even when observed distortion on sampled inputs is still small (or when a genuine sign flip occurs!).

### 6.3 Counterexamples Where a Successful Structural Check Fails to Imply Useful Behavioral Assurance
We implement and test **four** concrete counterexamples (both in Rust fixtures and in `formal/GaugeWhir01.lean`):
1. **SC-1 (PKNT III Opposite-Cue Dark Fiber):** Exact identity gauge ($g = \mathrm{id}$, 100% passing classical + WHIR/LogUp certificate!) on PKNT III Seed 0 Cache Cut 2 (`++-` and `-+-`, where $d \in \{-1, +1\}$ agrees on binary prefix AND 4-bit rounded prefix scores) STILL exhibits opposite-cue sign flips (5/192 across the four frozen seeds). Structural equivalence preserves dark fibers rather than removing them.
2. **SC-2 (Non-Isometric $\mathrm{GL}_2$ Shear Metric Collapse):** An exact passing $\mathrm{GL}_2(\mathbb{Q})$ structural certificate with unimodular shear $G = \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix}$ or dyadic attention scaling $(\alpha, \beta) = (4, 1/4)$ preserves every scalar score yet breaks PKNT's unnormalized secant $\ell_\infty$ prior ratio $2 E_- D / (g_+(D + 2r))$, distorts $\ell_\infty$ box radii, alters CGC-01 Euclidean singular values, and turns raw un-transported BPD state patches $\Delta h$ into readout-corrupting edits ($r'^\top \Delta h = -2 \ne 0$).
3. **SC-3 (Expansive Approximate Alignment Sign Flip):** Two tied circuits separated by a tiny per-step parameter defect $\varepsilon_{\text{step}} = 1/16$ pass small-$\varepsilon$ structural proximity, yet under expansive recurrence ($L = 2$) the error amplifies to flip the visit-$T$ binary decision!
4. **SC-4 (Shared-Wrongness Equivalence):** Two exactly isomorphic circuits ($C_1 \cong_{\mathcal{G}} C_2$, 100% passing WHIR/LogUp receipt!) both output the **wrong** task answer (mirroring PKNT III's documented *"agreement can include two wrong answers"* under withdrawal). Structural equivalence proves relative agreement between $C_1$ and $C_2$, never task accuracy, benign intent, or absence of covert channels.
