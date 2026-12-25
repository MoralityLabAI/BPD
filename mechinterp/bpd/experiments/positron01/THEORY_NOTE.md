# POSITRON-01 Theory Note: Mathematical Foundations of Learned Bidirectional Interpretability

**Study ID:** `POSITRON-01` — Learned Bidirectional Interpretability  
**Formal Verification Anchor:** [`lean/PositronFoundations.lean`](lean/PositronFoundations.lean) (pure Lean 4.35.0, `-DwarningAsError=true`, `12/12` kernel-checked theorems, zero `sorry`, zero custom axioms)  
**Pinned BPD Foundations:**
- **`BLC-22`** @ `7aa7e7d60e1a580189b1ce409b761715c1e5711e` — forward–backward adjoint duality, independent narrative construction, frozen Quad contract, and empirical limits of bidirectional consistency
- **`BAE-01`** (`research/bae-01-bounded-autoencoders`, anchored in Dark Fibers `CAUSAL_QUOTIENT_ARG03.md`) — Dark Fibers $K_s = \ker Dq(s)$, failure of Euclidean MSE to bound behavioral distortion, visit-balanced trajectory/increment fidelity, and commuting-square behavioral bounds
- **`GAUGE-05`** @ `6352667aa22181283794f6631d0a584fad0ed58f` — MAM-01 non-compensatory reliability and calibration floors (geometric invariance never overrides behavioral `HOLD`)
- **`NietzscheKey`** @ `d48c5360d06aa4918cc0512cb1929973fbf70de4` — Perspectival Transition Atlas ($\pi_{m,r+1,c}(\Phi(h)) \approx T_o(\pi_{m,r,c}(h))$), explicit `UNKNOWN` abstention, and visit-level transition taxonomy (`RESOLVE`, `PRESERVE_VALID`, `REINFORCE_WRONG`, `REGRESS`)

**Provenance Transparency Note:** Any external private/unauthenticated conversation link associated with early brainstorming is inaccessible from this repository environment and is **not** relied upon as an authority. Every definition, separation counterexample, and conditional certificate in this note and in `lean/PositronFoundations.lean` is grounded directly and self-containedly in the committed BPD pins listed above.

**Scope Boundary:** Strictly read-only interpretability, observer qualification, and mathematical certification over **frozen** weights. **Zero overlap with capability-increasing objectives** (see §7).

---

## 1. Exact Forward–Backward Adjoint Conservation ("Electron–Positron" Duality)

Consider a frozen recurrent transition system evolving latent states $h_0, h_1, \dots, h_k$ through local steps $h_{t+1} = \Phi_t(h_t)$, with local Jacobians $M_t = D\Phi_t(h_t)$. A forward infinitesimal state perturbation ("electron" tangent) propagates forward by pushforward:
$$v_{t+1} = M_t v_t, \qquad v_k = M_{k-1} \cdots M_0 v_0.$$
Dually, an output sensitivity covector or behavioral gradient ("positron" costate) propagates backward in reverse layer/visit order by the transpose adjoint pullback:
$$\lambda_t = M_t^\top \lambda_{t+1}, \qquad \lambda_0 = M_0^\top \cdots M_{k-1}^\top \lambda_k.$$

For every finite-dimensional linear map $M$, every tangent $v$, and every costate $\lambda$, the forward–backward bilinear pairing is conserved identically:
$$\langle \lambda,\, M v \rangle = \langle M^\top \lambda,\, v \rangle,$$
and inductively across two steps and arbitrary finite recurrent depth $k$:
$$\langle \lambda_2,\, M_2 M_1 v_0 \rangle = \langle M_1^\top M_2^\top \lambda_2,\, v_0 \rangle, \qquad \langle \lambda_k,\, v_k \rangle = \langle \lambda_0,\, v_0 \rangle.$$

In `lean/PositronFoundations.lean`, these identities are formalized over exact finite-dimensional vectors (`Vec2`, `Mat2`, `dot`, `mulVec`, `transpose`) and proved universally as:
- `exact_adjoint_conservation` (single-step exact conservation),
- `multi_step_adjoint_conservation` (two-step recurrent composition), and
- `k_step_adjoint_conservation` (arbitrary finite-depth `List Mat2` composition via `forwardChain` and `backwardChain`).

**Core Scientific Discipline:** Exact adjoint conservation is a *universal algebraic identity* of matrix transposition. Because it holds unconditionally for **every** matrix $M$ — including rank-deficient projections, semantically inverted reflections, and miscalibrated decoders — observing exact (or learned approximate) forward–backward inner-product conservation by itself certifies **neither** state reversibility, **nor** causal faithfulness, **nor** semantic preservation.

---

## 2. What Exact Adjoint Conservation Does NOT Imply

A central hazard in learned bidirectional interpretability is conflating an algebraic duality (or low static reconstruction error) with semantic or causal grounding. We explicitly separate and falsify six non-implications with constructive Lean 4.35.0 counterexamples:

1. **Exact adjoint conservation $\not\Rightarrow$ state reversibility or injectivity (`conservation_does_not_imply_reversibility`).**
   - *Witness:* $M = \mathrm{diag}(1, 0)$ satisfies $\langle \lambda, M v \rangle = \langle M^\top \lambda, v \rangle$ for all $v, \lambda$, yet collapses distinct latent states $M(0, 1) = M(0, 0)$ with $(0, 1) \neq (0, 0)$. It is neither injective (`¬ IsInjective (mulVec M)`) nor left-invertible (`¬ HasLeftInverse M`). Information destroyed in the forward pass cannot be magically resurrected by exact backward adjoint conservation.
2. **Exact adjoint conservation + exact orthogonality / zero reconstruction error $\not\Rightarrow$ semantic preservation (`conservation_and_reversibility_do_not_imply_semantic_preservation`).**
   - *Witness:* $M = \mathrm{diag}(1, -1)$ satisfies exact adjoint conservation universally, exact two-sided orthogonality ($M^\top M = I$, $M M^\top = I$), exact zero reconstruction error ($\|M^\top M x - x\|_2^2 = 0$ for all $x$), and exact Euclidean isometry ($\langle M u, M v \rangle = \langle u, v \rangle$). Yet relative to semantic readout $\mathrm{sem}(h) = \mathbf{1}[h_y > 0]$ and identity semantic transition $T_{\mathrm{sem}} = \mathrm{id}$, $\mathrm{sem}(M(1, 1)) = \mathrm{false} \neq \mathrm{true} = T_{\mathrm{sem}}(\mathrm{sem}(1, 1))$. Perfect reversibility and metric preservation are compatible with total semantic inversion.
3. **Approximate reversibility with arbitrarily small relative reconstruction error $\not\Rightarrow$ semantic preservation (`approx_reversibility_does_not_imply_semantic_preservation`).**
   - *Witness:* For **every** absolute squared-error budget $\varepsilon \ge 1$ and **every** relative precision factor $K \ge 1$ (e.g., $\mathrm{NMSE} < 1/K$), the transition $\Phi(x_1, x_2) = (x_1 - 1, x_2)$ with approximate inverse $\mathrm{inv} = \mathrm{id}$ satisfies uniform defect $\|\mathrm{inv}(\Phi(x)) - x\|_2^2 = 1 \le \varepsilon$ everywhere and relative defect $K \cdot \|\mathrm{inv}(\Phi(h)) - h\|_2^2 < \|h\|_2^2$ at $h = (0, K+1)$, yet flips the semantic boundary label $\mathrm{sem}(x) = \mathbf{1}[x_1 \ge 0]$ for both $\Phi(h)$ and $\mathrm{inv}(\Phi(h))$ relative to $T_{\mathrm{sem}} = \mathrm{id}$.
4. **Zero static reconstruction error + zero observational readout error $\not\Rightarrow$ correct causal perturbation attribution (`perfect_reconstruction_coexists_with_wrong_causal_attribution`).**
   - *Witness:* Under behavioral readout $q(h) = h_x$ with dark fiber $K = \ker(Dq) = \mathrm{span}\{(0, 1)\}$, an observer with exact zero static reconstruction error everywhere ($\mathrm{reconst}(h) = h$) and surrogate readout $q_{\mathrm{obs}}(h) = 2 h_y - h_x$ achieves exact zero observational error on the correlated observational manifold $\{h : h_x = h_y\}$. Yet under causal intervention $\delta_{\mathrm{causal}} = (1, 0)$, the true causal effect is $+1$ while the attributed effect is $-1$ (strictly inverted sign: $\Delta q \cdot \Delta q_{\mathrm{obs}} < 0$), and under a dark-fiber perturbation $\delta_{\mathrm{dark}} = (0, 1) \in K$ with zero true causal effect, it attributes a spurious nonzero effect $+2$.
5. **Strictly lower Euclidean MSE at matched bottleneck capacity $\not\Rightarrow$ better causal attribution (`lower_euclidean_mse_strictly_worse_causal_attribution`).**
   - *Witness:* On $h = (1, 10)$ where dark-fiber nuisance variance ($100$) dominates causal variance ($1$), the rank-1 Euclidean projector $P_{\mathrm{euclid}} = \mathrm{diag}(0, 1)$ achieves $100\times$ smaller static reconstruction error than the rank-1 causal projector $P_{\mathrm{causal}} = \mathrm{diag}(1, 0)$ ($1 < 100$). Yet $P_{\mathrm{causal}}$ achieves exact zero causal attribution error for **every** perturbation $\delta$, while $P_{\mathrm{euclid}}$ fails on $\delta_{\mathrm{causal}} = (1, 0)$ ($0 < 1$).
6. **Geometric or rewrite invariance alone $\not\Rightarrow$ reliability or calibration clearance (`geom_invariance_alone_does_not_certify`), and adjoint witnesses vanish on dark fibers (`dark_fiber_kills_adjoint_witness`).**
   - Passing geometric invariance can never override a failed behavioral reliability or calibration floor (`GAUGE-05` / `MAM-01`), and any perturbation pushed into the dark fiber $M\delta \in \ker(Dq)$ forces $\langle M^\top w_q, \delta \rangle = 0$ identically.

---

## 3. Comparison Table: Exact Adjoint Conservation vs. Approximate Reversibility vs. Semantic Preservation

| Property | Mathematical Definition | Epistemic Status | Behavior Under Dark Fibers $K_s = \ker Dq(s)$ | Certifies Causal Attribution? | Certifies Semantic Preservation? | Formal Separation Witness (`PositronFoundations.lean`) | Observed BPD Failure Mode |
|---|---|---|---|---|---|---|---|
| **Exact Adjoint Conservation** | $\langle \lambda, M v \rangle = \langle M^\top \lambda, v \rangle$ (and $k$-step chain $\langle \lambda_k, v_k \rangle = \langle \lambda_0, v_0 \rangle$) | **Tier I tautology** of linear algebra (holds for *all* $M$, singular or wrong) | Pullback $\lambda = M^\top w_q$ annihilates perturbations with $M\delta \in K_s$ (`dark_fiber_kills_adjoint_witness`) | **No** — requires non-degeneracy outside $K_s$, linearization margin, and readout grounding | **No** — holds identically for rank-0/rank-1 projections and label-flipping maps | `conservation_does_not_imply_reversibility` ($M = \mathrm{diag}(1,0)$); `conservation_and_reversibility_do_not_imply_semantic_preservation` | Cycle-consistent wrong roundtrips (`BLC-09A`: `5.3%` wrong-but-consistent) |
| **Approximate Reversibility** | $\|\mathrm{Dec}(\mathrm{Enc}(h)) - h\|_2^2 \le \varepsilon$ or $\|\mathrm{inv}(\Phi(h)) - h\|_2^2 \le \varepsilon$ | **Tier III metric** unless paired with readout-Lipschitz margin certificate (`BAE-01` §5) | Blind to $K_s$: unweighted MSE prioritizes high-variance nuisance fibers over low-variance causal directions | **No** — zero or $100\times$ lower Euclidean MSE coexists with inverted or dropped causal attribution | **No** — arbitrarily small relative MSE ($< 1/K$) still flips decision boundaries | `approx_reversibility_does_not_imply_semantic_preservation`; `perfect_reconstruction_coexists_with_wrong_causal_attribution`; `lower_euclidean_mse_strictly_worse_causal_attribution` | Euclidean PCA/SAE norm starvation & anisotropic readout amplification (`BAE-01` Props. 1–2) |
| **Semantic Preservation (Grounded Commutation)** | $\pi_{m,r+1,c}(\Phi_{m,r,c}(h)) = T_o(\pi_{m,r,c}(h))$ on calibrated support, with `UNKNOWN` outside support & cleared non-compensatory floors | **Tier I conditional** (`commuting_bidirectional_consistency_certificate`) + **Tier II/III** empirical calibration (`EvalMath`, `GAUGE-05`) | Explicitly guarded: requires non-degeneracy outside $K_s$ plus externally verified behavioral/calibration floors | **Conditionally Yes** — sign-faithful post-transition shift certified when $\|\mathrm{rem}\| < \|\langle \lambda, \delta \rangle\|$ and $M\delta \notin K_s$ | **Yes (within calibrated support)** — abstains as `UNKNOWN` outside support, `HOLD` if any floor fails | Positive: `commuting_bidirectional_consistency_certificate`; Necessity: `dark_fiber_kills_adjoint_witness`, `geom_invariance_alone_does_not_certify`, `abstention_outside_support` | Blocked whenever unseen dev/calibration fails (`GAUGE-05` `HOLD`, `NK-GDL-01` `HOLD_DEV_BLOCKED`, `BLC-22` narrative semantic-equivalence gate) |

---

## 4. Unified Synthesis of the Four Pinned BPD Foundations

`POSITRON-01` does not invent a disconnected formalism; it reconciles four complementary lines of BPD evidence into a single fail-closed architecture for learned bidirectional observers:

### 4.1 `BLC-22` (`7aa7e7d6`): Adjoint Duality & Empirical Limits of Bidirectional Consistency
Across the BLC program (`BLC-07` through `BLC-22`), three empirical boundaries constrain any bidirectional interpretability design:
1. **Prompted backward reasoning hurts frozen models (`BLC-07`, `BLC-08`),** whereas structural representation normalization (`BLC-09B`) recovers accuracy externally — proving that external interface structure must never be misattributed to a native learned adjoint.
2. **Unsupervised cycle consistency fails as a competence oracle (`BLC-09A`),** producing wrong-but-consistent roundtrips because any bijection (even the identity or an inverting reflection, as in `conservation_and_reversibility_do_not_imply_semantic_preservation`) is cycle-consistent.
3. **Independent narrative evaluation & semantic-equivalence gating (`BLC-22`):** On frozen six-architecture XDNA2 NPU panels evaluated under the frozen `BLC-21` Quad contract (`PosRec`, `NegSp`, `AUROC`, `BinFlip`, `BinInv`, `BinJoint`, $\Delta p_{\mathrm{flip}}$, $|\Delta p_{\mathrm{rewrite}}|$, $M_{\mathrm{SNR}}$, Anti-Goodhart Gate, and independent-root bootstrap CIs), `BLC-22` showed that semantic equivalence cannot be assumed even during benchmark generation (initial neural drafting omitted Act 3 repeals on `10/12` plays before strict semantic-equivalence gating brought audit compliance to `12/12`). Hence in `POSITRON-01`, backward adjoint consistency must always be audited against externally verified counterfactual flips (`BinFlip`) and rewrite invariance (`BinInv`), never self-consistency alone.

### 4.2 `BAE-01`: Dark Fibers $K_s = \ker Dq(s)$, Trajectory Fidelity, and Bounded Behavioral Distortion
From `BAE-01` and Dark Fibers (`CAUSAL_QUOTIENT_ARG03.md`), the local dark fiber at recurrent state $s$ is the nullspace of the behavioral readout differential:
$$K_s = \ker Dq(s),$$
and the $k$-step dark-to-visible observability Gramian $G_{t,k}(s) = P_{K_s}^\top \left(\sum_{j=1}^k A_j(s)^\top A_j(s)\right) P_{K_s}$ tracks which currently invisible components become causally visible over future visits.
- **Why static Euclidean MSE fails (`BAE-01` Proposition 1, formalized in Theorems 5 & 6):** A reconstruction perturbation lying inside $K_s$ induces zero behavioral distortion regardless of large Euclidean norm, whereas a tiny perturbation along the top right singular vector of $Dq(s)$ flips top-1 behavior while keeping Euclidean MSE arbitrarily small.
- **Why visit-balanced trajectory/increment encoding is required (`BAE-01` Proposition 2):** Under cross-visit norm growth ($\rho_{R-1} > \rho_0$) and recurrent amplification ($g_r = \prod_{j=r+1}^{R-1} L_j$), unweighted per-visit MSE starves early visits that govern downstream trajectories. A bounded trajectory observer therefore normalizes per-visit scales, models anchor + recurrent increments, and replaces ungrounded MSE with a **read-only behavioral distortion certificate** $\hat{\delta}(\mathbf{S}, \hat{\mathbf{S}}) \le \tau(\varepsilon)$ defining a calibrated acceptance set $\mathcal{C}_\varepsilon$ and commuting-square behavioral bound.
- **Link to `POSITRON-01`:** The backward adjoint pullback $\lambda = M^\top w_q$ is precisely the linear functional that projects onto the **behavioral-visible complement** of $K_s$. When $M\delta \in K_s$, `dark_fiber_kills_adjoint_witness` proves $\langle \lambda, \delta \rangle = 0$; conversely, any learned bidirectional decoder trained solely on static Euclidean reconstruction error is provably vulnerable to `lower_euclidean_mse_strictly_worse_causal_attribution`.

### 4.3 `NietzscheKey` (`d48c5360`): Perspectival Transition Atlas & `UNKNOWN` Abstention
`NietzscheKey` replaces the ungrounded "static Platonic manifold" assumption with a **perspectival transition atlas**: local, visit- and context-indexed partial semantic charts $\pi_{m,r,c} : H_{m,r,c} \rightharpoonup S_c$ satisfying the conditional commutation relation
$$\pi_{m,r+1,c}\!\left(\Phi_{m,r,c}(h)\right) \approx T_o\!\left(\pi_{m,r,c}(h)\right)$$
only on independently calibrated support, returning explicit **`UNKNOWN`** (`none` in Lean) outside support. Rather than collapsing dynamic behavior into one scalar similarity, transitions between consecutive visits are audited with exact externally verified counts across four disjoint outcomes:
- **`RESOLVE`**: invalid pre-visit semantic state corrected to valid post-visit state,
- **`PRESERVE_VALID`**: valid pre-visit semantic state preserved intact across the transition,
- **`REINFORCE_WRONG`**: invalid pre-visit semantic state perpetuated (including stagnant fixed points and wrong-but-consistent loops),
- **`REGRESS`**: valid pre-visit semantic state corrupted into an invalid post-visit state.

In `POSITRON-01`, `commuting_bidirectional_consistency_certificate` encodes this partial-chart contract directly (`pi_r pi_next : Vec2 → Option S`), and `abstention_outside_support` guarantees fail-closed `UNKNOWN` (`none`) behavior outside calibrated support.

### 4.4 `GAUGE-05` (`6352667a`): MAM-01 Non-Compensatory Floors & `HOLD` Discipline
`GAUGE-05` demonstrated empirically (and proved formally in `SplitDisjointnessAndMam01.lean`) that Layer-1 geometric invariance can pass at machine precision (`+1.000`, `1e-12`) while Layer-3 reliability and calibration preflights fail (`HOLD`, keeping `conf_split_sealed.json` unopened). Under the MAM-01 / MAM-02 evaluation discipline:
- Geometric invariance, behavioral reliability, and calibration are **non-compensatory floors** (`CalibrationGate.passed := geom_invariance_ok ∧ reliability_floor_ok ∧ calibration_floor_ok`).
- No linear scalar weighting or strong geometric score may trade off against a failed reliability or calibration gate (`geom_invariance_alone_does_not_certify`).
- Multi-objective comparisons over candidate bidirectional observers report simultaneous paired root-bootstrap intervals across independent roots (`mam02_frontier.py`), classifying dominance strictly as `CERTIFIED_DOMINATES`, `CANNOT_DOMINATE`, or `UNRESOLVED` without inferring equivalence from overlapping intervals.

---

## 5. Positive Conditional Theory: When Bidirectional Consistency Certifies a Semantic Transition

While Theorems 3–6 rule out naive conservation-only or MSE-only claims, **Theorem 7 (`commuting_bidirectional_consistency_certificate`)** establishes the exact positive boundary — WHEN a partial semantic chart pair $(\pi_r, \pi_{r+1})$ combined with a backward adjoint witness $\lambda$ genuinely yields a valid `SemanticTransitionCertificate`.

### Explicit Required Hypotheses

Given frozen transition $\Phi$, canonical semantic transition $T_o : S \to S$, partial charts $\pi_r, \pi_{r+1} : \mathrm{Vec2} \to \mathrm{Option}\, S$, calibrated support predicates $\mathrm{Supp}_r, \mathrm{Supp}_{r+1}$, local Jacobian $M$, readout covector $w_q$, backward witness $\lambda$, state $h$, perturbation $\delta$, actual post-transition behavioral shift $\Delta_{\mathrm{act}} = \langle w_q, M\delta \rangle + \mathrm{rem}$, and non-compensatory calibration gate `cal`:

1. **Support Domain & `UNKNOWN` Abstention:**
   - $h \in \mathrm{Supp}_r$, forward support invariance $\forall x \in \mathrm{Supp}_r,\; \Phi(x) \in \mathrm{Supp}_{r+1}$, grounded pre-chart on support ($\forall x \in \mathrm{Supp}_r,\; \exists s,\; \pi_r(x) = \mathrm{some}(s)$), and mandatory abstention outside support ($\forall y \notin \mathrm{Supp}_{r+1},\; \pi_{r+1}(y) = \mathrm{none}$).
2. **Non-Compensatory Calibration Gate (`cal.passed`):**
   - `cal.geom_invariance_ok` **AND** `cal.reliability_floor_ok` **AND** `cal.calibration_floor_ok` hold simultaneously.
3. **Exact Backward Adjoint Pullback, Non-Degeneracy Outside $\ker(Dq)$, and Calibrated Linearization Margin:**
   - $\lambda = M^\top w_q$,
   - $\neg\,\mathrm{InDarkFiber}\, w_q\, (M\delta)$ (equivalently $\langle w_q, M\delta \rangle \neq 0$, i.e., the pushed perturbation escapes $K = \ker(Dq)$), and
   - $|\mathrm{rem}| < |\langle \lambda, \delta \rangle|$ (nonlinear remainder strictly bounded by the adjoint witness margin).
4. **Commuting Semantic Diagram on Calibrated Support:**
   - $\forall x \in \mathrm{Supp}_r,\; \pi_r(x) = \mathrm{some}(s) \implies \pi_{r+1}(\Phi(x)) = \mathrm{some}(T_o(s))$.

### Certified Conclusion (`SemanticTransitionCertificate`)

Under (1)–(4), there exists a grounded semantic state $s \in S$ such that:
1. **Grounded, Non-`UNKNOWN` Commutation:** $\pi_r(h) = \mathrm{some}(s)$, $\Phi(h) \in \mathrm{Supp}_{r+1}$, $\pi_{r+1}(\Phi(h)) = \mathrm{some}(T_o(s))$, and `UNKNOWN` abstention holds outside $\mathrm{Supp}_{r+1}$.
2. **Dark-Fiber Clearance via Adjoint Conservation:** $\langle \lambda, \delta \rangle = \langle w_q, M\delta \rangle \neq 0$.
3. **Sign-Faithful Behavioral Perturbation Certification:** $\Delta_{\mathrm{act}} \neq 0$, with $\langle \lambda, \delta \rangle > 0 \implies \Delta_{\mathrm{act}} > 0$ and $\langle \lambda, \delta \rangle < 0 \implies \Delta_{\mathrm{act}} < 0$.
4. **Non-Compensatory Floor Clearance:** `cal.passed` holds without scalar compensation across layers.

Dropping *any* of these four hypotheses breaks the certificate: dropping non-degeneracy outside $\ker(Dq)$ triggers `dark_fiber_kills_adjoint_witness`; dropping calibration/reliability floors triggers `geom_invariance_alone_does_not_certify`; stepping outside calibrated support triggers `abstention_outside_support`; dropping the commuting diagram or linearization margin collapses back to Theorems 4–6.

---

## 6. Lean 4.35.0 Formal Verification Index & Kernel Axiom Audit

All theorems are proved in [`lean/PositronFoundations.lean`](lean/PositronFoundations.lean) using pure Lean 4.35.0 standard library (zero Mathlib downloads, zero `sorry`, zero custom axioms) and verified with `lean -DwarningAsError=true` (exit code `0`).

| # | Verbatim Lean Theorem Name (`Positron01.*`) | Mathematical Role | Kernel Axioms (`#print axioms`) |
|---|---|---|---|
| 1 | `exact_adjoint_conservation` | Single-step exact forward–backward inner-product identity $\langle \lambda, M v \rangle = \langle M^\top \lambda, v \rangle$ | `[propext, Quot.sound]` |
| 2 | `multi_step_adjoint_conservation` | Two-step recurrent forward-tangent vs backward-costate conservation | `[propext, Quot.sound]` |
| 3 | `k_step_adjoint_conservation` | Arbitrary $k$-step `List Mat2` chain conservation (`forwardChain` vs `backwardChain`) | `[propext, Quot.sound]` |
| 4 | `conservation_does_not_imply_reversibility` | Witness $M = \mathrm{diag}(1, 0)$: universal exact conservation, yet non-injective & no left inverse | `[propext, Quot.sound]` |
| 5 | `conservation_and_reversibility_do_not_imply_semantic_preservation` | Witness $M = \mathrm{diag}(1, -1)$: exact conservation + orthogonality + zero reconstruction error + isometry, yet flips semantic label | `[propext, Quot.sound]` |
| 6 | `approx_reversibility_does_not_imply_semantic_preservation` | Parameterized witness ($\forall \varepsilon \ge 1, K \ge 1$): defect $\le 1 \le \varepsilon$ and relative $\mathrm{NMSE} < 1/K$, yet flips semantic labels | `[propext, Classical.choice, Quot.sound]` |
| 7 | `perfect_reconstruction_coexists_with_wrong_causal_attribution` | Zero static reconstruction error + zero observational readout error on correlated manifold, yet inverted causal attribution & spurious dark-fiber attribution | `[propext, Quot.sound]` |
| 8 | `lower_euclidean_mse_strictly_worse_causal_attribution` | Equal-capacity rank-1 witness: Euclidean observer has $100\times$ lower MSE ($1 < 100$) when dark-fiber variance dominates, yet strictly worse causal attribution ($1 > 0$) | `[propext, Quot.sound]` |
| 9 | `commuting_bidirectional_consistency_certificate` | Positive conditional certificate uniting support domain/`UNKNOWN` abstention, non-compensatory calibration, adjoint pullback outside $\ker(Dq)$ + margin, and commuting diagram | `[propext, Classical.choice, Quot.sound]` |
| 10 | `dark_fiber_kills_adjoint_witness` | Necessity lemma: $M\delta \in \ker(Dq) \implies \langle M^\top w_q, \delta \rangle = 0$ | `[propext, Quot.sound]` |
| 11 | `geom_invariance_alone_does_not_certify` | Necessity lemma (MAM-01): geometric invariance cannot override reliability or calibration failure | `[]` (none) |
| 12 | `abstention_outside_support` | Necessity lemma (NietzscheKey): states outside calibrated support map to `none` (`UNKNOWN`) | `[]` (none) |

---

## 7. Scope Boundary & Zero Overlap with Capability-Increasing Objectives

`POSITRON-01` is strictly a **read-only mechanistic interpretability and observer-qualification study**:

- **Zero model weight modification or capability training:** Target models are strictly frozen. No fine-tuning, reinforcement learning, latent-reasoning optimization, or hidden-channel training is authorized or performed.
- **Zero steering or task-performance amplification:** Backward adjoint witnesses $\lambda$ and partial charts $\pi$ are used solely as read-only diagnostic observers audited against externally verified counterfactuals, calibration scores, and matched shams — never as optimization objectives to boost downstream capabilities or evade evaluators.
- **Fail-closed scientific governance:** Unsupported states emit `UNKNOWN`, failed non-compensatory reliability/calibration or `EvalMath` independent-root preflights emit `HOLD`, and all historical sealed confirmation reserves remain strictly unopened and untouched.
