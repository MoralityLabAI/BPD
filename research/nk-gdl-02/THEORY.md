# NK-GDL-02 Theory Note: The Perspectival Transition Atlas

**Study ID:** `NK-GDL-02`
**Central Question:** *When independently pretrained looped models are compared on externally grounded narrative counterfactuals, can a local, abstention-capable **Perspectival Transition Atlas** separate relational, metric, and dynamical similarity from external truth — and distinguish shared reliability from shared error?*
**Foundational Pins:**
- [`NK-GDL-01`](https://github.com/MoralityLabAI/BPD/blob/f39f184cbb54cb77f74df74ab194dffe2a032f67/research/nk-gdl-01/THEORY.md) (`f39f184c`) — Semantically fibered transition algebra, Lean 4 gauge-conjugation proofs, and `HOLD_DEV_BLOCKED` empirical diagnosis of cross-domain fiber collapse
- [`BLC-21`](https://github.com/MoralityLabAI/BPD/blob/805f235debc3394838014013308c94231489cecf/mechinterp/bpd/experiments/blc21/VERDICT.md) (`805f235d`) — Stagecraft 4-play quad contract (evidence-checked directed obligation flips, meaning-preserving rewrites, cross-author `N4` independence)
- [`NK-02`](https://github.com/MoralityLabAI/BPD/blob/0ed92d27318a36c3692f49f50354b9045a171ed6/research/nietzsche-key-02/REPORT.md) (`0ed92d27`) — Two-clock contraction negative result & false-consistency separation
- [`GAUGE-05`](https://github.com/MoralityLabAI/BPD/blob/6352667aa22181283794f6631d0a584fad0ed58f/research/bpd_gauge_05/REPORT.md) (`6352667a`) — Non-compensatory separation of Layer 1 exact $\mathrm{GL}(d)$ invariance from Layer 2/3 behavioral reliability
- Geometric Deep Learning Blueprint & Textbook, Ch. 3, 4, 7, 9 ([Bronstein et al., arXiv:2104.13478](https://arxiv.org/abs/2104.13478); [geometricdeeplearning.com/book](https://geometricdeeplearning.com/book/))
- Formal Lean 4.35.0 Kernel Proofs: [lean/NkGdl02/PerspectivalAtlas.lean](lean/NkGdl02/PerspectivalAtlas.lean) ([receipts/lean_verification.json](receipts/lean_verification.json))
- Locked Preregistration: [PREREGISTRATION.json](PREREGISTRATION.json)

---

## 1. From `NK-GDL-01` to the Perspectival Transition Atlas

`NK-GDL-01` (`f39f184c`) established two decisive structural results for looped reasoning models:
1. **Formal necessity of semantically fibered dynamics:** Neither a bare static representation manifold ($\mathrm{CKA}=1.0$, static Procrustes $\le 4.02\times 10^{-16}$, yet conjugation defect $\varepsilon_{\mathrm{conj}}=2.00$) nor an ungrounded transition algebra ($\varepsilon_{\mathrm{conj}}<10^{-15}$, yet `0.0` semantic accuracy) suffices to certify reasoning structure. What transfers across gauge-conjugate models is conditionally restricted to a *semantically fibered transition algebra* $\pi_{r+1}\circ\Phi_r = T\circ\pi_r$ under gauge-covariant decoding.
2. **Empirical locality and global-decoder collapse:** On frozen BF16 `Basil-1B`, linear transition operators achieved strong in-domain zero-refit $R^2$ (`0.920–0.991`) but collapsed off-diagonal across domains (`-8.84` to `+0.31`), suffered a `12.6×` commutation breakdown on `dev_unseen_72`, and produced a live fiber-misalignment mirage on `S2_storyworld_vault` (`5.86×` contraction paired with inverted calibration `Brier = 0.572`, `ECE = 0.596`, `AUROC = 0.415`). Meanwhile, live NPU `BLC-21` diagnostics showed `Dory 1.0-4B` collapsing to `YES`-Goodhart invariance (`NegSp = 0.000`, $M_{\mathrm{SNR}} = -0.030$) and `Nanbeige 4.2-3B` breaking binary flips under meaning-preserving rewrites (`BinInv = 0.250`, $M_{\mathrm{SNR}} = -0.138$).

**Philosophical inspiration (strictly heuristic, never proof):** In *Twilight of the Idols* ("Reason in Philosophy", §§1–2), Nietzsche criticizes the philosophical habit of replacing *Becoming* (process, transition, change) with *"mummied concepts"* (timeless static essences) and treating a single privileged frame as a universal view from nowhere. We cite this strictly as conceptual inspiration — it proves nothing mathematically or empirically. All mathematical claims below stand solely on kernel-verified Lean 4.35.0 proofs, and all empirical claims stand solely on preregistered held-out measurements gated by frozen `EvalMath` (`bc45006d...`).

What this shift concretely demands is replacing the search for a single global coordinate-aligned representation with a **Perspectival Transition Atlas**:
- **Local charts** indexed by `(model m, domain d, recurrent visit r)` rather than a universal global embedding;
- **Explicitly partial, abstention-capable semantic projections** $\pi_{m,d,r} : V_{m,d,r} \to \mathrm{Option}(\mathcal{S}_o)$ where non-support is an observable scientific output rather than a license to overfit a richer decoder;
- **A five-level similarity-to-truth lattice** separating local relational, global relational, calibrated metric, transition dynamics, and externally verified semantic truth; and
- **Explicit common-error vs. common-success discrimination**, preventing two models that fail in the same way from being misclassified as sharing genuine reasoning structure.

---

## 2. Local Context-Indexed Charts and Partial Semantic Projections

### 2.1 Local Charts $\mathcal{C}_{m,d,r}$
Rather than assuming a global bundle isomorphism across all architectures, task families, and visits, we equip each cell $(m, d, r)$ — for model $m$, domain/regime $d$, and recurrent visit $r \in \{0, \dots, R-1\}$ — with a **local chart**:
$$\mathcal{C}_{m,d,r} = \big(V_{m,d,r},\; M_{m,d,r},\; \Phi_{m,d,r},\; \pi_{m,d,r}\big)$$
consisting of:
1. **Calibrated state fiber $(V_{m,d,r}, M_{m,d,r})$:** A finite-dimensional activation subspace fitted strictly on disjoint calibration data (`cal`) with regularized Mahalanobis whitening $M_{m,d,r} = (\Sigma_{m,d,r}^{\text{cal}} + \lambda I)^{-1}$, transforming covariantly under admissible local gauges $A_{m,d,r} \in \mathrm{GL}(k)$ via $M' = (A^{-1})^\top M A^{-1}$.
2. **Local recurrent transition operator $\Phi_{m,d,r} : V_{m,d,r} \to V_{m,d,r+1}$:** Capturing state evolution across recurrent visits (written uniformly as $\Phi : V \to V$ when visit index is carried in the state type).
3. **Partial context-indexed semantic projection:**
   $$\pi_{m,d,r} : V_{m,d,r} \longrightarrow \mathrm{Option}(\mathcal{S}_o), \qquad \mathrm{Supp}(\pi_{m,d,r}) := \{h \in V_{m,d,r} \mid \pi_{m,d,r}(h) \neq \mathtt{none}\}.$$
   Here $\mathcal{S}_o$ is the externally verified semantic state space (e.g., `BLC-21` active vs. voided obligation status verified by exact symbolic oracle $T_o : \mathcal{S}_o \to \mathcal{S}_o$). A state $h$ is assigned `none` (**ABSTAIN**) whenever it falls outside the `cal`-calibrated Mahalanobis support envelope ($d_{M,\mathrm{cal}}(h) > \tau_{\mathrm{OOD}}$, 95th `cal` quantile) or below the `cal`-calibrated OOF posterior margin ($|p_{m,d,r}(h) - 0.5| < \tau_{\mathrm{margin}}$).

### 2.2 Partial Commutation on Supported Overlaps
On a supported overlap region $U \subseteq \mathrm{Supp}(\pi_1)$, local transition semantics is tested by the **partial semantic commutation diagram**:
$$\begin{array}{ccc}
U \subseteq V_1 & \xrightarrow{\;\Phi_1\;} & V_1 \\
\downarrow{\pi_1} & & \downarrow{\pi_1} \\
\mathrm{Option}(\mathcal{S}_o) & \xrightarrow{\;\mathrm{Option.map}\; T_o\;} & \mathrm{Option}(\mathcal{S}_o)
\end{array}
\qquad \text{i.e.,} \qquad
\pi_1(\Phi_1(h)) = \mathrm{Option.map}\; T_o\big(\pi_1(h)\big).$$

Three kernel-verified Lean 4.35.0 theorems ([lean/NkGdl02/PerspectivalAtlas.lean](lean/NkGdl02/PerspectivalAtlas.lean)) nail down the exact logical scope of partial commutation:
1. **Local overlap transfer (`partial_commutation_transfer_on_supported_overlap`):** Given charts $(\Phi_1, \pi_1)$ and $(\Phi_2, \pi_2)$, a supported overlap region $U : V_1 \to \mathrm{Prop}$, and a chart transition map $\psi : V_1 \to V_2$ satisfying on $U$:
   - (a) local dynamical conjugation $\psi(\Phi_1(h)) = \Phi_2(\psi(h))$,
   - (b) semantic chart agreement $\pi_2(\psi(h)) = \pi_1(h)$ and $\pi_2(\psi(\Phi_1(h))) = \pi_1(\Phi_1(h))$, and
   - (c) Chart 1 partial commutation $\pi_1(\Phi_1(h)) = \mathrm{Option.map}\;T_o(\pi_1(h))$,

   it follows **strictly on $U$** that Chart 2 satisfies $\pi_2(\Phi_2(\psi(h))) = \mathrm{Option.map}\;T_o(\pi_2(\psi(h)))$ and preserves support on $\psi(h)$ and $\Phi_2(\psi(h))$ — making **zero claim outside $U$**.
2. **Multi-step support induction (`partial_commutation_iterates_on_support`):** If $U$ is forward-invariant under $\Phi$ and supported, 1-step partial commutation lifts inductively to $k$-step partial commutation $\pi(\Phi^k(h)) = \mathrm{Option.map}\;(T_o^k)(\pi(h))$ for all $k \in \mathbb{N}$ and $h \in U$.
3. **Observable abstention propagation (`abstention_propagates_observably`):** Whenever $\pi(h) = \mathtt{none}$, $\mathrm{Option.map}\;T_o(\pi(h)) = \mathtt{none}$ (for 1 step and all $k$ steps), ensuring non-support propagates visibly rather than collapsing into a spurious default label.

### 2.3 Why Partial Projection Failure Must Remain Observable (No Forced Completion)
A standard failure mode in mechanistic interpretability is treating low linear-probe transfer on a held-out family as an invitation to fit a more flexible nonlinear alignment map until coverage reaches `100%`. Theorem `counterexample_forced_total_completion_creates_false_consistency` proves why forcing total completion on an unsupported region is mathematically unsound:
- A partial chart $\pi : \mathrm{Fin}\,2 \to \mathrm{Option}\,\mathrm{Bool}$ that supports state `0` and abstains (`none`) on unsupported state `1` incurs **0% false-consistency error** on state `1` across every possible external truth value.
- By contrast, **every** total completion $\bar{\pi} : \mathrm{Fin}\,2 \to \mathrm{Bool}$ forced to output a truth label on unsupported state `1` necessarily errs on either `truth = true` or `truth = false`.

In BPD diagnostics, `abstain_rate` and `chart_disagree_rate` are therefore **first-class empirical measurements**, never defects to be hidden behind higher-capacity post-hoc decoders.

---

## 3. The Five-Level Lattice Decomposition: Similarity vs. Dynamics vs. Truth

Comparing two models $m_1, m_2$ across aligned probes with a single scalar (e.g., CKA or k-NN overlap) conflates five mathematically distinct levels of structure. NK-GDL-02 decomposes every `(arch/pair, domain, visit)` cell across a strict five-level lattice:

```text
  Level 1: Local Relational Agreement       (mutual k-NN overlap, k = 5, 10)
      |  =/=>  [Lean Thm 4: counterexample_local_relational_not_global_relational (Fin 4)]
      v
  Level 2: Global Relational Agreement      (RDM Spearman rho, Kendall tau)
      |  =/=>  [Lean Thm 5: counterexample_global_relational_not_metric (Fin 3)]
      v
  Level 3: Calibrated Metric Agreement      (cal-whitened Mahalanobis corr, CKA, Procrustes)
      |  =/=>  [Lean Thm 6: counterexample_relational_and_metric_not_transition_dynamics (Fin 3)]
      v
  Level 4: Transition Dynamics Agreement    (operator conjugation residual, flip vector cosine)
      |  =/=>  [Lean Thm 7: counterexample_common_error_agreement_not_external_truth (Fin 3)]
      v
  Level 5: External Truth & Partial Comm.   (BLC-21 4 axes + supported delta_comm + 2x2 strata)
```

Each strict separation ($\not\Rightarrow$) is established constructively in `PerspectivalAtlas.lean` over genuine finite metrics (`IsFiniteMetric`) with non-vacuous unique 1-nearest neighbors:
1. **Local relational $\not\Rightarrow$ Global relational (Theorem 4, `Fin 4`):** Two exact metrics share 100% identical unique 1-NN relations at every point ($\mathrm{NN}(0)=1, \mathrm{NN}(1)=0, \mathrm{NN}(2)=3, \mathrm{NN}(3)=2$), yet strictly invert both within-cluster scale ($2<3$ vs. $3>2$) and all four cross-cluster pairwise distance rankings ($10<11<12<13$ vs. $13>12>11>10$).
2. **Global relational $\not\Rightarrow$ Metric geometry (Theorem 5, `Fin 3`):** Two exact metrics share 100% identical global strict pairwise rank orderings across all pairs ($d_1(x,y) < d_1(u,v) \iff d_2(x,y) < d_2(u,v)$), yet fail distance-ratio preservation ($d_1(0,2)/d_1(0,1) = 2$ vs. $d_2(0,2)/d_2(0,1) = 5$) and admit no global rescaling factor $c$.
3. **Relational + exact metric $\not\Rightarrow$ Transition dynamics (Theorem 6, `Fin 3`):** Two systems share identical local relations, global relations, and exact pairwise distances ($d_1 = d_2$), yet carry non-conjugate recurrent dynamics ($\Phi_1 = \mathrm{id}$ vs. $\Phi_2 = (x+1)\bmod 3$): no isometry (indeed no map at all) conjugates $\Phi_1$ to $\Phi_2$.
4. **All relational + metric + dynamical agreement $\not\Rightarrow$ External truth (Theorem 7, `Fin 3`):** Two distinct models (`modelId 1 ≠ 2`) share 100% identical local relations, global relations, exact metric distances, transition dynamics ($\Phi_1 = \Phi_2 = \mathrm{id}$), and supported chart predictions ($\pi_1 = \pi_2$), yet **both** fail the external counterfactual flip oracle $T_o(b) = \neg b$ on 100% of supported states.

---

## 4. Common-Error vs. Common-Success Discrimination and 4-Valued Atlas Cells

### 4.1 The Common-Error Mirage and 2×2 Stratification
If `Dory 1.0-4B` (nGPT `I-R-O`, `n_loops = 4`) and `Huginn-0125` (Raven `P-R^4-C`, `n_loops = 4`) exhibit correlated internal representations on `BLC-21` narrative counterfactuals, two opposite scientific mechanisms could produce that correlation:
- **Shared semantic reasoning (`Both-Correct`):** Both architectures represent binding vs. voided evidence along conjugate transition trajectories that commute with $T_o$ and survive meaning-preserving rewrites.
- **Common-error mirage (`Both-Wrong`):** Both architectures share lexical shortcuts, surface-template sensitivity, or `YES`-attractor collapse, yielding high cross-model similarity precisely when both fail external truth.

To separate these mechanisms empirically, NK-GDL-02 mandates two locked controls in [PREREGISTRATION.json](PREREGISTRATION.json):
1. **2×2 External Outcome Stratification:** Every cross-model cell partitions aligned independent roots into `Both-Correct`, `Both-Wrong`, `M1-Only`, and `M2-Only`, computing all four internal lattice similarity levels inside each stratum. Preregistered hypothesis **`H4`** directly tests whether `Both-Correct` similarity exceeds `Both-Wrong` similarity with bootstrap 95% CI separation and official frozen `EvalMath` verification (`bc45006d...`).
2. **External 4-Axis Grounding (`BLC-21`) + `SUB-06` Controls:** External truth is never collapsed into a single accuracy scalar; it is evaluated separately across counterfactual direction (`EvidFlip_orig`, `EvidFlip_rew`, `NegSp`, `AUROC`), rewrite invariance (`RewInv`, $|\Delta p_{\mathrm{rew}}|$, $M_{\mathrm{SNR}}$), factual preservation (`RESOLVE` / `PRESERVE_VALID` / `REINFORCE_WRONG` / `REGRESS`, `FCR`), and calibrated uncertainty (`1 - Brier`, 10-bin `ECE`, Wilson/Clopper-Pearson CIs), benchmarked against terminal output confidence (`H1`), static-only states (`H2`), and 16-draw independently refitted shuffled-visit controls (`H3`, `BPD SUB-06`) on the 3D `MAM-02` frontier (`1 - Brier`, `1 - false_consistency`, `-cpu_ms`).

### 4.2 Non-Compensatory 4-Valued Cell Classification
Every `(arch/pair, domain, visit)` cell in the Perspectival Transition Atlas receives a strictly non-compensatory verdict computed by `NkGdl02.classifyAtlasCell`:

| `chartsSupported` | `chartsAgree` | `externalTruthPass` | `allSimilarityPass` (L1–L4) | Cell Verdict | Interpretation |
|---|---|---|---|---|---|
| `false` | *any* | *any* | *any* | **`ABSTAIN_UNSUPPORTED`** | Support envelope / coverage fails; abstain observably (never coerce to total completion). |
| `true` | `false` | *any* | *any* | **`CHART_DISAGREE`** | Charts are supported but disagree on semantic predictions. |
| `true` | `true` | `false` | *any* (even `true`!) | **`COMMON_ERROR_MIRAGE`** | Supported models agree with each other while failing external truth; high internal similarity CANNOT promote this cell. |
| `true` | `true` | `true` | `false` | **`CHART_DISAGREE`** | Models agree on external truth via non-shared internal geometry/dynamics; not a shared chart. |
| `true` | `true` | `true` | `true` | **`RELIABLE_SHARED`** | Supported, externally verified, chart-agreeing cell clearing all 4 relational/metric/dynamical lattice levels. |

Theorems 9 and 10 (`perspectival_atlas_cell_verdict_sound` and `similarity_cannot_override_external_truth_or_abstention`) prove formally in Lean 4.35.0 that passing all four internal similarity and dynamical criteria can **never** promote a cell to `RELIABLE_SHARED` when support is absent (`ABSTAIN_UNSUPPORTED`) or external truth fails (`COMMON_ERROR_MIRAGE` / `CHART_DISAGREE`).

---

## 5. Summary of Kernel-Verified Lean 4.35.0 Theorems

Source: [lean/NkGdl02/PerspectivalAtlas.lean](lean/NkGdl02/PerspectivalAtlas.lean) (`SHA-256: 74efdb6de78e1c9c7f1af47893c9fb27c6418558d28198a1644d7133496c7b20`)
Compiler: `Lean 4.35.0` (`-DwarningAsError=true`), pure Lean core (no Mathlib), `exit_code = 0`, `warnings_count = 0`, `sorry_free_verified = true`, `standard_axioms_only = true` ([receipts/lean_verification.json](receipts/lean_verification.json)).

| # | Kernel-Verified Theorem (`NkGdl02.*`) | Axioms (`#print axioms`) | Formal Claim in the Perspectival Transition Atlas |
|---:|---|---|---|
| 1 | `partial_commutation_transfer_on_supported_overlap` | `[]` *(pure kernel)* | Local conjugation + semantic agreement on supported overlap $U$ transfers $\pi_2(\Phi_2(\psi h)) = \mathrm{Option.map}\;T_o(\pi_2(\psi h))$ and support on $\psi(U)$, making zero claim outside $U$. |
| 2 | `partial_commutation_iterates_on_support` | `[]` *(pure kernel)* | 1-step partial commutation on a forward-invariant supported region $U$ propagates inductively to all $k$-step iterates $\pi(\Phi^k h) = \mathrm{Option.map}\;(T_o^k)(\pi h)$. |
| 3 | `abstention_propagates_observably` | `[]` *(pure kernel)* | Unsupported state ($\pi h = \mathtt{none}$) maps to $\mathtt{none}$ under $\mathrm{Option.map}\;T_o$ (1-step and $k$-step), keeping abstention observable rather than masked. |
| 4 | `counterexample_local_relational_not_global_relational` | `[propext, Quot.sound]` | `Fin 4` finite-metric witness: identical non-vacuous unique 1-NN at every point, yet strictly opposite global pairwise distance rankings (within-pair and all 4 cross-pair distances). |
| 5 | `counterexample_global_relational_not_metric` | `[propext, Quot.sound]` | `Fin 3` finite-metric witness: identical global strict pairwise rank ordering across all pairs, yet metric distance ratios fail (`2` vs. `5`) and no global scale factor exists. |
| 6 | `counterexample_relational_and_metric_not_transition_dynamics` | `[propext, Quot.sound]` | `Fin 3` finite-metric witness: identical local relations, global relations, and exact distances ($d_1 = d_2$), yet dynamics fail conjugation under every map (hence every isometry). |
| 7 | `counterexample_common_error_agreement_not_external_truth` | `[propext, Quot.sound]` | `Fin 3` common-error mirage: two distinct models share 100% identical local/global relations, exact distances, transitions ($\Phi_1 = \Phi_2$), and predictions, yet fail external oracle $T_o$ on 100% of supported states. |
| 8 | `counterexample_forced_total_completion_creates_false_consistency` | `[propext, Quot.sound]` | `Fin 2` partial chart abstaining on state `1` has 0% false-consistency error there, while ANY total completion $\bar{\pi} : \mathrm{Fin}\,2 \to \mathrm{Bool}$ necessarily errs on either `true` or `false`. |
| 9 | `perspectival_atlas_cell_verdict_sound` | `[propext]` | Exact biconditional soundness characterizing all four verdicts (`RELIABLE_SHARED`, `COMMON_ERROR_MIRAGE`, `CHART_DISAGREE`, `ABSTAIN_UNSUPPORTED`). |
| 10 | `similarity_cannot_override_external_truth_or_abstention` | `[propext]` | Passing all four internal similarity/dynamical criteria can NEVER promote a cell to `RELIABLE_SHARED` when support is absent (`ABSTAIN_UNSUPPORTED`) or external truth fails (`COMMON_ERROR_MIRAGE` / `CHART_DISAGREE`). |

---

## 6. Why an Atlas of Reliable Local Interpretations Beats a Universal Decoder for BPD

For Behavioral & Process Diagnostics (BPD), aiming for a **Perspectival Transition Atlas** of reliable local interpretations is strictly more scientifically defensible than seeking a purported universal decoder of cognition:
1. **Honest epistemic boundaries over hidden extrapolation:** A universal decoder must produce an interpretation everywhere, guaranteeing false-consistency errors wherever representations leave the calibrated support domain (Theorem 8). An atlas makes abstention (`ABSTAIN_UNSUPPORTED`) and chart disagreement (`CHART_DISAGREE`) explicit, auditable quantities per `(model, domain, visit)`.
2. **Protection against shared-error illusions:** Unanchored representational alignment mistakes common dataset shortcuts or wrong-attractor collapse for shared reasoning (Theorem 7). Stratifying all four similarity levels across `Both-Correct` vs. `Both-Wrong` outcomes (`H4`) and enforcing the non-compensatory cell gate (Theorems 9–10) isolates `COMMON_ERROR_MIRAGE` before any claim of shared structure is admitted.
3. **Alignment with empirical domain locality:** `NK-GDL-01` already showed on frozen `Basil-1B` that transition operators and semantic fibers are strongly domain-local and visit-dependent. Treating each `(model, domain, visit)` as a local chart with explicitly tested overlap maps $\psi$ matches the actual empirical geometry of looped neural networks instead of imposing an unsupported global coordinate assumption.
4. **Fail-closed statistical governance:** Every empirical contrast (`H1–H4`) is locked in [PREREGISTRATION.json](PREREGISTRATION.json) prior to any model run, evaluated zero-refit on disjoint dev splits (`Suite 1`: `44` fresh `BLC-21` quads on read-only XDNA2 NPU `Dory 1.0-4B` & `Huginn-0125`; `Suite 2`: `240` authorized BF16 `Basil-1B` dev roots), gated by official frozen `EvalMath preflight.py --strict --report` (`bc45006d...`) and the 3D `MAM-02` frontier, while all sealed confirmation reserves (`confirm_seen_72`, `confirm_unseen_72`, `BLC-17` `72`-world reserve, `GAUGE-05` `conf_split_sealed.json`, `NK-03` `confirm_24`) remain strictly `SEALED_UNTOUCHED`.
