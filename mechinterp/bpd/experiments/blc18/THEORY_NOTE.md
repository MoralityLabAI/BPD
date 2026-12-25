# BLC-18 Theory Note — Theatre to Constraints: Stage-Separated Observability, Extraction-Error Propagation, and Continuous-Root Assurance

**Series:** BLC-18 (`Stagecraft: From Theatre to Constraints`)  
**Foundation Pins:**
- `BLC-17 @ 4b929d250dcdbd9ca49999e07db029d6d41862b1` (`mechinterp/bpd/experiments/blc17`)
- `BLC-16 @ 1b1b92b0dd49b9bfb941a6f0fbf4ea2cd75029ed` (`mechinterp/bpd/experiments/blc16`)
- `GPTStoryworld #29 @ 93a6ec9c62dd99178bca2baa3a300102ee9eac93` (canonical replay/verification semantics)
- `EvalMath MAM-02 #149 @ dc5a0d28b731c2d25cfff02d5b08ec0062767577` (3D simultaneous-interval Pareto frontier)
- `evalmath_preflight.py` unmodified verbatim git blob `bc45006d675378ab963aae42dd3270939e25e150`

**Scientific Scope Boundary (No Overlap with Nietzsche's Key):** BLC-18 studies **computational consistency and end-to-end constraint extraction from rendered theatrical prose** across a strictly separated 3-stage pipeline. It does not study internal hidden-state representation stability across recurrent visits (Nietzsche's Key). BLC-17's `72`-world confirmation reserve (`blc17/receipts/lattice_benchmark/sealed_cohort_manifest.json`) remains strictly unopened (`evaluated: false`).

---

## 1. Strictly Separated Three-Stage Formulation

Let $C$ denote a latent finite Stagecraft temporal CSP parameterized by structural dimensions $(G, T, K, W)$ and cross-scene temporal dependency distance band $D \in \{\mathrm{D1\_local}, \mathrm{D2\_medium}, \mathrm{D3\_long}\}$, with canonical feasible solution set $\mathcal{F}(C) \subseteq \{0, \dots, K-1\}^G$. A zero-leakage theatrical renderer produces rendered prose

$$\tau = R(C, \text{style}, \text{amb}), \qquad \text{style} \in \{\text{elizabethan}, \text{noir}, \text{promptbook}, \text{comedy}\}, \quad \text{amb} \in \{\mathrm{A0\_explicit}, \mathrm{A1\_indirect}, \mathrm{A2\_noisy\_rumor}\}.$$

Every non-oracle contestant observes **only** $\tau$, never $C$, never entity tables, and never oracle certificates. We factor end-to-end reasoning into three strictly isolated stages:

1. **Stage 1 — Evidence-Grounded Extraction ($\mathcal{E}$):** Maps $\tau \mapsto (\hat{C}, \mathcal{Q})$, where $\hat{C}$ is an extracted CSP and every extracted cross-scene constraint or terminal goal clause $e \in \hat{C}$ carries verbatim textual grounding $(l_e, [s_0, s_1], q_e, c_e)$ satisfying $\tau[s_0:s_1] = q_e$ and purely observable lexical confidence $c_e \in (0, 1]$. Decomposing $\hat{C}$ and $C$ into canonical atomic constraint sets yields:
   $$\mathrm{TP} = \hat{C} \cap C, \qquad \mathrm{FP} = \hat{C} \setminus C, \qquad \mathrm{FN} = C \setminus \hat{C}.$$
   Oracle extraction $\mathcal{E}^\star(C) = C$ is permitted **strictly as an explicitly labeled upper-bound control** (`is_oracle_upper_bound = true`).
2. **Stage 2 — Isolated Resolution ($\mathcal{S}$):** Maps $\hat{C}$ (or $\tau$ directly for `prose_only`) to $(\hat{s}, \hat{x}, \hat{p}) \in \{\mathrm{SAT}, \mathrm{UNSAT}, \mathrm{ABSTAIN}\} \times (\{0,\dots,K-1\}^G \cup \{\bot\}) \times (0,1)$ with **zero access to $C$ and zero silent repair**.
3. **Stage 3 — Independent Replay Verification & Error Attribution ($V_C$):** Evaluates $(\hat{s}, \hat{x})$ against the canonical world $C$ using the independent `StagecraftReplayEngine` and classifies every failure into mutually exclusive stage buckets (`ERR_S1_HALLUCINATED_FP_FALSE_UNSAT`, `ERR_S1_MISSED_FN_FALSE_CONSISTENCY`, `ERR_S1_MIXED_EXTRACTION`, `ERR_S2_SOLVER_FAILURE_UNDER_PERFECT_EXTRACTION`, `ERR_PROSE_ONLY_WRONG`, `ABSTAINED_PARSE_OR_CONFLICT`).

---

## 2. Asymmetric Propagation of Extraction Errors (Propositions 1–3)

### Proposition 1 (False-Negative Unrecoverability Under Zero Silent Repair)
*Suppose Stage 1 omits at least one load-bearing constraint ($\mathrm{FN} \neq \emptyset$, $\mathrm{FP} = \emptyset$), so $\hat{C} \subsetneq C$ and hence $\mathcal{F}(\hat{C}) \supseteq \mathcal{F}(C)$. Then:*
1. *No isolated Stage 2 solver $\mathcal{S}(\hat{C})$ — whether exact search, repeated forward refinement, hard BLC, or confidence-bounded BLC — can distinguish canonical solutions $\mathcal{F}(C)$ from spurious solutions $\mathcal{F}(\hat{C}) \setminus \mathcal{F}(C)$.*
2. *Whenever $C$ is unsatisfiable ($\mathcal{F}(C) = \emptyset$) yet the extracted CSP is satisfiable ($\mathcal{F}(\hat{C}) \neq \emptyset$), any sound solver on $\hat{C}$ (including an exact symbolic solver!) necessarily outputs a globally invalid assignment $\hat{x} \in \mathcal{F}(\hat{C})$ that exhibits **False Consistency** ($\mathrm{FC} = 1$) under $V_C$.*

**Mechanism & Dark-Fibers Interpretation:** Missing constraints enlarge the Stage 2 quotient fiber from $\mathcal{F}(C)$ to $\mathcal{F}(\hat{C})$. Because the omitted rules lie strictly outside the observable Stage 1 state $\hat{C}$, backward compaction over $\hat{C}$ computes $\mathrm{Comp}(\hat{C}) \supseteq \mathcal{F}(\hat{C}) \supseteq \mathcal{F}(C)$ and can never prune the spurious fiber $\mathcal{F}(\hat{C}) \setminus \mathcal{F}(C)$. Only improving Stage 1 recall eliminates FN-driven false consistency.

### Proposition 2 (False-Positive Brittleness & Confidence-Gating Decoupling)
*Suppose Stage 1 achieves complete recall ($\mathrm{FN} = \emptyset$) but hallucinates non-binding rumor/counterfactual constraints ($\mathrm{FP} \neq \emptyset$), so $\hat{C} \supsetneq C$ and $\mathcal{F}(\hat{C}) \subseteq \mathcal{F}(C)$. Then:*
1. ***Hard-solver brittleness:** Whenever $\mathcal{F}(C) \neq \emptyset$ yet $\mathcal{F}(\hat{C}) = \emptyset$, BOTH an exact symbolic solver $\mathcal{S}_{\mathrm{exact}}(\hat{C})$ and hard multi-hop BLC $\mathcal{S}_{\mathrm{BLC\text{-}hard}}(\hat{C})$ fail with `ERR_S1_HALLUCINATED_FP_FALSE_UNSAT`.*
2. ***Decoupling confidence gating from BLC compaction:** Define the observable confidence-gated core $\hat{C}_\gamma = \{e \in \hat{C} : c_e \ge \gamma\}$. Whenever lexical hedging separates rumors from binding clauses ($\max_{e \in \mathrm{FP}} c_e < \gamma \le \min_{e \in C} c_e$), fallback resolution on $\hat{C}_\gamma$ upon `UNSAT` recovers $\mathcal{F}(C)$ for **any** Stage 2 solver $\mathcal{S}$ — exact search, refinement, or BLC alike. Consequently, FP robustness is causally attributable to **evidence-confidence gating** ($\hat{C} \mapsto \hat{C}_\gamma$), NOT to BLC backward compaction.*
3. ***Mixed FN+FP backfire risk:** When both $\mathrm{FN} \neq \emptyset$ and $\mathrm{FP} \neq \emptyset$ (as with `surface_fast` on `A2_noisy_rumor`), relaxing hedged clauses upon `UNSAT` removes constraints from an already FN-weakened CSP, which can flip true `UNSAT` worlds into false `SAT` assignments and strictly **increase** False Consistency ($\Delta \mathrm{FC} > 0$) while lowering verified completion.*

**Empirical Confirmation (`64` independent roots, `576` unseen worlds):**
- Under pure FP noise (`paraphrase_unfiltered` on `A2_noisy_rumor`), `para_plus_blc_bounded` rescues `+31.8 pp` over `para_plus_exact` (`46/2/16` roots) and `+35.4 pp` over `para_plus_blc_hard` (`50/1/13` roots) — **yet** giving the exact solver the exact same confidence gating (`para_plus_exact_bounded`) jumps `+56.8 pp` (`63/0/1` roots) and beats `para_plus_blc_bounded` by `+25.0 pp` (`40/0/24` roots)!
- Under mixed FN+FP noise (`surface_fast` on `A2_noisy_rumor`), confidence relaxation backfires: `surf_plus_blc_bounded` drops `-4.7 pp` verified and raises False Consistency by `+8.9 pp` vs `surf_plus_exact` (`p = 0.0117`).

### Proposition 3 (End-to-End MAM-02 Cost Dominance Reversal)
*Let total end-to-end latency per query at amortization batch size $Q \ge 1$ be:*

$$T_{\mathrm{tot}}(m; Q) = T_{\mathrm{ext}}(m) + T_{\mathrm{solve}}(m) + \frac{T_{\mathrm{compile}}(m)}{Q},$$

*where narrative extraction $T_{\mathrm{ext}}$ is incurred per rendered play (cannot be amortized across distinct plays) while static compilation overhead $T_{\mathrm{compile}}$ amortizes as $1/Q$. On Stagecraft narratives where $T_{\mathrm{ext}} \approx 9.3\text{ ms}$ dominates Stage 2 search ($T_{\mathrm{exact}} \approx 0.57\text{ ms}$ vs $T_{\mathrm{BLC}} \approx 1.06\text{ ms}$ amortized):*
1. *Once Stage 1 is evidence-grounded (`evidence_grounded`), `evid_plus_exact` achieves $U = 1.000, \mathrm{FC} = 0.000, T_{\mathrm{tot}}(64) = 9.86\text{ ms}$, **certifiably dominating** both `evid_plus_blc_bounded` ($U = 0.769, \mathrm{FC} = 0.002, 11.00\text{ ms}$) and `evid_plus_eq_cost_rr` ($U = 0.646, \mathrm{FC} = 0.052, 10.40\text{ ms}$) across the full 3D `MAM-02` frontier `(U, 1-FC, -Cost)` at both cold ($Q=1$) and amortized ($Q=64, 1024$) regimes.*
2. ***Scoped BLC regime preservation:** Within the non-exact stochastic rollout / bounded-neural class (when an exact solver is disallowed or too costly at larger $K^G$), BLC backward compaction still yields a genuine equal-cost advantage over repeated refinement **once extraction is faithful**: `+12.3 pp` overall (`43/7/14` roots, `p = 2.1e-7`, `dFC = -5.0 pp`), `+16.1 pp` on `K=4` (`17/0/3`), `+19.6 pp` on `W=3` (`19/0/2`), `+21.1 pp` on `C6_G10_T5_K4_W3`, and `+11.1 pp` on `D3_long`.*

---

## 3. Resolving EvalMath's Discrete Sham Threshold Without Weakening the Gate

In BLC-17, single-world binary outcomes $Y_{m,r} \in \{0, 1\}$ produced single-world matched-sham residuals $|S_{A,r} - S_{B,r}| \in \{0, 1\}$. For `EvalMath`'s exact finite-sample 95/95 upper tolerance bound ($q = 0.95, 1-\alpha = 0.95$, requiring $N \ge 59$ independent roots with order-statistic rank $k = N$ at $N = 64$), the upper sham quantile satisfies:

$$\mathbb{P}\!\left(\max_{1 \le r \le N} |S_{A,r} - S_{B,r}| = 1\right) = 1 - (1 - p_{\mathrm{dis}})^N,$$

which exceeds `96%` whenever per-world sham disagreement $p_{\mathrm{dis}} \ge 0.05$. Consequently, BLC-17's single-world preflight pinned `upper_sham_quantile = 1.0`, blocking every conceivable bounded effect $\Delta \le 1.0$.

### Proposition 4 (Continuous Multi-World Independent Root Aggregation)
*Partition the evaluation into $N \ge 59$ completely independent root clusters (`N = 64`), where each root $r$ is a balanced $M$-world theatrical season ($M = 9$: all `3` ambiguity levels $\times$ all `3` solvability regimes) generated from an independent root seed with zero shared CSPs across roots. Define the root-level utility $Y_{m,r} = \frac{1}{M}\sum_{j=1}^M V_{C_{r,j}}(m) \in \{0, \frac{1}{M}, \dots, 1\}$ and signed root sham residual $Z_r = Y_{\mathrm{shamA}, r} - Y_{\mathrm{shamB}, r}$. Because independent positive and negative world-level sham fluctuations cancel within each root, $\mathbb{E}[Z_r] = 0$ and $\mathrm{Var}(Z_r) \le p_{\mathrm{dis}}/M$, strictly contracting the 95/95 upper order statistic below $1.0$ **without altering a single line, alpha, or confidence parameter of `evalmath_preflight.py` (`bc45006d...`)**.*

**Observed Verification (`N = 64` roots $\times$ `M = 9` worlds = `576` unseen worlds, `evalmath_preflight.py` verbatim):**
- `upper_sham_quantile` contracts from BLC-17's degenerate `1.000` to **`0.33333`** (`3/9`, matched-sparsity `shuffled_blc` root sham) and **`0.22222`** (`2/9`, BLC seed-noise root sham) across `6/6` preregistered contrasts (`discrete_sham_ceiling_resolved = true`).
- The headline better-extractor contrast `evid_plus_exact - surf_plus_blc_bounded` (`mean = +0.54688 > 0.33333`, $\sigma = 0.10154$) cleanly passes unmodified `EvalMath` (`decision = READY_FOR_CONFIRMATION`, `statistical_gate = READY_FOR_REVIEW`, `approx_worlds_for_80pct_power = 26 <= 72`, `confirmation_authorized = false` pending human authorization before touching BLC-17's sealed `72`-world reserve).
- Weaker/null solver contrasts (`surf_plus_blc_hard - surf_plus_eq_cost_rr`: `+0.071`, `evid_plus_blc_bounded - evid_plus_eq_cost_rr`: `+0.123`, `para_plus_blc_bounded - para_plus_exact`: `-0.035`) remain honestly `BLOCKED` by the unweakened floor, confirming high specificity.

---

## 4. Assumptions, Limits, and Research Hygiene

1. **Structured Grammatical Rendering vs. Open-Domain Free Prose:** Our deterministic `evidence_grounded` extractor achieves `1.000` F1 on Stagecraft's 4 styles $\times$ 3 ambiguity templates because all lexical cues follow defined theatrical grammars. On unconstrained human prose or neural LLM extractors (probed live on AMD XDNA2 NPU in Step 6), Stage 1 extraction remains noisy and costly — reinforcing the central BLC-18 lesson that **investing in higher-recall, evidence-grounded Stage 1 extraction yields larger gains than Stage 2 heuristics alone**.
2. **Zero Silent Repair & Sealed Cohort Integrity:** Every non-oracle extractor and Stage 2 solver is signature-audited and stress-tested against synthetic FP/FN mutations to prove zero privileged repair. BLC-17's `72`-world reserve stays strictly unevaluated (`evaluated: false`), and zero training-data exports are generated from provisional annotations.
