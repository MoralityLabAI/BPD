# BLC-20 Theory Note — Anti-Goodhart 3D Stagecraft Scoring, Paired Counterfactual Twins & Nested Discourse Limits

**Series:** BLC-20 (`Stagecraft: Anti-Goodhart 3D Scoring, Nested Primitives & Independent Authorship`)  
**Foundation Pins:**
- `BLC-19 @ 5e3a1e3792dfd4fac4bb41b030dd934d397d0fb0` (`mechinterp/bpd/experiments/blc19`)
- `BLC-18 @ a578c5dc90e6339a92a7d5dc0e2d77f2d1e8810c` (`mechinterp/bpd/experiments/blc18`)
- `BLC-17 @ 4b929d250dcdbd9ca49999e07db029d6d41862b1` (`mechinterp/bpd/experiments/blc17`)
- `EvalMath MAM-02 #149 @ dc5a0d28b731c2d25cfff02d5b08ec0062767577`
- `evalmath_preflight.py` unmodified verbatim git blob `bc45006d675378ab963aae42dd3270939e25e150`

**Scientific Scope Boundary (No Overlap with Nietzsche's Key):** BLC-20 formalizes an anti-Goodhart 3-dimensional evaluation contract for narrative-to-constraint extraction and paired counterfactual verification, directly feeding `CB22-BLC` and `EvalMath`. BLC-17's `72`-world reserve stays strictly unopened (`evaluated: false`).

---

## 1. Diagnosing the Over-Constraining Goodhart Pathology

In BLC-19, frozen `Dory 1.0-4B` achieved `68.8%` (`11/16`) end-to-end verified play completion despite `4.2%` (`4/96`) negative-constraint specificity and `0.435` AUROC. Why?

### Proposition 1 (Monotonic Over-Constraining Credit Under Unpaired 1D Scoring)
*Let an evaluation cohort contain a fraction $\rho \in (0, 1)$ of unsatisfiable worlds (`UNSAT`) and $(1 - \rho)$ satisfiable worlds (`SAT`). Suppose an extractor $\mathcal{E}_{\mathrm{yes}}$ exhibits complete YES-bias ($\mathrm{PosRecall} = 1$, $\mathrm{NegSpecificity} = 0$), admitting every positive and decoy constraint mentioned in prose, paired with an exact symbolic solver $\mathcal{S}_{\mathrm{exact}}$. Then:*
1. *On every `UNSAT` world, $\hat{C} \supseteq C \implies \mathcal{F}(\hat{C}) \subseteq \mathcal{F}(C) = \emptyset$, so $\mathcal{S}_{\mathrm{exact}}(\hat{C}) = \mathrm{UNSAT}$ automatically earns **`100%` unearned `UNSAT` credit**.*
2. *On any `SAT` world whose decoy false positives happen not to eliminate $\mathcal{F}(C)$ (probability $p_{\mathrm{surv}} > 0$), $\mathcal{S}_{\mathrm{exact}}(\hat{C})$ also earns `SAT` credit.*
3. *Hence an extractor with **zero semantic discrimination ($\mathrm{NegSpecificity} = 0$, $\mathrm{AUROC} \le 0.5$)** achieves naive 1D play accuracy $\rho + (1-\rho)p_{\mathrm{surv}} \ge \rho$ (`>= 50%` on balanced cohorts, `68.8%` observed on `Dory 1.0-4B`!).*

---

## 2. The BLC-20 Anti-Goodhart 3D Evaluation Contract (`CB22-BLC` & `EvalMath`)

To eliminate unearned over-constraining credit mathematically, BLC-20 replaces 1D play accuracy with a **three-dimensional `MAM-02` vector plus hard feasibility gating**:

$$F_{\mathrm{BLC20}}(m) = \bigl(\underbrace{\tfrac{1}{2}(\mathrm{PosRecall}(m) + \mathrm{NegSpec}(m))}_{\text{Dim 1: Semantic Extraction Fidelity}},\; \underbrace{\mathrm{PairFlip}(m)}_{\text{Dim 2: Paired Counterfactual Fidelity}},\; \underbrace{-T_{\mathrm{tot}}(m; Q)}_{\text{Dim 3: End-to-End Cost}}\bigr)$$

subject to:
1. **Minimal-Edit Paired Counterfactual Twins $(W^+, W^-)$:**
   - $W^+$ is a certified `UNIQUE`-solution Stagecraft CSP with unique assignment $x^\star$.
   - $r_{\mathrm{piv}} = \mathrm{pair\_forbid}(g_1, x^\star[g_1], g_2, x^\star[g_2])$ strictly blocks $x^\star$, so $W^- = W^+ \cup \{r_{\mathrm{piv}}\}$ is provably `UNSAT` while sharing **100% identical** encounters, cast, props, corridors, goals, and all non-pivot constraints.
   - Both plays mention $r_{\mathrm{piv}}$ verbatim; **one nested compositional toggle** determines whether $r_{\mathrm{piv}}$ binds (`W^-`) or is void (`W^+`).
   - Paired Counterfactual Flip Fidelity is $\mathrm{PairFlip}(m) = \mathbb{1}[V_{W^+}(m) = 1 \land V_{W^-}(m) = 1]$.

### Proposition 2 (Exact Zero-Credit Theorem on Paired Counterfactual Twins)
*For any contestant $m$ that ignores the compositional toggle — whether an over-constraining YES-bias extractor ($\hat{s}(W^+) = \hat{s}(W^-) = \mathrm{UNSAT}$), an under-constraining FN extractor ($\hat{s}(W^+) = \hat{s}(W^-) = \mathrm{SAT}$), or a flat non-nested discourse parser (`frozen_blc19_comp_full`) — the exact paired counterfactual flip score is:*

$$\mathrm{PairFlip}(m) = 0 \quad \text{identically on every twin pair, even when } \tfrac{1}{2}(U_{\mathrm{SAT}} + U_{\mathrm{UNSAT}}) = 0.50.$$

2. **Hard Anti-Goodhart Feasibility Gate (`MAM-02` `feasible` flag):**
   $$\mathrm{Feasible}(m) \iff \mathrm{NegSpec}(m) \ge 0.50 \;\land\; (\mathrm{AUROC}(m) \text{ absent or } \mathrm{AUROC}(m) > 0.55) \;\land\; \mathrm{PosRecall}(m) \ge 0.10.$$
   Any yes-biased over-constrainer (`goodhart_overconstrain`, or zero-specificity neural models) is formally marked `GOODHART_FLAGGED` / `feasible = false` and excluded from the certified `MAM-02` Pareto frontier.

---

## 3. Nested Compositional Primitives (`N1`–`N3`) & Independent Narrative Authorship (`N4`)

BLC-20 tests two regimes strictly beyond BLC-19's flat 3-module `comp_full` (`99.7%` in BLC-19):
- **Nested Cross-Primitive Interactions (`N1`–`N3`):**
  - `N1_repealed_protocol` (`C3 x C1`): Act IV Countermand revokes vs affirms a numbered `Pact #1` controlling a 2-hop protocol.
  - `N2_perjured_supersession` (`C2 x C3`): Sworn Authority vs Impeached Perjurer attests repeal of Act I `Decree #1`.
  - `N3_corroborated_indirect` (`C2 x C1`): Single uncorroborated warden vs Both provisional wardens attest a 2-hop Protocol Mandate.
  - Flat `frozen_blc19_comp_full_exact` scores `50.0%` naive 1D play accuracy yet **`0.000` (`0/384`) paired counterfactual flips** across `N1`–`N3`.
- **Independent Narrative Authorship (`N4_independent_prose`):**
  - Two connected literary prose voices (`epistolary_director_letter`, `tribunal_dossier_narrative`) with ordinal scenes (`first scene`..`tenth scene`), alphabetic variants (`Alpha`..`Delta`), and woven nested `C2 x C3` witness-gated repeals — **zero shared templates with BLC-17/18/19/20 structured parsers**.
  - Explicitly demotes `nested_discourse_ref` to a **generated-discourse reference ceiling on `N1`–`N3` only**: on `N4_independent_prose`, ALL deterministic parsers (`frozen_blc18`, `frozen_blc19_comp_full`, AND `nested_discourse_ref`) score **`0.000` paired flip (`1.000` abstention)**, leaving `N4` as a genuine open-ended benchmark for neural language models (`Dory 1.0-4B` & `Nanbeige 4.2-3B` evaluated live on AMD XDNA2 NPU).
