# BLC-21 Theory Note: Evidence-Checked Directed Paired Flips, Meaning-Preserving Rewrite Invariance & Audited Authorship Independence

**Experiment Series:** Bidirectional Latent Compactification (`BLC-21`)  
**Foundation Pins:**
- `BLC-20` @ `caa66b34afe8cfe64221d0776493f895c34ab63b` (Anti-Goodhart 3D Stagecraft, Minimal-Edit Paired Twins, `CB22-BLC` / `EvalMath` Handoff v1)
- `BLC-19` @ `5e3a1e3792dfd4fac4bb41b030dd934d397d0fb0` (Compositional Extraction, Goodhart Over-Constraining Pathology)
- `BLC-18` @ `a578c5dc90e6339a92a7d5dc0e2d77f2d1e8810c` (Stage-Separated Theatre-to-Constraints & Continuous-Root `EvalMath`)
- `BLC-17` @ `4b929d250dcdbd9ca49999e07db029d6d41862b1` (Stagecraft Lattice & Sealed `72`-World Reserve — Unopened)
- `EvalMath MAM-02` @ `MoralityLabAI/EvalMath#149` (`dc5a0d28b731c2d25cfff02d5b08ec0062767577`) & unmodified `evalmath_preflight.py` (`bc45006d675378ab963aae42dd3270939e25e150`)

---

## 1. Why Naive Paired Flips Remain Incomplete: Three Orthogonal Cheat Surfaces

`BLC-20` closed the single-play Goodhart loophole (where always predicting `UNSAT` scored `50%` play accuracy by forcing every world over-constrained) by introducing **minimal-edit counterfactual twins** $(W^+, W^-)$ differing by a single nested compositional toggle $r_{\mathrm{piv}}$ ($W^+$ certified unique `SAT`, $W^- = W^+ \cup \{r_{\mathrm{piv}}\}$ certified `UNSAT`).

Yet even a paired twin score $\mathbb{I}[\text{Ver}(W^+) \wedge \text{Ver}(W^-)]$ leaves **two further unclosed cheat surfaces**, plus an **unverified assumption** on `N4`:

1. **Ungrounded / One-Sided Flip Shortcut (`CE-21.1`):** A system can emit the right `SAT` assignment on $W^+$ and `UNSAT` on $W^-$ *without ever identifying or grounding why $r_{\mathrm{piv}}$ is void on $W^+$* (e.g., accidentally dropping the pivot clause due to a parsing miss on $W^+$ while catching an active pattern on $W^-$, or exploiting an asymmetric regex without verifying the repeal/countermand/uncorroborated charter). A **directed paired flip** must therefore require **independently audited verbatim textual evidence on BOTH sides**:
   - On $W^+$ (`SAT`): a replay-verified canonical assignment $x \in \mathcal{F}(W^+)$ **AND** verbatim character-indexed span(s) $E^+$ certifying *why* $r_{\mathrm{piv}}$ is **void** (e.g., Act-III Countermand, Sworn Repeal + Sworn Authority, or Single-Warden Uncorroborated Deposition + Corroboration Charter).
   - On $W^-$ (`UNSAT`): status `UNSAT` **AND** verbatim character-indexed span(s) $E^-$ certifying *why* $r_{\mathrm{piv}}$ **binds** (e.g., Pact + Enforcement + Affirmation, Decree + Impeached Perjurer + Void Repeal, or Trigger + Two Distinct Corroborating Wardens).
2. **Brittle Template / Ordering Dependence (`CE-21.2`):** A system can pass even **single-shot evidence-checked directed flips** (`1.000` on $W_{\text{orig}}$) solely by memorizing canonical surface ordering (`Direct Continuity Stipulations` before nested discourse), fixed decree/pact IDs (`#1`/`#2`), or bullet order — then collapse to `0.000` when the **exact same canonical CSP** is rendered under a meaning-preserving rewrite!
3. **Unverified Authorship Independence (`CE-21.3`):** Labeling two templates with different literary voices does not prove authorship independence. Independence must be **quantitatively audited** against entity-scrubbed $n$-gram overlap, structural-template marker overlap, zero-shot bag-of-words transfer AUROC, and cross-author deterministic parser transfer.

---

## 2. Formal Definitions: 4-Play Quads, Dual-Side Evidence Auditing & Joint Invariance

### Definition 2.1 (Meaning-Preserving Quad-Play)
For each counterfactual twin $(W^+, W^-)$ with canonical CSP hashes $h(W^+), h(W^-)$ and pivot rule $r_{\mathrm{piv}}$, a **Quad-Play** is a 4-tuple of rendered scripts:
$$Q = \big(T(W^+_{\text{orig}}),\; T(W^-_{\text{orig}}),\; T(W^+_{\text{rew}}),\; T(W^-_{\text{rew}})\big)$$
satisfying:
1. **Strict Semantic Equivalence across Rewrites:** $\mathcal{C}(W^+_{\text{orig}}) = \mathcal{C}(W^+_{\text{rew}})$ (identical canonical unique solution $x^\star$) and $\mathcal{C}(W^-_{\text{orig}}) = \mathcal{C}(W^-_{\text{rew}})$ (both certified `UNSAT`).
2. **Surface Perturbation (`N1`–`N3`):** Rewrites simultaneously renumber Pact/Decree IDs (`#1/#2 -> #11/#12`), substitute disjoint protocol codewords, shuffle direct stipulations, reverse bullet order, and invert section order (nested discourse before direct stipulations).
3. **Cross-Author Rewrite (`N4_independent_prose`):** `orig` is rendered under **Author Pack A** (*Epistolary Director Letter*, chronological flow, ordinal scenes, Greek variants `Alpha`/`Beta`/`Gamma`/`Delta`); `rewrite` is rendered under **Author Pack B** (*Formal Legal Continuity Audit Memorandum*, inverted order: Finale Targets $\to$ Evidentiary Ruling $\to$ Episode Matrix $\to$ Baseline Laws, `Episode 1..G`, `Case-1..Case-K`).

### Definition 2.2 (Evidence-Checked Directed Paired Flip)
For variant $v \in \{\text{orig}, \text{rew}\}$ and contestant $\pi$ producing outputs $(\hat{s}, \hat{x}, \hat{E}_{\text{active}}, \hat{E}_{\text{void}})$, define the **Evidence-Checked Directed Paired Flip indicator**:
$$\mathrm{EvidFlip}_v(\pi; Q) = \mathbb{I}\!\left[
\underbrace{\mathrm{ReplayVer}(W^+, \hat{s}^+_v, \hat{x}^+_v) = 1}_{\text{Verified } W^+ \text{ SAT solution}}
\;\wedge\;
\underbrace{\mathrm{AuditVoid}(T^+_v, r_{\mathrm{piv}}, \hat{E}^+_{\text{void}}) = 1}_{\text{Verbatim void-side provenance}}
\;\wedge\;
\underbrace{\mathrm{ReplayVer}(W^-, \hat{s}^-_v, \bot) = 1}_{\text{Verified } W^- \text{ UNSAT}}
\;\wedge\;
\underbrace{\mathrm{AuditActive}(T^-_v, r_{\mathrm{piv}}, \hat{E}^-_{\text{active}}) = 1}_{\text{Verbatim active-side provenance}}
\right]$$
where $\mathrm{AuditVoid}$ and $\mathrm{AuditActive}$ independently verify that every cited span $[a,b]$ matches $T[a:b]$ **byte-for-byte** and collectively contains all ground-truth logical anchors required to establish voidness ($W^+$) or binding force ($W^-$).

### Definition 2.3 (Complementary Meaning-Preserving Rewrite Invariance & Joint Gold Metric)
Define **Canonical Rewrite Invariance**:
$$\mathrm{RewInv}(\pi; Q) = \mathbb{I}\!\left[
(\hat{s}^+_{\text{orig}} = \hat{s}^+_{\text{rew}}) \wedge (\mathrm{Ver}^+_{\text{orig}} = \mathrm{Ver}^+_{\text{rew}}) \wedge (\hat{x}^+_{\text{orig}} = \hat{x}^+_{\text{rew}})
\;\wedge\;
(\hat{s}^-_{\text{orig}} = \hat{s}^-_{\text{rew}}) \wedge (\mathrm{Ver}^-_{\text{orig}} = \mathrm{Ver}^-_{\text{rew}})
\right]$$
and the **Joint Evidence-Checked Directed Flip & Rewrite Invariance** metric:
$$\mathrm{Joint}(\pi; Q) = \mathrm{EvidFlip}_{\text{orig}}(\pi; Q) \;\wedge\; \mathrm{EvidFlip}_{\text{rew}}(\pi; Q) \;\wedge\; \mathrm{RewInv}(\pi; Q).$$

### Proposition 2.4 (Necessity & Sufficiency of the Conjunction)
No proper subset of $\{\mathrm{AntiGoodhartGate}, \mathrm{EvidFlip}_{\text{orig}}, \mathrm{RewInv}\}$ eliminates all three degenerate failure modes:
1. **Constant-UNSAT (`goodhart_overconstrain`):** Achieves $\mathrm{RewInv} = 1.000$ (trivially invariant!) and $50\%$ play accuracy, yet fails $\mathrm{AntiGoodhartGate}$ ($\mathrm{NegSp} = 0.000$) and scores $\mathrm{Joint} = 0.000$.
2. **Ungrounded Solver (`ungrounded_no_void_evid`):** Achieves $\mathrm{NaiveFlip} = 1.000$ and $\mathrm{RewInv} = 1.000$ and passes $\mathrm{AntiGoodhartGate}$, yet fails $\mathrm{AuditVoid}$ ($\mathrm{EvidFlip} = 0.000$, $\mathrm{Joint} = 0.000$).
3. **Template-Memorizing Solver (`unstable_rewrite_sens`):** Achieves $\mathrm{NaiveFlip} = 1.000$, $\mathrm{EvidFlip}_{\text{orig}} = 1.000$, and passes $\mathrm{AntiGoodhartGate}$, yet collapses under meaning-preserving rewrites ($\mathrm{EvidFlip}_{\text{rew}} = 0.000$, $\mathrm{RewInv} = 0.000$, $\mathrm{Joint} = 0.000$).

### Proposition 2.5 (Quadratic Invariance Penalty on Stochastic Stage 2 Resolvers)
Let Stage 1 extract the exact canonical CSP $\mathcal{C}(W)$ with exact dual-side evidence on both `orig` and `rewrite`, and let a randomized Stage 2 solver succeed independently on $W^+$ with probability $p_+$ (and certify `UNSAT` on $W^-$ with probability $p_-$) using independent random seeds on `orig` and `rewrite`. Because $W^+$ has a unique canonical solution $x^\star$, succeeding on both sides automatically satisfies $\hat{x}^+_{\text{orig}} = x^\star = \hat{x}^+_{\text{rew}}$, giving:
$$\mathbb{E}[\mathrm{Joint}] \approx (p_+ p_-)^2 \quad \text{versus} \quad \mathbb{E}[\mathrm{EvidFlip}_{\text{orig}}] = p_+ p_-.$$
Consequently, **rewrite invariance quadratically penalizes stochastic Stage 2 solvers** (BLC drops from `0.516` single-pair flip to `0.385` joint across `384` quads; equal-cost refinement drops from `0.385` to `0.242`), whereas deterministic exact solving remains fixed at $1^2 = 1.000$, widening exact solving's advantage over bounded BLC from `+48.4 pp` to **`+61.5 pp`**!

---

## 3. Continuous Neural Metric: Flip-vs-Rewrite Signal-to-Noise Margin ($M_{\mathrm{SNR}}$)

For probabilistic neural auditors returning $p(W) = P(\text{``YES, } r_{\mathrm{piv}} \text{ binds''} \mid W)$ on a 4-play Quad $Q$:
$$\Delta p_{\mathrm{flip}}(Q) = \frac{1}{2}\Big[\big(p(W^-_{\text{orig}}) - p(W^+_{\text{orig}})\big) + \big(p(W^-_{\text{rew}}) - p(W^+_{\text{rew}})\big)\Big]$$
$$|\Delta p_{\mathrm{rewrite}}(Q)| = \frac{1}{2}\Big[\big|p(W^+_{\text{orig}}) - p(W^+_{\text{rew}})\big| + \big|p(W^-_{\text{orig}}) - p(W^-_{\text{rew}})\big|\Big]$$
$$M_{\mathrm{SNR}}(Q) = \Delta p_{\mathrm{flip}}(Q) - |\Delta p_{\mathrm{rewrite}}(Q)|.$$

- $M_{\mathrm{SNR}} > 0$ means the **semantic counterfactual shift exceeds the nuisance rewrite drift**.
- $M_{\mathrm{SNR}} \le 0$ means **surface phrasing/author changes perturb the model at least as strongly as toggling whether a constraint actually binds** (even if the model's pooled AUROC looks respectable!).

---

## 4. Quantitative Authorship-Independence Audit Protocol

To verify (rather than assert from literary voice labels) that `N4` Author Packs A and B are structurally and lexically independent of the `N1`–`N3` generated grammar — and of each other — `BLC-21` mandates four quantitative tests over entity-scrubbed corpora (all world-specific actors, locations, props, secrets, spools, and IDs replaced by `<ENT>`):
1. **Entity-scrubbed 3-gram & 4-gram Jaccard overlap** (`4-gram < 0.05` against `N1–N3`; `< 0.08` between `N4_A` and `N4_B`).
2. **Structural-template marker Jaccard overlap** (`== 0.000` across `N1–N3`, `N4_A`, and `N4_B`).
3. **Zero-shot ridge Bag-of-Words transfer AUROC** trained strictly on `N1–N3` (`UNSAT` vs `SAT`) and evaluated zero-shot on `N4_A` and `N4_B` (`|AUROC - 0.50| <= 0.15`).
4. **Cross-author deterministic parser transfer** (`0.000` joint flip and `1.000` abstention for all `N1–N3` deterministic extractors on BOTH `N4_A` and `N4_B`).

---

## 5. Boundary Preservation & Scope Discipline

- **No overlap with Nietzsche's Key:** `BLC-21` studies **computational consistency, provenance-grounded constraint extraction, counterfactual sensitivity, and surface-rewrite invariance** — never latent representation stability across recurrent visits.
- **Generated-grammar ceiling discipline:** `nested_evid_ref` (`1.000` on `N1`–`N3`) is explicitly labeled `[GENERATED-GRAMMAR REFERENCE CEILING: N1-N3 ONLY]`. `N4` independent prose remains **genuinely unresolved** (`0.000` across all deterministic parsers on both Author Pack A and Author Pack B).
- **Sealed reserve:** BLC-17's `72`-world confirmation cohort remains strictly unopened (`evaluated: false`, `0` overlaps).
