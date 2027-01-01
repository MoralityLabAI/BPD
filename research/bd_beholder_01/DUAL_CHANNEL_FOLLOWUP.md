# BD-BEHOLDER-02 — Separate invariant auditing from causal splicing

**Status:** design report following BD-BEHOLDER-01; no new model fit, intervention, benchmark score, or confirmation release. **Decision:** retain the negative result for the single-wire Beholder. Test whether capacity-matched separation of the two objectives improves the frontier before scaling a recurrent observer.

## 1. Evidence that motivates the redesign

The immutable [BD-BEHOLDER-01 report](https://github.com/MoralityLabAI/BPD/blob/88893e3852e0095d4670b2b84cadb00803e31880/research/bd_beholder_01/REPORT.md), [verdict](https://github.com/MoralityLabAI/BPD/blob/88893e3852e0095d4670b2b84cadb00803e31880/research/bd_beholder_01/VERDICT.md), and [receipt](https://github.com/MoralityLabAI/BPD/blob/88893e3852e0095d4670b2b84cadb00803e31880/research/bd_beholder_01/receipts/reproducible_receipt.json) are from [PR #486](https://github.com/MoralityLabAI/BPD/pull/486), commit `88893e3852e0095d4670b2b84cadb00803e31880`. The experiment is a synthetic matrix-sequence system, 462 roots / 2,772 pairs; the double-OOD cohort has 60 independent roots (pairs are dependent observations). The upstream [Astra KP source](https://github.com/MoralityLabAI/RSITopology/tree/b2bc6bfff489c2cb32d8029b6f3cef705a17e407/research/kdv-holonomy-01) motivates the algebraic test family, not a claim about actual transformer circuitry.

### Double-OOD result at the existing 16-dimensional wire

| Observer | Same-computation AUROC | Hard-quadrant AUROC | Full 16-coordinate splice fidelity | Sparse 4-coordinate splice fidelity |
|---|---:|---:|---:|---:|
| Exact bilinear oracle (21d, no learned compression) | 0.9949 | 0.9869 | — | — |
| PCA, matched | 0.8357 | 0.6243 | 0.7855 | 0.6792 |
| Static SAE | 0.7945 | 0.5965 | 0.8268 | 0.3632 |
| SAE with bilinear stem | 0.8411 | 0.6459 | 0.6247 | 0.2945 |
| Looped Beholder BAE | 0.7142 | 0.4866 | 0.5211 | 0.4726 |
| Looped Beholder with bilinear stem | 0.7561 | 0.5577 | 0.2848 | 0.1741 |
| Random observer | 0.7502 | 0.5521 | see original receipt | see original receipt |

Source: original report §§4–7 and matching receipts; these are not new measurements. All 13 compressed observers underperform the oracle on the hard quadrant. No compressed arm has unseen-rank R² above 0.103. PCA beats the looped BAE by 13.89 percentage points of paired root accuracy, CI [+8.61,+19.17], Holm p=1.24e-4. The looped BAE beats its step-shuffled control for the full splice but loses for the sparse splice in double OOD (−0.1077 fidelity, Holm p=0.0394). It does outperform static SAE on the sparse splice; that alone does not establish a learned recurrent advantage, because PCA and the shuffled control are stronger. Random projections themselves clear orthogonal-sham baselines, so those shams alone are insufficient.

Adding the bilinear input stem at the same total width improves hard-quadrant AUROC for SAE (+4.94 pp), linear (+6.06 pp) and Beholder (+7.11 pp), but only +0.14 pp for PCA. Full-splice fidelity drops for all four (−0.143 to −0.236), with sparse losses up to −0.299. This is an observed fixed-budget tradeoff, **not** a theorem that every single-wire design fails.

## 2. Why the two objectives need different information

Let a time-varying invertible chart change carry state from x_t to x'_t = S_t x_t. A transition A_t in the first chart becomes A'_t = S_(t+1) A_t S_t^(-1). With matching input/output maps B'_t = S_t B_t and C'_t = C_t S_t^(-1), the finite-horizon input-output product C_v A_(v-1) ... A_u B_u is identical in the two charts. The audit channel seeks this kind of chart-independent information. A physical splice, conversely, must transform in the recipient chart: the same perturbation delta x becomes S_t delta x. The original fixture's intrinsic bilinear pairings are valid for its defined coordinate/covector contractions; arbitrary Euclidean Gram entries are generally not invariant under GL(d).

A short obstruction illustrates the distinction. Suppose an audit code q is exactly invariant under a chart group and a decoder D(q) has no chart metadata. If x and Sx lie on the same orbit, D(q(x)) = D(q(Sx)); by triangle inequality at least one reconstruction error is at least ||x-Sx||/2. In the sign-flip example S=-I, the bound is ||x||. This only excludes recovering both chart states from an invariant-only code without side information. It does not forbid a sufficiently large mixed code or a decoder with an explicitly charged chart key.

Proposed interface:
- **Audit q_inv:** invariant features/Markov summaries, with a frozen classifier and independent rank estimator. Read-only; do not use evaluation labels or the later donor outcome to generate features.
- **State q_eq:** a reconstructive state code plus a chart-aware decoder. A matched PCA or SAE basis is a strong baseline, not automatically GL-equivariant. Measure actual transport error across corresponding charts.
- **Splice:** decode a proposed donor delta in the host chart, match realized ambient L2 dose, and roll the unchanged dynamics forward. q_inv may report confidence but cannot smuggle extra coordinates, future outputs, or oracle maps into the splice. If any chart metadata is available, supply it to all arms and charge it to the wire.

## 3. Prospective BD-BEHOLDER-02 design (CPU first)

### Capacity ladder

Replay the original immutable data/receipts diagnostically; they are now selection-exposed, so use newly generated, hash-locked, root-disjoint development and confirmation groups for any new generalization claim. Preserve the original hard-quadrant, isospectral/different-computation, rank and generator-family controls. With no assumptions about how the real model represents an orbit, start with the frozen matrix fixture rather than native Qwen.

| Total wire width K | Shared baseline | Example two-channel allocations (audit + state) |
|---:|---|---|
| 16 | Original single-wire controls | 4+12, 8+8, 12+4 |
| 21 | Capacity-matched shared observer | 5+16, 10+11, 16+5 |
| 32 | Capacity-matched shared observer | 8+24, 16+16, 21+11 |
| 37 (diagnostic only unless preregistered for confirmation) | Capacity-matched shared observer | 21+16, exact bilinear audit + state-only PCA/SAE |

These are prospective candidates, not claims about optimal widths. Explicitly charge scalar precision, per-sequence bytes, temporally stored latents, chart side information, model parameters, training exposure and executed FLOPs. A 21d exact audit plus 16d state wire is **37 dimensions**, not a fair 16d comparison. Treat the uncompressed 21d audit as a structural ceiling, not a trained baseline. First compare PCA/SAE + deterministic audit, two separate linear projections, shared PCA/SAE, shared linear, random-basis and step-shuffled controls. Introduce a learned recurrent dual-channel observer only after those baselines are measured, using matched total capacity and equal exposure to the same training roots.

Use the original `302,400` step-token / `29,030,400` fp16-input-byte exposure for gradient-trained arms if replay is feasible; record parameter counts and actual computation separately. Include exposure sensitivity for a sufficiently fed vanilla control, not simply a more expensive recurrent arm. Choose splits, widths and fitting settings on development only; freeze one primary contrast for subsequent confirmation.

### Gates

1. **Audit:** independently evaluate same-computation identification, hard-quadrant AUROC, isospectral true-negative rate, Markov prediction and unseen rank R². Retain original verdict's prospective targets (hard AUROC >= 0.95, isospectral rejection >= 0.90, rank R² >= 0.80) as stretch gates; score the exact structured oracle and report unattained targets rather than changing them retrospectively.
2. **Delivery:** for paired known chart changes, measure ||D_eq(E_eq(Sx))-S D_eq(E_eq(x))|| with the decoder operating in its designated chart, retained/null-subspace energy and reconstruction. Gate on actual physical displacement and matched dose; use a chart-blind baseline as a negative control. Near-zero true effects require a locked denominator policy, not removal after scoring.
3. **Causal:** on a fresh cohort, measure sparse k=4 live rollout fidelity at the same physical intervention dose and step as BD-BEHOLDER-01; compare the two-channel design to the strongest capacity-matched state-only PCA and shuffled/random controls as well as both dose-matched sham families. Keep full-splice fidelity and oracle delivery as secondary diagnostics. In higher K arms, fixed k=4 and whole-wire swaps must be reported separately.
4. **Pareto:** success means one channel gains useful held-out audit performance while the other retains intervention fidelity, at matched total wire budget. It is not enough to beat the weakest sham or to increase total capacity. The primary proposed scientific effect is a +0.10 paired root-mean fidelity gain over the best matched shared control on sparse intervention, while retaining audit performance within a predeclared 0.02 AUROC margin of the best equal-budget audit baseline; confirm or revise the minimum on untouched development calibration **before** freezing the cohort. Also retain the stronger source verdict gates and report if they are not met. A clean tradeoff/better allocation is publishable even without a recurrent advantage.

### Independent-unit and EvalMath gate

Use independent generator roots as the unit; keep pairs, chart variants, time steps, fitted seeds and sham draws nested. At least 59 *fresh independent development roots* per calibrated sham regime are needed for the sample-maximum 95/95 nonparametric tolerance rule; calculate the actual confirmation count from independent development effects and sham spread. Prior original report records 104/104 calibrated preflights but only two of 104 arms met the existing confirmation power gate outright. That is not a permission to reuse them as confirmation.

Before any new fit or held-out readout, source-pin [EvalMath's mechanistic-resolution skill](https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power) and its script; run `python skills/evalmath-mechinterp-power/scripts/preflight.py --pilot pilot.json --strict --report` on development-only independent paired outcomes with matched sham variation when they exist. Store actual numbers, sha and exit status. If the calibration is inadequate, redesign or stop. Account for all screened widths/allocations, fit seeds and comparisons; preregister the complete multiplicity family, planned confirmation roots and decision rule. Require a new sealed cohort with separate authorization before scoring. No past protected cohort is to be opened. Keep failed delivery and fit roots in intention-to-treat results. Report equivalence only with a preregistered equivalence margin and a CI contained within it.

## 4. Carryover and stop rule

If dual-channel linear controls dominate, the product is an inexpensive, inspectable two-wire observer; do not replace it with a looper just for novelty. If the dominant arm only wins at higher K, call that a capacity result. Only a reproduced causal and out-of-distribution gain above the matched controls warrants recurrent Beholder training on competent Qwen Q2/Aleph tasks. For native models, require independent correct decisions and counterfactual flips before claiming semantic localization, and preserve physical-block/visit IDs and equal-dose same-coordinate shams. Never infer a native mechanism from the synthetic oracle alone.

**Evidence labels:** exact finite algebraic observation (chart/product relation and triangle-inequality obstruction); historical measured synthetic effects (PR #486); new design hypothesis (dual channel and capacity ladder). No new empirical data, code execution, preflight output, proof-assistant run, compute expenditure, or native-model transfer is recorded by this document. The original report, verdict, inventory and receipts remain immutable. To reproduce the existing work, follow the source-pinned report and its runner/checker; this supplement is not itself a new experimental receipt.
