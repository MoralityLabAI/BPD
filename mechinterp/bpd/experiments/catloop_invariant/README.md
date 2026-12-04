# BPD-CATLOOP-01: exact invariant and quotient calibration

Upstream: [CATLOOP-12](https://github.com/MoralityLabAI/LoopedTransformers/blob/c21e8658778375643a57753855f365c32007d290/research/catloop/INVARIANT.md), source-pinned receipt `research/catloop/invariant_summary.json`. This is a constructed exact-algebra calibration, no BPD model fit, no model API, no native causal estimate, no access to historical sealed roots.

## Executed audit

An independent BigInt implementation replays the eight restored models' ten interval inclusions each. Rounded affine plus cubic restoration is monotone or antitone; exact endpoint checks establish invariant intervals [0,1/4] and [3/4,1] on the specified integer grid. The smallest verified inward slack across models is 11684/1,000,000. This is an all-depth proof for the declared discrete execution, not a floating-point transformer guarantee.

For sixteen constructed affine hidden-state systems x'=A_o x+b_o, verify the primitive readout q, rank-two reset matrix and q A_o=k_o q, q b_o=c_o for every operator. All sixteen commute. Independently construct a nonzero integer displacement v in ker(q), then verify that the intact successor gap q A_0 v is zero. Introduce a single matrix entry change that sends v into the readout; the same pair and identical displacement then have nonzero successor gap. All sixteen deliberately corrupted cases produce exact matched-fiber counterexamples. By the observable quotient note's Proposition 2, any deterministic predictor from the shared current readout has error at least half the successor gap on one of the two states. These pairs are algebraically constructed; native reachable donor validity and scientific matched sham distributions are separate questions.

Reproduce: `node mechinterp/bpd/experiments/catloop_invariant/audit.mjs /path/to/LoopedTransformers/research/catloop/invariant_summary.json`. The source-pinned CI compares the complete exact receipt. The committed result contains no checkpoint weights.

## Native-development proposal (source only)

Use the existing [observable quotient note](../../../../papers/shared_weights_dark_fibers/CAUSAL_QUOTIENT_ARG03.md), [INK-BPD-06](../inkling_component_flow/README.md), and [BPD-COL-01 application](../collatz_observability/BPD_APPLICATION.md) as interfaces. Choose a new independently generated development family with a known multi-step finite transition invariant. Freeze checkpoint, physical layer/loop mapping, candidate readout and symbolic state labels on fit-only roots. Include complete recurrent state, normalized full readout and input-dependent transition. Do not assume a linear projection is a quotient of a nonlinear normalized reader.

1. Fit a candidate behavioral coordinate and local transition from fit roots. Verify held-out transition labels and record residual commutation and interval margin. Report counterexamples; sampled residuals alone do not certify a supremum.
2. Build matched-fiber reachable donor pairs with same current readout (full normalization), same input context and registered physical radius. Compare selected BPD component edits, dose/rank-matched random directions and signed task-sensitivity-matched controls, with reconstruction and full-head parity checks. Track actual displacement, radius, correct-cell recovery/corruption and future task correctness, not just reader logits.
3. Separate a state-level donor effect from component mediation: keep donor state fixed and intervene later on the selected physical write. Use independent model or source-root units; no counting repeated steps as independent. Preserve all arms and failed fits. Before allocating native runs, register meaningful physical effect and matched sham floor, run the EvalMath mechanistic-resolution preflight, and freeze comparisons and untouched readout. No historical ARG-03-N, NC09 or AMM confirmation release.
4. A native all-depth certificate would need a proved reachable tube, a uniform bound on residual commutation and a robust inward margin under each allowed transition and numeric error. A one-step empirical probe or a good BPD decomposition cannot establish these premises. Use counterexamples from development roots to design repair data; keep evaluation families separate from training and confirmatory roots sealed.

Evidence remains exact algebra and a source-only native experiment design. No population or mechanism claim.

## TG-01 interval replay

`tg01_replay.mjs` independently checks the rounded-invariant and depth-boundary
families from the Inkling-2-Mini gym. It hashes the public tasks, checks split
custody, enumerates the rounded integer images, computes exact depth extrema,
and replays each submitted counterexample word. The receipt counts agreements
for successful and failed proposals across the three public splits.

```bash
node mechinterp/bpd/experiments/catloop_invariant/tg01_replay.mjs \
  /path/to/train/trajectories.jsonl /path/to/dev/trajectories.jsonl \
  /path/to/test/trajectories.jsonl
```

The [live replay receipt](tg01-receipt.json) uses the finite public gym and
records zero model calls or fits in BPD. [LoopedTransformers PR #456](https://github.com/MoralityLabAI/LoopedTransformers/pull/456)
