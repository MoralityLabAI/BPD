# FG-LDT-01: causal predictive horizon

Source: arXiv:2611.33896v1. Canonical CPU pilot: MoralityLabAI/DataGoblin branch research/fg-ldt-01-20261201.

## Registered next experiment (native pending)

Use existing Behavioral Parameter Decomposition engine on shared loop matrices with pass-indexed component write/reader instrumentation, and train-only component discovery. Freeze target model, prediction adapter and verifier. Do not use ARG-03-N sealed data. Predictive horizon is the number of consecutive proposal tokens accepted by the frozen verifier; compare to draft cross-entropy and underlying task accuracy.

- Measure linear readout predictability by recurrence pass and horizon, held-out conditional on next-token entropy and family.
- Decompose adapter/shared-block writes with BPD; intervene on drafter K/V or selected component outputs only. Separate early pass, late pass, all passes and cross-depth transport. Protect full-depth verification.
- Same item/pass donor swaps, covariance/PCA directions, ordinary gradient and random orthogonal baselines; match rank and actual Frobenius perturbation norm, report any residual mismatch. Re-use budget and parameter count. Include shams with the same training steps and data.
- Train causal example selection on development roots, compare against uniform and ordinary gradient selection with equal compute/labels. Report improvement in accepted prefix and measured wall time on independent roots; measure NLL damage and model-task accuracy.
- Use EvalMath mechanistic power preflight, preregister effect floor, root-bootstrap intervals and multiplicity correction. Distinguish causal NLL effect from committed-prefix effect.

Reference pilot: PCA rank-four removal reduced committed tokens/cycle from 1.677 to 1.555; rank-four random removal reached 1.714. Single seed; rank-only control, not evidence for identified BPD components. A second seed tested rank-two adapter component removal ranked by dev draft NLL; selected removal increased held-out draft NLL more than nearest-norm sham in three training variants, but norms were unequal and accepted-prefix effects inconsistent. Require actual norm-matched controls before any mechanism claim. Native BPD engine integration pending.
