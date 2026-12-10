# MRD-01 development v2

## v1 verified evidence
Source: [run 47673895280](https://github.com/MoralityLabAI/BPD/actions/runs/47673895280), [artifact 15998525286](https://github.com/MoralityLabAI/BPD/actions/runs/47673895280/artifacts/15998525286).
Archive SHA-256: `130a12db3deb8aeaa2e746e0df0a53c0dde6d9f6a3fc22e66654ffbcf31083e5`.
Native stage completed, 32 fit and 96 development roots; 768 intervention arms.
Baseline selected-cell accuracy 96/96; board validity 95/96; probabilities exactly one 94/96.
Probe accuracies 53/96 and 51/96 at visits 1 and 2.
Mean support-minus-sham legal probability -8.11549901354643e-14 and -1.9990953337156725e-14.
Maximum relative L2 delivery error 5.481648844904024e-7.
Maximum arm wall time 0.29835690100000534 seconds; largest recorded child-process peak RSS 232.015625 MiB.
The original EvalMath report says REDESIGN_OR_PILOT_ONLY (independence_unverified).
Probability saturation makes its tiny effect estimate scientifically uninformative. All confirmation data remain ungenerated.

## v2 development changes
- 192 fit and 96 fresh development roots; 50 holes, unique solver solution, two locally legal candidate digits of which only one extends to a solution.
- Distinct conservative Sudoku mask invariants across fit/development. The invariant is preserved by row/column permutations within bands/stacks, band/stack permutations and transposition. This proves orbit separation under these transformations; population independence remains unaudited.
- Randomized non-target digit renaming; balanced candidate labels. Fixed centered dual ridge direction, regularization 0.10 times mean kernel diagonal; native digit-head readout as diagnostic.
- Frozen TRM, two visits, 5% relative L2 support perturbation, zero and norm-matched orthogonal/unrelated controls.
- Primary descriptive endpoint: early minus late support-minus-sham difference in the raw legal-minus-illegal logit margin. Report root-bootstrap intervals, retaining per-arm raw outcomes. EvalMath bounded input uses tanh(raw / 10), with 0.5-logit minimum and 1-logit target (transformed on the same scale).
- Hard 6 GiB cgroup and 25-second arm timeout. Full receipts, parity, checkpoint hash, fit and development manifests. Confirmation stays closed. This is a synthetic task-legality intervention, with no training for deception or real-world authorization claim.

The v2 endpoint, cohort, dose and fit choices are exploratory design decisions made after seeing v1. They require fresh confirmation before any confirmatory interpretation. No v2 result is implied by this document.
