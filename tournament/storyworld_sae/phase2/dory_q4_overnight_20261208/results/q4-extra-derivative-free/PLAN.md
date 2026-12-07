# Derivative-free Q4_K_M lens pilot

The previously planned straight-through estimator failed its predeclared finite-direction gate on two of three actual gym states. This separate adaptive pilot keeps that failure in the record and does not use that estimator.

The pilot uses the CPU-native Q4 model's Q6_K output weights and Q8_K activation quantization. Reconstructed full-vocabulary forward logits passed the fixed tolerance on all 15 native gym-site perturbation receipts. On three already-exposed states, a basic feasibility check found repeatable loss reductions among fixed symmetric parameter probes. That check is not independent validation.

The lens receives only the captured activation and site. Its features are the fixed global 16-token head scores, site identifier, and a constant; it predicts a residual in the span of the same 16 frozen head directions for every case. The residual norm is bounded at 0.2. Training updates use symmetric finite differences of full-vocabulary loss, with no backpropagation through the quantized head. The true-label and within-family label-rotation sham arms share folds, initialization, sampled examples, and perturbations.

The three folds contain 15 previously exposed source-train roots across BPD COG-04, BSAR-09, and MOLT-GOBLIN-01. A per-family majority baseline is fitted using training roots only. The sham is degenerate for BSAR-09 in all folds and for MOLT in one fold; all held-out COG rule labels and one held-out MOLT label are absent from the corresponding training fold. COG scoring checks agreement with one verified useful rule and may count another valid rule as wrong. Fixed-roster scores include irrelevant options for some families. This is small, post-selection development evidence, not a causal result, sealed evaluation, free-generation score, or BF16 transfer test.

Three additional optimizer seeds were fixed before the base pilot completed. They share the same roots and are not independent examples.
