# CM-03: causal revision in trained tied attention

Development-only, stacked on CM-01 and CM-02. CM-02 established a useful
linearized optimization identity and a descriptive synthetic budget effect;
its discontinuous primary failed strict preflight. Preserve both earlier
receipts. No existing sealed BPD cohort may be opened or reused.

Train a 16-wide single-head, pre-LayerNorm residual attention/FF block with
tied weights at depths one and two, shared classifier, supervised pointer-chase
targets, 300 AdamW steps at batch 64. Four nodes, all 256 directed function
graphs, four starts per graph. Each independently seeded checkpoint has 128
training graphs and four disjoint 32-graph calibration/evaluation partitions:
old calibration, old evaluation, new calibration, new evaluation. All four
starts stay together. One checkpoint/split = one root, not tokens, graphs or
visits. Roots sample a common finite universe, so this tests variation over
seeds and splits, not transfer to a new task family. The new target is the
three-hop label at three visits. Independent-root source fit criterion:
old evaluation accuracy >=75% one-hop and >=60% two-hop. Report every root
including low-fit checkpoints; require at least 56/64 for a subsequent
meaningful trained-model development design. No root exclusions.

Use only the new calibration gradient of the actual shared attention output
matrix to select rank-three read/write bases by SVD. This is source-fitted
factor-space instrumentation; it is not discovery of native BPD components.
An explicit matrix patch U d V^T is applied at each visit. Compute per-visit
Jacobians of centered old logits on old calibration by symmetric finite
differences (eps=1e-5). Independently verify that their sum equals the tied
Jacobian (max absolute error <2e-6). The full metric keeps cross-visit terms,
the local metric drops them. Both trace-normalized and ridge .01. Frozen
trust direction uses the CM-02 constrained gain solver at .20 times the
Euclidean gain cap. Controls: raw gradient, exact polar Muon, and 10
pairs of full/local metrics conjugated by the same independent orthogonal
rotation (preserve each spectrum and their relative orientation).
24 arms. No momentum, one matrix patch only.

Common physical cap = .12 Frobenius (orthonormal factors). A per-root finite
old-logit MSE budget is set by the raw-gradient unit direction at .04 dose
on old calibration. ALL arms use the same oracle to line-search along their
direction (13 grid points, first violation then 24 bisection steps).
An arm that never crosses is capped at .12. These are common upper bounds,
not necessarily identical attained doses or old evaluation damage.
The old calibration oracle is a privileged shared instrument, so this
isolates direction quality rather than end-to-end compute efficiency.
No evaluation set chooses directions or steps.

Primary = paired heldout mean correct-label probability after full
transport trust minus visit-local trust. A continuous bounded score avoids
the discontinuous CM-02 failure gate. Old calibration feasibility required
for every arm. Report old evaluation centered-logit drift, physical dose,
recoveries/corruptions, new CE/accuracy/probability, source fit and all
failures. A gain with increased old evaluation damage is not causal
preservation evidence. Secondary comparisons are descriptive; no claims
of statistical significance. Scientific minimum .01 probability points,
design target .02, measurement resolution 1e-6; 95/95 worst-root sham
tolerance bound uses ten paired rotated full/local contrasts. Rotated
shams calibrate orientation sensitivity; they are not an exact
exchangeability proof for the full-vs-local hypothesis. 128 hypothetical
confirmation roots for planning only. Strict pinned EvalMath must block
release; there is no sealed confirmation cohort. Keep all raw receipts.
This is a synthetic task on a trained attention model, not Inkling or
Bonsai transfer or a validated native BPD mechanism. Smoke roots use
separate seeds and are excluded from development.

CPU only; pinned Torch CPU wheel, NumPy, single thread. No API calls.
