# CM-04: repeated causal-budget revision of tied attention

Development only; stacked on CM-03. CM-03 passed 64/64 source fits and tied
Jacobian parity, but its full-minus-local primary was 0.0002049 against
scientific minimum .01 and sham floor .0082376. Old evaluation drift was
slightly higher for the full metric. Preserve this result. No old confirmation
cohort is available or authorized.

Fresh seeds 86040400..86040463. Separate smoke 86040490..91. Same 4-node finite
graph universe and trained 16-wide residual tied attention architecture as
CM-03; each root has separately sampled graph partitions and separately
trained weights. Source training = 300 AdamW steps. Fit criterion unchanged:
old evaluation one-hop >=.75, two-hop >=.60; report all roots including
failures; at least 56/64 needed for further trained-model design.

Freeze rank-three read/write bases from initial new-calibration gradient of
shared output matrix. Eight revision steps. Recompute new-task gradient at
each current factor and retain momentum .9. Full/local trust directions
recompute transported/visit-local centered-old-logit Jacobians at the current
factor, with independent tied finite-difference parity check every time.
Four paired sham rotations per root, shared across visits and revision time,
preserve each spectrum and relative metric orientation. Regularization .01.
Controls include raw momentum gradient, exact polar momentum (Muon-style,
not a production Muon implementation), and Adam-style diagonal direction.
All arms use the same initial basis and have access to the same protected
calibration objective, including a common inward cone correction when drift
reaches 80% of budget. No weight decay on adapter updates; no claims of
optimizer throughput parity.

Cumulative old-calibration centered-logit MSE budget defined by initial
raw-gradient update of norm .12 against original readout. Step radius .06,
total Frobenius radius .36. At every step, all arms evaluate 17 equally
spaced candidate doses including zero; choose minimum new calibration CE
among candidates within both finite cumulative bounds. The grid is a finite
search, not a guarantee of global optimality or continuous path feasibility.
No evaluation examples choose directions or steps. Every arm gets same
query count; computing metric is extra work. Report all final and per-step
scores, actual dose, nonzero steps, evaluation drift, correct-to-wrong/
wrong-to-correct, old task accuracy, CE/probability/accuracy and source fit.

Primary: full-minus-local heldout correct-label probability, continuous.
Scientific minimum .01; target .02; resolution 1e-6. 95/95 worst-of-four
paired rotated sham differences per independent root; no exchangeability
theorem claimed. Secondary arms descriptive. Causal improvement requires
comparable old evaluation preservation (report actual evaluation drift and
corruption; a gain with worse preservation is not sufficient evidence).
All roots retained. No sealed heldout confirmation cohort, so strict pinned
EvalMath must block release. Hypothetical confirmation budget 128 roots.
No native BPD discovery or Inkling/Bonsai claim. Shared finite graph universe
limits generalization scope. Source and complete root trajectories archived
by CPU CI, including smoke and completed roots if a later root fails.
