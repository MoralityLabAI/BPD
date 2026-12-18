# FDN-05: future-signature steering and recurrent memory allocation

## Decision

Stop scaling the registered four-coordinate adaptive edit. Its primary I/X
counterfactual contrast against the matched scalar edit is -6.5755 percentage
points (3 positive, 9 negative roots). L-only editing merits a new targeted
experiment; that secondary finding is exploratory. No confirmation authorized.

## Scope and exact finite contract

The protocol was committed before local readout (afab400f1f915ce401eed33406c35f61254821e8).
Twelve new model/symbol environment draws (1261001..1261012), all distinct
mappings, in one fixed unary algebra. There are 128 length-three recipient
prefixes per root, 20 continuations (all words of lengths 1 and 2), and 16 arms:
30,720 future endpoints per arm, 491,520 total. Model roots, not prefixes,
operations or arms, are the independent units. Fit uses 42 unique length 0..2
prefixes, 336 paired random training edits, four future-word endpoints per
clean/edited state (1,512 endpoints per model for the future fit). IX and XI
are withheld from future-signature fitting, although those words occur in
teacher training. No sealed cohort accessed or generated. All fits local
CPU FP32, 128 AdamW steps, 14,082 parameters, one Torch thread. Wall time 16.366 s
excluding import/startup and replay.

The exact host automaton has two behavioral classes: identity distinguishes
the two bits, and any continuation containing reset erases the original bit.
Among the 20 tested words, six preserve the distinction and 14 erase it.
This finite theorem is separate from the model's learned behavior. The model
measurements concern a bounded continuation family, not equivalence for all
possible words or a uniquely identified mechanistic representation.

## Experimental outcomes

| Arm | I/X target /3072 | Both I/X /1536 | All six reversible /1536 | Reset correct /21504 | Full signature /1536 |
|---|---:|---:|---:|---:|---:|
| Clean | 99 | 6 | 0 | 21287 | 0 |
| Scalar | 1376 | 274 | 50 | 20896 | 38 |
| Future adaptive | 1174 | 165 | 59 | 21181 | 53 |
| Future mean | 1117 | 143 | 73 | 21041 | 69 |
| Shuffled future | 281 | 17 | 3 | 21190 | 3 |
| Head-null donor direction | 994 | 194 | 15 | 21224 | 14 |
| Full opposite donor (unmatched) | 2864 | 1328 | 1028 | 21080 | 1012 |
| Sham 0 | 355 | 15 | 6 | 21181 | 6 |
| Sham 1 | 350 | 13 | 3 | 21182 | 3 |
| Sham 2 | 342 | 14 | 4 | 21164 | 4 |
| Sham 3 | 369 | 23 | 4 | 21174 | 4 |
| Adaptive H-only | 120 | 6 | 2 | 21195 | 2 |
| Adaptive L-only | 862 | 87 | 15 | 21273 | 15 |
| H-only sham | 91 | 5 | 2 | 21259 | 2 |
| L-only sham | 236 | 9 | 3 | 21271 | 3 |
| Privileged local Jacobian | 1236 | 102 | 16 | 20414 | 15 |

Primary paired gains/losses vs scalar: 206/408. Root SD 0.171526; a posthoc
20,000-draw root bootstrap (seed 1261050) gives descriptive 95% interval
[-0.15332,+0.03060]. This does not establish population superiority or
inferiority. Identity counts adaptive/scalar 431/423, flip 743/953. Full
signature results are exploratory, and favor the mean future arm among the
constrained arms (69/1536), with low absolute accuracy. The scalar has more
joint I/X successes. The main future edit beats mean random sham by 26.6927
pp (12/12 positive), but the simpler scalar edit has a larger primary signal.
Adaptive reset recovery/corruption 145/251, net -106 responses (-0.49 pp).
The local Jacobian requires privileged recipient future queries, has 965
reset corruptions, and does not beat the scalar at this large finite dose.
Full donor is an unmatched diagnostic reference, not a literal upper bound.

## Geometry and surrogate mismatch

All constrained joint arms match per-token 90-degree H-null/L rotation
chords (mean per-token H 1.612799, L 7.999987); maximum full-head/radius/chord
certificate error across constrained arms 7.153e-6 < 1e-4. H-only and L-only
are compared with their own matched partial shams. L-only target accuracy
28.0599% vs 7.6823%, +20.3776 pp, all 12 roots positive, reset 21273/21504
vs clean 21287/21504. H-only 3.9062% vs 2.9622%, +0.9440 pp. The H and L
physical dose budgets differ, so this does not show H is irrelevant or L
would dominate at equal absolute displacement. Head-visible H is untouched.
The L-only result motivates testing whether L can transport state with all H
held fixed. The oracle supplies desired opposite-bit sign throughout.

Mean clean train signature MAE .03705, held-prefix clean MAE .15862;
paired response training MAE .26436, realized adaptive edit MAE 1.31887,
scalar edit .71226, first random sham .38731. The fitted response model
extrapolates poorly to its own selected direction at fixed 90-degree dose.
Average singular values of its 128-by-4 response map are 1.7565, .5619,
.3928, .1447. Neither numerical rank nor readable future margins establish
an independent multi-dimensional causal mechanism. Adaptive scalar sign
occupancy is only 53/1536 vs scalar 945/1536; those are observational readouts,
not a delivery criterion for the new behavior objective.

## EvalMath and evidence

Pinned upstream EvalMath preflight blob bc45006d675378ab963aae42dd3270939e25e150
executed with --report --strict, exit 2, NO_POSITIVE_PILOT_SIGNAL, gate BLOCKED.
One planned/actual primary contrast, 10 pp science floor, hypothetical 20 pp
target, 1/256 resolution. Maximum observed joint sham-clean root effect
29.6875 pp; the 95/95 sham tolerance bound is uncalibrated. A 12-root pilot
cannot establish that bound (59 fresh independent calibration roots needed
for sample-maximum rule); hypothetical normal-based power estimate 24 roots
at 10 pp conditional floor does not override the negative signal or unsealed
confirmation cohort. Secondary arms are descriptive, not corrected claims.

## Replay

From full BPD checkout, existing CPU Torch and NumPy dependencies:

    python -m py_compile research/bpd_foundations/fdn05/behavior.py
    python -m unittest research.bpd_foundations.fdn05.test_behavior -v
    python -m research.bpd_foundations.fdn05.behavior --out runs/fdn05
    python -m research.bpd_foundations.fdn05.behavior --out runs/fdn05-replay
    python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot runs/fdn05/pilot.json --report --strict

Compare roots and raw_sha256 fields, ignoring wall_seconds. All three tests
passed, all 12 weight/root and raw NPZ hashes exactly replayed on same host.
One initial offline module-path smoke failed before fitting; symlink repaired,
no scientific outcomes changed. Container DNS prevented full checkout; local
bridge uses pinned native excerpt (BPD blob bd77914c409e997bd343d47b1f6f0ba4d9915913)
and FDN03 causal blob 877ec48ae8cddce0251ac60e90a3b13c3382916f. Full-checkout
and hosted integration remain unverified. Local Python 3.13.5, Torch
2.10.0+cpu, NumPy 2.3.5. The protocol was committed before outcomes; code and
receipts follow. Summary includes all arm totals and per-root contrast,
arm counts and raw/weight digests. Full raw logits, signature/fit arrays,
full receipt and same-host replay receipt are in the offline bundle. No
checkpoint weights, credentials, protected data or GPU work.

## FDN-06 decision

Freeze a fresh development protocol for recipient-H-fixed, radius-preserving
L-state donor transport. Choose opposite training donors using source-safe
information only. Compare geodesic interpolation toward actual donor L with
scalar L-only, learned L direction and isotropic L-only random edits at exact
per-token chords, with same-bit donor and full donor diagnostics. Predefine
one dose rule and one primary contrast, preserve smaller-angle exploratory
arms, and score all finite continuations and reset corruption. A separate
absolute-dose-matched H-null versus L comparison is needed for localization.
Advance beyond unary algebra only after a meaningful causal transport signal
above controls and subsequent independent sham calibration.
