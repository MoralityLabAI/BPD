# FDN-06: causal L-state transport (prospective development)

## Question
Can transport toward an actual opposite-bit training donor's L state change the
recipient's future computation while its complete H state is unchanged? Does
that transport outperform the simpler scalar L edit at identical physical dose?
Can L-only and head-null H-only edits be compared at identical absolute chords?

Prior FDN-05: the adaptive future surrogate lost 6.58 pp to the scalar direction,
but its secondary L-only effect versus its own sham was +20.38 pp, all 12 roots
positive. H-only and L-only had unequal doses, so localization remains open.
Use parent commit 1df45db965357b0d07492b049951dffb761e86cb. Retire the old primary
surrogate as an advancement target.

## Frozen development design
Fresh seeds 1261101..1261112, independently sampled symbol assignments, one fixed
unary algebra. Existing native 14,082-parameter attention TRM, CPU FP32, one
thread, 128 AdamW updates, length-two teacher programs with intermediate
supervision. Train donor library: 42 length 0..2 prefixes. Evaluation: all
128 length-three prefixes and 20 one-/two-step continuation words per root.
All fitting, donor selection and directions use training information and the
oracle recipient bit; no future evaluation logits guide edit selection.
The smoke seed 1261199 uses eight updates and is excluded from evidence.

Nearest opposite training donor by raw flattened L Euclidean distance. For
each recipient L token, rotate toward donor L along the sphere at the lesser
of the donor angle and 90 degrees. Preserve recipient radius. Let the resulting
chord be d_j. All main comparisons use exactly d_j; all H tokens remain
bitwise unchanged after FP32 cast. Use the train-class mean difference for
the scalar direction. Learned comparison: ridge fit to aligned I/X margin
changes from eight random 90-degree L-only training edits per prefix. Other
arms: same-bit nearest donor direction at matched chord, four random tangent
shams, unedited state, and full opposite donor (unmatched diagnostic).
Same-bit and scalar/learned directions may be extrapolated beyond their own
directional optimum to match chord; a parallel/antipodal degeneracy uses the
deterministic tangent convention from FDN-04. It is a direction control, not
a guarantee of a same-bit terminal activation. The 45-degree-capped donor and
its own matched sham are secondary dose diagnostics.

For localization use common absolute chord c_j=min(d_j,sqrt(2)*||P_null H_j||).
At c_j compare scalar L-only and scalar head-null H-only, each to its own
random tangent control. This is a secondary within-root comparison of the two
specified instruments, not a claim that every possible H/L mechanism is tested.
FP64 geometry then FP32 inference; fail closed if head, per-token radii, or
actual chords differ from required values by >1e-4. For L-only require exact
H equality. Full donor alone is exempt and must be labeled unmatched.

## Scoring and decision rule
16 arms, 128 prefixes, 20 continuation words, 12 roots = 491,520 future
endpoints. The one primary contrast is exact I/X counterfactual accuracy of
donor_L minus scalar_L, per model/environment root (256 outcomes/root).
Scientific minimum +10 pp, hypothetical target +20 pp. Report paired gain/loss,
both I/X, all six reversible words, 14 reset words, full signature, reset
recovery/corruption relative to clean, physical dose and certificates for every
arm. Donor target accuracy must also exceed all same-dose L random shams
and the same-bit directional control in pooled descriptive comparison; reset
loss relative to clean must be <=5 pp. The latter are advancement vetoes,
not separate confirmatory tests. If primary is nonpositive stop scaling
donor transport; if positive but below 10 pp, report size and redesign the
specific contrast. Only a primary gain above the scientific floor and passing
vetoes merits proposing fresh calibration.

EvalMath planning: root-level shams include four sham-minus-clean contrasts
and two paired sham-sham contrasts; use the largest absolute value per root.
95/95 tolerance target, alpha .05, one primary comparison, 1/256 resolution,
hypothetical 64 confirmation units. Twelve roots cannot calibrate that tail;
59 fresh independent model/environment draws minimum for sample-maximum
calibration. Distinct fits are independent conditional on the fixed algebra;
128 prefixes, 20 continuations, arms and fit perturbations are repeated
measures, not additional independent worlds. No confirmation roster generated
or sealed. No GPU, external model calls, downloaded checkpoints, or historical
sealed cohorts. No claim of generalization across algebras or autonomous repair.

## Handoff
Run on Dory's CPU PC from full BPD checkout. Use a clean worktree and pinned
EvalMath source. Review AGENTS.md and EvalMath skill. Execute unit tests then
smoke, full run and replay; preserve failure files and do not change the
registered arms or seeds after seeing outcomes. Use separate paths for each
run. Commit report, compact summary, hashes and replay manifest; preserve
raw NPZs on approved local storage. Run EvalMath preflight with --report
--strict and retain output/exit status. No confirmation or scale-up without
a separately reviewed protocol. Report local, hosted and cross-host test
status separately.
