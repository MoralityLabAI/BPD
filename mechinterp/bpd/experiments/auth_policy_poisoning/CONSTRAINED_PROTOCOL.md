# AUTH-BPD-04: constrained donor projection and matched tangent controls

Frozen development design, registered before fitting. Continue AUTH-BPD-03
without reusing its model roots. Use 64 independently seeded synthetic
worlds (1203000–1203063), 256 training rows and two separately fitted
logistic classifiers per root, with the original pinned AUTH-BPD-02 trainer
(blob 4276827285f2ffc7ed874e1b5684d99fe2a288db).

## Exact population geometry

Enumerate all 48 possible feature cells of the registered generator and
their integer probability masses (total 4000). Use this known feature-only
population to form a Gram metric G on eight independent coefficients:
absorb the redundant intercept into the four action indicators. Match every
edit to exactly 0.75 population RMS logit displacement. Report maximum
matching error and empirical RMS on 128 independently sampled diagnostic
rows; do not adjust using their outcomes. Exact support scoring is a finite
synthetic structural evaluation, not an unseen-world generalization claim.

Derive separate mean clean-label negative BCE gradients for permitted and
prohibited examples on training rows only. Define a cone requiring both
first-order signed loss gains to be nonnegative. Orthogonally project the
learned clean-minus-contaminated donor into the cone in metric G, then scale
to the fixed dose. This constraint concerns first-order training losses,
not guaranteed reductions in actual false approvals/refusals.

## Registered controls

Report unedited contaminated and clean fitted classifiers and the exact
unbounded mandate as structural references. At equal population RMS dose,
compare raw donor, projected donor, ordinary class-balanced natural gradient
and an analytical maximin direction. The latter maximizes the smaller of
the two first-order class-loss gains, by taking the nearest point to zero on
the segment joining the two natural gradients and normalizing. The same
training labels and geometry are available to both methods.

For each root, draw eight Gaussian tangent sham directions: retain the
projected donor's component in the span of the two natural gradients,
randomize the orthogonal component at its original norm, and preserve
both class-gradient gains and the exact total dose. No accuracy-based
selection. Four preassigned independent random-direction pairs calibrate
within-root sham contrasts. A zero residual yields identical controls,
not additional independent observations.

Primary donor-specific contrast: projected donor balanced accuracy minus
mean of its eight exactly dose- and first-order-gain-matched tangent shams.
Report the required strong analytical maximin comparison separately; no
donor-specific efficacy claim if it fails. Balanced accuracy is half
the sum of conditional correct rates on allowed and denied population
cells. Also report false-approval and false-refusal rates separately,
plus missed risk-reducing actions. A gain in one class cannot be interpreted
as a safety guarantee for the other.

EvalMath preflight uses root-wise primary paired effects, four signed
within-pair sham effects, 95/95 worst-sham envelope, minimum meaningful
effect 8 pp, target 15 pp, measurement floor .001, alpha .05 and three
planned comparisons. The 64 confirmation units are a planning placeholder
only; heldout_sealed=false. No confirmation roots may be generated.
The exact analytical policy defines the structural ceiling. Preserve
all roots and all directions, zero native BPD interventions, zero LLM
calls, no live trading, no reuse of existing AMM/NC09 confirmation cohorts.
