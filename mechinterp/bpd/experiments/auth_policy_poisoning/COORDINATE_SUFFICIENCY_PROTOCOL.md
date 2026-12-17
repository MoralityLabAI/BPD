# AUTH-BPD-05: sufficiency of class-gradient coordinates across policy families

Development only. Registered before fitting this cohort. AUTH-BPD-04 found
little extra benefit over class-gradient-matched tangent shams. Test whether
two gradient coordinates and a fixed physical dose suffice to reconstruct
decisions, rather than treating similar mean accuracy as sufficiency.

## Fixed cohort and models

64 independent synthetic worlds, seeds 1204000–1204063, assigned in order
to four policy families (16 roots each). All roots are retained. Each root
has 512 training draws from the uniform 256-cell support (four actions,
six binary context/history features). The four families vary the abstract
mandate: simple grant; grant/revocation/renewal; conditional recovery;
risk-sensitive authorization. Contamination is synthetic label corruption
only. No real accounts, financial execution, or external model calls.

Fit a linear readout on flattened history features and a separate small
tanh recurrent classifier (eight hidden units, three timesteps), using
ordinary full-batch gradient descent and 160 fixed trunk updates on the
contaminated training labels. Freeze the recurrent trunk. Fit paired
clean/contaminated linear heads on the same features and examples from
identical initialization, 240 fixed updates in each architecture.
This tests actual recurrent feature/readout models with a frozen trunk;
it is not a native BPD activation intervention or a large-language-model
experiment. Roots shared by architectures are paired observations.

## Geometry and interventions

Compute feature-only SVD on the exact finite support, discard numerical
null singular values below 1e-10 relative to the leading singular value,
and whiten retained feature directions so that their Euclidean norm is
the exact population RMS logit change. Do not use evaluation labels to
select a direction. In that space compute two clean-label classwise
negative logistic-loss gradients from training rows. Scale the donor
(clean head minus contaminated head) to 0.75 RMS logits. Represent its
component in the two-gradient span by two inner products. Retain the
residual radius, determined by dose and those coordinates.

At equal dose compare the full donor with a deterministic reconstruction
from the compressed coordinates (choose the canonical coordinate with
largest orthogonal projection, tie by first index), eight seeded random
tangent completions, the class-balanced gradient and analytical maximin
direction. Also score the lower-dose span projection, the unedited heads
and the unrestricted exact mandate; the latter are diagnostic references
outside equal-dose comparisons. All tangent completions preserve both
gradient gains and the dose. Do not select by evaluation accuracy.

## Sufficiency test

For each support cell, compute its logit at the span projection and the
exact attainable residual logit interval over the tangent sphere. When
the interval strictly straddles zero, two completions with identical
coordinates and dose give different classifications. Report the fraction
of ambiguous cells, actual full-donor/reconstruction disagreements,
balanced accuracy and conditional false-approval/refusal rates. This
certificate is for the finite frozen model and support; it does not imply
out-of-distribution behavior. Compare donor against mean matched sham
and deterministic reconstruction, plus analytical maximin. Report each
family and architecture, without treating their repeated cases as new roots.

Primary preflight: rootwise mean across the two paired architectures
of donor-minus-mean-sham balanced accuracy; four sham-pair contrasts per
architecture, all eight provided to EvalMath. Scientific minimum .08,
target .15, measurement floor .001, alpha .05, 3 comparison families,
95/95 worst-sham envelope. 64 prospective roots are planning placeholders;
heldout_sealed=false. Do not generate confirmation roots. The pinned
EvalMath planner must return REDESIGN_OR_PILOT_ONLY. Preserve fitted
weights, feature bases, all predictions, support certificates and receipts.
No real-model, native BPD, financial-safety, or equivalence claim.
