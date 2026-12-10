# FDN-07: joint unary behavioral consistency (prospective development)

## Rationale
FDN-06 at a08246431197bb7564ca6ca04f7cd46151b4ef9f rejected nearest-donor L
superiority (-3.4505 pp on marginal I/X). Learned L added 10.32 pp over scalar
on marginal I/X but only one extra both-I/X success, and its complete signature
count fell from 20 to 12. Equal absolute-dose H/L differences were small.
Do not scale that donor contrast. Test a different hypothesis: an objective
that penalizes the worst continuation rather than optimizing average response
can recover a behavioral state satisfying a whole finite transformation
contract. A scalar readout and six marginal accuracies are insufficient.

## Frozen design
Fresh development model/symbol seeds 1261201..1261212. Native PureSudokuTRM,
width 32, 14,082 parameters, FP32, one CPU thread, 128 AdamW teacher updates,
all length-two programs with intermediate supervision. Stream initial bit
once and then one operation per recurrence. Train interventions only on 42
distinct prefixes of length 0..2, each with the oracle opposite target bit.
Development: all 128 length-three prefixes per root, 20 one-/two-operation
continuations (6 reversible words I, X, II, IX, XI, XX; 14 reset-containing).
This is a bounded behavioral signature, not universal equivalence over all
finite words. Independent roots are model initialization and randomized
symbol assignment conditional on a single fixed unary algebra.

Use a compact direction policy of two target-conditioned joint H/L tensors,
256 total parameters, initialized from the signed, per-token normalized
train class mean differences. Freeze all native weights. Optimize through
the actual frozen recurrence (no fitted response surrogate), using 32
AdamW steps, LR .03, no weight decay, gradient norm clip 2.0. Every
constrained edit rotates H's head-null residual and L by 90 degrees per
token, preserving H visible component and H/L radii. Match physical chords
sqrt(2)*r_null,H and sqrt(2)*r_L. Geometry is float64, inference FP32;
maximum absolute head, radius and chord discrepancy <=1e-4. Use
deterministic tangent fallback for degenerate directions. Every arm
retains all development prefixes and full 11-way argmax labels.

Let m_u be the correct-target logit minus the maximum of the ten other
logits after continuation u, and e_u=softplus(-m_u). Mean6 minimizes
mean_u e_u over the six reversible words. Maximin6 minimizes a smooth
worst-loss objective tau*log(mean_u exp(e_u/tau)), tau=.5, over exactly
the same words. Both include .25 times the mean reset-word loss and
use identical initialization, optimizer, update budget and physical dose.
This is a smooth worst-loss approximation, not an exact global maximin
solver. Neither policy has evaluation future access during fitting.

Registered arms (12): clean, scalar initialization, mean6, maximin6,
meanIX (same training and reset penalty, mean over I/X only), shuffled6
(maximin with training gold rows permuted independently of target
conditioning), four dose-matched random joint shams, nearest opposite
training full H/L donor (unmatched diagnostic), and privileged6.
The last is an explicitly outcome-informed diagnostic: after scoring the
ordinary policies, optimize a separate direction for each development
recipient, from scalar initialization, for 32 steps with the maximin6
loss and identical dose. It uses those recipients' actual future logits
and labels. It is a bounded optimization probe of attainable behavior,
neither a deployable policy nor a certified upper bound. Never use it to
choose or change ordinary development arms. Report its compute and
evidence separately. No model weights are updated during intervention
fits, and no external inference or GPU is permitted.

## Scientific decision
Primary: all-six reversible words correct on the same edited state,
maximin6 minus mean6 per model/environment root (128 binary prefixes).
Minimum meaningful +10 pp, hypothetical target +20 pp, one comparison,
resolution 1/128. Total 12*128*20*12 = 368,640 scored development endpoints
including diagnostics. No repeated words, arms or prefixes count as extra
independent units. Report the primary paired gains and losses, per-word
accuracy, both-I/X, all six, reset correct/all, all-20 complete signature,
reset recovered/corrupted relative to clean, actual dose and certificates.
Also report training-vs-development signature fit and full loss trajectories.

Advancement vetoes: maximin6 must exceed scalar, meanIX and every random
joint sham on pooled all-six accuracy; it must improve pooled complete
signature over mean6 and lose no more than 5 pp of reset accuracy
relative to clean. A primary mean above +10 pp with these vetoes passed
merits proposing fresh sham calibration. A nonpositive primary retires
this objective contrast; a positive subthreshold result does not justify
confirmation. Compare privileged6 with ordinary arms only as a diagnostic:
a strong privileged result with weak generalization suggests a policy
capacity/generalization problem; weak privileged behavior leaves
geometry or optimization limitations unresolved, not an impossibility
proof. Never infer unique H/L localization. Preserve all failures.
No new two-bit experiment yet.

EvalMath: one primary, alpha .05, 95/95 sham tolerance, six root-level
sham contrasts (four random minus clean, two sham-sham), hypothetical
64 confirmation units. 12 fresh conditional model/environment roots do
not calibrate the 95/95 tail (59 independent calibration roots minimum
for sample-maximum tolerance). No sealed confirmation roster; no
confirmation authorization. Use upstream preflight.py Git blob
bc45006d675378ab963aae42dd3270939e25e150, --report --strict; archive
exit status and result, do not promote secondary outcomes.

## Local engineering evidence
Before the registered development run, used only smoke seed 1261299
(eight teacher, two policy and two privileged updates, excluded from all
scientific statistics). Unit tests check algebra/score contracts,
objective conflict on explicit synthetic logits, differentiable geometry
and degenerate cases. All three passed. Final smoke passed all arms and
an independent NumPy score audit of 30,720 endpoints. The development
seeds remain untouched. See README for source-bridge limitations.
