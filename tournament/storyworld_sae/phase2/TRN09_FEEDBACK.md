# TRN09-FB01: error-directed mechanistic discovery during lens training

## Hypothesis

A frozen BPD-SAE atlas is a deterministic feature map of the current
residual. With unrestricted raw activation access it adds no independent
information; its value must come from inductive bias, sample efficiency,
or a better measurement and supervision policy. TRN08 had almost rank-one
source banks, low fresh-response retention, no incremental primary top-one
gain, and a failed auxiliary effect predictor. Do not expand that fixed
atlas or claim that larger response norm is semantic utility.

Test whether a lens can direct new native measurements toward missing
intermediate semantics and improve subsequent lens training at a fixed
native-forward and label budget. Keep the native Inkling checkpoint frozen.
This is an outer offline discovery loop, not a new runtime recurrent model.

## 1. Independent semantics and readout gradient

Each paired development root contains public recipient x, same-length
counterfactual donor x', exact semantic targets y and y', matched nuisance
variants, and verified final decision/continuation targets. Include
changed-relation/same-action and changed-relation/changed-action strata.
Verify native model competence and actual single-token identities. A
correct direct-intermediate companion is an additional competence check,
not proof of an intermediate state in the original final-answer prompt.
Follow TRN09_ENTRY_GATE.md for grammar/semantic grouping and root custody.

Fit a small initial lens L_theta on exact clean targets. At a declared
read visit t, on a discovery error or hard pair, take

    g_t = -grad_h CE(L_theta(h_t(x)), y')
    s_t = h_t(x') - h_t(x)

The gradient is computed through the existing frozen native head and lens
only, on detached residual captures. y' is evaluator-side target for the
counterfactual, not an input to the deployed lens. s_t is a finite
observational difference, potentially entangled with nuisance. A
label-preserving nuisance pair and actual native interventions are
required before claiming selectivity. Gradients cannot certify causality.

## 2. Nominate mechanistic measurements

For a source component, source invocation and target visit j, acquire
actual signed finite responses

    r_j = (h_t(+d_j) - h_t(-d_j)) / 2.

Use observed delivered vectors, not the requested edit, for dose admission.
A symmetric finite response is not an infinitesimal JVP, especially with
BF16 dose floors. Match both signs and physical source L2 for an
independently seeded random-source direction. Reuse the same clean
capture across arms. If a differentiable and source-locked transport
operator is available, its pullback of g can nominate edits more cheaply.
Otherwise use the existing response bank or small balanced acquisition
panel; do not trust unvalidated transport predictions to generalize.

Let Q_t be the current orthonormal observation span. Compute on exposed
discovery roots:

    u_j = (I - Q_t Q_t^T) r_j
    p_j = sign(s_t^T r_j) * g_t^T r_j
    a_j = |s_t^T r_j| / (||s_t|| ||r_j||)
    n_j = ||u_j|| / ||r_j||.

Here p is a predicted infinitesimal lens-target improvement along the
donor-oriented finite response, a is geometric alignment, n is novelty.
Record zero/undefined support explicitly. Normalization and sign
orientation are identical for component and random controls. A
candidate's discovery acquisition score is the root-weighted mean of
positive p * a * n, divided by actual extra forward cost. Freeze the
roster, radius, weighting, number of selections and tie-break before
using these scores. This is a heuristic measurement priority, not a
test statistic or proof that an edit changes the model's reasoning.
Low response energy may still be semantically specific; retain the
ordinary magnitude-only selection policy as a matched comparator.

Discovery may select the sign per pair using the known donor for this
offline experiment. The same rule and exposure apply to every control;
selection is never used to supply donor labels to runtime inference.

## 3. Qualify new directions before feeding them back

Measure nominated sites on separate calibration roots, preserving all
attempts. Record actual signed residual responses, downstream native
head/logit changes, native complete task outcomes where applicable,
and exact semantic predictions using independently fitted clean
semantic probes. Compare against equal-dose random source and
label-preserving nuisance controls. For a donor interchange, test the
verified target relation and action together; an increase in lens
confidence alone cannot qualify the edit. Keep semantic alignment,
donor-specific native outcome, and perturbation prediction as separate
endpoints. Never assign a ground-truth y' to an arbitrary edited state.
Require clean competence, source/target identity, delivery parity,
support and sham checks. Stop for redesign when no useful effects
generalize. Account for all candidates and selection rounds in EvalMath.

On qualified directions, extend or update a fixed-budget atlas using
a train-only weighted SVD of residual responses, prioritizing explained
semantic error rather than total write energy. Preserve rank and fit
data parity across policies. Old columns and their selection provenance
remain in the ledger. Use independent random source and label-shuffled
maps with identical acquisition and fit cost. No online weight mutation.

## 4. Retrain with an actual mechanistic objective

All arms share the exact clean intermediate-token cross entropy.
For verified clean fact-flip pairs use an oracle-defined contrastive
margin, with a positive label for each actual clean activation.
A separate auxiliary loss predicts measured native centered-logit
changes on h and h+r, which is an observed numerical target.
For a donor-specific native intervention that qualifies an interchange
test, one may add a verified donor/recipient margin target; keep this
term disabled for ordinary signed component responses. Never infer
counterfactual oracle labels from the lens itself.

A minimal one-round update freezes the observation maps at each fit:

    L = L_clean_token + lambda_pair L_clean_pair
        + lambda_effect L_measured_effect + lambda_radius L_radius.

Freeze nonzero lambdas on discovery/calibration and include a no-causal-loss
arm. Use a separate vocabulary-facing output translator as in TRN07;
the fixed transported output span failed badly. The atlas may condition
a gate or serve as a small-feature bottleneck. Include raw input plus map,
raw-only, and equal-supervision random-source controls. A smaller
feature-only lens is a diagnostic of semantic sufficiency, not proof of
necessity. Do not let raw h and an overparameterized dense head bypass
the map without measuring frozen input ablations and matched retraining.

## 5. Small closed-loop comparison

The proposed policies are:

- Uniform/magnitude native component acquisition, then lens training.
- Error-only acquisition using clean examples, no mechanistic measurements.
- Error-gradient plus random-source acquisition.
- Error-gradient plus BPD-SAE response acquisition.
- Same BPD-SAE acquisition with shuffled error-to-response credit.

All receive the same initial clean labeled roots, model, allowed visit
roster, native forward budget, incremental oracle-label budget and
optimization schedule. Charge every exploratory native forward, repeated
sign, failed edit and map-refit operation to its policy. Use common
captured candidate panels whenever this does not alter access budgets.
Keep acquisition discovery, calibration, and fresh final evaluation
separate; evaluation labels or errors never drive later acquisition.
Record both total GPU time and usable measurements.

First pilot: at most one feedback update after the initial fit, using
the TRN09 development budgets and a prospectively frozen forward cap.
Keep all previously exposed TRN08 cases diagnostic-only. Hold at least
one true grammar out of map and lens training. Use the existing GPU
supervisor and same local Inkling checkpoint/factors; the free hosted
API supplies separately verified behavioral/continuation checks. The
local model remains the causal instrument. No NDIF or submission path.

Primary comparison is incremental root-balanced final intermediate
token accuracy and NLL of error-directed BPD versus error-directed
random-source with matched supervision and cost. Native causal effect
prediction relative MSE against zero/raw ridge is a separate gate.
Report improvement over the clean-only acquisition policy, actual
map use, per-visit semantic transfer, source diversity and selective
native donor effects. Prespecify a +5 pp meaningful task effect and
a causal-effect resolution threshold based on a new development
pilot. One checkpoint, small development sample, no 95/95 calibrated
sham floor and no confirmation population. Apply pinned EvalMath
preflight before scaling or scientific claims. Preserve nulls and stop
if the feedback round cannot improve the relevant held-out endpoint.

## 6. Later extensions (unregistered)

If the feedback loop resolves a useful signal, estimate the downstream
semantic-error Gramian or a cross-fitted influence score for atlas
directions, and use this to allocate rank/site/visit budgets. Then
consider label-conditioned factor fitting with native weight
reconstruction and intervention parity constraints. Updating BPD factors
requires a new factor identity and fresh measurement bank. The first
pilot changes acquisition and lens fitting only; it does not jointly
optimize the underlying teacher or its decomposition.

This protocol is design-only. No new native measurements, lens fits,
scientific winner or protected population access are represented by it.

## Tied-loop retraining extension

[LENS_CAT.md](LENS_CAT.md) specifies compositional local-loss adjoints, verifier-backed reversible semantic supervision, and frozen-lens guidance of shared loop adapters after the native semantic entry gate. Includes a reference checkpoint-replay adjoint and CPU gradient contracts.
