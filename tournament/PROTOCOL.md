# Tournament protocol, development draft

**Status:** source fixtures checked; native adapters, budgets and development
measurements pending. Base repository commit:
`6a7eca333f635c79b0f25f74d51c46c2fab9ea38`.

The [`plan.json`](plan.json) file records the current unallocated design. A future
native run needs a separately committed complete development registration. The
present harness reads explicit JSON receipt paths and never searches historical
cohorts or opens their data.

## Comparison lanes

`frozen_model` admits v1, v2 and v2b with identical fixed teacher checkpoints.
Each adapter predicts finite intervention effects on that teacher. Registry
readiness, shared manifests and complete paired receipts determine technical
admission.

`training` admits all four families. Their target is the common fixed teacher's
interventional response. Register the teacher checkpoint manifest and paired
student initialization manifest before fitting. Shared training-data hashes and
equal allowances bind the available examples, labels and optimizer updates.
Each receipt reports the actual work consumed and its learned checkpoint per root.
A registered stopping policy can consume less work. Failed fits retain all
affected evaluation rows with the failure loss. Externally verified task gains remain a future endpoint.

Every comparison cell fixes dataset, action set, intervention family, physical
dose definition, horizons and metric. A boundary-state patch, a persistent shared
weight edit and a sequence of invocation edits belong to separately registered
cells. A physically shared weight edit acts at every later invocation.

## Primary outcome

For an observable probability vector, define

\[
\Delta_i = p^{\mathrm{edited}}_i-p^{\mathrm{clean}}_i,
\qquad
e_i=\frac{1}{d_i}\sum_{j=1}^{d_i}(\widehat\Delta_{ij}-\Delta_{ij})^2.
\]

The registered metric ID is `bounded_probability_effect_mse`. The intended
estimator maps each complete held-out case to a finite-effect prediction.
Predictions must lie in `[-1,1]`; the adapter should declare any clipping rule
before evaluation. Every loss lies in `[0,4]`.

The evaluator supplies the clean and edited teacher outputs underlying each target.
Predictions must be committed before revealing held-out targets. The evidence
receipt records that commitment's hash. Shared case identifiers and identical
target vectors are enforced across entrants.

Each receipt declares `exposure_case_ids` and `exposure_root_ids` for all fitting,
calibration and selection access. Evaluation-case overlap fails admission. Register
`generalization_scope: within_checkpoint_new_cases` for fresh tasks on the same
checkpoint population. The `across_model_roots` scope additionally requires
disjoint exposed and evaluation model roots. This ID audit relies on the recorded
case provenance; aliases for an exposed example require checking in the evaluator.

A missing prediction has status `failed`, `predicted_effect: null`, a stated reason,
and loss 4.0. Complete failed-fit roots remain present. The scorer computes losses
from vectors and checks any optional supplied loss against that computation.

For root \(r\), average its case losses to obtain \(L_r\), then average \(L_r\)
over independent model roots. The case manifest names every root and case.
Alternative angles, output coordinates and loop horizons remain observations
within a root. Root sets and case coverage must equal the plan exactly.

Every entrant pair reports the rootwise contrast
\(D_r=L_{r,\mathrm{right}}-L_{r,\mathrm{left}}\). Positive values favor the left
entrant. The harness reports these contrasts descriptively and declares no
scientific winner.

## Controls and budget

Future native registration must include a zero-effect predictor and a local
Jacobian predictor as baselines, plus a predictor fitted directly from the same
available responses. A rank-matched random decomposition supplies a relevant
component control where the proposed intervention uses ranks. Record the full
control family in the shared controls artifact and its hash.

The present four-family scorer compares registered family receipts. Companion
control results belong to the controls artifact; their measurements are required
for EvalMath and future scientific inference.

Each entrant receives the same ceilings for:

- Training examples and external labels.
- Forward calls and backward calls.
- Optimizer updates and hyperparameter trials.
- Intervention candidates and dose-search rollouts.
- Wall time and peak memory.
- Base-model parameters and fitted adapter parameters.

Count discovery, fitting, calibration, profiling, rejected candidates and failed
attempts. Charge every model execution used to select a dose. Base-model parameter
counts must agree within the paired comparison. Runtime limits operate per entrant
across the complete case/root manifest. The resource vector remains available for
cost analysis.

Training additionally supplies an identical `training_allocation` for example,
label and optimizer budgets. Actual resource use can be smaller under the registered stopping policy or
following failure. Adapters must document that policy, and the evaluator must retain all
registered rows. Fixed teacher weights and source access remain the same for all
methods.

## Scientific registration and evidence

Read the repository [AGENTS.md](../AGENTS.md) and the
[EvalMath mechanistic-resolution skill](https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power)
before interpreting native comparisons. The skill read for this implementation had
blob SHA `c1c60a502e0e512b77387056da4e1036c68b09dc`.

The current plan records preflight as pending because independent development
effects and matched sham variation are absent. Future registration must provide
the measured development preflight artifact, its pilot manifest and planner source
hash. It must state the meaningful effect in MSE units, calibrated sham floor,
independent-root count, comparison family, selection exposure and estimated power.

Admission checks require these fields, the registered execution manifest and
the shared controls hash. Each native receipt also provides full-head parity,
physical-dose and prediction-commitment hashes. The physical audit must measure
state radius and actual delivered displacement through complete continuation,
alongside correct-cell recovery and corruption when the task is cell based.

This source version checks declared values and hash identity. The evaluator's
source and referenced evidence still require review before their measurements
support claims. A future inferential procedure must use independent roots, account
for the registered comparison family and test the meaningful effect floor.

All historical confirmation cohorts keep their existing seals. The CLI accepts
development plans only. It exposes no confirmation generation or release action.

## Source-stage completion

The self-test constructs synthetic receipt rows to check resource limits,
cross-entry identity, complete root coverage and failure accounting. Schema labels
such as `v1` and `v2` name entry slots during this test. The source receipt records
test outcomes and hashes without assigning algorithm scores or a winner.

The four reference implementations carry their own evidence scope. An exhaustive
finite transition table gives oracle access; any adapter using that table must
charge it accordingly in a future comparison. v2's finite-horizon quotients map
`q_H` to `q_(H-1)` under an action. A stationary quotient requires a partition
stable under every action.
