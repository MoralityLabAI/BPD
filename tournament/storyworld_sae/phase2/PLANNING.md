# TRN-04: belief and optimal-action transport with prospective dose calibration

The previous Relay Audit action values depend on information availability but
not the actual parity values. This extension makes the secret restoration
conditional on a public target parity A XOR C. A correct eligible code
earns the original reward; a correct ineligible code earns zero. An
incorrect code retains the penalty. Use the existing exact finite World
and Evidence machinery, uniform prior and rational Bellman calculation.

With safe=2, correct=6, wrong=-4, cost=1 or 2, permit present:
E2 with eligible parity -> inspect; E2 with ineligible parity -> safe.
At E3 the measured bit makes the entire code known; eligible -> submit,
ineligible -> safe. Both parity clues matter to the posterior and the
decision. Absent permit forces safe and supplies same-action negative
controls with changed beliefs. No hidden truth is available before B is
measured. This is a structured task fixture; the original playable export
is unchanged. It does not execute full generated inspection continuations.

## Frozen multivariate selector

Train one 24-dimensional three-pass attention teacher on 128 independent
public contexts and all evidence stages, both parity bits, permit values
and observations. Train the complete three-action head and eight-state
posterior head using soft exact labels. Qualify >=90% action accuracy
overall and by represented class and mean posterior TV <=.15 on distinct
competence, discovery and calibration roots. Wrap its query weight using
the original 12-component SVD-initialized TiedComponentLinear; residual
keeps the clean weight. No behavioral BPD factor training.

Fit a TopK6 48-feature SAE and raw/SAE probes on unique clean discovery
states. At the actual residual input call 2, for signed finite source
edits at query call 1, let r be measured residual response, n the actual
three-action probability change, a and b the SAE-decoded action and belief
changes. Form the root-balanced cross-moment

    M = sum_i w_i unit(r_i) max(0,cos(n_i,a_i))
          [n_i/RMS(n), a_i/RMS(a), b_i/RMS(b)]^T.

Take top two left singular directions. The random-source response arm
uses identical supervision, source contexts, signed physical dose,
number of edits, ranks and fit code. Retain native-only, response-energy,
raw clean probe, SAE clean probe decoder-weighted, and two random residual
controls. Rank-deficient geometry fails closed. No outcome selection of rank.

16 train and 8 calibration roots, E2/E3 opposite clue variants, one
largest clean component per case for source support, dose .05. Use signed
TRN-02 native source panels and preserve raw arrays. Calibration probes
are diagnostic. Fit all nine axes on discovery only; freeze with all
exposure hashes.

## Dose calibration and evaluation

A separate 8-root population is used for a predeclared relative residual
radius ladder [.05,.10,.20,.35,.50]. All arms use projection of the same
opposite-clue donor difference, equal rank two (full donor direction is
a separate unrestricted reference), common attainable physical L2 dose
with no amplification, and at least 50% of the requested radius.
Select smallest radius with >=80% panel coverage and >=.05 full-donor
reference action-probability gain. Otherwise use largest coverage-qualified
radius, explicitly unresolved diagnostic. This selection does not optimize
the BPD-vs-control contrast. If none qualifies, retain the failed pilot.
Freeze both basis and dose before generating 16 fresh evaluation roots.
Each root has both donor directions at E2 and E3; absent-permit E2 pairs
are reported separately as same-action collateral controls.

Record actual rounded delta, norm ratio, same-state parity, hook counts,
full action and belief head effects, exact recipient/donor correctness,
donor action probability gain and donor posterior TV gain. Count all
failed panels in the ITT denominator with zero improvement. Changes
toward donor answers are counterfactual transfer, not clean-task gains.
Primary contrast: joint BPD-SAE minus joint random-source-SAE donor
action probability gain, +.05 meaningful minimum, within-checkpoint
root clustering. All arms' effects retained; matched random residual
difference provides exploratory sham variation. Pinned EvalMath preflight
runs on measured roots; 16 roots cannot establish a 95/95 sham floor.
No confirmation population authorized.

Run from tournament/storyworld_sae with repository root on PYTHONPATH:
    python -m unittest phase2.test_planning -v
    python -m phase2.planning_fixture --out runs/trn04

The archive contains actual trained checkpoint, source panel arrays,
frozen bases, all calibration panels, dose-selection receipt and evaluation
panels. This is an additive pilot; old protected cohorts remain sealed.
Pretrained Inky and actual legal lens improvement are separate tasks.

## Results

[PLANNING_RESULTS.md](PLANNING_RESULTS.md) records the completed TRN-04 development pilot, failed reference/coverage gates and independent archive replay. No confirmation admission.
