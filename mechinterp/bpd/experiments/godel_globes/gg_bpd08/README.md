# GG-BPD-08: matched-dose boundary selector

Status: SOURCE_FIXTURE_REPLAY_ONLY. Native Inkling weights, trained BPD factors and continuation captures were unavailable to the authoring runtime. No new model runs, no task evidence. The NumPy adapter replays INK-BPD-06 reader-local receipts, plans single boundary interventions and audits declared returned outcomes. It cannot attest the caller's native hook or model identity.

## Calibration and method

For physical write w and raw block-3 gap Jacobian G, whole-write removal score is ||Gw||²; equal-dose boundary direction score is ||Gw||²/||w||². Probability derivative score uses beta(1-beta)G. Magnitude baseline is ||w||², invariant to reciprocal rescaling. These are not the upstream input Jacobians from GG-BPD-07. A fixed comparator averages development scores first within each root, then over roots for the same physical writer/reader group. Component IDs must belong to one immutable decomposition. Select k nonzero-write directions with valid shams per method. Use the union of selected candidates to deduplicate executions. Interventions are separate single-direction edits, not simultaneous subset ablations. The random sham retains the component's radial projection along the original boundary b, with orthogonal tangent direction. Both signs match the clean-to-patched state radius exactly in exact arithmetic. A nearly radial direction or degenerate sham is ineligible. Signed gap response and weighted thin-SVD frame coordinates are exported in charts of at most five dimensions; these are orthogonal display slices, not discovered manifold factors.

Two constructed INK-BPD-06 cases reversed rank between removal and matched-dose scores; finite ±.125 local reader edits preserved the equal-dose rank. Eight local unit tests passed on an extract of the retained fixture. See summary.json. No repository CI run.

## Run

From this directory, NumPy only:
    python -m unittest -v test_adapter
    python adapter.py fixture ../../inkling_component_flow/evidence/source_fixture.json --out fixture_replay.json
    python adapter.py plan capture.json --k 5 --relative-dose .02 --out plan.json
    python adapter.py evaluate plan.json --outcomes outcomes.json --out audit.json

## Capture contract

capture.json: schema gg-bpd08/native-capture/v1; evidence_class NATIVE_CAPTURE_DECLARED; checkpoint_sha256, decomposition_sha256, hook_sha256, split_sha256 (64 lowercase hex digits); root_split map of distinct root IDs to dev or confirm, canonical adapter.digest(root_split) as split hash; endpoint_spec {type: frozen_logit_contrasts, dimension: positive integer, definition: explicit precommitted contrast/readout specification}; cases list. Each case contains observed_output from actual clean native forward and flow exactly as produced by component_reader_flow, optionally patch from patch_reader_audit. Capture both block states and independently assemble remainder. Hash actual model/decomposition/hook source; freeze semantic root partition before measuring. Source and receiver identity/adjacency must pass, as must writer/block closure (1e-5 absolute and relative), derivative reconstruction and any included finite local patch. Do not substitute reconstructed output for the observed output. For low precision, inspect capture errors; do not relax tolerance after seeing confirmation outcomes.

plan.json holds all signed component and radial-sham requests and a hash binding the capture, endpoint, selections, dose and vectors. Default pilot: k=5, relative L2 dose .02 of clean block norm. Native execution must insert each exact request at the declared completed block-3 boundary, hold clean prefix and other block fixed, then run actual continuation. Use audited hook, log physical dtype, exact delivered vector from hook, unchanged clean path parity, original and edited radii, actual task correctness and endpoint. The 1% relative L2 tolerance is fixed in plan. If quantization causes rejection, report failure; preregister new pilot separately. No proof of host execution from JSON alone.

outcomes.json: schema gg-bpd08/native-outcomes/v1; plan_sha256 and endpoint_sha256 from plan; clean_task_correct map site_id to actual bool; rows list, exactly one per request with site_id, component, kind, sign, requested_delta_sha256, delivered_delta (measured vector), contrasts (fixed-length real vector from actual continuation), task_correct bool. Evaluator rejects missing/duplicate/extra outcomes, hash mismatches, delivery error above tolerance and endpoint dimension mismatch. Report root-level central effect norm, matched-sham-adjusted effect, actual correctness, clean correctness. A large logit response alone does not imply task utility. For pilot use no inferential p-values; choose independent roots and a new confirmation split via EvalMath after pilot power analysis.

## Execution handoff

Run local CPU fixture then supervised native development on one available decomposition; use current local RAM/GPU guard and bounded captures, no paid endpoint/compute. This adapter reads the whole JSON and serializes full vectors; use small batches and measure RSS before scaling. Do not use the sealed ARG-03-N split. Do not use ordinary API text responses as hidden-state evidence. Require actual capture and continuation receipts before native claims. If no model/factors/hook exist, emit NOT_RUN with missing prerequisites. After this matched-dose tournament, compare GG-BPD-07 sparse supports and geodesic frames on signed finite intervention prediction; keep those distinct from the task-level single-edit tournament. Push raw non-sensitive receipts, source and manifest with immutable URI. No claims about geometric manifold, task improvements or Inkling until verified.
