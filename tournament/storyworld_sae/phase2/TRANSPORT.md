# Phase 2 cross-site transport (TRN-01)

A query-space factor has a different physical address from a residual-stream
lens. Write at the source module output, then record the actual residual
input of a later layer in the same native forward. Use separate source and
target module identities and invocation counters; a target read before the
edit fails admission.

For the source component c at a particular invocation, w=(x V_c) U_c.
Let F be native execution from the intervention to a declared residual site.
Measure r(d)=F(h;d)-F(h;0), where d is the delivered source write, not an
assumed residual direction. The clean reference retains residual weights and
bias. Fit a separate residual response basis Q at each target visit using
root-weighted SVD of TRAIN component responses. Fit reduced responses z=r Q
with dual ridge on the physical source delta. The context kernel is

    K((d,x),(e,y)) = (d.e)/s^2 * (1 + normalized(x).normalized(y)).

This is a linear-in-edit, affine-in-normalized-context predictor. It is
homogeneous in the write, so zero gives zero. It is a learned finite-response
surrogate, not the true nonlinear Jacobian. The source input is available
during offline discovery. At deployment only Q, the actual single-visit
residual state, and permitted readout functions may enter the lens.
No query-space vector, other live visit or oracle label enters the lens.

## Native adapter

Use the model already loaded by the RAM gym. Bind actual model/checkpoint,
tokenizer, source/factor and adapter hashes, module paths and calls. Select
components, doses, contexts and targets prospectively. The source should be a
TiedComponentLinear in eval target mode; use snapshot_bpd once. The target is
the actual residual layer-input module. Provide a closure that resets the
recurrence/KV state and returns the full vocabulary logits at the chosen
position. Remove conflicting intervention hooks.

    from gym.atlas_native import snapshot_bpd
    from phase2.transport_native import collect_panel, rows_from_panel
    from phase2.transport import save_bank
    bank, factor_digest = snapshot_bpd(source_module)
    report, traces = collect_panel(source_module, target_module, forward,
        position=last_token, source_call=0, target_calls=[1,2],
        component=registered_component, dose=registered_dose, seed=registered_seed,
        bank=bank, tangent_fraction=.1)
    # Archive report and traces before proceeding. For eligible panels:
    rows, arrays = rows_from_panel(report, traces, public_metadata)
    # Accumulate same-identity panels in one bounded bank.
    save_bank("runs/train", identity, all_rows, all_arrays, all_panel_reports)

The metadata row contains case_id, root_id, split, component, dose,
prompt_sha256 and token_ids_sha256. Bank identity fields are model_id,
checkpoint_sha256, tokenizer_sha256, factor_digest, factor_source_sha256,
adapter_source_sha256, source_module, source_call, target_module,
target_calls, evidence_class. Local checkpoints are caller-attested.
For a real model use evidence_class=local_native_source_attested.
Keep raw traces (including actual small-dose delivered vectors and full-head
outputs), panel reports and failed attempts under the existing RAM supervisor.
The numerical bank stores signed main-dose response arrays, source context,
clean target states, actual source deltas, first-response-token head deltas
and a privileged centered-difference diagnostic. It refuses a failed/incomplete
panel roster; archive failures separately and report incomplete coverage, never
drop them and claim a complete scientific comparison.

Each eligible panel requires ten forwards: clean, zero sham, two signs of
component and random controls, and both signs of each at a smaller dose.
Actual delivered vectors, source parity, execution order and full-head sham
parity are checked. The local centered finite-difference reference uses extra
evaluation-context forwards and has privileged access. It is not an exact JVP
and not a candidate lens. Norm matching cannot establish semantic specificity.

## Fit and evaluate

From tournament/storyworld_sae:

    python -m phase2.transport fit --bank runs/train/manifest.json --rank 4 --out runs/frozen
    python -m phase2.transport evaluate --bank runs/eval/manifest.json --frozen runs/frozen --out runs/result

Freeze before capturing evaluation. Train-only basis/dual ridge compares
zero, global linear and contextual finite-response prediction. Compare
response energy retained in equal-rank response SVD, clean-state PCA and
random residual subspaces. Score both actual component and matched random
responses, weight roots equally. No test-driven choice of rank. Relative
squared error is ratio of root-equal squared errors to root-equal response
energy; zero-energy entries are null. A low prediction error or high energy
fraction does not imply better task scores. Attach the basis for the actual
target visit to readout.matched_projection_panel only after independent
checkpoint/read-site validation, then compare against the ordinary blend.

## Constructed attention fixture

    PYTHONPATH=../..:. python -m phase2.transport_fixture --out runs/transport-fixture

Use repository-root absolute PYTHONPATH if the import path differs. This
fixture runs real PyTorch tied attention with original TiedComponentLinear,
one randomly initialized 8-dimensional model, independent continuous source
contexts, no pretrained weights, no task labels. Train 24 roots and evaluate
16 disjoint roots at withheld nominal doses, rank 4 and three later residual
read sites. Component selection by clean write magnitude is an explicitly
chosen fixture rule. Source captures, signed finite responses, frozen fits
and score receipts are archived. The fixture establishes numerical behavior
and engineering contracts only. It is not a pretrained mechanism finding.

EvalMath skill blob c1c60a502e0e512b77387056da4e1036c68b09dc read for design.
Native scientific preflight stays pending; independent development task
effects and matched sham variation have not been collected. The future primary
contest contrast remains verified gain over the plain coda/logit blend (+5 pp
provisional effect floor); transport regression is an auxiliary diagnostic.
Protected cohorts remain sealed. No new competition entry.

## Stronger follow-up control

[RESPONSE_CONTROLS.md](RESPONSE_CONTROLS.md) adds a response basis learned from equal-dose random source edits, calibration-only ridge selection on fresh contexts, raw-trace replay and an exact single-head first-hop query transport formula. The original TRN-01 bank remains unchanged.
