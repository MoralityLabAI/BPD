# TRN-02: calibrated transport and stronger geometry controls

The first TRN-01 fixture showed a high retained-energy response basis and poor
generalization of an underregularized contextual predictor. Both results stay
in its original workflow. This follow-up uses fresh continuous contexts from
a different namespace, fixed rank four, 24 training roots, 8 calibration roots,
16 evaluation roots, a new nominal dose grid, and five predeclared ridge values.
Select each operator's ridge only on calibration, before evaluation capture.

A basis built from matched random source edits is the primary geometry
control: identical source module, clean contexts, physical dose, signs,
data count and fit rank. Compare both response banks with clean-state PCA
and untrained random residual directions. Train global and contextual
operators separately from component and random response banks. Evaluate all
four frozen operators against both kinds of edit, alongside zero and the
privileged centered-difference diagnostic. Report every calibration candidate.

## Exact first-hop query transport

For a single effective query q, key matrix K, value matrix V, output projection
W_o and a delivered query edit d, attention probabilities are
p=softmax(Kq/sqrt(d_k)) and p'=softmax(K(q+d)/sqrt(d_k)).
The resulting residual response is exactly

    r(d) = W_o V^T (p' - p).

Its local derivative is

    J_q d = W_o V^T (diag(p) - p p^T) K d / sqrt(d_k).

Use the actual post-position-transform query and keys, legal key subset,
head layout, output projection, and residual gain. Bias cancels. This fixture
uses one head, no RoPE or GQA, fixed key/value states, no dropout. General Inky
admission requires a source-specific adapter for those transformations.
Later loop states change keys and values too; the exact first-hop formula
does not replace native continuation or an ordered native JVP.

## Replay

From tournament/storyworld_sae:
    PYTHONPATH=../..:. python -m phase2.response_fixture --out runs/response-control-fixture
    python -m unittest phase2.test_response_controls -v

This fixture saves raw trace arrays for every arm, per-panel audit and source
hashes, replays delivered writes, target effects, full-head changes and derived
training rows before each fit/evaluation, and compares the exact analytic
first-hop prediction with actual PyTorch attention forwards. It is constructed
numerical evidence on one untrained model, not an Inkling/task performance
result. For native use, save actual raw arrays with archive_raw, attach the
returned file/hash to each panel report, and preserve the sibling raw directory.
fit_control(train_manifest, calibration_manifest, frozen_dir) and
evaluate_control(eval_manifest, frozen_dir, result_dir) enforce source,
site identity and root/observable separation. Native source and checkpoint
attestation remain model-owner responsibilities.

All results are development diagnostics. EvalMath native task-effect minimum
and independent sham calibration remain pending. No protected cohort opened.
