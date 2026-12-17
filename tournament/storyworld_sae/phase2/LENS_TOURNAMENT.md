# TRN-07: observation/actuation tournament

TRN06's fixed causal output spans performed poorly. Separate the input map
from the native vocabulary-facing correction. Use exact native intermediate
token labels and the same measured centered-logit auxiliary effects.

For each single visit, the observation network sees the normalized residual,
visit address and (depending on arm) frozen map coordinates and descriptor.
The output correction is B_t a_t, with radius capped at 2||h|| as before.
Compare four output geometries: own fixed transport span, common fixed
head-gradient span, trainable low-rank chart, and unrestricted dense output.
The common span is a root-weighted SVD of actual negative full-vocabulary
CE gradients through the frozen native head on clean discovery states.
Every arm gets the same discovery labels; no eval labels enter this span.

For the learned output, start from the common orthonormal origin B0_t.
A_t is a trainable ambient D-by-r matrix at each visit. Retract
B0_t + A_t - B0_t B0_t^T A_t by thin QR with positive R diagonal.
This is a local chart with redundant ambient gauge, counted in stored
trainable parameter budget. No D-by-D complement allocation. The fitted
span is frozen with the lens; report orthogonality and subspace drift.
The chart can learn to write outside the observation span.

The full registered roster has 22 entrants. Raw-only, joint BPD,
equal-supervision joint random-source, clean-supervised and SAE inputs
each get common-fixed and learned outputs. Joint BPD, joint random-source
and PCA also get their own fixed and dense outputs; include raw dense,
native BPD, descriptor ablations and two learned random controls.
No unused padding for parameter matching: raw-only and explicit
no-descriptor modes omit those input blocks. Some descriptor coordinates
are identically zero from map construction, and ambient chart gauge is
redundant; count stored trainable scalars, not independent degrees of
freedom. Choose hidden width prospectively to match 2,587 parameters
within 2%. Primary pair has exactly equal width, count and initialization
schedule. Architecture/width differences across output modes are explicit.

## Development fixture

Reuse exact TRN05 teacher checkpoint 07ad765cba0d016b7144ab5551b30d651832ff155cf88e95ba808e6a80dcb633
from Actions run 47527967420. All previous cohorts remain exposed.
24 fresh map roots starting 4000, 32 incremental lens roots starting 4100.
Fixed rank 4, nested 8/32 additional label roots, paired seeds 111/112,
240 updates, batch 32. All arms also receive the 24 map-label roots
and identical signed source effect training arrays. Source edits .05 L2;
the translator radius is a separate bound, not a native intervention.
Freeze all checkpoints before generating 24 seen-graph and 24 withheld
renaming-graph roots and 12 separate held-graph native effect roots.
One teacher, one chain grammar. No behavioral BPD-factor retraining.

Score all arms' full-vocabulary top-one accuracy, NLL, per-visit accuracy,
correction radius, actual span leakage, fresh centered-logit prediction
relative MSE, and evaluator-only first-order target-gradient energy
retention. The last diagnostic uses evaluation labels strictly after
freeze; it is neither an exact reachability certificate nor a runtime
lens feature. Primary: learned-output joint BPD minus equally supervised
learned-output random-source at the +8 label budget on held graph.
Meaningful floor +5 pp, root clustering, no scientific winner; all other
tables descriptive. Pinned EvalMath preflight uses the measured pilot
root effects and exploratory random-map difference, counting all
arm-vs-reference choices across displayed strata. No sealed confirmation,
no calibrated 95/95 sham floor at 24 roots. No further structured sweep
if there is no credible improvement over the plain learned/dense control.

## Native local entry points

lens_tournament_native.fit_native and evaluate_native reuse the actual
already-loaded native norm/unembedding, the source-attested identity,
TRN06 raw full-logit transport bank, and loop_lens_native clean-bank
format. Use the frozen global label/monitor token IDs and actual read
positions. Explicitly provide target_parameters and incremental root
budgets; default is the eight-arm NATIVE_PILOT, one seed, 120 steps,
batch four. The caller owns actual checkpoint/adapter attestation and
RAM supervisor. All fits stream full-vocabulary batches; evaluation
stores top-ten IDs/CE/radius rather than huge full-logit banks. Optional
fresh effect bank gives measured auxiliary prediction error. Source
locks, head digest/parity, row-exposure and complete-roster guards
remain mandatory. No model download or official submission. The
actual competition coda/logit comparator and Phase2 legal/runtime
qualification must be added in the owner adapter; this is not a
standalone NDIF entry. Native execution remains pending.

Run from tournament/storyworld_sae with repository root on PYTHONPATH:
    python -m unittest phase2.test_lens_tournament -v
    python -m phase2.lens_tournament_fixture --teacher /path/to/teacher.pt --out runs/trn07

## Results

[LENS_TOURNAMENT_RESULTS.md](LENS_TOURNAMENT_RESULTS.md) records the completed tournament and independent replay. The primary map contrast is negative; prioritize the native pilot over additional structured sweeps.
