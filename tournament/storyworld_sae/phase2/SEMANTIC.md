# TRN-03: select transport directions by finite semantic effects

TRN-02 showed that a matched random-response SVD spans almost the same
geometric response space as BPD. Here the primary comparison is **joint
semantic selection on component responses vs joint semantic selection on
equal-dose random source responses**, with equal rank and exposure.

## Mathematical contract

Choose an actual residual read call, a binary oracle relation and validated
answer coordinates in the native full vocabulary. Fit a shared-at-site TopK
SAE on unique clean training activations, and a linear semantic probe in its
feature coordinates. Also fit a raw-state linear probe as a strong control.
For each actual finite source edit, r is its measured residual response,
n is the native change in p(answer1)-p(answer0), and s is the finite change
in the SAE probe after re-encoding h+r. Root weights are inverse row counts.
Let sigma_n and sigma_s be root-weighted RMS. Joint rank-one direction is
the normalized cross-moment

    v = sum_i w_i unit(r_i) sign(n_i) sqrt(|n_i s_i|/(sigma_n sigma_s))
            * 1[n_i s_i > 0].

Zero is unresolved and fails closed. Native-only cross-moment, component and
random-source response SVD, clean raw and SAE probe directions, and two
untrained random residual directions complete the fixed nine-arm roster.
The source random arm gets identical signed edits/doses, roots, feature
probe and native answer semantics. This scalar cross-moment is a pilot
choice; higher-rank and multivariate extensions require a new registration.

Use the actual residual site's projected donor difference, never the
source query vector. Match all active arms down to the same feasible
physical norm; no amplification of weak projections. Full donor direction
is an extra rank-unrestricted reference, zero-write sham checks parity.
Two donor variants have opposite exact relation and the same public regime.
A donor transfer is an intervention experiment, not a deployed lens.
The evaluated outcome is change in full-head donor-token probability,
with exact answer flips from correct clean decisions separately recorded.
Failed panels get zero gain in the planned ITT denominator, and conditional
observed results remain visible.

## Native adapter

The existing TRN-02 capture and raw archive format supplies training and
calibration banks. Ensure same checkpoint/site/answer protocol and root,
prompt and token separation. Use actual model input and token hashes. The
structured fixture uses vector bytes and synthetic sequence identifiers.
For each bank supply a JSON mapping every case ID to exact binary oracle
target. Run fit_semantic(train_manifest,cal_manifest,train_labels,cal_labels,
frozen_directory,target_call=...,negative_id=...,positive_id=...) in
phase2.semantic_basis. The function verifies raw receipts via audited_bank
and freezes nine rank-one bases, probe/SAE artifacts and all exposure hashes.
No evaluation labels may enter basis fitting. The actual caller is
responsible for checkpoint/model and forced-answer attestation.

After freeze, load_frozen and guard_case check the expected identity and
fresh evaluation case metadata. Use semantic_native.donor_panel on the
actual residual module with deterministic recipient/donor forward closures,
same declared call, actual read positions, axes, predeclared dose and
binary oracle truths. This runs native residual edits (not source edits),
checks one hook write, full head, baseline parity and actual dtype-rounded
vector. Archive all attempts with archive_raw. The model-owning adapter must
ensure deterministic state reset and that the bound case's prompt is used.

## CPU fixture

Train a 16-dimensional tied-attention model for 600 AdamW updates using
128 independent public contexts, each with all four parity pairs. Inputs
are structured vectors containing explicit A XOR B, B XOR C, permit, cost
and independent context nuisance. Labels use the exact Relay Audit E2
oracle p_A_xor_C; hidden truth never enters the inputs. This is a focused
relation subtask, not language generation or full secret-ending competence.
The single query module's actual trained weights are wrapped by the
original TiedComponentLinear with eight SVD-initialized factors, preserving
the residual. No behavioral factor training is claimed.

Separate 16 discovery and 8 calibration roots, two variants per root,
two largest supported clean source writes (explicit magnitude roster),
equal-dose signed component/random source edits at call 1, later residual
read at call 2. The clean competence gate is >=90% on both splits, fixed
before collection. Fixed discovery dose .05, 32-feature TopK4 SAE 250
steps, nine rank-one bases. Fit only discovery; calibration is diagnostic,
not an optimization search. Freeze before generating 16 fresh evaluation
roots, both opposite relation donors, residual dose .10, minimum supported
fraction .25. The two doses refer to different physical sites. Evaluate
all arms in each root, including failed panels. No old sealed cohort used.
No training seed sweep, no model substitution, no checkpoint downloads.

Run with repository root in PYTHONPATH:
    python -m unittest phase2.test_semantic -v
    python -m phase2.semantic_fixture --out runs/trn03

Use the pinned EvalMath planner (blob 0ff062f76f5534d9f18425f986ae3e750397f50c)
on measured independent development root differences in donor probability
gain, with two matched random residual controls' difference as sham
variation. Provisional minimum .05, target .10, eight planned contrasts,
64 illustrative future units, no confirmation allocated or opened.
This is within-checkpoint evidence, one grammar and one training seed.
16 pilot roots cannot resolve a 95/95 nonparametric sham floor. A failed
gate or REDESIGN_OR_PILOT_ONLY remains a recorded outcome.

Phase 2 competition still requires a legal same-activation readout and
fresh actual task gains over the ordinary coda/logit blend. A donor-patch
success does not establish that a frozen direction improves that lens.
