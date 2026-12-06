# LT-07C: artifact replay and physically matched controls

## Mathematical control

For a nonzero low-rank edit D = U S V^T, replace U by a seeded random
orthonormal Q of the same shape, retaining S and V. In exact arithmetic
D_control^T D_control = D^T D. For any common projection input x,
the norm of x D_control^T equals the norm of x D^T. This matches the
entire local per-token activation-norm profile and the weight spectrum,
not just the overall weight norm. It deliberately retains input-side
alignment, so the contrast isolates output orientation conditional on
that alignment. It does not isolate all possible differences among
trained and random adapters. Finite precision and rank truncation are
checked explicitly.

## Reproduction

CI verifies the committed adapter and response NPZ hashes, reconstructs
the delta from the original frozen factors, recomputes the state
finite-difference discrepancy, verifies archived displacement norms, and
tests the dose identity on synthetic inputs. No pretrained weights are
downloaded.

On the local machine only, reuse the exact cached checkpoint and exposed
historical fixture bundle used in fit_sudoku.py. Run each arm under the
existing supervisor, separately for the two historical roots:

```
python -m Manifold.gym.looptrace07_native.supervise --receipt lt07c-dev-resource.json python -m Manifold.gym.looptrace07_native.matched_native --checkpoint PATH_TO_STEP_21700 --bundle PATH_TO_ORIGINAL_BUNDLE --root 1 --out lt07c-dev
python -m Manifold.gym.looptrace07_native.supervise --receipt lt07c-train-resource.json python -m Manifold.gym.looptrace07_native.matched_native --checkpoint PATH_TO_STEP_21700 --bundle PATH_TO_ORIGINAL_BUNDLE --root 0 --out lt07c-train
```

The runner refuses a mismatched checkpoint, adapter, fixture, root,
split-execution parity, or common-input equality. The four control
orientations are fixed before measurement. Report all rows including
failed gates. The intervention site and visit match the historical
final-visit FP32 fit. This is a readout projection diagnostic, not a
trained GG-BPD factor repair experiment.

## EvalMath status

Read the EvalMath mechanistic-resolution skill before any benchmark.
Independent unit: unique Sudoku puzzle, grouped by checkpoint and
provenance. This engineering replay has zero new independent roots; the
local diagnostic uses two previously exposed roots, one used for fitting.
Primary prospective contrast for a later development study: paired
blank-cell NLL gain of a fitted adapter vs the average of its fixed
right-Gram controls, at identical common-input per-token local dose.
Secondary: correct-cell recovery and corruption, state displacement and
centered digit-head visible energy. Proposed mechanistic minimum 0.020
nats per blank (to be registered before new development); no sham floor,
power estimate or preflight verdict is available without independent
development effects. Four repeated control orientations are not four
independent roots. No confirmation authorization. All native artifacts
must retain hashes, resource receipts and failures.
