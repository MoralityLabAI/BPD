# LT-07R: physical local-response geometry

LT-07P/Q predict terminal state or logit changes poorly across the two
archived Sudoku rosters. LT-07L separately retains paired clean input and
local projection output arrays for 16 roots, one checkpoint, five fixed
benign rank-two edits, and 96 sampled tokens per root. These are not the
same roots as J/K, and their archives do not contain paired terminal
responses. Do not join them by position or claim a downstream forecast.

Use the original eight calibration and eight evaluation seeds; all are
already exposed. Verify registration, root, checkpoint, archive and
adapter hashes and recorded delivery admission. Reuse the actually
executed five matrices stored in the J archive; independently verify
their common right Gram and agreement with the L measured local outputs.
No regenerated orientation, native model call or checkpoint download.

Compare the exact known-delta local map with its physical rank-two
input-side factorization; both have access to the weights and are
analytical references. Fit a calibration-only regression in the known
input-side subspace and a calibration-only full linear ridge, with and
without rank-two output projection. The latter regression has no
weight information. Compare ordinary uncentered clean-input PCA of
ranks 1,2,4,8,16,32,64,128, learned only on calibration inputs, by
applying the known delta to projected evaluation inputs. Report
clean-input energy retained, physical input-subspace overlap, full
local response error, per-root and per-edit scores, and negative results.
No threshold selection, monitoring-evasion experiment, or behavioral
inference. The known rank-two factorization is an identity, not evidence
of learned manifold discovery. The calibration models are empirical
comparators on the same exposed checkpoint and fixed edits.

This tests whether dominant clean-state directions preserve the local
effect of a known benign edit. The unresolved downstream question is
how the coupled-state computation transports that write. A prospective
native atlas needs matched clean inputs and subsequent H/L responses
on the same root. No new independent roots and no change to EvalMath
REDESIGN_OR_PILOT_ONLY.

    python -m Manifold.gym.looptrace07_native.local_geometry --out OUT/local-geometry.json
