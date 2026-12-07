# LT-07Q: clean-context conditional forecasting

LT-07P showed that a same-arm mean template has weak native directional
information but negative full-vector prediction skill. The next offline
diagnostic uses the clean model output and puzzle context before the
edit, without using true answers, edited activations, edited logits,
test-response scales or task outcomes as inputs.

Use the two reciprocal LT-07J/K roster holdouts and all 80 archived
responses. Reuse the strict provenance and dose-admission checks in
response_forecast.py; separately lock the clean logits and questions.
Train each arm separately using the eight boards in the other roster.
All tokens are repeated observations within each root. Retain every
board and arm, including ceiling cases.

Features are fixed: row/column/box indicators, stable clean digit ranks,
log1p gaps from the top clean logit, clue status and digit, top-predicted
digit indicators, and clean row/column/box peer averages (excluding the
cell). Ridge uses training-only feature standardization, an intercept
and penalty 0.1 times training row count. No tuning. Compare zero,
same-arm position and role means, position-only ridge, rank-only ridge,
digit-aware ridge, and full-context ridge. For logits also compare
rank-aligned target means and ridge fits, decoding into the test
board's clean digit order. Stable digit tie handling is not strictly
permutation equivariant for tied logits; the unit test exercises
non-tied permutations. For state predictions use the same training-only
prefix estimate across ridge arms; report prefix, board and blank
errors separately. All targets are unnormalized full responses.

Primary engineering diagnostic: full-context ridge state board
prediction versus position-mean and zero. Report all methods, cohorts,
arms, energy-weighted and mean root skill, and nonzero directional
cosines. Rank-aligned logits are a secondary diagnostic. This is an
adaptive, retrospective analysis on exposed data; no independent
validation or behavior inference. No new model call or weight fitting.
No EvalMath readiness or change to LT-07J/K's negative verdicts.

    python -m Manifold.gym.looptrace07_native.clean_context --out OUT/clean-context.json

CI runs on the committed NPZ files, with no pretrained checkpoint
downloads. A positive result would motivate capturing clean hidden
states and actual clean local inputs prospectively; clean logits alone
provide only a partial view of the recurrent computation.
