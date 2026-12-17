# LENS-CAT-03: preregistered short-budget extension

LENS-CAT-02 completed 24 fits, 1,536 adapter updates, and 36,864 replay
transition calls. All three teachers and both frozen lenses passed their
qualification gates. First-step full-tape parity error <=3.26e-9 and edge
replay error zero. Every arm reached 100% at every evaluation depth,
including 24. The primary task-only vs reversible-edge difference is zero.
This is a ceiling, not evidence that training objectives are equivalent.
The original full result is in LENS_RETRAIN_RESULTS.json.

Reuse exactly those teachers, lenses and frozen visit weights, from
Actions run 47614797882, artifact 15972389572. Verify all referenced tensor
digests. Every old word is exposed. Generate 16 new depth-eight training
words. Fit the same eight arms for 16 updates, saving steps 0,1,2,4,8,16.
No evaluation during optimization. Freeze all checkpoints before generating
four new 24-word cohorts at depths 8,16,32,64. All eight initial states
per word, same three teacher seeds and all checkpoint steps nested.
Use original exact oracle, tied adapter, loss weights and optimizer.
Model competence in this controlled grammar is already qualified. This
is an early learning-curve comparison, not new task-family generalization.

Primary metric: root-balanced mean actual final-answer accuracy across
the five nonzero registered update counts on depth 32, reversible-edge
minus task-only. This is a log-spaced checkpoint average, not continuous
time AUC. +5 pp meaningful minimum. Secondary: forward vs reverse,
aligned vs shuffled, early NLL, depth 64 stress. Task-repeat batch seed
provides exploratory matched training variation. Pinned EvalMath uses
24 root-level effects, no sealed confirmation and independence unverified.
No claim of optimizer-compute parity beyond equal adapter steps and
transition calls; extra lens/edge work differs. No ranking by selected
best checkpoint. No further synthetic budget sweeps after this pilot.
