# Phase 2: atlas-guided lens development

Parent: BPD-SAE atlas PR #251. Owner reports Phase 1 accepted an unflagged full-sequence coda entry at 55.97%, +0.08 pp over 55.89%. The late matched-capture comparison is 28/72 coda, 30/72 coda+ordinary logit, 30/72 storyworld BPD hybrid. The latter two pass on exactly the same roots. BPD's incremental gain is zero on this exposed set. Out-of-fold schedule curation adds zero passes. The earlier 32/72 coda score used a different capture. All these are owner-supplied reports, preserved in PHASE1_REPORTED.json; the raw Windows files and local commits have not been independently replayed.

## Recover source and data without changing the historical result

Astra owns local commits ed4e82d and 0e768e7. From that local project, export a scrubbed archive of exact sources, manifests, hashes, grade, paired rows, curation folds and native effects. Keep credentials, model weights, provider tokens, and any organizer-hidden data out of the archive. Do not upload hidden contest questions. Preserve the original artifact hashes and add an export manifest rather than rewriting originals. Store large permitted captures separately with a content hash and access-controlled location. Do not push the entire local working tree or force-push this branch.

Normalize paired.jsonl to evaluator-side JSONL:
{"id":"actual-dev-id","family":"multihop_st","capture_sha256":"<real 64 hex digest>","passes":{"coda":true,"coda_logit":true,"bpd_coda_logit":true}}

Keep a JSON array of all expected IDs (derived from the original development roster). Run from tournament/storyworld_sae:
    python -m phase2.compare --rows imported/paired-normalized.jsonl --roster imported/roster.json --capture-sha256 "$CAPTURE_SHA" --scope exposed_development --out imported/replay.json

The report rejects mixed captures, omitted arms and missing rows. Explicit nulls are failures. It lists all paired wins/losses and family breakdowns. This is an offline evaluator, never a submitted lens dependency. Preserve the actual conversion script and all original outcome rows. If identity differs by arm, preserve that as an unmatched experiment, rather than forcing an identity match.

## Phase 2 scientific target

The plain coda/logit blend is the challenger baseline for BPD-specific gain. Preserve coda and ordinary logit as standalone references. Use fresh development worlds disjoint from the 72 exposed cases and their paraphrases/structural roots. Generate intermediate targets from exact finite tasks: multi-clue relational inference, delayed pointer/permutation composition, value of information, symbolic arithmetic with independent verifiers. Keep harder later-phase task contracts subject to the organizers' actual published rules.

Compare equal visit schedules and token positions:
- Coda, ordinary logit, coda/logit blend.
- Same-site BPD-informed, SAE-informed, joint atlas-selected directions, and equal-rank random direction control.
- The same score normalization, alpha, dose and compute/access budgets for each projected candidate.
- Freeze model/checkpoint, source, visit policy, basis and candidate roster before fresh evaluation. Do not choose by question ID, prompt-derived answers, dataset labels, or known correct options. No hidden contest access. No per-case deletion based on correctness.

The current atlas maps actual BPD component writes at a physical module output. A layer-17 query write is not a residual-stream feature vector. Measure the corresponding finite residual response at the intended lens read site through real native continuation, using matched controls and predeclared edit scope. Use that same-site response bank for the projected readout helper; rank and basis fitting are training-only. Direct copying of query vectors into hidden coordinates is invalid even if widths coincide. A large write norm is a candidate-selection diagnostic, not evidence of a reasoning mechanism.

readout.py is a small offline reference for testing a bounded same-visit residual projection plus a standardized coda/logit blend. Its normalization and mixing are explicit new design choices; they are not a reconstruction of Astra's unavailable code. The model-owning adapter must supply site-aligned factors, actual readout functions and delivered dtype audit. The helper uses only one hidden vector and fixed bases. It is not a complete implementation of full-sequence coda; preserve and test the actual accepted coda implementation separately. Before any NDIF deployment, check current phase rules, use permitted trained weights delivery, run the official practice smoke, and measure end-to-end runtime and exact native parity. No new contest submission is made by this code.

## Preflight and release gates

Read EvalMath mechanistic-resolution skill c1c60a502e0e512b77387056da4e1036c68b09dc and repository AGENTS.md. Primary BPD-specific contrast is paired improvement over the ordinary blend at the same budget. Provisional meaningful task gain +5 pp, independent units are fresh generator roots (and model roots for across-model claims), count all registered comparisons and selected candidates, calibrate sham/measurement floors in development, run pinned preflight before scaling. No confirmation roots allocated or released. No claim of scientific readiness. Native causal specificity additionally needs donor-specific verified outcome gains; downstream displacement alone is insufficient.

The 72 exposed rows and their reported winning IDs may be replayed only as retrospective development evidence. The 1023 subset search and failed out-of-fold improvement stay in the negative-result ledger. For future schedule optimization, learn on development only, freeze, and test once on a fresh panel. Treat exact-match practice and official judged scores as distinct endpoints. Read the current organizer Phase 2 rules before designing a submission; do not assume Phase 1 constraints or cooldown unchanged.

## Tests

    python -m unittest phase2.test_phase2 -v

These are constructed contract fixtures, not measured new model results.

`matched_projection_panel` tests multiple pre-frozen bases at the same rank and common achievable displacement, sharing one clean coda call. Weak support produces an explicit ineligible panel. It reports each actual NumPy displacement and head change; native dtype verification and independent downstream task scores remain separate requirements. The response-basis helper selects the span of measured responses, not a fitted transport operator.

## Cross-site transport

[TRANSPORT.md](TRANSPORT.md) specifies the new measured query-to-residual transport stage, frozen response-space regression, matched controls and a constructed repeated-attention CPU fixture. It does not replace the primary plain-blend comparator.

## Semantic transport selection

[SEMANTIC.md](SEMANTIC.md) adds TRN-03: a joint native-effect/SAE-feature rank-one selector, equal-access random-response semantic null, clean probe controls and matched native residual donor tests on a trained structured parity fixture. It retains the ordinary blend as the competition comparator.

## Belief/planning semantic transport

[PLANNING.md](PLANNING.md) registers TRN-04: a goal-conditioned Relay Audit oracle, trained structured two-head teacher, multivariate rank-two semantic spans, prospective relative-radius calibration, and exact counterfactual action/belief controls. It is separate from competition lens scoring.

## Supervised loop-aware atlas lens

[LOOP_LENS.md](LOOP_LENS.md) adds TRN-05, a shared trainable full-vocabulary translator over three visits, with explicit BPD–SAE map conditioning, equal-supervision random-source and descriptor ablations, nested incremental label budgets, and native finite-effect auxiliary supervision. Structured token fixture; no pretrained/contest claim.

## Constrained trained loop lens

[CONSTRAINED.md](CONSTRAINED.md) defines TRN-06: rank-constrained shared translators, matched dense controls, fresh label and native-effect evaluation roots, and centered-logit supervision.

## Observation/output tournament

[LENS_TOURNAMENT.md](LENS_TOURNAMENT.md) registers TRN-07, separating the observation map from the vocabulary-facing output basis and comparing fixed, learned and dense translators. Includes a bounded native fit/evaluation handoff.
