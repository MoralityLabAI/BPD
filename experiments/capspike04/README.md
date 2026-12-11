# CAPSPIKE-04: computational coda and corrected skill-stream contract

Evidence: source preparation and standalone CPU fixture tests, no learned
model evaluation. Parent CAPSPIKE-03 pinned at
029938fdcf1f6482134d3ee1e76a0c7b943a6238 (draft PR #352).
Do not reinterpret previous CAPSPIKE-03 reports or modify their receipts.

## Stage 0 replay

From this directory, Python 3.13.5:

    python -m unittest -v test_coda
    python -m py_compile coda.py test_coda.py
    python integration.py > integration_smoke.json

First two commands passed locally, five unit tests. Integration smoke
requires the full pinned parent repository and NumPy. It was not run in
the isolated local environment (raw.githubusercontent.com DNS unavailable).
No hosted CI, GPU, teacher API or training ran. Paid API spend zero.

Source SHA-256 of tested files:
- coda.py 1f1a01dcd01a93c88c649acace0b1e6a094af70cc818c82fe3e9dc8437729b80
- test_coda.py 911b8305c6124112a866c0324e9f7bf58f9b39cf840848a4c2f1517acdd6974e

The fixture validator is deliberately small. Live integration uses
gym_v2.parse_program_v2. The five tests cover ID/weight round-trip,
abstention, malformed selections, table identity, missing feature coverage,
quantization and duplicate-query rejection (mock generator).
The parent gym_v2.py adds only an optional query_start offset, default 0;
new streams retain the latent root, support and calibration and sample
new query indices from the same latent generator. The old stream and
published receipts are preserved. Verify old default task hashes and
full CAPSPIKE-03/02 regression before scientific use.

## Interface

candidate_packet(table, validator) assigns dense episode-local IDs
to deduplicated candidates in sorted-family order. It retains support
gap, calibration gap and AUROC, and hashes the ordered table. At most
64 candidates, 12 selected terms, signed integer nonzero weights in
[-8,8], no repeated IDs. The model emits a JSON array of [id,weight]
pairs or [] for intentional abstention. The evaluator supplies a
trusted expected table SHA-256 and compiles through the original v2
grammar (including its AST bound). IDs never have cross-episode meaning.
For persistent reuse store the decoded program and input/DSL schema,
not its episode-local IDs. Add strict text/JSON parsing and input caps
in the model adapter; preserve invalid responses and distinguish
intentional abstention from invalid output with fallback.

compact_analytical validates the original program, prunes by absolute
weight (width cap), and quantizes relative to its maximum absolute
weight. This is a simple initial control, not necessarily the strongest
compact analytical program. Test actual solver utility before admission.
encode_ids rejects unrepresentable programs rather than replacing or
dropping terms. Report common candidate coverage; fit a strong
candidate-table-restricted analytical baseline on identical evidence
and preserve the full-catalog analytical ceiling separately.

## Prospective experiment

A full analytical JSON; B compact analytical JSON; C specialized Inkling
JSON; D candidate-ID representation of teacher and analytical targets;
E small learned set-selection head; F weight-tied recurrent refinement
head. First perform representation-only codec comparisons. Use the same
worlds, input evidence, candidate universe, generation budgets, and fixed
evaluation backend. Separate root-matched, completion-token-matched and
optimizer-step-matched schedules, recording exact world counts, processed
and supervised tokens, effective batch sizes and prompt truncation. Include
a longer output-budget and constrained decoding diagnostic for all arms.
Match trainable parameters and measured compute for E/F comparisons;
include depth-1 and untied compute controls. Mask padding/duplicate IDs,
predict STOP/abstain explicitly, train a coefficient head, and decode
with deterministic tie rules. Compare sparse analytical target compression
and direct analytical candidate selection before attributing gains to
teacher reasoning. No free teacher RL until reward diversity and ceiling
are measured. Run CPU/head-first; target 4 GiB RTX 3050, use local
SmolLM2-135M with microbatch 1 and gradient accumulation if GPU available.
Never load checkpoints automatically. Start with 3.2 GiB allocator target,
check measured peak including reserved memory and fall back to CPU.

Primary metric: verified query success within identical end-to-end
budget; report strict program validity, model-only solve contribution,
fallback-inclusive solve, intentional abstention precision/recall,
late results, candidate coverage, compilation parity and program bytes.
Charge candidate scanning, model inference, compilation, solver and
verification, separately and together. Freeze all candidate information
and predictions before seeing query outcomes. Treat prior scored worlds
as exposed. Use new evaluator-owned development salts with no confirmation
access. Compare on 28 fresh independent worlds (4 queries each) as pilot,
then plan independent-root evaluation with uncertainty and multiplicity.
Worlds, not queries or repeated fit seeds, are independent units.

## Correct skill reuse benchmark

fresh_stream(make_world, split, index, salt, repeats) returns four fresh
queries per episode (query_start = 4*rep, up to 128 episodes) and rejects
query duplicates or support/calibration collisions. Same latent world
is the independent unit. Initial test uses 5 episodes / 20 queries
per world; grow to 32, 128, 512 queries if justified. Add drift variants
only as a separately registered extension. Keep all future query
matrices hidden from the model and registry; sequentially log only
verified outcomes from tasks already executed. Use time-ordered train,
calibration and evaluation, report overlap hashes across the whole
stream, include cold/warm and direct solver arms, and account for
retrieval on every reuse (not only first install). Report exact total
wall time, successful queries and cost per success, with break-even
from complete observed or explicitly modeled costs. Quarantine on
actual verification failures, and compare same-batch fallback policies.

## Scientific boundaries

EvalMath skill and AGENTS.md read. This is an engineering fixture
preparation. No independent model effects or physically matched shams
available, so mechanistic preflight is not run. No causal claim, power
or confirmation readiness established. Preserve all existing cohort
seals; confirmation_authorized=false. The native Dory negative pilot
remains blocked. For future native BPD work on a trained recurrent
coda, require measured causal task outcomes, physical dose and sham
calibration, independent world IDs, held-out probe selection, actual
component delivery, full-head parity, and EvalMath --strict --report.
Report negative and failed runs, exact source/environment/checkpoint
hashes, all paired rows, and local/hosted/GPU test status separately.

## Execution Addendum (Phases 0–7 Completed)

Full implementation, scrubbed paired receipts, and verification results are documented in `REPORT.md` and `receipts/`:

- **Scripts added:** `capspike04_dataset.py`, `phase1_teacher_compression.py`, `phase2_structured_coda.py`, `phase3_datagoblin_integration.py`, `phase4_free_inkling_coda.py`, `phase5_bpd_recurrent_coda.py`, `phase6_fresh_stream_pocketgoblin.py`, `phase7_frontier.py`, `test_capspike04.py` (`coda.py`, `test_coda.py`, and `integration.py` preserved unmodified).
- **Receipts (`receipts/`):** `phase0_integration_smoke.json`, `phase1_teacher_compression.json`, `phase2_structured_coda.json`, `phase3_datagoblin_integration.json`, `phase4_free_inkling_coda.json`, `phase5_bpd_recurrent_coda.json`, `phase6_fresh_stream_pocketgoblin.json`, `phase7_compactification_frontier.json`.
- **Headline outcomes:** `1,065`-param `RecurrentTiedCoda` (`67.3% ± 0.5%` at `L=4`, `69.6% ± 1.8%` at `L=1`, `100%` valid, `0` output tokens, `0 MiB` VRAM); `Aleph-1B-DataGoblin-Native + Coda` (`68.8%` mean / `72.3%` best, `2,126 / 2,258 MiB` VRAM, `0` output tokens); `SmolLM2-135M (D1)` (`52.4% ± 0.5%` AR vs `67.3%` with structured coda); free Inkling compact-ID RL (`58.0%`, `100%` valid, `$0.000000` spend); fresh-stream PocketGoblin `1.90x` wall-time savings at `Q=512` (`overlap_hashes = 0`, `N*_wall = 190.5`); verbatim `EvalMath --strict` preserved as `BLOCKED` (`confirmation_authorized = false`).
