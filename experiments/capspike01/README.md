# CAPSPIKE-01: free teacher spike, local harvest, student handoff

2026-12-09. Evidence tier: exact finite engineering fixture and source tests.
Base: BPD main 714d78b95b40a59bfc57f635125a95d5cf854d60.
No native BPD mechanism, teacher capability gain or student training measured.

## Objective and scope

Post-train the free Inkling 2 Mini rank-32 adapter on an executable
recurrence-repair proxy. Export its PEFT weights, establish local delivery
on the matching base revision, and evaluate the incremental capability
retained at each quantization. PocketGoblin runs the local teacher and
delivers a compact, verifier-checked chat corpus for small students.
This directory supplies an interchange contract and context-budget helper;
it does not modify the PocketGoblin application or implement its inference
backend. Existing BPD protected cohorts were not read or used.

The finite task starts with base/donor vectors and an affine modular
recurrence. The answer is the unique minimum-cardinality coordinate
replacement mask that exactly matches a three-step observable trace.
The oracle exhausts every mask. Train and dev use dimensions 4/5 and
moduli 5/7; transfer uses dimension 6, modulus 11 and a different prompt
representation. These three changes are confounded in the transfer lane;
future ablations should isolate them. The proxy is a structural ceiling,
not a native learned-state intervention.

## Registered source-level design

- Unit: one independently generated synthetic task root; 960 train, 96 dev,
  96 transfer. Rollout replicates are not independent roots. These public
  dev/transfer generators are development-only, not sealed confirmation.
- Primary exploratory contrast: tuned API minus base API exact-success rate
  on the same dev roots, one sample per root per arm. Secondary: transfer
  gain and local tuned-minus-base differences by precision. Rank-32
  adapter is a model treatment, not a physically calibrated causal dose.
- Proposed practical floor: +10 percentage points API dev gain, positive
  transfer gain, and at least 0.8 local gain retention on a fixed precision.
  These are provisional development admission criteria, not statistical gates.
- Fixed temperature .7, effort .3, max output 2048, LR 5e-5; compare all
  planned arms with identical tasks and generation budgets. Same-precision
  untuned local baseline is required. Use independent fit seeds and a fresh
  prospectively sealed task family before confirmation; do not select a
  winner and reuse the same dev roots as a test.
- EvalMath mechanistic-resolution skill read. No model root effects or
  matched sham data exist yet, so no preflight input, sham tolerance
  bound, statistical power estimate or causal claim. Preflight must run
  on actual independent development effects and sham variation before
  any mechanistic benchmark or GPU sweep. Verdict: SOURCE_ONLY;
  confirmation_authorized=false.

## CPU replay

From this directory using Python 3.13.5 (standard library only):

    python -m unittest -v test_gym test_bridge
    python -m py_compile gym.py run.py bridge.py test_gym.py test_bridge.py

Local results: test_gym 7/7 passed (14.920 s); test_bridge 4/4 passed
(0.063 s). 1152 roots regenerated exactly; 1152 distinct task SHA-256
values. 31744 candidate masks checked (23200 train, 2400 dev, 6144
transfer). Exact known-trace fixture, malformed/truncated answer rejection,
paid-model rejection, training-only corpus admission, aligned RL vectors,
context budget, duplicate/missing/foreign root rejection, file-hash fixture
and descriptive retention all passed. Syntax compilation passed. The
manifest fixture tests byte identity only, not safetensors validity.
No hosted CI run is claimed.

Source SHA-256:

    242ce1fce3ead8f040c079fee635e52fb98e64bc026c65144016099f7f6858ad  gym.py
    367b86b7c47427e9aabf59711177da47c2fdad85065191a7a694866d9ac0b320  run.py
    331782acae153c35e5a466841cf1358f1a1d0fa75b1903ab6b6661ebb65223f7  test_gym.py
    0444e74b54a126a436d6f4b67aadbc7b1045ab858c04d49398f42a7549eda290  bridge.py
    877b32caa359535ae4575d4ff600469162804994223187b8c743045d1d398e65  test_bridge.py

## Stage 1: free Tinker smoke

Use a local environment with Tinker SDK 0.42.0 and Cookbook 0.7.2
(documented versions, live compatibility untested here).
Set TINKER_API_KEY privately. Verify the organization is on the free
checkpoint-storage plan with enough remaining bytes and checkpoint count.
The script never chooses a paid model, never attempts fallback, and requires
manual storage confirmation. This guard cannot verify account billing.
Do not run if free eligibility or storage is uncertain. No API requests
were made here (SDK and credential absent).

    python run.py train --out private-smoke --execute-free --free-storage-checked

The smoke requests 32 training rollouts plus 32 evaluation rollouts.
Inspect parse completion, token alignment, mixed reward groups and actual
optimizer updates. If all groups are constant, retain the negative result
and redesign difficulty. No external export is attempted when updates=0.
Only after the live smoke and independent development review, run up to
30 rounds with --batch 32 --samples 4 --eval-roots 96, at most 3840
training and 384 evaluation rollouts. Store private receipts outside Git.
Checkpoints include optimizer state every five rounds and at the end
with seven-day TTL. Automated resume and rate-limit retry are not yet
implemented; stop on a failure, inspect last saved state and provider
billing before resuming. Never silently restart a paid run.

## Stage 2: export and local delivery

The successful run writes private export.json containing a
tinker:// external_weights path. Download using the documented
Tinker CLI (keep the path and any signed URLs private):

    tinker checkpoint download <external_weights_path> --output local-adapter/
    python run.py manifest --directory local-adapter > adapter-manifest.json

Check adapter configuration, target names, dimensions, shared loop weights,
base model exact revision and dtype. Save hashes of the base, tokenizer,
adapter, runner, merge/conversion code and resulting quantized files.
Establish high-precision adapter delivery before testing local IQ1/IQ2/IQ4.
If the selected backend cannot attach the LoRA, merge into the matching
high-precision base and quantize the merged result; compare against the
same quantization of the unmodified base. No checkpoint conversion or
download was performed here. Quantized weight size alone does not establish
VRAM feasibility. Log actual peak memory, prefill/decode speed, context
length, stop reason and model/adapter identity on the RTX 5080.

## Stage 3: PocketGoblin bridge

    python bridge.py tasks --split dev --count 8 > dev.jsonl
    python bridge.py tasks --split transfer --count 8 > transfer.jsonl

Run each prompt through base and specialized local models at matched
effort/context and sampling settings. Each output JSONL row must contain
root, task_sha256, answer (final assistant text), completed (boolean);
also record input/output tokens, wall time, runtime/quantization/model
identity in a sidecar manifest. Include failure rows. Do not copy oracle
solutions into model output files. The checked scorer rejects missing,
duplicate, foreign or altered task roots, regrades all API and local answers
and emits paired rows and descriptive gains.

    python bridge.py compare --api private-smoke/eval.jsonl --base local-base.jsonl --tuned local-tuned.jsonl --split dev --count 8

Retention = (tuned_local - base_local)/(tuned_api - base_api).
Undefined if API gain <= 0. A positive ratio is descriptive and needs
paired uncertainty and replication. The source pack_context helper keeps
required blocks, adds optional blocks only if the complete rendered token
count fits, and escalates if required evidence alone exceeds the budget.
A real PocketGoblin integration must pass its actual tokenizer/render
functions, account for output/KV budgets and log evidence IDs. It is
currently a deterministic packing helper, not a learned retriever.

## Stage 4: train-only student data

    python bridge.py tasks --split train --count 960 > train-local.jsonl
    python bridge.py harvest --input local-train-outputs.jsonl --count 960 --teacher inky-iq2-adapter --manifest-sha <sha256-of-teacher-manifest> > student-sft.jsonl

The harvest admits only correct completed train roots and emits a
canonical final-answer chat example per successful root. It does not
distill raw hidden reasoning, unverified explanations or repair sequences.
Keep failed attempts in local receipts for future repair training.
The API run also emits verified_sft.jsonl, which can contain repeated
successful samples; deduplicate by root before fitting a student.
Proposed student progression: 3B, 450M, 100M using locally supported
low-bit training and trainable higher-precision adapters. A 1-bit base
does not imply a 1-bit optimizer or adapter. Compare each student to its
own untuned baseline and the exact solver ceiling. No student trainer,
student fit, native BPD gym integration, or actual PocketGoblin application
changes are included in this source-only stage.

## References

- https://tinker-docs.thinkingmachines.ai/changelog/
- https://tinker-docs.thinkingmachines.ai/tinker/quickstart/
- https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/
- https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/
- https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power

Next decision: obtain a real free-only smoke receipt with mixed rewards and
at least one successful optimizer step. Audit parser, storage, sampled-token
alignment and export before any full run or local quantization comparison.
