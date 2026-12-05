# Astra handoff: SWL01 native development run

Start in the BPD checkout at `tournament/storyworld_sae/`. The authored world is pinned in `REGISTRATION.json`. The initial deliverable is a reproducible pilot receipt with observed model captures and a qualified semantic map. A native task score requires complete model responses or a validated forced-answer protocol.

## Working instructions for the agent

Run the supplied source checks. Verify access to the exact deployed Inkling model and retain the model ID, requested revision, tokenizer fingerprint and configuration revision. Capture only the public question file. Keep evaluator targets in the local analysis process. Fit representations on training rows, select features with training/calibration, freeze those artifacts, and then capture evaluation.

Use the registered A/C parity target for the first feature. Its relation becomes determined at E2 while A, B and C individually retain probability one half. Compare the same physical layer at visits 12, 24 and 36 when the loaded model's configuration yields the registered loop map. The adapter validates the actual configuration. Choose the primary visit and physical dose from development information before reading evaluation results.

Retain failed fits, malformed answers, unsupported dose panels and incomplete attempts in the run ledger. Native results need genuine endpoint or local checkpoint receipts. Tests use declared fixtures; their figures belong to source validation. The default bank is public development within one shared grammar. Historical protected cohorts remain sealed.

Read the BPD root `AGENTS.md`, the linked EvalMath skill, `gym/native_contract.md` and `gym/intervene.md` before extending the native runner. The preflight status in this package is pending because no native development effects or matched sham variation have been observed. Collect a bounded development pilot, declare a meaningful task effect and multiplicity family, and run the pinned EvalMath preflight before expanding a causal sweep or claiming a winner.

## Three-hour budget

| Elapsed | Work | Saved result |
|---|---|---|
| 0–15 min | Run source checks; verify endpoint and one public-prompt capture; time the request | Environment record and native smoke receipt |
| 15–60 min | Capture training/calibration at registered visits; obtain a small complete-response competence sample through the established model interface | Capture arrays, identities, response receipts and stage/permit scores |
| 60–95 min | Fit the pilot SAE and comparison probes; check reconstruction; freeze feature IDs and the chosen dose | Frozen dictionaries/probes, feature-selection file and calibration report |
| 95–130 min | Capture evaluation, score frozen representations and render semantic maps | Evaluation receipt and actual loop plots |
| 130–160 min | Execute a bounded frozen intervention panel, subject to native parity and dose gates | Saved clean/sham/edited distributions and delivered-dose receipts |
| 160–180 min | Score complete task responses and any executed continuations; assemble the report with source hashes and limitations | Reproduction commands, figures, failed-arm ledger and submission-ready evidence notes |

These are planning allocations. Use the smoke latency to set the actual case budget. If endpoint or provenance checks fail, preserve their receipts and complete the source/authoring package. A native attribution claim needs successfully recorded native effects. Any contest submission must use its verified current deadline and requirements.

## Build and validate

Use the challenge environment for native calls. The source package needs NumPy and Matplotlib. Its CLI imports torch/nnsight lazily.

```bash
python -m pip install -r requirements.txt
python validate.py --out reports/pre-run-validation.json
python -m gym.build --out runs/bank --counts 24,8,8 --presentations table,numbered
python -m gym.audit --bank runs/bank --out runs/bank-audit.json
```

All commands refuse to reuse an existing output directory where frozen artifacts could be overwritten. Give each new attempt a distinct directory. `--namespace` can register another public development bank, whose split and overlap audit should be recorded separately.

The baseline action scores and permit proportions are in `reports/default-benchmark-audit.json`. Safe mode dominates many cases. Report results for E2/permit-present and E3/permit-present separately, alongside the full denominator. The code and belief queries offer direct checks of the parity reasoning.

## Native capture and fit

Set `MODEL_ID` through the normal challenge environment. If using a revision, pass the identical `--revision` value to every capture and intervention call. The commands below use the endpoint's default requested revision. Credentials remain in the existing environment.

```bash
python -m gym.capture_ndif \
  --questions runs/bank/public/train_calibration.jsonl \
  --out runs/capture-fit --model-id "$MODEL_ID" --dry-run

python -m gym.capture_ndif \
  --questions runs/bank/public/train_calibration.jsonl \
  --out runs/capture-fit --model-id "$MODEL_ID" \
  --visits 12,17,24,29,36,41,42,44,46,47

python -m gym.analyze fit \
  --captures runs/capture-fit/capture.npz \
  --manifest runs/capture-fit/manifest.json \
  --targets runs/bank/evaluator/train_calibration_targets.npz \
  --out runs/frozen --features 128 --k 8 --steps 200 --rank 8

python -m gym.intervene select \
  --frozen runs/frozen \
  --captures runs/capture-fit/capture.npz \
  --manifest runs/capture-fit/manifest.json \
  --targets runs/bank/evaluator/train_calibration_targets.npz \
  --target-name p_A_xor_C --feature-count 1 --visit 12 \
  --out runs/selection-v12.json
```

`fit` records SAE training and calibration reconstruction error, realized sparsity, dead-feature fraction and probe parameter counts. Each visit gets its own dictionary. Across-visit comparisons should use aligned semantic targets; feature index 7 at one visit need not represent feature index 7 at another.

The NumPy SAE is deliberately bounded for this pilot. The native model executes on the configured endpoint. A GPU SAE trainer can be added later with a source-locked recipe and fresh frozen artifacts if calibration establishes that the small dictionary is inadequate.

## Evaluate the frozen representation

```bash
python -m gym.capture_ndif \
  --questions runs/bank/public/evaluation.jsonl \
  --out runs/capture-evaluation --model-id "$MODEL_ID" \
  --visits 12,17,24,29,36,41,42,44,46,47

python -m gym.analyze evaluate \
  --captures runs/capture-evaluation/capture.npz \
  --manifest runs/capture-evaluation/manifest.json \
  --targets runs/bank/evaluator/evaluation_targets.npz \
  --frozen runs/frozen --out runs/evaluation

python -m gym.plot runs/evaluation/results.json runs/evaluation/sae-semantic-rmse.png --method sae
python -m gym.plot runs/evaluation/results.json runs/evaluation/raw-semantic-rmse.png --method raw
```

The plot shows per-target RMSE over visits, using actual supplied captures. Examine the joint posterior and A/C relation alongside bit marginals and action values. The central question is where a task-defined quantity becomes decodable, and whether an intervention at that site changes the later model output in the predicted direction.

## Freeze and execute one intervention panel

Choose a dose using development activations, register it, and set `SWL01_L2` to that positive L2 value. The planner scales arms down to their common supported dose. The first pair below is fixed by its public ID, without using its model performance to select it.

```bash
python -m gym.intervene plan \
  --frozen runs/frozen --selection runs/selection-v12.json \
  --captures runs/capture-evaluation/capture.npz \
  --manifest runs/capture-evaluation/manifest.json \
  --questions runs/bank/public/evaluation.jsonl \
  --recipient SWL01-20261205-A/evaluation/0000/E1/table/action \
  --donor SWL01-20261205-A/evaluation/0000/E2/table/action \
  --requested-l2 "$SWL01_L2" --out runs/panel-v12

python -m gym.intervene execute \
  --plan runs/panel-v12/plan.json --out runs/effects-v12 \
  --model-id "$MODEL_ID" --dry-run

python -m gym.intervene execute \
  --plan runs/panel-v12/plan.json --out runs/effects-v12 \
  --model-id "$MODEL_ID"

python -m gym.intervene score \
  --run runs/effects-v12 --out runs/effects-v12/full-head-effects.json \
  --targets runs/bank/evaluator/evaluation_targets.npz
```

One pair at one visit has six arms and requires 18 forwards. The runner stores full-vocabulary clean/sham/edited distributions, hook counts, captured-state parity and actual delivered displacement. `comparison_eligible` requires all active arms to meet the common dose within tolerance. A failed gate stays in the receipt.

The E1/E2 panel transfers the semantic effect of adding one relation. Its input strings differ in length and content. Projection, residual-transfer and noise controls help characterize that transfer. An additional same-length fact-flip condition and counterbalanced variable names would strengthen a future causal task claim; register them before generating a new comparison population.

## Complete-response and ending scores

The current capture ends at the final prompt token. Its next-token readout can be used for a full-head effect measure. To report action accuracy, collect complete generated responses with the established native model interface, retaining case ID and unmodified response text:

```json
{"case_id":"SWL01-20261205-A/evaluation/0000/E2/table/action","text":"ACTION: I"}
```

```bash
python -m gym.score \
  --labels runs/bank/evaluator/evaluation.jsonl \
  --responses runs/responses-evaluation.jsonl \
  --query action --out runs/task-score.json
```

Use the same registered generation parameters for every arm. If a forced answer prefix is adopted, regenerate and recapture that condition with separate IDs and hashes. Individual S/G/I probabilities from the existing unprefixed prompt do not score eventual actions.

After I, `run_policy` returns an inspection receipt. Build the follow-up using `continuation_evidence` and `render`, request the model's next action/code, then call `continue_policy`. Inspecting with fewer clues preserves that uncertainty. The scorer for a single action leaves terminal success unclaimed until these continuations exist.

## BPD contribution maps

Use `gym.capture_local` with an adapter for the actual local checkpoint when source-provided BPD factors are available. Bind the adapter file digest, checkpoint bytes and model source before running. `validate_bpd_factors` audits the supplied W = LR + E decomposition. A component's physical contribution needs the actual module input and a declared hook consistent with the intervention site.

The v1/v2/v2b/v2c tournament arms stay pending for this world until those adapters emit their own valid native receipts. NDIF-only activations support the SAE and activation-control panels. Source factor identities and parameter access determine whether a BPD parameter map can be produced.

## Evidence to retain

Keep the exact prompt bank and its manifest, environment versions, model/tokenizer provenance, capture arrays and complete/incomplete flags. Freeze the fitted dictionary and feature-selection files before evaluation. Save all intervention arrays, delivered doses and failed gates. Complete-response scoring should include every declared case.

The report should state the number of generator roots, the shared task grammar, checkpoint identity status and every selection step. Show source validation separately from observed native effects. For a loop plot, label the physical layer and pass. Describe the recovered semantic sequence as a tested model of the computation, with the competing algorithms that remain compatible with the evidence.
