# Execute one frozen tracing panel

Run these commands from the directory containing `gym/`. Native execution needs
the challenge environment and the usual NDIF credentials. Numerical planning
and dry runs use NumPy. Complete the training/calibration capture and run
`gym.analyze fit` before selecting features.

## Freeze the feature selection

Choose one semantic coordinate from the evaluator target NPZ. The example uses
`p_A_xor_C`, whose joint parity becomes identifiable at E2. `--visit`
is an actual global layer visit, such as 12, rather than an NPZ column index.

```bash
python -m gym.intervene select \
  --frozen fitted \
  --captures captures_fit/capture.npz \
  --manifest captures_fit/manifest.json \
  --targets data/evaluator/train_calibration_targets.npz \
  --target-name p_A_xor_C --feature-count 1 --visit 12 \
  --out selection-v12.json
```

The selector ranks absolute root-balanced correlations on training/calibration
cases. It binds the original fit capture, target file, visit, frozen SAE, and
source files. For a declared feature list, replace `--targets`, `--target-name`,
and `--feature-count` with `--feature-ids 7,12`. Freeze this choice before
inspecting evaluation activations or labels.

## Plan an E2 donor and E1 recipient

Capture evaluation questions after freezing the selection. Choose exact case IDs
from that public file. The pair must share its generator root, presentation,
and target query. The example variables hold those IDs.

```bash
python -m gym.intervene plan \
  --frozen fitted --selection selection-v12.json \
  --captures captures_eval/capture.npz \
  --manifest captures_eval/manifest.json \
  --questions data/public/evaluation.jsonl \
  --recipient "$E1_CASE_ID" --donor "$E2_CASE_ID" \
  --requested-l2 0.1 --minimum-retained-fraction 0.5 \
  --noise-seed 0 --out panel-v12
```

The six arms are SAE donor features, the PCA projection of the donor difference,
its projection through a frozen random subspace, transfer of the difference in
SAE reconstruction residuals, isotropic noise, and a zero-write sham. The noise
direction starts with the full donor difference norm. All five active arms are
scaled down to the minimum physically available norm or the requested norm,
whichever is smaller. The sham receives zero dose. An inadequate common dose
remains visible in `plan.json`, and execution rejects the panel.

`deltas.npz` keeps every proposed and matched edit, along with the captured donor
and recipient states. The plan binds this file, the source code, the frozen
representation, the feature selection, both capture banks, and public prompts.
The selected feature edit uses `h + (z_donor - z_clean) D` on the chosen feature
coordinates, preserving the clean reconstruction residual.

## Execute the native forwards

Use the same model ID and requested revision as the capture. Omit `--revision`
when the original capture omitted it.

```bash
python -m gym.intervene execute \
  --plan panel-v12/plan.json --out effects-v12 \
  --model-id "$MODEL_ID" --revision "$MODEL_REVISION" --dry-run

python -m gym.intervene execute \
  --plan panel-v12/plan.json --out effects-v12 \
  --model-id "$MODEL_ID" --revision "$MODEL_REVISION"
```

Each arm calls `capture_paired_edit`, which performs clean, zero-write sham,
and edited forwards. This pilot therefore requests 18 forwards for one pair
and one visit. The runner checks the tokenizer, observed revision, prompt bytes,
token sequence, read position, actual loop address, hook counts, captured-state
parity, full-vocabulary sham parity, and delivered dose after native dtype
rounding. It checks each active arm against the same common dose within 1%.

Every arm writes its clean, sham, and edited full-vocabulary distributions and
before/after states to an NPZ. `run.json` records completion and eligibility,
including failed arms. A partial run keeps `complete: false`. Native execution
has to pass against the deployed endpoint before any model-effect claim is made.

The current NDIF path has `provenance_status: remote_id_only`. Its configured
model identity does not attest deployed checkpoint bytes. A capture carrying a
local checkpoint digest requires the local adapter.

## Score the saved effects

```bash
python -m gym.intervene score \
  --run effects-v12 --out effects-v12/full-head-effects.json \
  --targets data/evaluator/evaluation_targets.npz
```

Scoring reports full-head L1 change, KL from clean to edited output, token argmax,
and delivered dose. The optional target file is opened only in this final phase;
it adds the exact recipient and donor semantic vectors as an oracle reference.
The prompts end before the response begins, so these distributions describe the
first response token. `task_action_accuracy` remains null. Scoring S/G/I actions
requires a validated answer-prefix or complete-response protocol.

The heatmap and tracing receipts can support a study of where semantic state is
decodable and which interventions change downstream output. They do not identify
a unique latent chain of thought. Layer visits share parameters in the looped
model, so the saved address includes the physical layer and invocation number.

Contract tests use synthetic states and injected fake heads; their receipts
declare `native_execution: false`.

```bash
python -m unittest discover -s gym/tests -p 'test_intervene.py' -v
```
