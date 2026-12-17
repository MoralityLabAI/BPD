# Native capture and intervention contract

`capture_ndif.py` implements the official nnsight 0.8 repeated-module API. Its
native execution remains unverified until it runs against the user's deployed
Inkling endpoint. Local contract tests exercise schemas and numerical audits.

## Capture the public questions

Run from the package root containing `gym/`. Use the challenge's locked Python
environment, which supplies nnsight, transformers and torch. Supply credentials
through the endpoint's usual `NDIF_API_KEY`, `NDIF_HOST` and `HF_TOKEN`
environment variables. Keep credential values outside scripts and receipts.

```bash
python -m gym.capture_ndif --questions public-fit.jsonl --out captures/fit --dry-run
python -m gym.capture_ndif --questions public-fit.jsonl --out captures/fit --model-id "$MODEL_ID"
python -m gym.capture_ndif --questions public-evaluation.jsonl --out captures/evaluation --model-id "$MODEL_ID"
```

Execute the evaluation capture after the SAE, probe and feature-selection
artifacts have been frozen. The fit file contains train/calibration roots. The
evaluation file contains evaluation roots. Preserve root assignments across
every presentation, clue stage and counterfactual variant.

Public JSONL fields are `case_id`, `root_id`, `split`, `model_input`,
`presentation`, `evidence_stage`, `target_query`. The first four are required.
Unknown fields fail validation, which catches accidental oracle/answer columns.
The runner sends only token IDs made from `model_input` to the model. It uses
`add_special_tokens=False`, refuses overlong prompts without truncation, and
reads the last prompt token before any answer is generated. Public question
authors are responsible for ensuring the prompt itself contains no answer key.

`--visits` accepts ascending visit IDs. The default is
`12,17,24,29,36,41,42,44,46,47`. Visit addresses derive from actual
`model.config.text_config`, using `num_hidden_layers`, `loop_layer_index_start`,
`loop_layer_index_end` and `loop_num_passes`. Inkling's 24 physical layers with
layers 6 through 17 repeated three times produce 48 visits. Visits 12, 24 and 36
read physical layer 12 at passes 0, 1 and 2. All hooks read layer inputs.

Each NDIF request contains at most `--batch-size 8` prompts. Successful batches
write a checkpoint; `complete` becomes true only when every public case has
returned. A failed session leaves previous successful batches available with an
explicit incomplete status. Resume by recapturing into a fresh run directory;
the current runner has no automatic deduplication/resume protocol.

## Files and provenance

`capture.npz` stores float32 `activations[cases, visits, hidden]`, per-visit
top-token IDs/probabilities, and final output top-token IDs/probabilities. These
probabilities use the full vocabulary softmax denominator. Optional
`--score-token-ids 123,456` stores probabilities for that same publicly chosen
token set for every case. Choose token IDs before consulting the oracle. Scores
are single-token readouts. Multi-token answer scoring needs a separate teacher
forcing protocol and should never be inferred from first-token rank alone.

`manifest.json` uses `swl01/activation-capture/v1`. It records row identity,
generator root, split, presentation, evidence stage, target query, prompt and
token-sequence SHA256, read position, visit addresses, source SHA256, tokenizer
fingerprint, package versions, native activation dtypes and capture SHA256.
Source hashing covers this adapter file. Model and tokenizer provenance also
include the requested revision and any commit exposed by model configuration.

NDIF does not expose checkpoint tensors for direct inspection. Consequently
`checkpoint_sha256` is null, `provenance_status` is `remote_id_only`, and
`qualification_status` is `checkpoint_identity_unverified`. The requested model
ID and an observed configuration revision do not prove the exact bytes deployed
on the server. Such captures support qualified diagnostic analysis. Claims that
require identical checkpoint bytes need independent endpoint attestation or a
local checkpoint with a verified hash. `bpd_weight_maps.status` is `unavailable`
for this remote runner.

Oracle targets stay in evaluator-owned files, joined by case ID after capture.
This runner rejects a `targets` array in its own output writer. The SAE analyzer
accepts a separate target NPZ containing `case_ids`, `targets` and `target_names`.

## Native causal tracing

`capture_paired_edit(model, token_ids, physical_layer=..., invocation=...,
delta=..., score_token_ids=...)` is a callable NDIF entry point. Obtain a finite
physical residual delta from `gym.trace` and freeze its source case, visit,
feature set and matching dose. This function performs clean, zero-delta sham
and edited forwards, adds the delta to the final prompt position at precisely
one invocation, and retains the before/after activation values. It reports the
delivered dose after dtype conversion and full-vocabulary sham/readout changes.
The default sham tolerance is 1e-6 in probability units. A failed parity or dose
audit must exclude the scientific comparison and remain visible in receipts.

The function returns tensors and small metadata; callers bind these to the case
and prompt hashes in their edit plan and save a receipt. The baseline capture
CLI does not itself select features or execute an intervention sweep.

An invocation edit changes `h` to `h + delta` at one particular call. A
persistent shared-weight edit changes every later use of that physical weight.
These experiments require separate result labels and exposure counts. The
paired runner deliberately accepts only `activation_at_invocation`; a future
persistent-weight adapter must restore the full checkpoint between arms and
enumerate every affected call.

## Local checkpoint and BPD bridge

`capture_local.py` loads a user-supplied adapter whose file SHA256 matches
`--adapter-sha256`. The adapter exports:

```python
def describe():
    return {
        "model_id": "actual/checkpoint-id",
        "implementation": "actual implementation identifier",
        "checkpoint_sha256": "<verified checkpoint byte digest>",
        "tokenizer_sha256": "<verified tokenizer digest>",
        "model_source_sha256": "<verified model code digest>",
        "hook_convention": "layer_input",
        "capabilities": ["activation_at_invocation"],
        "hidden_size": 2048,  # replace with the loaded model's actual width
    }

def run_case(model_input, intervention=None):
    # Tokenize the public prompt, run the actual checkpoint, and return:
    return {
        "probabilities": full_vocabulary_probabilities,
        "probability_scope": "full_vocabulary",
        "read_position": final_prompt_token_index,
        "native_dtype": str(actual_activation.dtype),
        "activation_before": actual_before_vector,
        "activation_after": actual_after_vector,
        "hook_events": [{"physical_layer": layer, "pass": invocation,
                         "hook": "layer_input", "edited": True}],
    }
```

For a clean call, `intervention=None`, and `hook_events` contains no edit.
Reset model state and disable sampling/dropout between paired forwards. A sham
still installs one zero-delta write, so the hook must report it. Hash verification
binds the callback source. The callback remains responsible for computing honest
checkpoint identity from files it loaded; a syntactically valid identity string
alone does not establish provenance.

The JSONL edit plan contains `edit_id`, `case_id`, `prompt_sha256`, `visit`,
`physical_layer`, `pass`, `hook`, `kind="activation_at_invocation"`, and a finite
`delta` array. `run_paired` checks prompt binding, one delivered write, equal
read positions, full-head sham parity and actual delivered L2 dose. It writes
each full output distribution and physical delta to NPZ, then records hashes in
`edit-receipts.jsonl`. Oracle outcome scores can be computed later from these
stored distributions. Comparing several arms also requires the matched-dose
eligibility check implemented in `gym.trace.matched_deltas`.

```bash
python -m gym.capture_local --adapter native_adapter.py \
  --adapter-sha256 "$ADAPTER_SHA256" --questions public-evaluation.jsonl \
  --edits frozen-edits.jsonl --out interventions/run-001 --dry-run
```

`validate_bpd_factors` checks actual supplied `W = left @ right + residual`,
weight bytes and declared factor/checkpoint/source provenance. The
`weight_sha256` covers C-contiguous bytes in the supplied native NumPy dtype;
the receipt also records dtype and shape. Supply factors from the exact BPD
implementation under review. This bridge does not derive BPD factors from SAE
features. It does not read remote weights or run a local checkpoint by itself.

## Official implementation sources

The API follows these sources read during implementation:

- [nnsight skill](https://github.com/ndif-team/skills/blob/main/plugins/nnsight/skills/nnsight/SKILL.md), blob `b4cc02c32dfadb12e220e8eb616c4c5655ccdf43`.
- [Remote execution guide](https://github.com/ndif-team/skills/blob/main/plugins/nnsight/skills/nnsight/references/remote.md).
- [Repeated-module and input guide](https://github.com/ndif-team/skills/blob/main/plugins/nnsight/skills/nnsight/references/access-and-modify.md).
- [Activation-patching guide](https://github.com/ndif-team/skills/blob/main/plugins/nnsight/skills/nnsight/references/activation-patching.md).
- [Official challenge runner](https://github.com/ndif-team/looped-lens-challenge/blob/main/submission/main.py), blob `d2f95f257717a844d30a6151a426e94a89ade835`.
- [Official lens and visit mapping](https://github.com/ndif-team/looped-lens-challenge/blob/main/submission/lenses.py), blob `3796810480b0bba546efc059990124077b7208c2`.

Run contract checks with `python -m unittest discover -s gym/tests -p 'test_capture_contract.py' -v`.
