# INK-ATLAS-01 development preflight, 2026-12-05

**Verdict: blocked before pretrained model load.** PR #236 and the source branch resolved to `e7fca939f7aa98c86b962a142eec3e5aaa758179` at the start. The selected Cloud host exposed no full Inkling-2-Mini checkpoint or compatible frozen BPD writer factors. The host had a 16 GiB cgroup memory limit, no swap, four CPU equivalents and no visible GPU. Thinking Machines describes the official 20 GB release as mixed NVFP4/MXFP8 and recommends 32 GB or more on supported platforms. See the [local inventory](receipts/local-inventory.txt) and [official model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini).

The configured Tinker credential returned HTTP 200 for the read-only capabilities request and listed Inkling-2-Mini. The documented sampling interface exposes generated tokens and log probabilities. Its custom loss interface operates on target log probabilities. Neither exposes a hook that replaces the previous block-3 state for the twelve readers in each of the two passes. The run used zero paid API calls, zero training updates and zero Inkling weight downloads. The BPD source checkout included unrelated `.pt` blobs already tracked in Git. They were unused. See the [capability receipt](receipts/tinker-http-capabilities.json), [sampling interface](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/samplingclient/) and [custom loss interface](https://tinker-docs.thinkingmachines.ai/tinker/losses/custom/).

## Evidence

| Check | Outcome | Wall time | Peak process RSS |
| --- | --- | ---: | ---: |
| Atlas, INK-BPD-05 and pinned Transformers engineering suite | 22 passed | 4.76 s | 421.16 MiB |
| Initialized 24-layer native text continuation | Full-head zero-hook difference 0, 24 reader checks, maximum message error `2.38e-7`, two delivered chords of `0.08` | 0.33 s inside the fixture | 418.08 MiB |
| Initial 88-forward run | Source verified, checkpoint lookup failed, 0 attempted forwards | 1.92 s | 376.24 MiB |
| Conditional extension | 352-forward plan validated, 0 attempted forwards | — | — |

The installed modeling file matched Git blob `78498834e2806e83a1bb96eea5cf5447d9b1531f` at Transformers commit `046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3`. The initialized continuation used a 64-token head and three fixture forwards. Its joint edit changed the full head by a maximum of `1.40e-5`. These results exercise the measurement path. The official checkpoint manifest and its GPU or offload path remain unverified. See the [engineering tests](receipts/engineering-tests.log), [native fixture](receipts/upstream-atlas-continuation.log), [failed preflight](receipts/native-preflight.json) and both plans ([88](receipts/plan-88.json), [352](receipts/plan-352.json)).

A replay of the initialized fixture retained the three complete 64-token logit vectors, the selected basis direction, all 24 per-reader gate vectors in each hooked forward, and both delivered doses. The zero-hook and joint-edge measurements matched the original fixture summary. Classification is `engineering_fixture_replay` with zero pretrained forwards. See the [raw fixture trace](receipts/upstream-atlas-fixture-trace.json).

The authored calibration partition contains familiar expressions and the evaluation partition contains elementary factual completions. Root IDs, family IDs and prompts are disjoint. The provider's `H200kBaseChatTokenizer` verified all eight roots and all 16 labels, including the exact append-one-token condition. The runner repeats that check with the checkpoint's local Transformers tokenizer before model load. The first record of each frozen input forms the pilot. All protected cohorts stayed sealed. See the [token receipt](receipts/token-verification.json) and the [provider's model-to-tokenizer mapping](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/tokenizer_utils.py).

No pretrained source effect, cancellation spectrum, corruption or recovery outcome, control comparison, or numerical convergence estimate was measured. The candidate contrast would require a locally energetic calibration direction whose joint final-logit change is small relative to the two single-edge changes on separate development roots, with quiet-full, loud-local and three randomized directions evaluated at identical per-edge dose. Even a successful replay would identify a candidate in the tested query span. Distinguishing compensation from delayed observability would require pass-resolved causal readouts, and usefulness for revision supervision would require a downstream revision comparison. No variant was selected on evaluation outcomes. The independent task unit for this engineering protocol is a prompt root, with all signs, doses and arms within root and all roots sharing one checkpoint. EvalMath's scientific preflight needs measured independent development effects and matched sham variation. No such input exists from this run. The 95/95 sham floor and scientific resolution are unestimated. The EvalMath planner self-tests passed at `3c9afc089d4e3ef57b876d19952a270fe44944dc`.

The DataGoblin handoff contains one `preflight_only` run record, zero mechanistic observations and no training-eligible rows. The versioned JSONL carries checkpoint and factor digests when available, task partition hashes, source identity, intervention parameters and raw receipt hashes. The export uses an explicit BPD schema for ingestion. DataGoblin's existing TRM-specific importer serves a different schema. See the [revision record](receipts/mechanistic-revision.jsonl).

## Reproduction

From the BPD root, use a Python 3.12 environment. For the tested CPU engineering configuration, install PyTorch `2.11.0+cpu` and the pinned Transformers source. The provider-tokenizer check uses `tml-renderers==0.5.0`. This fixture configuration uses the PyTorch reference convolution.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
python -m pip install 'numpy==2.3.5' 'accelerate==1.16.0' 'safetensors==0.8.0' 'tml-renderers==0.5.0' \
  'git+https://github.com/huggingface/transformers.git@046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3'
cd mechinterp/bpd/experiments/inkling_routing
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest test_causal_atlas_native test_pretrained_dev_source \
  test_pretrained_message_hook test_pretrained_upstream_module -v
python -c 'import json; from test_pretrained_upstream_module import capture_atlas_fixture_trace; print(json.dumps(capture_atlas_fixture_trace(), indent=2, allow_nan=False))' > /tmp/ink-atlas01-fixture-trace.json
python atlas01_development/check_tokens.py
```

Prepare the pilot inputs and reproduce the failed preflight in a fresh output directory. The zero hash is only a sentinel for this absent-checkpoint reproduction.

```sh
work=$(mktemp -d)
head -n 1 atlas01_development/calibration.jsonl > "$work/calibration-pilot.jsonl"
head -n 1 atlas01_development/evaluation.jsonl > "$work/evaluation-pilot.jsonl"
unset_checkpoint_hash=$(printf '%064d' 0)
python causal_atlas_native.py --model-dir "$work/unavailable-checkpoint" \
  --checkpoint-sha256 "$unset_checkpoint_hash" --calibration "$work/calibration-pilot.jsonl" \
  --evaluation "$work/evaluation-pilot.jsonl" --out "$work/native-preflight.json" --max-forwards 88 --plan-only
python causal_atlas_native.py --model-dir "$work/unavailable-checkpoint" \
  --checkpoint-sha256 "$unset_checkpoint_hash" --calibration "$work/calibration-pilot.jsonl" \
  --evaluation "$work/evaluation-pilot.jsonl" --out "$work/native-preflight.json" --max-forwards 88
python export_atlas_revision.py --report "$work/native-preflight.json" --out "$work/preflight-revision.jsonl"
```

On a compatible compute host, set `MODEL_DIR` to the existing full checkpoint and `CHECKPOINT_SHA256` to its independently trusted manifest digest. This command prints the observed local digest for comparison.

```sh
python -c 'import sys; from pathlib import Path; from run_pretrained_dev import checkpoint_manifest; print(checkpoint_manifest(Path(sys.argv[1]))["sha256"])' "$MODEL_DIR"
python causal_atlas_native.py --model-dir "$MODEL_DIR" --checkpoint-sha256 "$CHECKPOINT_SHA256" \
  --calibration "$work/calibration-pilot.jsonl" --evaluation "$work/evaluation-pilot.jsonl" \
  --out "$work/pilot.json" --max-forwards 88
python export_atlas_revision.py --report "$work/pilot.json" --out "$work/pilot-revision.jsonl"
```

Run the full development roster only following `DEVELOPMENT_ENGINEERING_ONLY` and 88 completed pilot forwards. The four-root calibration computes a new direction over the full calibration partition. The extension reuses the pilot roots and is exposed development evidence.

```sh
python -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if r["status"]=="DEVELOPMENT_ENGINEERING_ONLY" and r["forwards_completed"]==88 else 1)' "$work/pilot.json" &&
python causal_atlas_native.py --model-dir "$MODEL_DIR" --checkpoint-sha256 "$CHECKPOINT_SHA256" \
  --calibration atlas01_development/calibration.jsonl --evaluation atlas01_development/evaluation.jsonl \
  --out "$work/extended.json" --max-forwards 352
python export_atlas_revision.py --report "$work/extended.json" --out "$work/extended-revision.jsonl"
```
