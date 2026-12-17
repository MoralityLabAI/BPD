# BLC-07: isolated forward/reverse model harness

Development only. This adapter extends the BLC-05 exact permutation gym. It is a text-model behavior benchmark and verified chat-SFT export, not a native activation intervention. No checkpoints or external services are downloaded. All seven requests are isolated; the request ID, paired sibling, arm name, root and gold label stay in the harness. Reverse intentionally receives the terminal node, but not the start; forward receives the start, but not the terminal node. Meet requests receive both endpoints and a boundary; compatible and incompatible endpoints are balanced. Compatibility is not disclosed. In the incompatible arm the wrong target is chosen by a deterministic hash offset. A patch is an explicit symbolic state substitution. Graph permutations are zero-indexed; boundaries count applied rows.

## Run

From this directory, with the sibling `../blc05/gym.py` available:

```sh
python -m unittest -v test_runner.py
python runner.py --seed 202612050700 --roots 64 --count 8 --split depth_dev --max-requests 3584 --out reference
python runner.py --seed 202612050900 --roots 32 --count 8 --split dev --max-requests 1792 --out same_depth
python runner.py --mode export-train --seed 202612050800 --roots 16 --count 32 --split train --max-requests 3584 --out train
```

For Inkling-2-Mini, first start your existing local OpenAI-compatible inference service. Use the exact served model identifier. No authentication required by this loopback-only adapter; no proxy or redirect. Run a small smoke before a longer pilot:

```sh
python runner.py --mode local --url http://127.0.0.1:8000/v1/chat/completions --model YOUR_SERVED_MODEL_ID --seed 202612050999 --roots 1 --count 8 --split depth_dev --max-requests 56 --max-tokens 256 --out inkling_smoke
```

The output directory must not exist. Each request contains one user message, temperature zero, bounded response tokens, no conversation history. No automatic retry. Invalid JSON, wrong keys/types, timeout, and server errors remain in the denominators; errors do not count as recovered or corrupted answers. Usage totals include only reported tokens; they do not measure loop depth. Pair-level forward/reverse consistency compares the intermediate trace, and agreement with a wrong trace or answer is counted separately. All manifest data are exposed development data. Private requests contain gold; do not send these files wholesale to models. Use training `sft.jsonl` (standard messages format plus group/split/arm metadata) for data ingestion after schema conversion if needed; do not train on evaluation manifests. DataGoblin import is not exercised. The runner does not ship an inference service.

## Results and evidence limits

Offline CPU exact-reference replay: 64 depth-transfer generator roots × 8 cases = 512 graphs, 32 same-depth generator roots × 8 cases = 256 graphs. All 5,376 requests correct; 768/768 complete forward/reverse pairs and compatible/incompatible meet pairs; 768/768 causal changes and zero nuisance changes. Structural labels cross-checked via independent solver implementation. 16 train generator roots × 32 cases = 512 graphs and 3,584 exact SFT messages records. All 3,840 base/edit graph hashes are unique within their split and across these three exports. All six unittest methods pass, including 56 in-process mock HTTP requests with usage accounting, malformed-response failure retention, false-agreement detection, and disjoint partition tests. No actual native or hosted model calls, no model training, no mechanistic effect or power claim. Generator roots are not independent trained model roots. No sealed confirmation cohort. The local runtime had no mounted native checkpoint or live model service. The reference and mock transport results are ceilings and plumbing tests only.

For subsequent science, freeze a model/checkpoint and a root-level primary contrast against a matched control with the same inference/label budget. For causal claims follow BPD AGENTS.md, calibrate physically matched sham variation on independent development units using the pinned EvalMath preflight; the exact solver is not an effect pilot. Model-specific hidden-state access and physical displacement accounting are needed for true latent patches. No existing confirmation cohort may be used. The forward/reverse relation is exact under bijections; inverse prompts expose task labels as inputs, so compare training benefits against information-matched prefix supervision, not a forward task with less information.

## Hosted Inkling development campaign

See the [protocol](CAMPAIGN.md), [results](HOSTED_RESULTS.md), and
[evidence archive](hosted_results/README.md) for the follow-up on the
official free Tinker endpoint. The commands above reproduce the original
structural reference and loopback harness.
