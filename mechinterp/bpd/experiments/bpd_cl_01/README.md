# BPD-CL-01 operator handoff

The completed [native Stage 0 replay](STAGE0.md) recovered 161 verified dense solves when the cap increased from 384 to 1,536. All 207 capped prefixes and 12 stratified EOS controls matched exactly. Paired outcomes, per-family latency and artifact hashes are linked from the report.

Read PROTOCOL.md before fitting. This standalone reference scores a 96-world development pilot only. It does not contain native weights, real activation receipts, native fitting, sealed generators or a release decision.

## Local and CI commands

From the repository root:

```sh
python mechinterp/bpd/experiments/bpd_cl_01/reference.py --self-test
python mechinterp/bpd/experiments/bpd_cl_01/reference.py
python mechinterp/bpd/experiments/bpd_cl_01/reference.py --pilot-jsonl /operator/path/pilot.jsonl
```

The second command produces fabricated predictions to exercise accounting; its accuracies carry no scientific evidence. The last command requires exactly 96 worlds and refuses confirmation-labelled input.

Each JSONL row has stage "pilot", visit 29, position "last_prompt", family, a canonical world object (including family), world_id (SHA-256 of the sorted compact JSON), and variants. Each variant has a unique id within its world, an integer target, target_token_id (null if unavailable), and predictions keyed by bpd, svd, affine. Every prediction records token_id and decoded integer value (null if malformed). Unrepresentable targets stay in the denominator and score zero in all three arms. Other controls and raw vocabulary rankings belong in separate native receipts. The producer must verify canonicalization against latent task semantics, tokenizer decoding, tied maximum-logit selection and true visit/position provenance; hashes alone cannot establish these properties. Run check_splits on actual canonical manifests before model fitting. The reference does not enforce custody of private worlds.

The design sensitivity uses a stratified paired covariance estimate and Gaussian sampling at an assumed +10-point effect in each contrast. Normal lower bounds and simulated power are diagnostic only, sensitive to small pilot strata and zero observed variance. A fresh frozen confirmatory plan must preflight uncertainty and clustering; this script cannot release confirmation.

## Native operator tasks

1. Locate the original 768 dense receipts and 207 capped trajectories; pin checkpoint, runner, tokenizer and source commits. Replay at cap 1536 and verify exact 384-token prefixes. If an artifact or native checkpoint is missing, record its precise path and stop that stage.
2. Resolve native query-factor optimizer, single-residual bridge and writer-reader hooks; preflight rank-eight masked rollout and visit 29, with native parity. Create fresh disjoint fit, tune and 96-world pilot manifests. Freeze seed 151 and controls before evaluation; no competition submissions.
3. Fit seeds 151/163/167 with 0/8/32 update receipts. Export primary pilot JSONL and other controls; run reference scorer. Use the measured paired covariance and compute budget to preflight the joint confirmation design only if both point gains meet +5 points.
4. Run Stage 2 and Stage 3 in protocol order only when their gates permit; compare against matched additional-objective control and ordinary continuation. Export train-only verified targets to DataGoblin with source pins. Never use unopened confirmation material to select any parameter.

Local CPU reference: 5/5 unittest cases passed; source blob 9302934a54c6598124ab6619a8066b5a5413b1b4 was checked against the tested file. Hosted CI is separate. No real Inkling inference or optimizer step is claimed.

## Stage 0 replay accounting

Generate the replay manifest before inference:

```sh
python mechinterp/bpd/experiments/bpd_cl_01/cap_replay.py --original original.jsonl > replay_manifest.json
python mechinterp/bpd/experiments/bpd_cl_01/cap_replay.py --original original.jsonl --replay replay.jsonl > replay_audit.json
```

Each row contains root_id, family, prompt_sha256, checkpoint_sha256, tokenizer_sha256, runner_sha256, decode_config (including do_sample=false), max_new_tokens, generated_token_ids (generated portion only), stop_reason (eos/cap), target and parsed_final (integer or null). Bind these to the actual artifacts; keep identical prompt and decoding settings apart from max_new_tokens. Preserve the original parser and independent verifier, and archive their source pins. The auditor verifies receipt consistency, not model inference, parser correctness, hash authenticity or runtime; archive measured latency separately. Original receipts must contain 768 distinct roots, 207 capped traces and exactly three correct-at-cap results. If source counts differ, investigate before adapting the manifest. Every cap event is included, plus up to two deterministic EOS controls per family, selected by salted SHA-256 ordering of the original root IDs. Missing EOS strata are reported. Full EOS output, parsed result and termination must match. The original 384-token prefix must match exactly on every capped replay.

Completed correct, wrong, malformed, still-capped and correct-at-cap counts remain separate. Both recovery and corruption are reported; the overall accuracy uses all 768 assigned roots. The synthetic tests exercise these invariants only. Local replay accounting tests: 5/5 passed, blob 5577a7ca95dbc95c02811192dc857231dc749765 matched the tested file. The native replay also passed this auditor against the recovered original token journals. [Native Stage 0 evidence](STAGE0.md)
