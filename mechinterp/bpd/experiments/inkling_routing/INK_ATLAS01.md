# INK-ATLAS-01: native Inkling cross-loop read-edge interference

Source-pinned engineering integration with the existing INK-BPD-05 offline
loader and its verified native reader equations. It is independent of the
CA-01..03 stacked branches; no earlier result or sealed cohort is changed.
No pretrained run is claimed by this source-only PR.

## Physical object

The two eligible intervention sites are the previous block-3 state read by
the twelve Q/K/V/MoE readers at cross-loop passes 1 and 2. This is a read-edge
state intervention; it does not edit shared weights, or constitute twelve
independent interventions. The same raw state must recur unchanged across
the twelve calls within a pass; fail closed otherwise. One tangent edit is
computed and reused for all twelve readers, with 24/24 native message
equation parity checks and full-vocabulary zero-hook parity. All native
continuation executes with use_cache=False.

Basis: orthonormal span of four query vectors at reader index 11 by default.
These are reader-space directions, not discovered BPD semantic components.
Alternatively provide 2..4 externally captured writer directions, row-wise
[rank,2304] NumPy .npy file, with expected SHA256 and separately documented
factor provenance (`--basis-provenance`). The provenance JSON binds
`checkpoint_sha256`, `basis_sha256`, `state_space` (`previous_block3_raw`),
`frozen` (`true`) and a `source` reference for the writer capture. Verify the
underlying capture before supplying it. Reject dependent directions. The source is pinned to
HF Transformers 046bdb8 via the original INK-BPD-05 source blob check.
Checkpoint architecture and manifest hash are enforced.

## Calibration and replay

Each root gets a clean and zero-hook full-head forward. For every basis
direction and each of pass 1, pass 2, and both, use signed relative tangent
steps .02 and .01. The infinitesimal edit is radius times the tangent
projection of the unit direction, linear in the coefficients at zero.
The joint perturbation independently executes both read edges, accounting
for changed pass-2 input after a pass-1 edit. At a fixed clean input, the
first derivative is the sum of the two single-edge derivatives. Normalize
centered final logits by clean RMS per root, retaining full vocabulary.
Compute H_local, H_full, H_cross and independently measured joint Gram.
Reject source resolution if two-dose convergence or tied-sum relative
error exceeds .05 on any calibration root. Keep partial source receipts.

Average matrices over explicit development calibration roots only.
Minimize H_full relative to H_local plus .01 mean-local ridge; choose
lowest eigenmode with local energy >=10% average local eigenvalue.
Skip evaluation if no source mode clears the energy gate.
Compare the frozen direction with quiet-full and loud-local eigenvectors
and three isotropic directions from the same physical span. For every
evaluation root replay both signs at each single/joint site, exact .08
relative chord preserving the read-state norm. Equal displacement is
per active read edge; a joint edit has two doses and the second state's
radius may differ after the first. Report delivered state displacement,
full-head task correctness, restricted label margin, and finite
local/joint readout energy. These are descriptive diagnostics, no
effect-size claim or statistical test. A small full/local ratio is a
candidate cancellation direction in the observed span, not evidence of
a semantic dark fiber or a specific hidden algorithm. One checkpoint and
<=4 task roots cannot calibrate a 95/95 sham tolerance bound. All prior
confirmation sets stay sealed. Before a scientific pilot use the BPD
AGENTS.md EvalMath protocol with fresh independent development effects
and physical sham variation.

## Local-only runbook

Requires the official full local checkpoint, compatible PyTorch >=2.6,
pinned Transformers installation, memory/offload sufficient for native
hooks, and explicitly separate UTF-8 JSONL development tasks conforming
to INK-BPD-05. Use root IDs and prompts from disjoint development source
partitions; the script checks exact duplicates, not semantic independence.
No remote API or GGUF inference compatibility assumed.

First compute the local manifest SHA256 using the existing helper:
```sh
cd mechinterp/bpd/experiments/inkling_routing
python -c "from pathlib import Path; from run_pretrained_dev import checkpoint_manifest; print(checkpoint_manifest(Path('/local/Inkling-2-Mini'))['sha256'])"
```
Then plan (no model load or execution):
```sh
python causal_atlas_native.py --model-dir /local/Inkling-2-Mini \
  --checkpoint-sha256 EXPECTED_HASH --calibration /local/dev-cal.jsonl \
  --evaluation /local/dev-eval.jsonl --out /local/ink-atlas01.json \
  --max-forwards 88 --plan-only
```
Remove --plan-only to execute. Start with one calibration and one evaluation
root; four directions cost 50 calibration + 38 evaluation forwards (88).
Explicit forward cap required; maximum four roots per partition. Source
failure stops before evaluation; checkpoints are never downloaded.
The report is updated atomically at root boundaries. The adjacent
`.forwards.jsonl` journal records each attempted forward and the delivered
dose and task outcome for completed forwards. Use a fresh output filename
per attempt. Completion and failure receipts include runtime and process
RSS, with per-device CUDA allocator peaks where applicable. CI exercises the
atlas on an initialized upstream text continuation without checkpoint weights.

```sh
python -m unittest test_causal_atlas_native -v
```

See [the development preflight and reproduction commands](atlas01_development/RESULTS.md).
