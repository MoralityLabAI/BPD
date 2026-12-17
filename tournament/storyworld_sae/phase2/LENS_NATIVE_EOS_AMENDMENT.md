# LENS-CAT native competence: prospective EOS amendment

Parent: BPD PR #264 at `2e5c78320543235b84930a13f6c783d4e75a64dc`.
This is an engineering protocol change after exposed trace acquisition. The
original 128-token attempt and the corrected 2,048-token registration remain
unchanged. The seven successful exposed traces cover three independent roots;
they do not replace the separate engineering gate.

The amendment pins the existing effort-0.2 v2 registration and its six exact
engineering cases, plus all current execution-source hashes. It prospectively
removes the completion-token cap. It starts a new journal without importing
prior capped output. Every attempt has a wall-clock deadline and a fresh
supervisor/worker receipt directory. One active decoder preserves the packed
model and avoids concurrent KV caches. An interrupted case replays its entire
committed token prefix before extending it; any mismatch aborts. A case is
scored only at native EOS, with the existing exact answer parser. All six
cases must pass, irrespective of intermediate failures or pause history.
Never regenerate a difficult registered case or substitute an exposed trace.

## Owner GPU commands

Run from `tournament/storyworld_sae` with the pinned BPD checkout and the
existing pinned LoopedTransformers checkout, model shard, dense snapshot and
official metadata. Keep all private plans and journals local. If the corrected
v2 registration already exists, use it as-is. Do not generate replacement
roots. Only if the corrected registration has never been made, create it
once using `python -m phase2.native_semantic_gate register --out PLAN`.

Register before decoding (fresh amendment file, existing plan):

```sh
python -m phase2.native_competence_eos register --plan PLAN --out AMENDMENT.json
```

For a shared GPU, the alternative registration is
`--min-free-vram-gib 6 --max-cuda-reserved-mib 5120`. This is a prospective
resource choice, not a guarantee that arbitrarily long fresh traces fit.
Default startup requires 14 GiB free. Choose once and preserve the amendment.

Run under the existing supervisor, with a future timezone-aware deadline:

```sh
python -m phase2.trn08_supervisor --out ATTEMPT/supervisor.jsonl \
  --heartbeat ATTEMPT/heartbeat.json --timeout 1200 --reserve-vram-mib 768 -- \
  python -m phase2.native_competence_eos run --plan PLAN --amendment AMENDMENT.json \
  --out JOURNAL_DIR --monitor-dir ATTEMPT --lt PINNED_LT --shard SHARD \
  --snapshot DENSE_SNAPSHOT --metadata OFFICIAL_METADATA --until FUTURE_ISO_TIMESTAMP
```

Replace uppercase placeholders with local paths. Resume using the same plan,
amendment and journal directory, and a new ATTEMPT and future deadline.
The journal and identity are local; only sanitized aggregate receipts and
hashes should be shared. Exit 3 means paused/unresolved, exit 2 means all six
finished with at least one miss, exit 0 means all six finished correctly.
A supervisor termination is a separate execution outcome; do not infer a
qualification from a partial journal. Preserve every attempt.

## Verification and next gate

```sh
python -m unittest phase2.test_native_competence_eos phase2.test_native_semantic_gate phase2.test_native_trace_collection -v
```

CPU contracts exercise a synthetic 4,472-token trace, pause/reopen/replay,
mismatch rejection, EOS-only scoring, exact roster locks and resource bounds.
They do not establish native CUDA compatibility. The owner GPU run, source
replay of the actual activation journals, independent lens fitting, and causal
utility are pending. No optimizer updates, API calls or retention release are
authorized by this amendment. After engineering qualification, register fresh
independent discovery/training/calibration roots, matched frozen forward and
reversible lenses, then equal-radius task/auxiliary/shuffled-credit trials.
Read the EvalMath mechanistic-resolution skill and run its preflight with
independent root effects and matched shams before causal interpretation.
