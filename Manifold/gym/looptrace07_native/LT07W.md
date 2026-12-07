# LT-07W: native portability handoff

The CPU architecture fixtures are complete through LT-07V. Do not
expand the fixture matrix in lieu of native evidence. The two registered
native checkpoints, if locally available, are the remaining prerequisite.
LT-08/Terra is a separate branch; do not change it here.

Run from repository root with Python, numpy, torch, psutil and scipy in
the existing environment. The harness never downloads checkpoints.
Cache-only inventory (default, no native execution):

    python -m Manifold.gym.looptrace07_native.native_portability_run --out OUT

It checks explicit HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE, HF_HOME,
XDG_CACHE_HOME, and the standard home cache. An additional existing hub
cache may be supplied with --cache-dir. Alternatively pass each model's
explicit file path (quotes are useful on Windows):

    python -m Manifold.gym.looptrace07_native.native_portability_run --out OUT --checkpoint "gaoxin492=PATH_TO_STEP_21700" --checkpoint "yagizdevre=PATH_TO_MODEL_PT"

Both expected SHA-256 values are in LT07S_REGISTRATION.json. Every matching
candidate is byte-identical to its registered artifact; the harness takes
the first verified path. A missing or mismatched explicit path blocks
rather than searching alternatives. Cache discovery does not establish
model training independence.

Once both files and dependencies are available, use the same command
with --execute. It runs only the existing S/V registrations, 32 monitor
model/board cases and eight precision model/board/mode cases. Optional
--stage monitor or --stage precision restricts the existing matrix.
Each case uses the historical 25-second/6-GiB sampled process-tree
supervisor and logs the child exit code; the supervisor process exit
alone is not accepted. The code verifies checkpoint bytes before each
child process. The execution lock pins source hashes, Python environment
and checkpoint identities. No model weights or GPU work are scheduled.

On resume, retain complete receipts and re-audit the whole admitted
matrix. A partial, failed, or mismatched case is preserved, not
overwritten or silently retried. Repair in a separate output directory
with a documented source amendment. Final full replay checks are
required even if every child receipt appears complete. Raw outputs
may be sizable; 4 GiB free is a conservative minimum guard, not a
guarantee of disk usage. No background work or paid APIs.

Return actual receipts or exact missing cache/hash/dependency blockers.
The same two model files and reused boards cannot establish independent
checkpoint-family generalization or operational safety. No threshold
optimization, new root generation, confirmation, or changed EvalMath
verdict. Do not merge this research draft based only on fixture tests.
