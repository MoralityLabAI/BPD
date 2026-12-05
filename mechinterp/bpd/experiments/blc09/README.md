# BLC-09: cycle consistency and inverse-table representation

## BLC-09A synthetic CPU development (executed)

64 fresh independently initialized/data-seeded roots; 320 arm fits of a tied width-16 lookup model. All arms share trace labels in both directions and training steps. The primary teacher-forced control uses the verified intermediate embedding for its return step; the cycle arm uses its own predicted embedding. Both receive the same input, destination and return labels, including the same initial forward auxiliary step. Shams shuffle the return targets. Protocol and hashes in REGISTRATION.md and FROZEN_SHA256.txt.

| Arm | Depth 3 exact /8192 | Depth 6 exact /8192 | Depth 6 roundtrip /4096 | Wrong but consistent /4096 |
|---|---:|---:|---:|---:|
| trace | 4671 | 4556 | 2280 | 230 |
| forced | 5149 | 4841 | 2434 | 210 |
| cycle | 4837 | 4763 | 2391 | 218 |
| sham1 | 4924 | 4761 | 2377 | 206 |
| sham2 | 5056 | 4878 | 2445 | 197 |

Primary effect: -0.9521484375pp; 20 wins/34 ties/10 losses; descriptive root bootstrap 95% interval [-3.8818359375,+0.72021484375]pp. Both primary arms miss competence gates (80% same-depth and 70% depth transfer). Pinned EvalMath strict preflight: REDESIGN_OR_PILOT_ONLY, 73.4375pp randomized-label sham floor. Shams are not physical native activation interventions. No confirmation roots, no tuning, no native-model or latent mechanism claim. Cycle consistency alone cannot certify correctness: e.g. returning the input in both directions meets the cycle objective while ignoring the permutation. Root arithmetic and aggregate replay passed; not independent retraining.

Reproduce in a fresh directory with torch 2.10.0+cpu and numpy 2.3.5:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python cycle.py
python preflight.py --pilot pilot.json --strict --out preflight_result.json
```
Expected strict exit 2. Fetch the planner from EvalMath commit 3c9afc089d4e3ef57b876d19952a270fe44944dc, path skills/evalmath-mechinterp-power/scripts/preflight.py, Git blob 0ff062f76f5534d9f18425f986ae3e750397f50c.

## BLC-09B inverse-table diagnostic

Represent a reverse traversal as ordinary indexed lookup through reversed inverse rows. Precomputing these rows is external solver work; this is a representation diagnostic, not evidence of a native adjoint or overall compute savings.

Four isolated arms per graph: forward; inverse_search (original rows, search instruction); inverse_indexed (reverse row order and invert each row, forward lookup instruction); indexed_repeat (exact repeat of inverse_indexed). Both reverse arms have the same target. They differ jointly in row order, representation and instruction, so their individual causal contributions are not isolated. No gold passed to model. All four share the per-request completion cap. Primary: depth 4 at cap 512, indexed minus search exact accuracy (8pp meaningful floor, 15pp hypothetical target); report failure-inclusive total tokens per correct and cap rates. Matched repeated indexed request is a behavioral repeatability surrogate. Other depths/budgets exploratory. Development graph and inverse hashes are disjoint within registry and restricted to dev buckets; no cross-campaign exclusion audit. Roots share one fixed API model; no native mechanistic inference.

Local reference: 1024/1024 requests, 128 graphs, 256 oriented graph hashes, all 1024 node roundtrips verified. Four local tests passed (inverse, resume, interruption and failure accounting). The original PR recorded the offline reference. See the hosted execution below for live results.

```sh
python -m unittest -v test_transpose.py
python transpose.py --roots 64 --depths 4 8 --caps 512 1024 --out reference
python transpose.py --backend inkling --roots 8 --depths 4 --caps 512 --max-requests 32 --out smoke
python transpose.py --backend inkling --roots 64 --depths 4 --caps 512 --max-requests 256 --out primary
python preflight.py --pilot primary/behavioral_pilot.json --strict --out primary/behavioral_preflight.json
```

Use TINKER_API_KEY from environment and the exact free Inkling-2-Mini route, via hash-pinned BLC-08 transport (blob 1d94e6f6bb9db7a02e8771c38188aa69b11e5aab at BPD f2c15414c76cd96980fc500d5fc694c9edeef6f7). If sibling source differs, extract pinned run.py and pass --transport. One writer, resume same config; request ceiling cumulative. Preserve unknown interrupted requests, malformed and capped outputs. Stop on auth, rate or transport error; no retries or paid fallback. Smoke and primary overlap by design, so do not tune on smoke or count it as independent replication. Optional complete grid: 64 roots at depths 4/8 and caps 512/1024, max 1024 calls, with its own output directory; if run after primary, treat overlapping cells as repeats. Compare matched roots only when partial. Keep all development records out of train. All historical seals remain closed.

## Hosted BLC-09B execution

The [hosted results](HOSTED_RESULTS.md) report the registered primary at
depth 4 and cap 512, along with exploratory depth and cap follow-ups.
The [evidence index](hosted_results/README.md) links raw checkpoints,
the pinned EvalMath receipt, the exact reference and the train-only
DataGoblin handoff. The BLC-09A protocol and evidence above retain their
original scope.
