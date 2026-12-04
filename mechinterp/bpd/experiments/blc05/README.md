# BLC permutation reasoning gym (BLC-05/06)

Dependency-free Python 3.11+ generator, exact verifier, JSONL request adapter, and development-only CPU learning studies. No network or model downloads. A case has an eight-node permutation graph, start node, equal-dose causal and nuisance swaps, and an explicit donor node at a boundary. Depth 2–4 train/dev, depth 5–6 extrapolation development. Hash partition disjointness is enforced for all base/edit graphs, with within-root deduplication. Ideal missing-layer chance is 1/8; partition conditioning and rejection may alter the empirical value. Do not count tokens, visits, or edit pairs as independent roots. Existing BPD confirmation cohorts remain sealed; this gym has no confirmation split.

## Run

From this directory:

```sh
python -m unittest -v test_gym.py
python gym.py generate --seed 780 --split depth_dev --count 128 --out cases.json
python adapter.py export --cases cases.json --jsonl requests.jsonl
# Run each request independently; retain its ID in the harness, do not expose paired siblings.
# Write predictions.jsonl, one JSON object per request: id, answer, trace (trace required for base only).
python adapter.py score --cases cases.json --jsonl predictions.jsonl
```

Each request uses zero-indexed nodes. A patch request specifies the one-indexed boundary after which the supplied donor replaces the current node. This is an explicit symbolic intervention, not a claim that a text model permits latent patching. The scorer reports exact final/trace counts, step accuracy numerator/denominator, causal and nuisance both-correct/change, patch exact, and pair recovery/corruption. All counts are raw; normalize by n, or 2n for recovery/corruption, and trace_total for trace steps. Keep graph/answer receipts and score per independent seed before paired inference. Gold labels can be generated with gym.gold; never pass gold or other pair members to the student. For training, forward intermediate labels equal inverse labels exactly. Prefix endpoint supervision is the information-matched control. The generator makes no claims of secrecy for published seeds.

## Research results (all exposed development data)

Both studies have 64 independent initialization/data roots (same task family), 256 arm fits, 12,288 training bases and 6,144 bases per evaluation split, with 1,152 distinct base/edit graph hashes per root. BLC-06 additionally pretrains each arm on 32 depth-1 permutations with all eight start nodes per root. Shared initialization, minibatch schedule, and fixed arm definitions. No external weights or paid inference. Exact same-depth / depth-transfer counts out of 6,144 each:

| Arm | BLC-05 same depth | BLC-05 transfer | BLC-06 same depth | BLC-06 transfer |
|---|---:|---:|---:|---:|
| Endpoint | 870 | 882 | 2837 | 2866 |
| Trace | 3332 | 3401 | 2820 | 2826 |
| Sham 1 | 853 | 823 | 2839 | 2858 |
| Sham 2 | 892 | 858 | 2806 | 2862 |

BLC-05 gain +40.99935pp (47 wins, 1 tie, 16 losses); descriptive root bootstrap 95% [30.43579,51.67643]pp. 31/64 trace and 1/64 endpoint roots individually meet 80% same-depth and 70% transfer thresholds. BLC-06 gain -0.65104pp (18 wins,29 ties,17 losses), descriptive interval [-1.67643,+0.30924]pp; both arms competent in the same 25 roots, each of which has 96/96 exact transfer in both arms. Both studies fail the registered aggregate competence gate. EvalMath 95/95 sham floors 94.79167pp and 9.375pp, respectively, so both return REDESIGN_OR_PILOT_ONLY. No sealed heldout; no confirmation generation. BLC-06 was designed after exposure to initial BLC-05 outcomes. The pretraining comparison uses distinct roots and is descriptive; not a paired causal estimate across studies. All roots kept. Endpoint failure is an optimization problem within this inductively structured architecture; no native transformer or adaptive-halting result.

## Structural ceiling and exact symmetry

At boundary t, P_t ... P_1(x) equals P_(t+1)^(-1) ... P_D^(-1)(y) in the appropriate reverse application order. This is an exact identity, so inverse-derived labels convey the same target as forward-prefix endpoint labels. Swapping two outputs involving the reached source changes the terminal node; a matched swap of two unreached sources preserves it. Both edit exactly two categorical rows, squared one-hot displacement 4. Substituting the causal donor node after that layer reproduces the causal answer under the unchanged suffix. These are structural facts.

The learned attention architecture admits an analytic initialization: V_i=e_i, Q=16 I on node coordinates, C=I. If correct node mass >=.99, attention logit gap >=16*.98 and the next correct mass >=1/(1+7 exp(-15.68)) > .99. Since permutations preserve mass, the correct argmax is maintained at any depth in exact real arithmetic. `structural.py` verifies 512 fresh cases and every edit/patch outcome using this analytic initialization (not training). Three stdlib regression tests and 40 isolated-request exact-solver adapter round trips passed. The structural solver and analytic parameter assignment are ceilings, not learned mechanisms.

## Replay and deployment boundary

`experiment.py` requires torch 2.10.0+cpu and numpy 2.3.5 for the recorded run. Execute in a fresh directory to avoid overwriting root receipts. `../blc06/experiment.py` repeats the follow-up with its own frozen protocol. Run the pinned EvalMath planner against generated pilot.json with `--strict --out preflight_result.json` (expected exit 2). Pin: https://github.com/MoralityLabAI/EvalMath/blob/3c9afc089d4e3ef57b876d19952a270fe44944dc/skills/evalmath-mechinterp-power/scripts/preflight.py. Git blob 0ff062f76f5534d9f18425f986ae3e750397f50c. Full raw and root audit receipts are in the run archive. Receipt replay verifies integer arithmetic, not independent retraining. Use the gym for model evaluations and trace data generation now; native activation interchange, actual loop-depth savings, and confirmation require new protocols and matched controls. No hosted CI claim for this new branch.
