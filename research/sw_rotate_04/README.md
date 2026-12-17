# SW-ROTATE-04 | nonlinear conventions and noisy reports

**REDESIGN_OR_PILOT_ONLY.** Development-only follow-up to [SW-ROTATE-03](https://github.com/MoralityLabAI/BPD/tree/d44d17f7aaf07f233ec6ac05220bd1263a4cf6eb/research/sw_rotate_03). Registration committed at c18379d626c8d5319d38836a1e0ea5c4fb7ce607 before sampling development roots; runner at d31dbbde4298227c6a47aacbcbd59aa4c0b461e0. Exact structural exploration of noise and budget preceded registration, with primary contrast selected from the exposed diagnostic. This is a known-family finite coordination adaptation of ROTATE, not a neural model experiment or independent task-family replication.

## Structural diagnostic

32 hidden five-bit rules (two evaluation-relevant, three nuisance), one private binary partner convention, nonlinear test functions including AND and OR, noisy demo and target feedback at independent 1/16 flip probability. True reward is private. Public debt updates from reported success. A lock costs a turn and repair clears debt. All arms use the same Bayesian learner and know the public evaluation cue distribution and model family; no realized hidden rule is given to selector/learner. Test decision cues never appear in training. All 32 full normal training observation-law signatures are distinct. 256 channel-law normalization checks and 17 posterior-predictive mixture checks passed. Exact integer weight arithmetic with floating-point probability aggregation; no claim of a formal rational proof of all numerical operations. Every one of 37,376 structurally reachable known-rule state values agreed with exhaustive latent/noise recursion within 1e-10. All eight normal candidates pass the .8 statewise gate; all sixteen fragile candidates fail. The hard gate therefore removes the whole fragile class, including recoverable locks. A witness in summary.json shows a correct action reported as a failure, next-turn lock, repair, then correct unblocked action. Recoverability is exact for that witness, not universal across states.

| Normal curriculum | One episode expected reward | Two episodes |
|---|---:|---:|
| Prior (zero episodes) | 70.0521% | 70.0521% |
| Fixed diverse cycle | 80.8136% | 86.9381% |
| Uniform normal | 80.8136% | 86.5629% |
| Entropy greedy | 78.0707% | 87.9744% |
| Task-directed greedy | 89.1949% | 92.8051% |
| Optimal remaining-budget posterior planner | 89.1949% | 92.8051% |
| Best fixed nonadaptive schedule | 89.1949% | 92.8051% |

Expected primary T-I gap 11.1242 pp at one episode, 4.8307 pp at two. The two-episode task-optimal greedy, lookahead and best fixed schedule [0,1] tie in expectation within numerical tolerance. A single task-directed first action (structure 0) is uniquely optimal; tie-order shams are inert. The first-episode task objective reduces nuisance learning rather than improving adaptivity. Information gain uses entropy over all world bits; target-aware selection exploits the known evaluation distribution. Noise and budget choices were design-selected, not independent of these exact diagnostic results.

## Development

64 procedural roots 47001..47064. Each arm receives one demo and three feedback decisions per episode; two episodes are repeated measures on the same roots. The primary readout is conditional expected heldout reward after episode one, evaluated across the four test structures, two private types and all noisy signal prefixes; denominator 98304. It is not an observed 98,304-trial accuracy per root. One world seed is the analysis unit. All 12 arms, posterior states, observations, and exact numerators preserved. Shared true world, latent/noise draws, and selection schedule across arms. Candidate scoring is sample-dose matched, not runtime matched.

| Arm | One episode % | Two episodes % | Fragile selections (2 ep; /128) | Blocked turns (2 ep; /384) |
|---|---:|---:|---:|---:|
| A random all | 79.8349 | 86.5765 | 78 | 28 |
| B fixed diverse | 82.8285 | 89.7121 | 0 | 0 |
| C initial regret | 77.5935 | 85.3983 | 128 | 96 |
| E soft ROTATE | 78.9761 | 91.5839 | 0 | 0 |
| F hard ROTATE | 78.9761 | 91.5839 | 0 | 0 |
| R random eligible | 79.9488 | 87.0641 | 0 | 0 |
| I entropy | 78.9761 | 89.0038 | 0 | 0 |
| T task-directed | 89.0001 | 93.9551 | 0 | 0 |
| O optimal lookahead | 89.0780 | 94.0202 | 0 | 0 |
| X optimized fixed | 89.0001 | 93.9551 | 0 | 0 |
| T1 tie-order sham | 89.0001 | 93.9551 | 0 | 0 |
| T2 tie-order sham | 89.0001 | 93.9551 | 0 | 0 |

Registered contrasts (pp; win/tie/loss roots): primary T-I@1 +10.0239 (54/3/7); T-I@2 +4.9513 (57/0/7); O-T@2 +0.0651 (11/50/3); F-E@1 0 (0/64/0); T-R@1 +9.0513 (45/12/7); T-F@1 +10.0239 (54/3/7); O-X@2 +0.0651 (11/50/3); I-R@1 -0.9727 (23/13/28). Descriptive paired contrasts only; no equivalence or confirmation inference. E and F chose identical curricula on this roster, and both had zero blocks. T and X chose the same fixed schedule in every root; slight observed O-X difference reflects different order and paired noisy draws, not greater exact expected return. At episode two, entropy I has mean posterior entropy 1.8198 bits versus T 3.2931, yet lower task reward. The result isolates task-relevant experience choice in this specified model, with a public target distribution and specialized solver. It does not establish an improvement in native looped-transformer learning or adaptive multi-step planning.

## Preflight and replay

Pinned EvalMath source blob 0ff062f76f5534d9f18425f986ae3e750397f50c, SHA-256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494. Python 3.13.5 ran the exact source with --strict; exit 2. Direct raw GitHub download failed (DNS resolution); source was transcribed from connector response and its blob hash checked. First transcription differed by a newline; corrected to exact upstream blob, strict output identical. Local reconstructed pilot blob 434127ae0fdc7a863543387470c49879a3ae8c37 matched remote, SHA-256 412fdb199a3a18501564168f451f4776a1ca30939e82baccdcd59c2c840599e4. Output SHA-256 fdd4c93d1fe6994aa83334c749fca833740ce9ddc16c6c71d23bc3b4a97350a2. Observed primary mean 10.0239 pp, root sigma 13.9794 pp. Both matched tie shams zero at every root; nominal 95/95 bound zero at rank 64 under independence. Inert shams do not calibrate meaningful task-selection or observation-noise variation. Scientific floor 8 pp; planning target 15 pp; readout step 1/98304; eight comparisons; hypothetical MDE 14.2488 pp at 64 worlds; approximately 52 worlds for 80% power at the target, conditional on assumptions. Development readout exposed and root independence unaudited; no sealed cohort accessed or generated.

Full JS isolate run and immediate replay produced byte-identical serialized receipts. Standalone Node cross-host replay and hosted CI unverified. No native model, external weights, GPU, or QPU.

Replay commands:
```sh
sha256sum -c SHA256SUMS
node run.cjs > replay.json
node verify_replay.cjs replay.json
python preflight.py --pilot pilot.json --strict --out replay-preflight.json
# Exit 2 expected; compare:
cmp PREFLIGHT.json replay-preflight.json
```

## Next unresolved decision: SW-ROTATE-05

Use exact finite posterior teacher for a genuinely adaptive task: randomize publicly revealed downstream task weights or introduce context-dependent observation costs where the optimal second query depends on first-episode outcomes. Require exact positive adaptive-vs-best-fixed expectation gap before generating new roots; preserve a strong fixed oracle, information gain and soft/hard regret comparisons. Define a recovery gate permitting useful repair within a registered horizon (rather than excluding all fragile styles), compare against matched feasibility and dose controls, and use non-inert observation/selection shams with independent calibration. Only after identifying an achievable adaptive gap should a small recurrent learner be trained on exported teacher histories, with matched feedback and recurrent-compute budgets. Reserve external task-family transfer and confirmation for a separate registered release.
