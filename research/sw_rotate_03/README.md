# SW-ROTATE-03 | bridge curriculum and finite-budget posterior planning

**REDESIGN_OR_PILOT_ONLY.** Original finite-game adaptation of ROTATE v5, following [SW-ROTATE-02](https://github.com/MoralityLabAI/BPD/tree/97f1697f1ef178f04cfbc5e62cf13204e5475071/research/sw_rotate_02). Registration committed before sampled development roots at cc5845bf4661817408264c476ff4849e81bad65b; runner committed at 7d97d26d2075f727498dd3f13363a9a25e3b93f9. Read REGISTRATION.md for design and budget selection. Design exploration of the exact structural roster preceded registration and is exposed.

## Exact structural result

The bridge roster eliminates the cross-block gauge ambiguity of SW-ROTATE-02. The elimination span of the 8-bit world rule has rank 6; 64 observational classes of four rules each remain, with all 8,192 within-class heldout signature checks passing. Consequently the remaining symmetry preserves every test target-vector distribution. With a normal partner, the ego observes the correct target after each binary decision even when it guesses incorrectly. Eliminating the independent two-bit episode convention yields linear constraints on the global rule. The uniform posterior is an affine coset; its dimension is checked after every training episode. In a normal heldout episode, the expected reward on a decision is 1 if the target is implied by preceding observations and 1/2 otherwise. This permits exact structural planning over posterior row spans with no hidden rule access. Extra observations from a normal partner can be ignored to simulate a fragile counterpart. This upper-bound argument concerns this specified game and public-information model.

| Episodes | Optimal posterior planner | Fixed diverse | Eligible random | Greedy rank gain |
|---:|---:|---:|---:|---:|
| 1 | 64.5833% | 54.6875% | 58.5938% | 62.5000% |
| 2 | 79.1667% | 64.0625% | 64.5996% | 73.2639% |
| 3 | 87.5000% | 64.0625% | 69.0521% | 84.7222% |
| 4 | 87.5000% | 71.8750% | 72.5119% | 87.5000% |

Budget three is the first to reach the known-rule ceiling and exceed both registered baseline expectations by >=8 pp. Structural gap above the stronger baseline is 18.4479 pp. 2,172 reachable-state BR comparisons against a separate nonmemoized exhaustive recursion pass; 15 posterior-value checks against explicit enumeration pass. All 16 normal candidates qualify and all 32 fragile candidates fail the statewise 0.8 competence threshold. The resulting exact certificates concern finite game mechanics, not model mechanisms.

## Development outcomes

64 fresh procedural seeds 37001..37064; 96 heldout decisions per root, 6,144 per arm; three training demos and nine feedback decisions per root. All ten arms retained. Bayesian ego, candidate roster, feedback and demo budgets matched; policies condition on the posterior and public structure. Finite-budget O uses more sophisticated planning, so comparison is sample-budget matched rather than runtime matched.

| Arm | Correct / 6144 | Heldout % | Full rank roots /64 | Bridge selections /192 | Fragile selections /192 | Blocked decision states /576 | Min competence |
|---|---:|---:|---:|---:|---:|---:|---:|
| A random all | 4248 | 69.1406 | 0 | 99 | 130 | 38 | 0 |
| B fixed diverse | 3952 | 64.3229 | 0 | 64 | 0 | 0 | 1 |
| C trajectory regret | 5208 | 84.7656 | 18 | 192 | 192 | 81 | 0 |
| E soft ROTATE-inspired | 4868 | 79.2318 | 0 | 158 | 29 | 0 | 0 |
| F hard statewise | 4876 | 79.3620 | 0 | 156 | 0 | 0 | 1 |
| R random eligible | 4272 | 69.5313 | 0 | 99 | 0 | 0 | 1 |
| I greedy information gain | 5224 | 85.0260 | 45 | 188 | 0 | 0 | 1 |
| O optimal posterior planner | 5376 | 87.5000 | 64 | 192 | 0 | 0 | 1 |
| F1 tie-order sham | 4956 | 80.6641 | 0 | 156 | 0 | 0 | 1 |
| F2 tie-order sham | 4948 | 80.5339 | 0 | 164 | 0 | 0 | 1 |

Paired world contrasts, in pp (wins/ties/losses): primary F-E +0.1302 (5/55/4); F-R +9.8307 (55/7/2); F-B +15.0391 (64/0/0); F-C -5.4036 (7/17/40); F-A +10.2214 (55/7/2); I-F +5.6641 (41/21/2); O-I +2.4740 (19/45/0). All seven declared contrasts shown, no confirmatory inference or equivalence claim. Report realized scores and exact posterior expectations separately in summary.json: F and E expected means are 80.2409% and 80.2083%; I 85.0260%; O 87.5%. Fragile selections indicate counterfactual vulnerability; actual blocked decisions are counted separately. Soft E avoids realized blocks despite selecting 29 fragile partners. Trajectory regret C has high learning return but selects a fragile partner every episode. I reaches 85.03% with zero observed blocks and certified competence; O reaches exact ceiling on every root. Both I and O are known-structure Bayesian algorithms, not trained neural policies. The I-F secondary is below the registered 8 pp science floor; no post-hoc primary substitution.

## Preflight and verification

EvalMath source blob 0ff062f76f5534d9f18425f986ae3e750397f50c, SHA-256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494. Python 3.13.5 ran the strict upstream preflight (exit 2); local pilot blob matches remote 0a2eef8493c3a3fad33090f5d812f362c3610fcf, SHA-256 e6983f3631a9504aa70d9807f5f9a5874d484fd0bbc12a28137dcc6bb54231e1. Preflight receipt SHA-256 370bd2224ff3be32a39c377b127545d776b8abea16d110192c4a29562869762b. Initial local source transcription joined two output lines; detected by hash check before execution and corrected to exact upstream blob. No data altered. Observed F-E +0.1302 pp, root sigma 2.2233 pp, maximum matched tie-order sham 12.5 pp; nominal 95/95 order-statistic rank 64 assuming independence, conditional floor 12.5 pp. Target 15 pp, scientific minimum 8 pp, discrete resolution 1/96, seven comparisons. Hypothetical normal planning MDE 13.4815 pp at 64 units and sample size 10 for 80% power at target; these do not authorize confirmation since actual observed contrast is below variation floor, independence unaudited and readout unsealed. Shams change selector tie-order only; they do not certify a causal null for all comparisons. Evidence class: exact finite domain for structural checks, development-only synthetic observations for comparisons. No protected data accessed.

Full CPU JS isolate run and immediate replay yielded byte-identical serialized results. Standalone Node.js cross-host replay and hosted CI not yet verified. Source, seed schedule, all raw per-root outcomes and matched shams archived; no model weights or external datasets. No GPU/QPU or confirmation runs.

Replay from this directory:
```sh
sha256sum -c SHA256SUMS
node run.cjs > replay.json
node verify_replay.cjs replay.json
python preflight.py --pilot pilot.json --strict --out replay-preflight.json
# Expected exit 2; then:
cmp PREFLIGHT.json replay-preflight.json
```

## Next decision

Move beyond exact rank accumulation into an explicitly nonlinear, partially observable convention game with an imperfect observation channel and a recoverable cooperation failure. Register identifiable heldout laws and a budget-matched posterior or bounds-based achievable reference before spending model compute. Keep competence as a feasibility gate and optimize expected heldout improvement under a limited feedback budget. Compare greedy information gain, task-specific lookahead, strong fixed curriculum and soft-regret selection; vary information noise, recoverability threshold and planning depth. Treat the current exact planner as a structural ceiling and possible teacher for LudoJinn/Storyworld and DataGoblin repair traces. A subsequent recurrent learner needs matched inference tokens/loops, independent roots, calibrated causal shams, and a separate confirmation release. Current results offer no native transformer or activation evidence.
