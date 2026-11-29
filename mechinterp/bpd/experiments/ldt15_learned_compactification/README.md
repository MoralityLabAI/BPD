# LDT-COMP-15: learned compactification and compiled decisions

Development-only follow-up to BPD PR #202. Exact finite calculations and CPU neural surrogates; no existing transformer checkpoint or physical BPD intervention. Prior confirmation cohorts stay sealed.

## Exact state discovery

The observation-table learner (Angluin L*-style) has no supplied state count or latent labels. Membership queries return binary output for a word. The synthetic equivalence oracle uses privileged product-graph access to the true machine. Partition refinement independently verifies minimal reachable cardinality. All 96 generated machines are recovered exactly: 1,056 implementation states (including duplicates and possibly unreachable states), 514 minimal reachable behavioral states, 93.0104 distinct membership queries on average (maximum 272). Two gate/tail machines require 113 and 91 queries, respectively, plus the equivalence oracle. Exact equivalence is not available for an arbitrary neural teacher.

For a fixed sequence of pairs of admissible symbols and fair independent observation bits, recursively partition reachable states by terminal output, then by the ordered pair of successor classes. Induction proves this is the coarsest layerwise partition preserving terminal output for every allowed continuation word. Conditional terminal means and Bellman continuation values are functions of the class; macro costs are state-independent, and tie-breaking is preserved. The separate layered compiler matches all 2,282 reachable state-layer pairs over 64 worlds; slots reduce from 2,744 full to 2,282 reachable to 1,731 quotiented. Adaptive value 25.98046875 vs best fixed depth 22.68359375, including per-bit cost and head cost 1. No end-to-end timing or acceleration measured.

## Output-only neural pilot

Two GRUs (6,657 parameters) and two causal tied-layer transformers (8,929 parameters, two passes of one shared encoder block) trained on CPU with AdamW, 500 steps, batch size 96, random lengths 4–12, seed 81/82. Binary prefix-output targets only; the known operation alphabet has eight symbols (set0/set1/flip/id for gate or tail). The task reward depends on gate and tail; model training uses no true state labels. Neural membership queries threshold logits; the finite counterexample search uses 2,121 sampled or exhaustive short words and does not guarantee universal neural equivalence. The table query count excludes the finite counterexample search. A linear readout is fit to the recovered automaton state on 4,096 sampled prefixes, not to true latent labels. Transformer seed 81's logistic readout hits the iteration cap; its metrics are retained. Sampled sets use separate RNG seeds and length regimes, without a strict word-deduplication audit on overlapping ranges. This is one task grammar, two model seeds, development-only.

| Source | States before MDL | Deep (13–32) neural accuracy | Deep extracted accuracy | Exact extracted/task equivalence | Deep activation state accuracy | Decoded transition consistency |
|---|---:|---:|---:|---|---:|---:|
| GRU 81 | 4 | 1 | 1 | yes | 1 | 1 |
| GRU 82 | 4 | 1 | 1 | yes | 1 | 1 |
| Transformer 81 | 20 | .744629 | .957520 | no | .208984 | .280273 |
| Transformer 82 | 4 | .729980 | 1 | yes | .417480 | .537109 |

Both transformer learners hit the state cap; the best finite-search candidate is reported, not a certificate of equivalence to the neural function. Exact equivalence in the table is to the simulated task machine, verified afterward. GRU behavior and activation decoding succeed in the sampled tests; this is not an interventional mechanistic result. The readouts for the two transformer rows have different target cardinalities.

## Description-length selection after exposed pilot

Preserve every candidate and use a separate 4,096-output neural selection sample (no true task labels). Charge unary state-count code, fixed-width start and transitions, output bits, mismatch count, and log2 binomial(n, errors) bits for mismatch locations. This is an enumerative code-length score (ideal fractional residual code lengths). Select smallest score. Both transformers select 4 states; exact task equivalence verified only after selection. For seed 81, the 20-state candidate has 509 selection errors vs 598 for the four-state candidate, but 3,071.28 vs 2,538.67 description bits. Fresh length 25–48: transformer accuracies .706787 and .729736; both extracted machines 1.0. All four selected policies attain exact adaptive utility 3.453125 on the 32 easy-negative gate worlds, compared with fixed-depth .296875. Behavioral extraction reconstructs a task machine from noisy outputs; the original transformer need not internally implement that machine.

## Regret certificate and task-distribution mismatch

Let the complete word law and costs agree between true and estimated models. Terminal actions C and D give gain +A/-A based on the true terminal label, or zero, respectively. A fixed history policy induces the same observation-dependent cost in both models. The utility contrast between any two policies changes by at most 2A*epsilon, where epsilon is their models' terminal-label mismatch probability on the actual complete-word law: on each mismatch the gain changes by 2A and the difference of their C indicators has magnitude at most 1. Using optimality of the estimated-model policy gives true regret <=2A*epsilon. Exact product-automaton counting computes epsilon. All 416 candidate/world checks pass. The 20-state candidate gets 95.75% broad deep-sequence accuracy but .225952 error on the decision distribution; it chooses net -1, regret 4.453125, mean bound 29.370483. Rejected 3-state candidates happen to be correct on this restricted policy grammar while failing universal equivalence. This illustrates task-relative sufficiency.

## Resolution

Archived EvalMath preflight replay on 32 generated easy-negative roots, averaging shared model seeds; four schedule permutations per root preserve total depth and head-call dose. These are offline controls, not physical interventions. Primary normalized contrast uses strongest of the fixed oracle and shuffled controls; mean 0.0313004, maximum observed sham 0.04296875, insufficient roots for 95/95 tolerance calibration, scientific floor .05. REDESIGN_OR_PILOT_ONLY, strict exit 2. Flags for independence and confirmation seal are false. This uses archived preflight source from LDT14 (not claimed byte-identical to current upstream). No sealed data released and no statistical or neural-mechanism claim. MDL rule introduced after seeing the initial pilot; fresh random words provide an audit, not a blinded confirmation. All timings outside scope.

## Reproduction

From this directory, Python 3 with NumPy, PyTorch and scikit-learn:

```sh
python exact.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python neural.py --steps 500
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python regularize.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python audit.py
```

For the resolution replay, the separately distributed reproducibility bundle includes preflight_archived.py; run it with --pilot preflight_input.json --out preflight_result.json --strict (expected exit 2). summary.json contains hashes and key results; full receipts, four trained checkpoints, logs and archived preflight script are in that bundle. Replay the current EvalMath preflight independently before any future confirmation.
