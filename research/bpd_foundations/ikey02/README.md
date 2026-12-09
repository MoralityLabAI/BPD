# BPD-IKEY-02: behavior-conditioned shared atlas

## Development evidence, 2026-12-09

Parent: IKEY-01 at 3516fc07e89fd96d75b72d56d2e8c9a76ef58eb2. Frozen before local execution: PROTOCOL.md and pilot.py. This is a four-dimensional synthetic coordinate-alignment and intervention diagnostic using an independently implemented ICA proxy. No actual iKey package, native LLM, Theta, FDN continuation suite, or learned BPD intervention was executed. No confirmation cohort was generated or accessed. The local label for bit 0 is explicit extra supervision.

64 independent primary worlds (34 exchangeable, 30 sign-symmetric); 16 additional distinct-axis diagnostic worlds. Three independently rotated frames per world, 4096 independently generated fitting rows/model and 256 model-local balanced label rows/model. Local calibration banks contain the same finite state support in independently permuted order, and the mapping consumes no cross-model row correspondences. All 96 evaluation cases per world enumerate all 16 donor bit configurations and the six recipient masks flipping exactly two bits. These cases share state support with local calibration, so this is an engineering diagnostic of alignment, not held-out semantic generalization. The 20 synthetic continuation outputs include all four identity reads. Full-signature equality is therefore equivalent to exact four-bit state equality.

## Primary mixture

| Arm | Complete signature / 6144 | Bit 0 / 6144 | Repaired / 3072 | Corrupted / 3072 |
| --- | ---: | ---: | ---: | ---: |
| No-op (zero dose) | 0 | 3072 | 0 | 0 |
| Oracle | 6144 | 6144 | 3072 | 0 |
| Direct geometry | 3532 | 3768 | 1884 | 1188 |
| Composed geometry | 3224 | 3544 | 1772 | 1300 |
| Joint geometry | 3416 | 3640 | 1820 | 1252 |
| Anchored joint | 5952 | 6144 | 3072 | 0 |
| Anchor only | 0 | 6144 | 3072 | 0 |
| Shuffled donor | 977 | 2966 | 1483 | 1589 |
| Sham 0 | 663 | 3098 | 1571 | 1545 |
| Sham 1 | 683 | 3042 | 1527 | 1557 |
| Sham 2 | 682 | 3124 | 1582 | 1530 |
| Sham 3 | 654 | 3079 | 1535 | 1528 |
| Sham 4 | 648 | 3062 | 1523 | 1533 |

Primary contrast anchored joint minus joint geometry +41.2760417 pp; descriptive marginal root-bootstrap 95% interval [31.5104,51.1068] pp. 38 positive, zero negative, 26 tied worlds; two-sided sign p Bonferroni adjusted across eight prespecified primary-population comparisons = 5.820766091346741e-11. Regime-specific analyses are descriptive diagnostics, not additional confirmation tests. Exchangeable axes: joint 2072/3264, anchored 3072/3264. Sign-symmetric: joint 1344/2880, anchored 2880/2880. Distinct axes: both 1536/1536. Four exchangeable worlds remain imperfect after anchoring; retain every root.

Physical controls: all 12 non-noop arms delivered recipient radius 1 and chord displacement sqrt(2), maximum absolute error 3.197442310920451e-14 across 80 worlds. Five independent random tangent shams; shuffled donor preserves exact recipient group. Oracle positive control all 7680 cases. No-op separate zero-dose reference. No degenerate delivery or ICA convergence warning. Geometry-only joint synchronization enforces cycle consistency algebraically; max direct/composed error 1.4142135623730958, max joint cycle error 1.6617392362833743e-15. The joint method did not improve over direct geometry on primary full signatures. Near-tie flag <0.002 and weak sign <0.1 are fixed heuristic diagnostics; each correctly detected its designed symmetry class and neither fired on distinct axes. These are deliberately simple populations and thresholds, not validated LLM uncertainty scores.

## EvalMath gate

Exact upstream EvalMath preflight.py blob bc45006d675378ab963aae42dd3270939e25e150. Local strict report exited 2 as expected: ADD_FRESH_ROOTS / BLOCKED, heldout_unsealed and confirmation_underpowered. Scientific minimum 8 pp, resolution 1/96, 95/95 rootwise sham upper tolerance bound 15.625 pp from 64 independent primary worlds (maximum of 4 sham differences per world). Nominal planning target 25 pp; approximate 235 independent confirmation roots for 80% power under the planner, versus 64 hypothetical roots. Resolvable effect at 64 roots 33.5593 pp. Positive pilot signal above floor does not authorize confirmation or spend. The sham floor is specific to the random tangent null, and the primary comparator is geometry-only joint; stronger label-preserving and rank/dose-matched semantic controls are needed for a native mechanism claim.

## Replay

Python 3.13.5, NumPy 2.3.5, sklearn 1.8.0. Seed 410902. Same-environment two full runs reproduced receipt.json, planner_input.json, summary.json and preflight.json byte-for-byte; no GPU, no hosted run verified. Use the exact upstream preflight source blob cited above.

```sh
cd research/bpd_foundations/ikey02
python audit.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pilot.py --out /tmp/ikey02
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot /tmp/ikey02/planner_input.json --out /tmp/ikey02/preflight.json --strict --report
# Expected strict exit 2.
cmp summary.json /tmp/ikey02/summary.json
cmp planner_input.json /tmp/ikey02/planner_input.json
cmp preflight.json /tmp/ikey02/preflight.json
```

See SHA256SUMS for the exact archived files. Full per-case complete-signature and target-bit correctness masks for every root and arm are losslessly archived as three base64 parts. Concatenate stripped parts in numeric order, base64 decode, then LZMA decompress to 24960 bytes; SHA-256 1bc2882f60229f6fe470d7f3a402bbc9ba0d51bbb29bbc1991138497f4abe75e. Axes: 80 roots, 13 alphabetically sorted arms, two outcome masks (signature equality then bit-0 equality), 96 cases, MSB first. audit.py independently derives all counts and planner rows from these 199680 bits. It passed locally including checking the full generated receipt. The verbose receipt is reproducible from pilot.py (SHA-256 b136d4812dddb45e2db05655b3dc9606dd70c424dd85f01611a7b7bc98e678c6), not committed in uncompressed form. Cross-host numeric portability not tested. Protocol was frozen locally before scoring and committed after scoring, not timestamped independently before scoring.

## Next decision

IKEY-03 should test imperfect/low-budget model-local anchors, different local sample supports, nonorthogonal representations, dimension mismatch, and actual downstream recurrent continuations. Use a task-family-disjoint development split and equal semantic information budgets for supervised alternatives. Keep synthetic, native development and future confirmation evidence separate. Audit upstream iKey and use it as its own arm before any native comparison. No GPU or confirmation allocation from this result alone.
