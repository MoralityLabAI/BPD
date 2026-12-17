# LDT-COMP-17: recurrent state feedback

CPU development pilot on the two synthetic LDT16 state-supervised tied-layer transformer checkpoints, not a native BPD checkpoint. No sealed confirmation cohort opened.

## Contract

The original transformer runs two passes of the same causal encoder block. A shared auxiliary state head predicts a four-state posterior after the first pass; a new zero-initialized 4-to-32 linear projection injects a centered state vector into the second pass. All five arms have 9,189 neural parameters, the same starting checkpoint, 128 AdamW updates, batch 48, 6,144 sequence exposures, 129,024 supervised prefix positions, identical minibatch hashes within each seed, and identical auxiliary state losses. The no-feedback arm injects zero. Learned feedback uses the predicted posterior, shuffled training uses another sequence's posterior at the same prefix length, chain feedback uses an externally maintained state from a fitted discrete transition table, and oracle feedback supplies exact teacher prefix state. The fixed table (128 fitted logits, 32 hard transition entries) is trained once per seed on adjacent prefix-state labels from these same batches and is shared across arms; only the chain arm uses it at inference. The chain does not use true latent labels at inference. State topology, starting state, grammar and label supervision are supplied from LDT15's exactly verified extracted machine. This is supervised recovery, not autonomous discovery. Compute overhead of the chain was not matched or timed; only the neural architecture and main training budget are matched.

Train words at lengths 8/16/24/32, uniform and blocked grammars, balanced final label. Evaluation: five fresh generated panels of 64 roots x 32 unique words, lengths 4–12, 33–48, 49–64, blocked 33–48 and alternating 33–48. Full-word disjointness from current training, not all historical pretraining or prefix overlap. All are development observations; seeds share the same task and evaluation roots.

## Results

| Arm | Short % | Long % | Extra-long % | Blocked % | Alternating % |
|---|---:|---:|---:|---:|---:|
| Starting LDT16 | 93.481445 | 72.973633 | 72.778320 | 69.750977 | 70.703125 |
| None | 93.994141 | 72.460938 | 72.314453 | 70.263672 | 67.089844 |
| Learned posterior | 93.969727 | 72.558594 | 72.192383 | 70.288086 | 66.894531 |
| Shuffled | 94.067383 | 72.485352 | 72.241211 | 70.214844 | 66.870117 |
| Chain | 97.045898 | 80.175781 | 81.298828 | 83.715820 | 76.635742 |
| Oracle | 97.045898 | 80.175781 | 81.298828 | 83.715820 | 76.635742 |

Both tables recover 32/32 entries; all 777,728 prefix-state comparisons agree. With correct initial state and table, induction gives exact state recovery for arbitrary finite words under the same interface. Chain and oracle evaluations are identical, including overriding the chain with exact state labels on the same weights. The direct symbolic decoder is exact by construction, not a neural accuracy result. The neural readout remains imperfect even with exact state available. Learned posterior feedback has negligible effect.

## Fixed-weight intervention

Audit after the pilot on its exposed evaluation roots. Freeze weights. Zero injection, exchange injection across sequences, and use shifts 1,7,13 with per-position norm matching (maximum norm discrepancy 5.96e-8 on chain). The norm-matched controls preserve injection magnitude, not matched displacement between directions or physical native BPD dose. Retain actual displacement, logit changes, recovery, corruption and flips in full receipt. Each edit verifies correct_after = correct_before + recovered - corrupted.

On 4,096 pooled blocked examples (two checkpoints, same roots), intact chain 3,429 correct; shift-1 norm-matched edit 3,050 correct, 11 recoveries and 390 corruptions. Zero feedback 3,024 correct. Learned posterior feedback intact 2,879 correct, norm-matched 2,878 (14 recovered, 15 corrupted). This supports a causal contribution of the *injected externally maintained state* in this toy architecture, not a discovery of the original model's native algorithm.

## Resolution

Current upstream EvalMath preflight Git blob 0ff062f76f5534d9f18425f986ae3e750397f50c replayed; identical outputs to archived copy. Both exit 2. Learned training contrast against max(none, shuffled) per root/seed: -0.000732421875; variation floor .0625. Chain intact vs max of three norm-matched shuffles per root/seed: .031494140625; variation floor .15625. Scientific floor .05, hypothetical target .10, four comparison family, 128 hypothetical confirmation units. Post-pilot diagnostic, no certified independence, no seal. REDESIGN_OR_PILOT_ONLY for both. Counts of positions, words and shared seeds are not independent model roots.

## Replay

From this directory, extract the LDT16 bundle so prior/ contains ldt15/ and ldt16/:
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiment.py --prior prior --out run
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python audit.py --prior prior --run run
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot run/preflight_input.json --out run/current_preflight_result.json --strict
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot run/edit_preflight_input.json --out run/current_edit_preflight_result.json --strict
```
Both preflight exits 2 expected. Source blobs match executed files. Key metrics and receipt/source hashes in summary.json; full receipts, logs, upstream dependencies and ten new checkpoints are in the separately delivered reproducibility bundle. No end-to-end latency or production transformer transfer claim.

Next: constrain the output readout to a certified state trajectory where the task admits such a representation, with an explicit abstention/fallback contract for unknown or unverified transitions. Evaluate learned gating and noisy state recovery on new grammars, rather than claiming gains from exact symbolic substitution.
