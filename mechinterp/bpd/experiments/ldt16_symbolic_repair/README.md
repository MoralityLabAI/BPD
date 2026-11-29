# LDT-COMP-16: symbolic repair and state distillation

Development-only CPU experiments following LDT15 (BPD PR #204). Both original transformer checkpoints and their selected extracted four-state machines were loaded from the archived LDT15 run. The synthetic teacher equivalence was verified before training. All labels are computed from the selected machine. No native BPD checkpoint, physical intervention, or confirmation cohort used.

## A: matched-budget hard repair

For each seed (81/82), clone the same original checkpoint for four arms. 128 AdamW updates, batch 48, learning rate .001, 6,144 sequence exposures and 129,024 supervised prefix positions per arm. Match length (8/16/24/32), uniform vs gated-parity grammar, and terminal-label strata. Pools are scored once by the starting model. Random A/B sample uniform within strata; hard samples the highest-loss quartile (at least 16 examples); mixed uses half hard and half uniform. Sampling with replacement. Fresh evaluation contains 64 generated roots per panel, 32 words per root; deduplicate full words against the current repair pools. Prefix overlap and original training overlap are not ruled out. Candidate scoring costs are outside training timing.

Mean final output accuracy across the two seeds (%):

| Arm | Short 4–12 | Long 33–48 | Extra-long 49–64 | Gated parity 33–48 | Alternating 33–48 |
|---|---:|---:|---:|---:|---:|
| Original | 94.092 | 72.070 | 71.362 | 69.263 | 70.166 |
| Random A | 93.604 | 73.657 | 73.706 | 72.510 | 70.386 |
| Random B | 93.652 | 72.632 | 71.826 | 70.874 | 73.071 |
| Hard | 93.091 | 72.778 | 71.851 | 66.406 | 70.850 |
| Mixed | 93.628 | 71.533 | 70.361 | 70.728 | 72.412 |

Hard mines more original errors (63.273% vs random A 40.169%) while sampling fewer distinct words (2,659.5 vs 4,572). No advantage over strongest random control. Diversity loss is a possible explanation, not an independently isolated cause.

## B: matched-input state supervision

Restart from original checkpoints on a fresh panel and repair pool. All three arms share exact minibatch inputs within seed, confirmed by hashes, 256 updates, batch 48, 258,048 supervised prefix positions. Auxiliary head has 4 state logits. Output arm has zero auxiliary weight (untrained state head); state arm uses true extracted state at each prefix; shuffled arm independently permutes state labels across examples in each time/output stratum, preserving histograms. Auxiliary weight .5 in state and shuffled. All primary output accuracies are ordinary neural binary readouts, not oracle substitutions.

| Metric (%) | Output | State | Shuffled |
|---|---:|---:|---:|
| Short final state | 31.592 | 80.786 | 51.416 |
| Short transition consistency | 42.593 | 90.184 | 54.957 |
| Long final state | 31.641 | 39.331 | 35.791 |
| Long prefix state accuracy | 31.886 | 61.886 | 44.333 |
| Long transition consistency | 38.627 | 71.151 | 51.567 |
| Long output | 72.241 | 72.241 | 72.852 |
| Gated-parity output | 64.966 | 68.384 | 64.771 |

The output-only auxiliary head is untrained, so shuffled supervision is the stronger state-readout control. Transition consistency compares consecutive predicted states under the known operation rule, not the correctness of both states or a causal intervention on hidden activations. A coherent wrong trajectory remains possible. State supervision improves observational transition consistency but fails to produce robust output gains over matched controls.

## Resolution

Both archived EvalMath preflight runs returned REDESIGN_OR_PILOT_ONLY (strict exit 2). Primary long-output effect vs strongest per-root control in A: -0.02099609375; worst observed sham .1875. B: -0.016357421875; worst observed sham .15625. Scientific floor .05, hypothetical target .1; shared starting checkpoints, exposed panels, and no certified independent model roots. These are planning diagnostics using control differences, not calibrated physical sham interventions. No confirmation release or causal-mechanism claim.

## Reproduction

Requires the LDT15 reproducibility bundle (exact.py, neural.py, regularize_receipt.json, looped_transformer-81.pt, looped_transformer-82.pt, preflight_archived.py). From this directory:
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python repair.py --prior /path/to/ldt15 --out run
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python state_repair.py --prior /path/to/ldt15 --out run/state
python /path/to/ldt15/preflight_archived.py --pilot run/preflight_input.json --out run/preflight_result.json --strict
python /path/to/ldt15/preflight_archived.py --pilot run/state/preflight_input.json --out run/state/preflight_result.json --strict
```
Both preflight commands are expected to exit 2. Full receipts and trained checkpoints are in the LDT16 reproducibility bundle. Source blob SHAs checked against executed files. This is a synthetic recurrent generalization result, not evidence about production DataGoblin/BPD weights.

Next experiment: explicitly feed a learned compressed state back through the recurrent computation or constrain the prediction to the state trajectory; compare a learned state, shuffled state, no feedback and exact symbolic state oracle, with matched inputs and parameters. Do not interpret oracle substitution as neural learning.
