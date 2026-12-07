# Dory Q4 lens work
Updated: 2026-12-08 05:35:44 Taipei.

Model: Dory1.0-4B Q4_K_M, SHA-256 `7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab`, two-loop CUDA unless a run says otherwise.
All current lens scores use training or previously exposed engineering roots. They do not establish held-out generalization, native end-to-end gradients, BF16 transfer, or causal effects.

- Head instrument: independent Q8-matched full-head replay passed (max absolute error 0.00000763); surrogate finite-direction test passed (3/3 directions). [Receipt](q4-head-gradient/result.json)
- Original six-case Q4 engineering gate: [False, True, True, None, True, None]; null denotes a 2,048-token cap. The first false is a correct state with extra text after the required final answer line. [Receipt](q4-lens-engineering/summary.json)
- q4-reduced-engineering: [False, False, True, False, False, True]; null denotes a capped response. [Receipt](q4-reduced-engineering/summary.json)
- q4-reasoning-engineering: [True, False, False, False, True, False]; null denotes a capped response. [Receipt](q4-reasoning-engineering/summary.json)

## Multi-gym engineering fit

| Family | Roots | Forward top-1 | Swap arm top-1 |
| --- | ---: | ---: | ---: |
| AGN-02 | 5 | 42/60 | 45/60 |
| BSAR-05 | 6 | 36/36 | 32/36 |
| DataGoblin LDT array sorter | 4 | 6/24 | 7/24 |
| SGRT history | 6 | 1/36 | 1/36 |
| gsm8k | 6 | 37/72 | 37/72 |
| rlt_revision | 5 | 31/60 | 33/60 |

Each root is repeated across six layer sites; these are in-sample state readouts. Swap consistency is an action/presentation engineering control, not a qualified reversible semantic lens. [Forward](q4-expanded-lens-pilot/forward-final.json) · [Swap](q4-expanded-lens-pilot/swap_consistency-final.json)

## Boolean lenses

| Arm | Full-vocabulary top-1 | Conditional eight-state top-1 | Mean target mass | Mean transport KL |
| --- | ---: | ---: | ---: | ---: |
| forward | 214/1536 | 214/1536 | 0.0981 | 0.2188 |
| reversible | 217/1536 | 217/1536 | 0.0978 | 0.1865 |

These are 16 simplified Boolean training roots, eight starts and six sites, with two exact verifier-related ticks. The conditional chance level is 12.5%. [Forward](q4-boolean-lens-pilot/forward-final.json) · [Reversible](q4-boolean-lens-pilot/reversible-final.json)

## Normalized Boolean lenses

| Arm | Full-vocabulary top-1 | Conditional eight-state top-1 | Mean target mass | Mean transport KL |
| --- | ---: | ---: | ---: | ---: |
| forward | 901/1536 | 901/1536 | 0.3754 | 0.9446 |
| reversible | 886/1536 | 886/1536 | 0.3484 | 0.7706 |

These are 16 simplified Boolean training roots, eight starts and six sites, with two exact verifier-related ticks. The conditional chance level is 12.5%. [Forward](q4-boolean-normalized-lens-pilot/forward-final.json) · [Reversible](q4-boolean-normalized-lens-pilot/reversible-final.json)

## Unspoken-state readout

| Arm | Tick 1 conditional | Tick 2 conditional | Final state conditional |
| --- | ---: | ---: | ---: |
| raw | 95/768 | 98/768 | 99/768 |
| forward | 114/768 | 122/768 | 110/768 |
| reversible | 116/768 | 125/768 | 114/768 |

Final-answer prompts use the same 16 training roots. The first two states are unspoken; all six sites are reported without selecting one. These are not free-generation scores. [Full readout](q4-boolean-unspoken-readout/summary.json)

## Normalized unspoken-state readout

| Arm | Tick 1 conditional | Tick 2 conditional | Final state conditional |
| --- | ---: | ---: | ---: |
| raw | 95/768 | 98/768 | 99/768 |
| forward | 247/768 | 187/768 | 199/768 |
| reversible | 219/768 | 179/768 | 182/768 |

Final-answer prompts use the same 16 training roots. The first two states are unspoken; all six sites are reported without selecting one. These are not free-generation scores. [Full readout](q4-boolean-normalized-unspoken-readout/summary.json)

- The further multi-gym fit completed on 45 training roots. Tinker and Hypergame labels are verified selected actions and can have ties. [Summary](q4-more-lens-pilot/summary.json)

## Normalized multi-gym training fit

| Family | Forward | Paired consistency |
| --- | ---: | ---: |
| AGN-01 paired decisions | 21/24 | 21/24 |
| AGN-02 | 55/60 | 55/60 |
| BSAR-05 | 36/36 | 36/36 |
| DataGoblin LDT array sorter | 11/24 | 11/24 |
| Hypergame research taste | 20/30 | 20/30 |
| SGRT history | 28/36 | 24/36 |
| Tinker Gym | 21/36 | 23/36 |
| gsm8k | 43/72 | 50/72 |
| rlt_revision | 42/60 | 41/60 |

These are training rows across repeated sites, from 45 roots. Tinker and Hypergame labels are verified selected actions and can have ties. This selection-exposed fit does not establish generalization. [Forward](q4-more-normalized-lens-pilot/forward-final.json) · [Paired consistency](q4-more-normalized-lens-pilot/swap_consistency-final.json)

The mixed-backend continuation has verified 5 of five folds and 45 of 45 test roots. Folds 0–2 used GPU and folds 3–4 use CPU, so backend and fold are confounded. [Custody audit](q4-more-gym-crossfit-cpu/custody-audit.json)

## Exploratory root-disjoint multi-gym comparison

Across 45 roots and all five folds, equal-root fixed-global-roster accuracy is 40.0% for a per-family majority baseline fitted on training roots, 18.3% for the raw head, 50.4% for the forward lens and 50.7% for paired consistency.

The baseline also gets every BSAR-05 example in this panel, so its perfect lens score does not by itself distinguish learning from label imbalance. The folds were designed after earlier exposed results, backend varies by fold, the global roster can include irrelevant options, family counts are small, and some actions have ties. [Per-family comparison](q4-more-gym-crossfit-cpu/COMPARISON.md) · [Q4 CPU parity](q4-cpu-head-preflight/result.json)

A post-hoc audit found 8 of 63 held-out root/target units absent from their family’s training labels, including 4 absent from all training families. Token identity does not establish semantic equivalence across families. [Label coverage](q4-more-gym-crossfit-cpu/LABEL_COVERAGE.md)

The four-loop CPU-native retry completed with verdicts [True, False, False, False, True, False]; the exact six-case competence gate remains unqualified. It reused the exposed engineering cases and differs in backend from the earlier CUDA retry. [Summary](q4-four-loop-cpu-engineering/summary.json)

The CPU-native Q8_K head replay passed on one matched prompt, with maximum full-vocabulary error 6.68e-06; it differs from the CUDA Q8_1 activation quantizer. [CPU native head](q4-cpu-native-head/q8k-result.json)

CPU Q8_K finite checks passed the direction gate on three directions. The integer quantization codes matched across 14 states, while a strict bitwise scale check failed at 1.49e-08; full-vocabulary torch replay nevertheless passed the original tolerance on 14 states, max error 8.7e-06. [Finite checks](q4-cpu-q8k-gradient/result.json) · [Bitwise audit](q4-cpu-q8k-gradient/torch-rounding-audit.json) · [Full replay](q4-cpu-q8k-gradient/torch-full-head-parity.json)

The additional CPU-native panel captured 15 source-train roots at six sites: BPD COG-04, BSAR-09, and MOLT-GOBLIN-01. COG useful rules may tie and BSAR labels are imbalanced. [Capture](q4-datagoblin-extra/capture-result.json) · [Fold plan](q4-extra-gym-crossfit/PLAN.md)

The predeclared extra-gym site check reports head replay passed and finite-direction gate failed (1 of three sites). This is a small surrogate check, not a causal or BF16 result. [Site check](q4-extra-site-gradient/result.json)

After the STE site gate failed, a separate adaptive derivative-free exact-forward pilot had feasibility passed on three previously exposed states. This only establishes local loss reductions, not generalization. [Feasibility](q4-extra-derivative-free/feasibility.json)

The 15-root derivative-free pilot produced equal-root fixed-roster accuracy of 47.8% for the true-label lens, 51.1% for the label-rotation sham, and 60.0% for the training-majority baseline. It did not beat either control. [Comparison](q4-extra-derivative-free/COMPARISON.md)

The derivative-free residual bound audit passed on the captured panel. [Displacement audit](q4-extra-derivative-free/displacement-audit.json)

Across four optimizer seeds on the same 15 roots, equal-root fixed-roster accuracy averaged 54.2% for the true-label lens and 56.4% for the sham; the seeds are not independent roots. [Seed report](q4-extra-derivative-replication/SUMMARY.md)

The residual-bound audit passed for 18 additional-seed checkpoints on the captured panel. [Audit](q4-extra-derivative-replication/displacement-audit.json)

The journalled CPU Boolean runtime preflight passed on a 20-token comparison, prefix replay, and replay-only check. This does not establish long-context or CUDA parity. [Preflight](q4-long-boolean-cpu-preflight-v2/result.json)

The adaptive CPU-native Boolean inverse retry ended at 3800 tokens with stop cap and oracle verdict None. Its common token prefix with the earlier capped CUDA retry was 14 tokens. The CPU backend and context differ; this is not BF16 transfer. [Trace result](q4-long-boolean-cpu/result.json)

The adaptive CPU-native Relay retry ended at 3800 tokens with stop cap and oracle verdict None; its common prefix with the earlier capped CUDA retry was 30 tokens. It resumed after a monitor error by replaying and verifying its 636-token journal. [Trace result](q4-long-relay-cpu/result.json)

## Exploratory new-library readout

| Arm | Tick 1 conditional | Tick 2 conditional | Final state conditional |
| --- | ---: | ---: | ---: |
| raw | 47/384 | 48/384 | 47/384 |
| forward | 97/384 | 84/384 | 79/384 |
| reversible | 87/384 | 85/384 | 83/384 |

Eight canonical Boolean library identities are distinct from the fitting roots, but the panel was designed after the initial results and uses the same simplified grammar. It is exploratory development, not a sealed final evaluation. Each prompt is repeated at six sites, so rows are not independent. [Full readout](q4-boolean-exploratory-readout/summary.json) · [Root-level descriptives](q4-boolean-exploratory-readout/root-descriptives.json)

A later audit allowing operation reordering and bit relabeling finds that 8 of 8 exploratory libraries share a class with training libraries. Including the program word yields 0 shared structural program classes under those relabelings. This limits new-library claims, while distinguishing the new program sequences. [Library and program audit](q4-boolean-exploratory-readout/UNORDERED_LIBRARY_AUDIT.json)

## Resource and custody notes

GPU work uses a VRAMorama lease, an 8 GiB WSL memory cgroup, a temperature guard, checkpoint or receipt journaling, and a 2 GiB output-drive free-space stop. The Q4 head uses a straight-through surrogate whose finite changes were checked locally; it is not native end-to-end differentiation.
The earlier BF16 checkpoint and its captures are not present in this environment, so Q4-to-BF16 activation, gradient and perturbation transfer has not been tested.

[Proposed next study](NEXT_LENS_STUDY.md)
