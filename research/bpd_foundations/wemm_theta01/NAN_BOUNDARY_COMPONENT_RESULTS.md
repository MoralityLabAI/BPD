# Answer-sensitive BPD components at Nanbeige's first loop

The native recurrent boundary could carry an answer-changing intervention. The unrestricted gradient in a fit-selected 32-row value projection window broke three of 26 clean-correct A/B decisions at a 24% state chord. The eight selected BPD components in that same window broke zero through the 48% dose. A privileged state-gradient control broke ten at only 12%. These are fit-only results on one pretrained Nanbeige checkpoint and establish a candidate direct lesion for new development prompts. [Registered calibration](NAN_BOUNDARY_COMPONENT_PROTOCOL.md) · [Fit metrics](nan_boundary_components_metrics.json) · [Independent audit](nan_boundary_components_audit.json)

## Recurrent effects at matched state dose

The native chat template produced 26/32 correct forced A/B and exact full-vocabulary first-token answers. The loss derivative passed through the full second visit, then back through the first visit's final value projection. Among 32 contiguous 32-row windows, rows 864–895 had the largest aggregate V-gradient norm and captured 5.92% of its squared norm. All fitted weight directions used that same window. The oracle instead used each prompt's truth-signed boundary gradient and serves as a privileged fit-only control.

| Direction | Broken at 12% | Broken at 24% | Broken at 36% | Broken at 48% | Mean margin shift at 24% on clean-correct cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected eight BPD components | 0 | 0 | 0 | 0 | −0.313 |
| Same-rank BPD sham A | 0 | 0 | 0 | 0 | −0.284 |
| Same-rank BPD sham B | 0 | 0 | 0 | 1 | −0.091 |
| Unrestricted gradient in the window | 0 | 3 | 3 | 3 | −1.529 |
| Per-prompt state-gradient oracle | 10 | 18 | 19 | 19 | −13.188 |

At 24% the unrestricted lesion also made one initially wrong case correct, for 24/32 in total. Its three broken A/B answers meet the numerical fit headroom threshold at the smallest observed dose. The original threshold applied to the selected BPD arm, so its registered dose selection remains empty. The direct dose has been frozen under a separate repair protocol. [Frozen direct-lesion repair protocol](NAN_BOUNDARY_REPAIR_PROTOCOL.md)

The frozen direct lesion later broke 10 originally correct answers on 96 separate development prompts. Unrestricted direct feedback repaired all 10. The selected eight-component BPD mask limited both the direct and WeMM–Theta repair arms at the same state dose. [Fresh-prompt repair study](NAN_BOUNDARY_REPAIR_RESULTS.md)

## Fit gradient and Theta geometry

The eight selected BPD components captured 0.000231% of the unrestricted window gradient's squared norm. Including all 32 analytical components of the same window increased coverage to 0.000282%. Raising the number of chosen components within that decomposition would recover little of this particular native gradient. The test uses the pinned analytical factors of one window. It leaves other BPD component constructions and locations open.

The three decoder conditions used the exact 384 weight tokens beginning at native Theta index 10,368. Native Qwen stayed in the encoder. Eight local directions were decoded using native Qwen, aligned WeMM for the correct V matrix, or aligned WeMM from a same-shape wrong key.

| Theta decoder input | Largest principal cosine to selected BPD span | BPD gradient norm retained by BPD–Theta–BPD before dose normalization |
| --- | ---: | ---: |
| Native Qwen | 0.02305 | 0.0294% |
| Correct-key WeMM | 0.02437 | 0.0326% |
| Wrong-key WeMM | 0.02463 | 0.0356% |

The strongest subspace alignment and projected gradient norm both came from the wrong key on this fit window. These values measure the unnormalized projection. The planned feedback rescales every nonzero proposal to equal physical dose, so this geometry alone does not establish a recovery ranking. The independent check re-orthonormalized the saved Theta columns and reproduced the reported gradient ratios. [Theta geometry](nan_boundary_component_theta_metrics.json) · [Geometry audit](nan_boundary_component_theta_audit.json)

## Runtime and checks

The worker passed native full-head and differentiable A/B bitwise parity. The independent audit recomputed 640 boundary writes. Worst relative chord and radius errors were 0.668% and 0.173%. The successful GPU worker took 91.2 seconds and peaked at 8,192 MiB device-wide memory, 2.55 GiB host RSS, and 54.22°C. Theta preparation on CPU took 62.1 seconds and peaked at 1.34 GiB host RSS. Three earlier executions stopped before dose scoring. The retry preserved the original head input shape, recomputed second-visit activations during backward, and accumulated wide BPD basis reductions in FP64. [Attempts](nan_boundary_components_attempts.json) · [Replay](NAN_NATIVE_FEEDBACK_REPLAY.md)
