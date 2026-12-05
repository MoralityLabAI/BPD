# TRN-01 / TRN-02: constructed attention transport results

Source commits b99ab1f1 and 6332ed6d. These are numerical CPU fixtures on one shared, untrained, eight-dimensional attention model using the original TiedComponentLinear. Zero pretrained model or competition evaluations.

[TRN-01 CI](https://github.com/MoralityLabAI/BPD/actions/runs/47519305009) and [TRN-02 CI](https://github.com/MoralityLabAI/BPD/actions/runs/47519692785) contain the complete archived evidence. The [JSON](TRANSPORT_RESULTS.json) records scores and archive hashes. Independent offline replay verified both ZIP digests, manifest/array hashes, split exposure and score arithmetic. TRN-02 additionally replayed all 96 raw panels and 384 derived rows. There were 42 numeric score checks for TRN-01 and 6,021 raw/score checks for TRN-02, with no mismatches. TRN-01 has no raw-panel archive; preserve that limitation.

## First fixture

24 train roots, 16 evaluation roots, 80 panels, 840 actual forward calls including clean selection captures. All panels eligible. On held-out component edits the rank-four response basis retained 98.41%, 98.44%, 98.47% of response energy at three later reads. Clean-state PCA retained 75.62%, 76.22%, 79.60%. The random residual basis retained 42.34%, 57.00%, 72.65%.

The global predictor relative squared errors were .7751, .7402, .7071 (zero = 1). Contextual fit at ridge .01 failed: 11.6247, 12.5901, 13.8929. The privileged centered finite-difference diagnostic had about .00004 relative error. The strong geometry is not evidence of a uniquely BPD mechanism.

## Matched-response control

Fresh namespace: 24 train roots, 8 calibration roots, 16 evaluation roots. 96 eligible panels, 384 signed response rows, 1008 model forwards. No sham residual or full-head displacement. Max evaluation source vector rounding error 1.26545e-7. Rank fixed at four, ridge chosen from [.01,.1,1,10,100] only on calibration roots. BPD-global and contextual select 1; random-global selects 10; random-contextual selects 100.

Held-out component edits, retained response energy:

| Basis | First later read | Second | Third |
|---|---:|---:|---:|
| BPD response SVD | 99.228% | 99.242% | 99.234% |
| Matched random-source response SVD | 98.964% | 99.078% | 99.163% |
| Clean PCA | 49.002% | 65.651% | 74.673% |
| Untrained random residual | 45.314% | 37.425% | 48.839% |

Matched random-source basis explains nearly all component-response energy. BPD geometry has only 0.071–0.264 pp descriptive advantage here. The primary useful contribution is correct source-to-residual transport. Under these fixture conditions neither energy retention nor prediction proves that BPD selects task-relevant directions.

Held-out component edits, relative squared response error (zero = 1):

| Predictor | First later read | Second | Third |
|---|---:|---:|---:|
| Component-trained global | .6362 | .6474 | .6570 |
| Component-trained contextual | .8417 | .8762 | .9043 |
| Random-trained global | .8411 | .8401 | .8393 |
| Random-trained contextual | .9748 | .9745 | .9741 |
| Privileged local centered difference | .000534 | .000542 | .000558 |

The calibrated contextual predictor no longer diverges on the fresh fixture but loses to the global model. This is a different set of contexts and doses; improvement across fixture rounds does not isolate regularization. Random-edit prediction scores are also preserved in JSON. No independent model roots or task outcomes are present.

## Exact first-hop transport

The analytic single-head finite query formula matches observed evaluation residual responses with maximum absolute error 2.39288e-7 and relative squared error 4.17211e-11. The first-hop tangent has relative squared error .00046161. Later passes require ordered continuation. The formula applies to this fixture's effective Q/K/V and output projection; adapting it to native Inkling RoPE, GQA, normalizations, masking and routing requires explicit architecture parity.

## Next native work

Keep the matched random-response basis as a required control, along with the plain coda/logit blend. Use qualified storyworld tasks and a source-locked local checkpoint. Record independent world-level task gains, sham variation and physical dose before expanding the sweep. Freeze the measured residual basis per actual read site. The submitted lens must rely only on permitted same-visit activations and frozen parameters. Historical seals remain unchanged and native EvalMath preflight remains pending.

