# BPD-QV-03: exact-dose recurrent quantization transfer

**NO_POSITIVE_PILOT_SIGNAL.** Development-only synthetic experiment, no confirmation or native BPD claim. Prior source and QV-02 result: https://github.com/MoralityLabAI/BPD/tree/11964db205a6ceef47742e13dbfa61b83cae8061/mechinterp/bpd/experiments/qv02_cpu_transfer . Read AGENTS.md and EvalMath skill; QV-02 tests 5/5 and all 680 count cells replayed exactly, preflight byte-identical (strict exit 2). QV-03 registration SHA256 8b42977f8b10fec497f00dbbfdd967631035f270a3d6aff9509cf10c9c8c8379 written before QV-03 smoke and readout; no external timestamp lock. All 12 new model roots retained. 560 parameters, 23 states, 8 latent dimensions, 200 pretrain steps then 100 matched donor/receiver steps; training through depth 4, source-only metric through 8, dev through 16. 387 receiver affine tables for training, 96 disjoint development tables per root, all 23 starting states per table (2,208 cases/root, 26,496 model-root cases; five repeated depths). No test-table overlap, donor families exclude affine maps except translations with a=1; all families use common transition-execution structure. No confirmation partition created. Training seeds, table splits, label permutations are independent across 12 model-root units. Roots are not independent task families.

3-bit symmetric rowwise fake quantizer (-3..3), frozen receiver scales for lattice arms, exactly one signed unit-code move per eligible row of Q/K/V. All 24 rows eligible in every root. 11 physically dose-matched arms/root, 132 delivered interventions, 24 changes each, global norm 2.00275..2.62727 across roots, max within-root spread 4.6045e-8. Each delivered row norm checked against its fixed scale in float64; E/O unchanged. FP, PTQ and receiver QAT are diagnostic baselines with different doses. QAT uses dynamic scales in training and its own row scales in evaluation. QV rank constraints apply to continuous directions before lattice snapping; the delivered integer edits need not be rank two. Source metric computed by exact forward autodiff on 36 source draws through depth 8; full 192x192 Gram with ridge .05 normalized by mean diagonal. Max relative independent JVP comparison error 1.4200e-6. Jacobian factor optimization initialized at ordinary SVD; 120 Adam steps best objective, no global optimum guarantee. Lattice coordinate descent four sweeps, same initialization/dose for Euclidean/Jacobian arms. Euclidean result identical to uncompressed donor snap for all 12 roots. Mean relative Jacobian rank objective reduction 48.982%, lattice objective reduction 55.981%.

## Full arm ledger
| Arm | Mean accuracy % | Depth 16 accuracy % |
|---|---:|---:|
| fp | 100.000 | 100.000 |
| ptq | 84.067 | 60.481 |
| qat | 96.378 | 91.486 |
| donor | 71.276 | 40.097 |
| svd | 69.121 | 38.836 |
| cov | 75.891 | 48.007 |
| jac | 68.129 | 37.972 |
| jac_flip | 53.974 | 15.889 |
| sham0 | 58.605 | 18.490 |
| sham1 | 60.847 | 22.313 |
| sham2 | 62.052 | 25.985 |
| sham3 | 64.341 | 30.420 |
| lattice_euc | 71.276 | 40.097 |
| lattice_jac | 68.931 | 41.855 |

Primary development effect (jac minus cov at depth 16) -10.0355pp; 3 positive, 8 negative, 1 tied root; descriptive 50,000-root-bootstrap 95% [-30.8499,+10.0921]pp (NumPy RNG seed 832031). Root SD 37.7163pp. Jacobian vs SVD -0.8643pp, vs PTQ -22.5091pp (1/12 improved), vs sign-flip +22.0826pp (8/12 improved). Lattice J vs Euclidean +1.7588pp (6/6, bootstrap [-10.6016,+15.3496]pp), vs PTQ -18.6255pp. All correction arms worse than PTQ on average. At depth16, Jac recovered 2589 cases and corrupted 8553 versus PTQ, covariance 4190/7495, direct lattice Jac 2229/7164, QAT 9711/1496. FP 100% across every root/depth; one PTQ root also 100%, mandatory edits hurt it. Mean latent RMS drift at depth16: PTQ 1.9994, QAT .9326, SVD 2.4821, cov 2.2428, Jac 2.5142, lattice Jac 2.3515.

EvalMath strict exit 2, **NO_POSITIVE_PILOT_SIGNAL**. Registered primary at depth16, 8pp floor, 12pp target, 65 conservative comparisons (13 non-PTQ arms times five depths), 64 hypothetical confirmation units, minimum exact-sign roots 11; 12 actual development roots only. Worst observed absolute sham minus PTQ 86.4583pp; worst absolute sham minus cov 89.8551pp (matched-dose alternative). 95/95 sham bound absent, minimum 59 roots for sample max; hypothetical 80% power at 12pp target estimated 1573 roots before sham calibration, not a recommendation. No seal, underpowered and negative primary. All secondary analyses descriptive and no multiplicity-adjusted discovery. Stop scaling this intervention; no new GPU budget. QV-03 is a mechanistic negative directional pilot, not a population refutation of QV.

## Reproduction and limits

Environment Python 3.13, torch 2.10.0+cpu, one thread. Run from this directory:
```sh
python -m unittest -v test_experiment.py
python experiment.py
python verify.py
python evalmath_preflight.py --pilot pilot.json --out preflight-replay.json --strict --report
```
Local tests 5/5 passed. First run 26.657s, exit 0. Complete second run exit 0; all 840 accuracy cells and full 12 root dictionaries reproduced exactly (split manifests, accuracy/recovery/corruption, latent drift, physical delivery, JVP and source objectives). Verify.py checks integer counts, split/dose and recovery accounting; full-dictionary comparison can exclude top-level elapsed_s. Cross-host replay untested. No hosted QV03-specific tests verified at time of commit. counts.csv records all 840 correct counts, root_audit.csv dose/JVP/objective checks. Full detailed raw results.json (524788 bytes) SHA256 f1a2f53d34ad59da4f359d3bff8fbb02c343bcd501e7d8b49ba925a2bc15abf3; arm_receipts.csv SHA256 733e139d701aebdd318b33a0ab530a1b49c58691d6921e29f7b0fd87f2336eb1. Detailed raw artifacts in local replay zip; remote source regenerates them. No packed kernels, GPU, native BPD, stronger PTQ beyond this rowwise baseline or broader task families tested. Physical dose matching in this synthetic lattice does not prove a general robust correction.

## QV-04 redesign proposal

Stop trying to approximate v_D alone. Use receiver FP quantization residual e=Q(W)-W and source-safe unlabeled calibration to estimate J_R. Optimize ||J_R(e+delta)||^2 plus a donor-prior term lambda||delta-v_D||^2, legal sparse code changes and zero/no-op candidate. Include all quantized weights in e, even when only core can change; compare donor-prior to residual-only optimization at matched move budgets, zero-dose PTQ, identical-budget random control and receiver QAT diagnostic. Disjoint calibration and evaluation tables. Receiver unlabeled calibration is PTQ/calibrated transfer, not zero-shot. Preregister sparse budgets (0, 1, 2, 4, 8, 16, 24) and choose only on calibration, use no-op if predicted improvement fails; verify physical dose and report selection exposure. Nonlinear FP trajectory distillation check vs first-order objective; record all failures. Fresh independent roots, EvalMath gate, no confirmation or GPU until justified. Preserve old cohorts and receipts. Use a dedicated branch, commit and verify remote.
