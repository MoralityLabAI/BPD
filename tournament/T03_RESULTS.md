# BPD-T03 registered development and retrospective stability audit

Source commit: 6c8dfebb981799abb0e231f16887b5d77c9b5c7b. [CI run 47494053060](https://github.com/MoralityLabAI/BPD/actions/runs/47494053060), six of six jobs successful. All 24 independently initialized teacher roots completed; 12 calibration roots and 12 comparison roots. Each root has eight evaluation cases, four signed boundary edits and five horizons. All 49,920 prediction rows (24 x 160 x 13 arms) are present; zero failed rows. The primary four entrants have 7,680 comparison rows. Root-weighted MSE remains descriptive. All 36 EvalMath comparisons returned REDESIGN_OR_PILOT_ONLY. No protected confirmation cohorts accessed.

## Registered results

| Gym | v1 | v2 | v2b | v2c | Zero | Native JVP | Exact depth 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| arc_style | 1.2041e-9 | 1.0112e-1 | 1.0946e-1 | 9.0326e-9 | 1.2934e-9 | 6.6098e-13 | 0/16 |
| blc_permutation | 2.7690e-5 | 1.2799e-1 | 1.2345e-1 | 2.6804e-5 | 2.6841e-5 | 1.0348e-4 | 5/16 |
| ctc_absorb | 4.4949e-4 | 4.2330e-1 | 4.7523e-1 | 4.4954e-4 | 4.4977e-4 | 4.1516e-4 | 9/16 |
| ctc_periodic | 1.1273e-3 | 4.6300e-1 | 4.8736e-1 | 1.0086e-3 | 1.0116e-3 | 1.2697e-1 | 7/16 |
| storyworld | 2.6530e-12 | 2.4753e-7 | 2.4707e-6 | 1.9495e-11 | 8.6736e-12 | 9.2377e-14 | 16/16 |
| sudoku4 | 8.7997e-7 | 3.0062e-1 | 3.2749e-1 | 3.1672e-7 | 3.0452e-7 | 1.6781e-2 | 0/16 |


Depth 64 is 62 continuation steps after the boundary at depth 2. All variants use the same discovery trajectories but actual fitting and prediction costs and retained model information differ. Only storyworld clears the 80% exact competence criterion; both comparison teachers finish all eight public-policy episodes. BLC and CTC finite-map tasks are endpoint/orbit classification, not a claim of native latent inverse dynamics or equilibrium convergence. Native JVP has privileged access; at deep horizons nonlinear saturation can make it worse than predicting zero.

v2c improves substantially over the same-round legacy dictionary reference (13.2x BLC, 1.50x CTC absorption, 1.09x periodic, 92.4x Sudoku, 13,161x ARC, 14.8 million x storyworld) but its improvements over the zero-effect predictor in the three finite-map tasks are respectively only 0.141%, 0.050%, 0.292%. It has greater error than zero in Sudoku, ARC and storyworld. No family passes the scientific or competence gate jointly. 

## Stability diagnosis (post-primary, exposed data)

From all downloaded CI archives, the offline audit recomputed 49,920 row losses and checked exact prediction-commitment and teacher SHA-256, complete paired coverage, dose/parity admission, aggregate scores and fitted spectral quantities. Total 50,526 checks; zero failed rows. Archive SHA-256 values match the Actions artifact digests. Run the included audit script on the ZIP files.

The fitted v2 transition has spectral radius >1 on 10/12 comparison roots (16/24 including calibration). Largest comparison radius 2.982652, 62-step induced norm about 5.30e29 (CTC absorption); largest calibration radius 9.869914 (ARC). The surrogate extrapolates a short fitted recurrence into a regime unsupported by the discovery data. This also affects the context-response v2b and the full-rank control.

The following diagnostic reuses the same exposed targets and archived matrices E,A,C. It uses nominal edit vectors from evaluation.pt (not the exactly delivered FP32 displacement). The two fixed algebraic scale rules were examined after primary outcomes: A/max(1,rho(A)/.98) and A/max(1,||A||_2/.98). They eliminate blowups yet mostly recover the zero-effect baseline. These scores do not replace the original entrants' results and are not a new registered comparison.

| Gym | Nominal original | Spectral cap .98 | Norm cap .98 | Zero |
|---|---:|---:|---:|---:|
| arc_style | 1.0112e-1 | 1.2332e-9 | 1.2338e-9 | 1.2934e-9 |
| blc_permutation | 1.2799e-1 | 2.6841e-5 | 2.6841e-5 | 2.6841e-5 |
| ctc_absorb | 4.2330e-1 | 4.4978e-4 | 4.4977e-4 | 4.4977e-4 |
| ctc_periodic | 4.6300e-1 | 1.0116e-3 | 1.0116e-3 | 1.0116e-3 |
| storyworld | 2.4753e-7 | 8.2773e-12 | 8.3835e-12 | 8.6736e-12 |
| sudoku4 | 3.0062e-1 | 3.0441e-7 | 3.0441e-7 | 3.0452e-7 |


For the next fresh-root round, use verified competence, stronger or task-sensitive edit effects, full paired state/response supervision, finite-horizon induced-gain bounds and a time-varying or context-conditioned transition. Compare against a calibrated zero predictor and exact finite native continuation at equal query/FLOP allowances. Do not impose universal contraction on real persistent modes: report transient gain and finite task effect, distinguish finite horizon from fixed-point claims, and reserve new roots for any guarded candidate.

## Evidence

Full root-level and horizon summaries, all six artifact IDs/digests and the retrospective nominal-dose numbers: [T03_COMPARISON.json](results/T03_COMPARISON.json). All original model/checkpoint arrays and raw prediction/target data are in the CI artifacts. For local replay:

```sh
python tools/audit_bpd_t03.py --output audit.json bpd-t03-*.zip
```

The audit reads only those explicit development artifacts. It does not run training or native inference.
