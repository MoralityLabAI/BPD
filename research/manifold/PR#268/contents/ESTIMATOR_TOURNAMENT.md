# N2 synthetic nonlinear estimator tournament

Source frozen before local execution at e61819c3fa4e2dc3b621beb7c684ece841579d13. Source blob c0a5fb8fb96d7c26130d4a3656970d5c65d80a26 matched the executed file. The complete per-case JSON is reproducible from:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' timeout 25s python Manifold/gym/hcm_bpd01/estimator_tournament.py > tournament.json

NumPy 2.3.5; 1.46 s outer wall, 98192 KiB maximum process RSS, hard container memory limit 4 GiB. Timing fields and floating-point details can vary. Aggregate receipt is checked in as estimator_tournament_summary.json. Original local full receipt SHA-256 c1d4fd566260f86cee849b68a65b729f86d6a4651379e8a529e7b2d475a8af5c.

96 systems, 16 each of linear, even quadratic, saturating, variance-only, mediated and null mechanisms. Fixed intervention at first transition; half of each family have shared nonstationary clock drift. Oracle conditional KL at fixed pre-state integrated over 4096 separately seeded roots. All five fixture checks passed. For each arm, 768 fit and 1024 evaluation roots; common innovations for paired displacement on a separate seed. These designed systems are neither random samples of real models nor scientific confirmation.

| Estimator | AUROC | Spearman | Precision at 64 |
|---|---:|---:|---:|
| Paired displacement | 1.0000 | .9958 | 1.0000 |
| Conditional fitted KL | .8828 | .8335 | .9062 |
| Mean finite-difference Jacobian proxy | .8745 | .8565 | .8438 |
| Held-out conditional log ratio | .8281 | .7193 | .8438 |
| Joint path Gaussian log ratio | .7334 | .7212 | .7656 |
| Second-order reversal response | .5596 | .3039 | .6719 |
| First-order reversal response | .5010 | .0794 | .7031 |

The path estimators use Gaussian approximations and raw reversal, not true physical entropy production or the paper's Hamiltonian mechanism estimator. Finite-sample held-out log ratios may be negative. The immediate gold excludes mediated paths; joint path scores are not designed solely for that target. In the null family the baseline reversal score has median 2.3701 without clock and 16.7609 with clock. Even the zero-clock fixture is nonstationary at initialization. These are nuisance reversal effects. The paired displacement score benefits from exact common random numbers and zero null changes; it measures a simulator-specific coupling of stochastic trajectories, not KL. Its advantage could diminish under independent innovations or inaccessible stochastic state. The conditional Gaussian surrogate has fitting bias; oracle variance-only median .1393 vs fitted conditional KL median .4836. Do not infer transfer of the perfect ranking.

Decision: keep projected path arrow as a diagnostic arm, with explicit clock/initialization controls. Prioritize direct paired finite-dose response for deterministic TRMs, signed JVP/finite differences for local response, and conditional density methods for independently sampled noisy interventions. For the next noisy-surrogate pilot, stress independent and partially shared innovations and compare equal-call budgets. Measure direct and multi-visit mediated effects separately. No estimator was selected for sealed confirmation or a native behavioral trial.

The local checkpoint and BPD factors are absent; direct Hugging Face DNS and web retrieval of the checkpoint failed. Pretrained N0 remains blocked, and no native data, repair outcomes, EvalMath power results or confirmation access are claimed.
