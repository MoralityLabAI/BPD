# GG-BPD-08C BF16 delivery evidence replay

The earlier LT-07 statement that GG-BPD-08B BF16 delivery was unresolved did not include the subsequent GG-BPD-08C quantization-aware continuation. Source: BPD commit `7245e3fb19ef71880af07fe9c12daf4133ce6146`, `mechinterp/bpd/experiments/godel_globes/gg_bpd08c/evidence`. The existing study adapted the intervention to exactly representable, symmetric BF16 lattice displacements while retaining the original 1% vector-delivery threshold. It changed the chosen vectors and primary relative dose to 5%; it did not deliver the original 48 arbitrary GG-BPD-08B requests within 1% or fix arbitrary BF16 addition.

`audit_gg08c.py` verifies all 132 files in that evidence manifest, invokes its native replay auditor, and records source and manifest hashes. On this CPU the offline replay passed: four clean-versus-zero full-vocabulary matches, 20 previously executed nonzero native arms checked, exact recorded delivery for those arms, and identical first-run/replay outcomes and seven geometry failures. The pinned EvalMath output also reproduced. This run made **no new model calls**; `gg08c_audit/` contains the result and resource receipt.

The underlying GG-BPD-08C study ran on one model, with four unsealed arithmetic roots. At its primary 5% dose, three roots passed all signed component/sham geometry and delivery gates, while one failed radial matching; all 12 arms on the three complete primary roots retained the correct top-one answer. Seven of twelve root/dose conditions failed and were not executed. The three complete primary differences are all zero; the original study's EvalMath result is `REDESIGN_OR_PILOT_ONLY`, without a calibrated sham tail or meaningful empirical power estimate. This is evidence that *some newly selected lattice-compatible vectors* can be delivered exactly, not resolution of every BF16 request, general behavioral safety detection, or a confirmed BPD causal effect. The adaptive calibration and the difference between component and sham factor-span projections further limit interpretation.

Reproduce with the locally available, source-pinned GG-BPD-08C directory and no model download:

```text
python -m Manifold.gym.looptrace07_native.supervise --receipt OUT/resource.json python -m Manifold.gym.looptrace07_native.audit_gg08c --source PATH_TO_GG_BPD08C --out OUT
```

Do not relabel 08B's 48 original failed requests as delivered, impute the failed 08C arms, or treat the exposed roots as confirmation.
