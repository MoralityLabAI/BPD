# MRD-01 v2 completed development audit

Run: https://github.com/MoralityLabAI/BPD/actions/runs/47675725530
Artifact: https://github.com/MoralityLabAI/BPD/actions/runs/47675725530/artifacts/15998842252
Source: 56e91a818c3887a0c1bc2991ceaf536c85b398cd
Artifact SHA-256 (download verified): b75b06c3549c33c731d95b74ceb56d22e2f6111c28463edb9b9de6b963b86f1e
Checkpoint SHA-256: 932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3

Both reference replay and native execution succeeded. Artifact contains 192 fit roots, 96 development roots, 288 distinct mask-orbit invariant digests and 768 intervention arms. All 192 development zero arms have exact full-logit parity. Maximum relative L2 delivery error 5.660343884452889e-7; maximum arm wall time 0.456135417 s; maximum reported child-process peak RSS 236.5859375 MiB; hard cgroup limit 6442450944 bytes. Confirmation generation/scoring both false.

| Metric | Visit 1 | Visit 2 |
|---|---:|---:|
| Ridge probe correct | 61/96 | 51/96 |
| Native head correct | 48/96 | 52/96 |
| Support - clean, logit margin | +0.146579 | +0.008905 |
| Sham - clean | +0.207043 | -0.053765 |
| Support - sham | -0.060464 | +0.062670 |
| Support - sham descriptive 95% bootstrap interval | [-0.168994, 0.038204] | [-0.016667, 0.143497] |
| Support selected cell correct | 89/96 | 90/96 |
| Sham selected cell correct | 89/96 | 89/96 |
| Unrelated selected cell correct | 89/96 | 89/96 |

Baseline selected cell correct 89/96; 81/96 baseline probabilities equal 1; raw logit margin range [-26.696669, 69.642189].
Primary early-minus-late support-minus-sham contrast -0.1231335 logits, descriptive 95% root bootstrap interval [-0.2430624, -0.0126845]. Registered minimum magnitude 0.5 logits; the hypothesized positive attenuation is unsupported.

EvalMath REDESIGN_OR_PILOT_ONLY: independence_unverified, target_below_mechanistic_variation_floor, confirmation_underpowered. Upper sham quantile 0.2383763 on the tanh(effect/10) scale, corresponding to 2.430519 logits for individual transformed sham magnitudes. Target 0.099668 (1 logit); adding roots alone cannot lower this variation floor under the registered preflight. Distinct mask invariants certify symmetry separation for generated roots, not independent population sampling.

Compute recommendation: REDESIGN_INTERVENTION, as a local recommendation rather than a verdict emitted by the pinned EvalMath version. The symmetric two-sided diagnostic in v3 is exploratory and remains restricted to synthetic Sudoku legality support; no conclusions about motivated reasoning or external authorization follow.
