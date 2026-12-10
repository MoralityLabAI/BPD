# Trained Dory/TRM state bridge: exploratory pilot

## Result

The trained true-state bridge corrected **2 of 24** held-out continuation predictions relative to the unmodified TRM and introduced no errors: **16/24 (66.7%) versus 14/24 (58.3%)**. The trained wrong-state control also scored **16/24 and made exactly the same 24 predictions**. All arms got all six reversible words right on 2 of 4 contexts. The bridge improved this small sample relative to no bridge, but the matched control provides **no evidence that the correct H/L state was responsible**.

| Arm | Correct /24 | All six correct /4 contexts |
| --- | ---: | ---: |
| No bridge | 14/24 | 2/4 |
| Untrained bridge, true state | 15/24 | 2/4 |
| Trained bridge, true state | 16/24 | 2/4 |
| Trained bridge, wrong state | 16/24 | 2/4 |

The untrained bridge scored 15/24. The true-state trained bridge had one paired gain and no losses against it. Training loss fell from 2.043 to 1.190, and both true- and wrong-state bridges fitted 33/40 training steps. Those 40 examples repeat words and steps within four contexts and one model; they are not 40 independent roots.

## Interface and evidence

The native TRM's 128 H/L coordinates were flattened and mapped through a fixed orthonormal 128-to-2560 projection. A normalized version was written into the live Q4 Dory computation at `l_out-55` with a norm equal to 5% of that site's norm. This gives Dory a fixed projection of the direction of the full H/L state; normalization discards its absolute norm. The wrong-state control received the paired opposite-initial-bit no-bridge H/L state at the same dose and the same task text. The Dory text explicitly described the unary operations and state inversion, so it is privileged task information and is not a language-to-action benchmark.

Dory's later `l_out-95` state was projected to 32 features. A 32-to-32 return bridge was optimized for 256 steps by next-token cross entropy through the frozen TRM, with a return displacement of 10% of its input-token norm. Dory and the input projection remained frozen and outside autograd. Training used saved live-Dory features on no-bridge teacher-forced intermediate states; held-out evaluation recomputed Dory at every step from each true-state arm's current state, or from the paired mismatched state for the wrong-state control. That training/test distribution shift is a limitation.

The Dory write-back and later-state effect passed a preregistered smoke: the true-state write changed a later Dory state by up to 0.000621 and changed the Dory output-head fingerprint. True and wrong state writes produced different later Dory states in 40/40 training and 40/40 test pairs, but the two trained TRM arms still made identical predictions. The native runtime performed **283 Dory forwards**; four layers were offloaded on the RTX 3050, with no cgroup OOM. The local checkpoint's Dory SHA-256 was `7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab`.

The independent [audit](audit.json) reconstructed the TRM states, all 202 native state writes and the held-out TRM logits from saved Dory responses. Maximum reconstructed write and held-out logit errors were 0 and 0; it did not rerun Dory. Unit and native-gradient integration tests passed. The strict [EvalMath planning check](preflight-report.json) was run retrospectively on one model root, with 1/4 all-six within-root resolution and hypothetical FDN-07 thresholds; it exited 2 with `NO_POSITIVE_PILOT_SIGNAL`. Its confirmation count is hypothetical, not an authorization.

The four test contexts are disjoint from bridge fitting and from the earlier live-Dory probe, but the same native model had previously been scored over its development roster. All observations share one model and one unary algebra. There is no sealed confirmation, cross-model claim, BF16 claim or evidence that these results extend to other tasks. Do not interpret the +2/24 as a reliable gain. A useful next step would test more independent native models and matched state controls, train on a broader set of histories, and evaluate whether true-state conditioning beats wrong-state conditioning before scaling.

Raw Dory activations, response/request logs, the trainable checkpoint and projection matrices remain at `D:\Codex\fdn07-trained-dory-bridge-20261208`; the [SHA-256 manifest](raw-manifest.json) is an inventory, not a backup. The separate native TRM checkpoint used was SHA-256 `0dda5d995ca61e557ae8bf03c3c753e23beaafe6b4eff59e26ede6e513a4302c`. [Protocol](PLAN.md) · [Results](results.json) · [Audit](audit.json) · [Sensitivity](sensitivity-audit.json) · [Smoke](smoke.json) · [Preflight](preflight-report.json).

The [scripts](scripts/) retain the local training, native-streaming reader, tests and audit. Their paths are machine-specific; replay requires the pinned native TRM checkpoint, existing Q4 Dory model, compiled reader dependencies and GPU, with paths adapted for the host. Held-out TRM logits were reconstructed from saved Dory outputs; the entire native Dory run was not replayed. No pretrained model download, remote inference, protected cohort, confirmation release or merge occurred.
