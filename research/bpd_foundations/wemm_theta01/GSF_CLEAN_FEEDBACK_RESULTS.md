# Clean-head feedback improves matched BPD repair

**Switching the WeMM/Theta update target from task labels to the paired clean head restored more of the decisions broken by the lesion and corrupted fewer survivors.** At the same state dose and in the same component mask, clean-head feedback repaired **39 of 53** lesion errors and corrupted **16** surviving clean decisions. Task feedback repaired **21** and corrupted **31**. On the registered endpoint, clean-head feedback retained **33 more originally correct decisions out of 1,152 cases**, an equal-checkpoint increase of **2.86 percentage points**. The gain was positive on nine of twelve newly trained models, with two ties and one decrease. [Protocol](GSF_CLEAN_FEEDBACK_PROTOCOL.md) · [Root and case evidence](gsf_clean_feedback_metrics.json) · [Audit](gsf_clean_feedback_audit.json)

| Repair arm | Overall correct / 1,152 | Originally correct retained / 805 | Lesion errors recovered / 53 | Surviving clean decisions corrupted | Mean KL to clean |
|---|---:|---:|---:|---:|---:|
| Lesion | 787 | 752 | 0 | 0 | 0.06916 |
| Exact inverse | 805 | 805 | 53 | 0 | 0 |
| Initial proposal | 784 | 741 | 12 | 23 | 0.10391 |
| WeMM/Theta, task NLL | 790 | 742 | 21 | 31 | 0.10970 |
| WeMM/Theta, paired clean KL | 798 | 775 | 39 | 16 | 0.03123 |
| WeMM/Theta, shuffled clean KL A | 734 | 686 | 5 | 71 | 0.23186 |
| WeMM/Theta, shuffled clean KL B | 749 | 700 | 7 | 59 | 0.22544 |
| Direct gradient, task NLL | 799 | 752 | 28 | 28 | 0.09903 |
| Direct gradient, paired clean KL | 807 | 786 | 47 | 13 | 0.01759 |
| Qwen/Theta, paired clean KL | 799 | 772 | 40 | 20 | 0.03119 |
| Wrong-key WeMM/Theta, paired clean KL | 797 | 774 | 38 | 16 | 0.03134 |

The direct gradient gained **34** retained decisions when it received the clean head and was the strongest fitted arm on clean retention, repairs and KL. The clean objective's effect therefore extends beyond the WeMM bridge and sampled Theta subspace. Qwen and the wrong WeMM key finished close to matched WeMM. The two shuffled teachers kept the same period-stratified clean-output distributions and lost the prefix pairing. Their lower retention separates matched feedback from merely exposing the optimizer to a clean output distribution. The WeMM clean objective reduced KL to the native head by **71.5%** versus the WeMM task arm. The task arm had lower task NLL, **0.99288** versus **1.01991**, because the clean teacher preserves some initially wrong predictions as well.

## Resolution and verification

The root-paired retention effect exceeded the registered 2-point practical floor. The strict planner reported `PILOT_SIGNAL_ABOVE_FLOOR` and returned `CALIBRATE_SHAMS` with exit 2. The largest observed sham difference was **4.17 percentage points**, which exceeds the observed **2.86-point** gain. Twelve development roots do not provide the distribution-free 95/95 sham bound, and the run designates no sealed confirmation set. [Root-paired EvalMath input](gsf_clean_feedback_preflight_input.json) · [Strict preflight](gsf_clean_feedback_preflight.json)

- All twelve trained checkpoint files, state hashes and both registries reproduced exactly. The procedure trained on fresh source-law prefixes and excluded **10,704** older prefixes. The **4,992** new prefixes were unique across checkpoint and task roles. The paired component mask contained an average **89.3%** of the exact inverse weight's squared norm. [Training replay](gsf_clean_feedback_training_replay.json)
- The independent audit verified **12,672** state writes and **288** weight steps. Maximum relative state-chord error was **6.90 × 10⁻⁸** and maximum radius error was **3.50 × 10⁻⁸**. The exact inverse restored all 53 lesion errors and matched full clean logits to **1.20 × 10⁻⁶**. Native BPD and dense repair shared all full-head decisions. Their maximum logit difference was **8.35 × 10⁻⁵**, inside the registered numerical gate.
- The first coarse FP32 directional difference missed the selected check tolerance. An FP64 epsilon sweep on the same first root and fixed pair of component directions converged for both the clean and shuffled KL objectives. At step 0.0001 its maximum discrepancy was **3.69 × 10⁻⁴**. The FP32 and FP64 analytic slopes differed by at most **6.31 × 10⁻⁵**. The published fit receipts label KL values as KL and task NLL as NLL. This corrects the generic runner's original fit-loss label without changing values or readouts. [Gradient check](gsf_clean_feedback_gradient_check.json)
- Training took **17.89 s** in the original run. Feedback took **330.16 s** on CPU at **1.27 GiB** sampled peak RSS. The verified GPU-generated WeMM vectors and CPU Qwen vectors were reused. All 21 family tests passed. [Replay commands](GSF_CLEAN_FEEDBACK_REPLAY.md)
