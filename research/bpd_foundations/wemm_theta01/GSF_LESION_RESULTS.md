# Repairing a reversible component lesion in GSF-10

**The exact inverse recovered all 17 decisions that the lesion broke. WeMM-conditioned Theta recovered seven and corrupted two surviving clean decisions. Direct task feedback in the same component mask recovered eight and corrupted two.** Native Qwen, aligned WeMM, and wrong-key WeMM recovered and corrupted the exact same cases across all three models. The registered WeMM/Theta effect versus direct feedback was **−0.35 percentage points** on retention of originally correct decisions. [Protocol](GSF_LESION_PROTOCOL.md) · [Per-case audit](gsf_lesion_audit.json) · [Strict EvalMath](gsf_lesion_preflight.json)

| Repair | Correct overall / 288 | Originally correct retained / 180 | Lesion-induced errors recovered / 17 | Still-correct clean decisions corrupted |
|---|---:|---:|---:|---:|
| Lesion only | 177 | 163 | 0 | 0 |
| Exact inverse | 180 | 180 | 17 | 0 |
| Shared initial proposal | 173 | 161 | 3 | 5 |
| Direct gradient, selected components | 184 | 169 | 8 | 2 |
| WeMM/Theta, selected components | 178 | 168 | 7 | 2 |
| Qwen/Theta, selected components | 179 | 168 | 7 | 2 |
| Wrong-key WeMM/Theta, selected components | 179 | 168 | 7 | 2 |
| WeMM/Theta, random mask A | 182 | 165 | 5 | 3 |
| WeMM/Theta, random mask B | 186 | 167 | 7 | 3 |

The lesion also made **14 originally incorrect decisions correct**. On seed 659 it raised overall accuracy from 71 to 74 of 96 while breaking five originally correct predictions. Random mask B had the highest aggregate overall accuracy. The direct gradient retained the most originally correct decisions among the fitted arms. The repair tally and overall accuracy track different effects of the same physical edit.

## Component geometry

The model-specific difference was the mask's overlap with the damaged components. The following diagnostic was computed after the readout using the exact dense weight inverse. Feedback never used that inverse vector.

| Checkpoint | Damaged components represented in fit mask | Squared inverse-weight norm in that mask | Inverse cosine, direct | Inverse cosine, WeMM | Inverse cosine, Qwen | Inverse cosine, wrong key |
|---|---:|---:|---:|---:|---:|---:|
| Archived | 1/4 | 0.219 | 0.243 | 0.235 | 0.234 | 0.226 |
| Seed 431 | 1/4 | 0.296 | 0.169 | 0.113 | 0.082 | 0.123 |
| Seed 659 | 4/4 | 1.000 | 0.528 | 0.946 | 0.906 | 0.925 |

In seed 659 all three Theta variants retained two more originally correct decisions than direct feedback, recovering three of five lesion errors with zero new corruptions. Their higher alignment with the known output-weight inverse is a checkpoint-specific numerical observation. On the other two seeds the selected mask omitted three of the four damaged components and all three Theta variants retained fewer originally correct decisions than direct feedback. The three model-level differences were **−2/96, −1/96 and +2/96**. EvalMath returned `NO_POSITIVE_PILOT_SIGNAL`. Three roots do not provide the matched-sham tolerance bound or a confirmation cohort. [Root-level observations](gsf_lesion_metrics.json) · [Preflight inputs](gsf_lesion_preflight_input.json)

## Verification and resources

- Each checkpoint had 64 fit and 96 development prefixes. The two new checkpoints each had 256 independent training prefixes. Training used the original deterministic GSF-10 rule, with distinct seeds and prefixes and a fixed 240-step final-only recipe. An independent training replay reproduced both checkpoint files and state hashes exactly. The 992 study prefixes were disjoint across cohorts and excluded 6,384 earlier prefixes. [Training replay](gsf_lesion_training_replay.json)
- The audit verified **2,592** physically matched state writes and **54** weight updates. Maximum relative state chord error was **6.11 × 10⁻⁸** and maximum relative state radius error was **2.51 × 10⁻⁸**. Earlier full-head logits and untouched positions were bitwise identical. The native and dense matched repair paths agreed on all full-head decisions with a maximum logit difference of **5.68 × 10⁻⁵**. The exact inverse reproduced the clean full logits within **9.54 × 10⁻⁷**.
- The two new CPU target fits took **4.48 s** together including verification, and the repair run took **78.05 s** with **1.26 GiB** sampled peak RSS. It reused the verified WeMM and Qwen metadata vectors on the CPU, with every checkpoint kept local. All 16 family tests passed. [Replay commands](GSF_LESION_REPLAY.md)

This pilot identifies a sharper BPD target than another metadata sweep. A fit-only component rule must reliably cover the directions in which the model was damaged. The seed-659 result supplies a concrete case for testing that rule on an independent lesion and checkpoint with a fixed negative control.
