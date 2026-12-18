# Exploratory FDN-07 with a Dory feature component

This separate pilot adds frozen, cached Q4 Dory activations to the native TRM's token embeddings. It does not modify the registered FDN-07 comparison or make an end-to-end language-to-action model. Six Dory prompts explicitly describe the true semantic role of each initial-bit/operation token. The same privileged role lookup is supplied to a matched random-feature control; a third arm is the original model without a feature table. Thus any observed difference compares these specific role-feature representations under a shared source of semantic side information.

On four new model/symbol roots, the Dory-feature arm scored **318/512 (62.11%)** on Maximin6 all-six correctness, versus **339/512 (66.21%)** for the matched random-feature arm and **300/512 (58.59%)** for the no-feature baseline. The paired pooled differences were -4.10 pp versus random and +3.52 pp versus baseline. This small, prompt-specific result does not show a Dory-specific advantage and is not a confirmatory comparison.

| Model component | Mean6 all-six /512 | Maximin6 all-six /512 | Maximin6 both I/X /512 | Maximin6 reset /7168 | Maximin6 full signature /512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 306 | 300 | 348 | 6980 | 260 |
| random | 365 | 339 | 371 | 7166 | 337 |
| dory | 318 | 318 | 342 | 7156 | 318 |

| Root seed | Baseline | Random role features | Dory role features |
| --- | ---: | ---: | ---: |
| 1261301 | 112 | 79 | 128 |
| 1261302 | 63 | 66 | 64 |
| 1261303 | 59 | 68 | 62 |
| 1261304 | 66 | 126 | 64 |

The four seeds are model/symbol environments conditional on one algebra; prefixes and words are repeated measurements. Each mode used identical initialization of trainable native weights, the same registered native architecture, 128 teacher updates and 32 updates for each ordinary/privileged intervention fit. Dory and random features have six roles, 32 dimensions, equal aggregate RMS and the same 0.25 embedding coefficient; random features do not control for every geometric property or prompt dependence. One random-feature draw and four roots do not calibrate a null distribution. All 12 intervention arms, per-word metrics and optimization traces are retained in the [receipt](hybrid-main.json).

The six fixed role activations came from the existing Q4 model SHA-256 `7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab`, two loops, graph site `l_out-95`, and a seed-71203 fixed 2560-to-32 random orthonormal projection. No Dory answer or gradient was used. The RTX 3050 offloaded four of 113 layers; repeated native capture had zero activation difference and matching full-head fingerprints. The feature audit reconstructed the projection within 6.14e-06; maximum projector orthogonality error was 4.77e-07. The main 368,640-endpoint audit and separate same-host replay audit passed; all 12 model/root records and raw hashes matched. The smoke was excluded. These checks do not independently recompute hidden states or establish a Dory mechanism.

The principal registered FDN-07 result is documented [separately](../RESULTS.md). This exploratory pilot is not the registered primary, BF16 transfer, a confirmed cross-gym effect, or equivalence across arbitrary continuation lengths. A stronger study needs independently registered model roots, multiple random controls and prompt paraphrases, an explicit end-to-end interface if that is the target, and fresh sham calibration before confirmation.

Raw native activations, feature matrix, NPZs and complete logs remain at `D:\Codex\fdn07-dory-component-20261208`; the [SHA-256 manifest](raw-manifest.json) is an inventory, not a backup. [Frozen plan](PLAN.md) · [Feature audit](feature-audit.json) · [Main audit](hybrid-main-audit.json) · [Replay audit](hybrid-replay-audit.json) · [Registration](registration.json).

The historical [scripts](scripts/) preserve the local runner and GPU guard, with machine-specific paths. To reproduce on another host, provide the same SHA-locked Q4 model and compiled pinned native reader, adapt those paths and run the frozen requests, feature audit, smoke, main, independent audit and replay in separate output directories. Identical hashes are only expected for the same host and environment. No model download, remote inference, sealed cohort, or merge was used.
