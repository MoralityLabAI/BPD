# TRN08 retrospective native diagnosis

Source data: TRN08 #256, commit 66c982bfe814a7b26b70005ad3dfbd1b62b442e2.
Diagnostic source 93735fe10b4b6f8a0ec16b30241c98bdeccc589c; [CPU run](https://github.com/MoralityLabAI/BPD/actions/runs/47612876689). The script checked committed array, panel, map and source-manifest digests, native checkpoint/site identities and disjoint root/prompt/token IDs; replayed signed response arrays and centered logit differences. No new model forwards or full-head training. All populations are previously exposed.

## Source geometry

| Source arm | Effective rank, eight discovery roots | Effective rank, four effect roots |
|---|---:|---:|
| Component | 1.000123 | 1.000111 |
| Random | 1.000112 | 1.000098 |

Both banks contain effectively one direction. A rank-one component writes along its fixed U direction; the random control reused seed 111. BF16 delivery perturbs the directions slightly. These source-direction diagnostics do not imply that the nonlinear downstream response matrices have rank one.

The frozen joint BPD atlas retains 6.487% and 3.076% of measured component-response energy on the four fresh-in-TRN08 effect roots at visits 29/41. The matched random-source atlas retains 2.443% and 1.231%. This is a descriptive alignment difference with very low absolute capture, not an established semantic benefit.

## Fixed ridge effect prediction, relative squared error

Zero prediction = 1. Fit on all 32 discovery signed rows and evaluate the separate 16 signed rows. Fixed ridge=1 with normalized mean row energy; no hyperparameter search.

| Representation | Visit 29 | Visit 41 |
|---|---:|---:|
| clean_supervised | 1.07745 | 1.56467 |
| joint_bpd | 1.04642 | 1.01339 |
| joint_random_source | 1.04948 | 1.02244 |
| raw | 1.02471 | 0.99120 |
| sae | 1.06831 | 1.18092 |

All projected representations exceed the zero predictor's error at both sites. Full raw response narrowly beats zero at visit 41 only. The effect bank has only four independent roots.

## Label and task structure

At both label budgets, the family-conditioned modal label fitted on the common map roots and the incremental supervised roots gets 3/8 evaluation cases (37.5%). This privileged diagnostic knows task-family metadata and a training label prior. It is not a legal activation-only lens comparator. All eight evaluation label IDs are present in the available labels at both budgets. The map and lens-label corpus contains nine distinct token labels at +8 and thirteen at +32. Both arithmetic evaluation cases repeat the discovery addends; both Boolean cases repeat the discovery truth assignments. Renamed graphs and distinct hashes are not sufficient to claim grammar-independent transfer.

A fixed ridge diagnostic using the 13-token global training label roster yields:
| Representation | +8 visit 29 | +8 visit 41 | +32 visit 29 | +32 visit 41 |
|---|---:|---:|---:|---:|
| clean_supervised | 50.00% | 50.00% | 37.50% | 37.50% |
| joint_bpd | 37.50% | 12.50% | 25.00% | 12.50% |
| joint_random_source | 25.00% | 37.50% | 37.50% | 25.00% |
| raw | 50.00% | 50.00% | 37.50% | 25.00% |
| sae | 37.50% | 25.00% | 37.50% | 37.50% |

This small-roster classifier includes the common labeled map roots and actual selected incremental roots. The global label roster comes from both training budgets, and does not reproduce the full 200,058-token native unembedding problem. Its numbers are not new official or native full-vocabulary accuracy. No candidate selected from the exposed evaluation.

## Decision

Preserve the native pilot's REDESIGN_OR_PILOT_ONLY status. Next test latent semantic counterfactual pairs and intervention alignment against independently seeded random writes, with fresh logical configurations and verified same-local-model competence. Do not widen translator rank or increase optimizer budgets on this exposed sample. See [TRN09_ENTRY_GATE.md](TRN09_ENTRY_GATE.md). No NDIF, no new confirmation cohort, no scientific winner.
