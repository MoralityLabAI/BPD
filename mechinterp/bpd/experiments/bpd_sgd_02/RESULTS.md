# BPD-SGD-02 development results

**The enrichment passed both provisional closure audits and failed the repair advancement screen.** Signed expanded edits repaired two boards on the first fit and none on the second, while harming two clean boards per fit. The full-site gradient repaired two and three boards respectively with zero clean-board harms. EvalMath stayed gated. This is a native development pilot.

## Cohort and intervention

The pinned frozen 7M Sudoku TRM, trained BPD factors and inherited physical-weight instrument matched SGD-01. CPU FP32 zero-edit parity was exact for both recurrent states, all logits and the halt head at every visit on all 32 screened boards. The fixed screening pool contained eight roots at each of 22, 23, 24 and 25 clues. Seven boards were baseline-incorrect and 25 were correct. All seven incorrect boards and the first four correct boards entered assessment. The target of eight incorrect boards fell short by one, and the registered minimum of six incorrect and four correct boards was met.

The core unit is the independent Sudoku root. The two fits and the two signs are repeated measurements on each selected root. Screening and assessment IDs preserve the same source puzzle for each selected board. Fit roots, audit roots and screening puzzles passed the identity and content-hash overlap checks against SGD-01. Existing sealed splits were preserved.

Each signed arm used the negative fit-gradient projection at a fixed Frobenius dose of 0.03771177, corresponding to 0.5% of the frozen site weight norm at `layers.0.o_proj.weight`. The edit persisted across all visits. The sign was chosen from two construction roots per fit using average blank-digit cross entropy at visit 7. Whole-board correctness at visit 42 was the primary endpoint. The opposite sign had the same forward budget and was scored as a diagnostic. The previous covariance arm used the unsigned leading rank-one mode from the two projected fit gradients and retained both signs.

## Independent curvature audit

Each fit expanded from four to eight physical Frobenius-orthonormal columns. The audits used fresh roots and separate HVP blocks for the seed and added columns. Leakage is the residual Frobenius norm divided by the full action norm.

| Fit seed | Seed action outside rank-four BPD | Seed action outside enriched rank eight | Full expanded action outside rank eight | Added-direction action outside rank eight |
| --- | ---: | ---: | ---: | ---: |
| 270201207 | 99.94% | 30.49% | 48.69% | 48.71% |
| 270202207 | 99.98% | 13.28% | 39.96% | 39.99% |

Both fits cleared the registered provisional leakage gate. Raw rank-matched BPD, shuffled BPD and random subspaces each left more than 99.9% of the same held-out seed action outside their span. The enriched subspace captured 54.54% and 47.20% of the independent audit gradient norm, versus 1.57% and 1.81% for raw rank-eight BPD. Projected Hessian asymmetry stayed below 9 × 10⁻⁸ relative Frobenius norm. These measurements cover one audit root per fit. Optimizer stability and covariance calibration require separate work. [Fit 270201207 audit](receipts/fit-270201207/audit.json), [fit 270202207 audit](receipts/fit-270202207/audit.json)

## Whole-board outcomes

The table uses the fit-selected descent sign for signed arms. Covariance is a separate descriptive row that counts whether either of its two unsigned directions produced the outcome. Every arm received two forwards per root.

| Arm | Repairs on fit 270201207 | Harms on fit 270201207 | Repairs on fit 270202207 | Harms on fit 270202207 |
| --- | ---: | ---: | ---: | ---: |
| Expanded signed descent | 2/7 | 2/4 | 0/7 | 2/4 |
| Raw rank-matched BPD | 0/7 | 0/4 | 0/7 | 0/4 |
| Rank-four BPD | 1/7 | 0/4 | 1/7 | 0/4 |
| Shuffled BPD | 0/7 | 0/4 | 0/7 | 0/4 |
| Random subspace | 0/7 | 0/4 | 0/7 | 0/4 |
| Full-site gradient | 2/7 | 0/4 | 3/7 | 0/4 |
| Previous covariance selector, either sign | 2/7 | 0/4 | 1/7 | 0/4 |
| No-op | 0/7 | 0/4 | 0/7 | 0/4 |

Expanded had two wins over raw rank-matched BPD on the first fit, zero on the second, and zero reverse discordances. Both first-fit wins were fit-discordant. The full-site gradient repaired the same two boards on the first fit and three on the second. The expanded opposite sign repaired one board per fit with zero clean harms. It remains diagnostic under the registration. All 352 root-by-fit-by-arm-by-sign observations were delivered and scored, with maximum relative nonzero dose error of 2.24 × 10⁻⁸ and exact no-op full-logit parity. [Per-fit and joint outcomes](receipts/analysis.json)

All seven incorrect boards contained stable, confidently wrong cells at visits 21 and 42, totaling 111 distinct blank cells. The expanded descent sign recovered 33 and 14 of these cells across the two fits. The full-site gradient recovered 45 on each fit. Across all 11 roots, expanded reclaimed 47 and 20 cells and corrupted 35 and 38. These cell totals describe the mechanism at the fixed dose. Whole-board repairs remain the primary outcome.

On the seven incorrect roots, mean visit-7 loss fell by 1.741 and 1.633 nats with expanded descent. Its visit-42 changes were −2.452 and +0.064 nats. Full-site descent lowered visit-42 loss by 3.626 and 3.166 nats. The early objective therefore had inconsistent endpoint effects across the expanded fits.

## Advancement and accounting

The cohort-size, matched-delivery and zero reverse-discordance gates passed. Shared wins, clean-board harm and advantage over the full-site gradient failed. EvalMath was gated by the registered advancement criteria. The registered follow-up is a separately specified late-visit gradient or margin-targeted intervention. There were zero confirmation workers.

The run used all 32 allowed Windows Job Object workers, eight curvature and 24 repair-side. Eleven score workers reached the 25-second deadline. Their completed unit receipts were kept, and two reserve workers filled the remaining 11 units. The longest worker with a successful exit took 24.77 seconds. Workers used 561.52 CPU-seconds, with 580.80 measured CPU-seconds including roster preparation and the parent process. Peak worker commit was 678 MiB under the hard 6 GiB cap. [Worker ledger](receipts/ledger.json), [resource totals](receipts/resources.json)

## Reproduction

The registered self-test and four independent tests passed locally before native integration and in hosted CI. The standalone tests cover degeneracy, rank deficiency, orthogonality, fit-only construction, rectangular leakage and matched FP32 delivery. [Synthetic CI](https://github.com/MoralityLabAI/BPD/actions/runs/47743954268)

From the repository root on Windows with the pinned local checkpoint, run the following commands. The launcher prepares a fresh deterministic roster, checks the SGD-01 model and source pins and accounts for every native launch.

```powershell
Push-Location mechinterp/bpd/experiments/bpd_sgd_02
python subspace.py
python -m unittest discover -s . -p 'test_*.py'
Pop-Location
python -m mechinterp.bpd.experiments.bpd_sgd_02.run --checkpoint $checkpoint --factors notes/data/bpd_b4_v2_stage4_weights.pt --out $freshReceipts
```

The archive contains both fit gradients and Hessian-action blocks, measured audit blocks on the seed and added columns, frozen edit arrays, screening and scoring outcomes, and the hash of the assessment manifest fixed before scoring. The source fingerprint record pairs the executed bytes with canonical Git bytes where line endings differ. [Input and source provenance](receipts/provenance.json), [assessment freeze](receipts/assessment-freeze.json), [file checksums](receipts/SHA256SUMS.json)
