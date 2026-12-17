# Dense Inkling solves by generation budget

Dense Inkling gained **161 verified solves** when the output cap rose from 384 to 1,536 tokens. Accuracy rose from **564/768 (73.44%) to 725/768 (94.40%)**. All 207 original capped prefixes and 12 EOS controls matched exactly. Of the 204 original misses, 100 Boolean repair problems and 61 multihop problems became correct. No previously correct answer regressed. Every parseable final answer was correct at every reported cap. [Complete root changes and family totals](stage0_evidence/budget-1536.json)

**117 of the 161 additional solves were already available by 512 tokens.** Reaching 512 consumed 18,109 of the 80,328 additional tokens required by the full extension. At the 1,536-token cap, 44 multihop runs were still generating. One already had the correct final integer and 43 had no parseable final answer. This gives a matched dense comparison for any claim of improved reasoning or lower inference cost.

| Generation cap | Correct / 768 | No parseable final answer | Reached EOS | Actual generated tokens | Gains / losses from previous cap |
|---:|---:|---:|---:|---:|---:|
| 64 | 148 | 620 | 139 | 48,500 | — |
| 128 | 262 | 506 | 259 | 82,192 | 114 / 0 |
| 256 | 515 | 253 | 515 | 121,869 | 253 / 0 |
| 384 | 564 | 204 | 561 | 152,301 | 49 / 0 |
| 512 | 681 | 87 | 680 | 170,410 | 117 / 0 |
| 768 | 698 | 70 | 698 | 189,598 | 17 / 0 |
| 1,024 | 708 | 60 | 708 | 206,468 | 10 / 0 |
| 1,536 | 725 | 43 | 724 | 232,629 | 17 / 0 |

| Family, 128 roots each | 64 | 128 | 256 | 384 | 512 | 768 | 1,024 | 1,536 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arithmetic | 100 | 128 | 128 | 128 | 128 | 128 | 128 | 128 |
| Boolean repair | 0 | 0 | 0 | 28 | 120 | 127 | 128 | 128 |
| Lean | 48 | 128 | 128 | 128 | 128 | 128 | 128 | 128 |
| Multihop | 0 | 0 | 3 | 24 | 49 | 59 | 68 | 85 |
| Nullspace | 0 | 2 | 128 | 128 | 128 | 128 | 128 | 128 |
| Pointer chase | 0 | 4 | 128 | 128 | 128 | 128 | 128 | 128 |

Each row uses the original greedy token stream, sliced at the stated cap or at its earlier EOS. The archived parser checks the final-answer channel and grades the exact integer against the verified world. A complete integer can precede EOS, which explains the three correct-at-cap cases at 384. The same root can in principle gain or lose correctness when a later token changes a partial integer. The table counts both directions. It measures the effect of output-token budget on dense generation. All streams used the model's fixed recurrent pass schedule.

This is a secondary descriptive analysis on the exposed Stage 0 corpus. The four higher budgets were fixed before the full replay was graded. The extended curve reproduced the original four budget rows exactly, including every changed root. Early EOS trajectories retain their original length. Timings belong to the actual native runs. Slicing a token stream supplies no per-prefix wall-clock measurement. [Original four-budget receipt](stage0_evidence/budget-384.json) · [Operator replay protocol](STAGE0.md)

From this directory, run `python stage0_recount.py` to verify the final per-family solves, individual gains and losses, token totals, and four censoring outcomes using the committed receipts alone. The raw-token comparison requires the original operator inputs. [Portable CPU recount](stage0_recount.py)

Run `stage0_budget_curve.py` with the same local tokenizer, lens sources and work directory as Stage 0. Give `--output stage0_evidence/budget-384.json` for the original curve. Add `--extended` and use `--output stage0_evidence/budget-1536.json` after the full exact replay. The script verifies input hashes, re-grades each final prefix, and reconciles the endpoints against the registered audits. Repeating it verifies the immutable result. [Source](stage0_budget_curve.py)
