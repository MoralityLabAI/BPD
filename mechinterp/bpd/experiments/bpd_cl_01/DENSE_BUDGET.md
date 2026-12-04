# Dense Inkling solves by generation budget

Of the original 768 problems, **515** had a verifier-correct final answer within 256 generated tokens and **564** within 384. Those extra 49 solves were all Boolean repair (28) or multihop (21). Extending this interval consumed 30,432 additional generated tokens across the cohort. At all four reported caps through 384, every parseable final answer was correct. The missing answers were unparseable at that budget. [Root changes and family totals](stage0_evidence/budget-384.json)

| Generation cap | Correct / 768 | No parseable final answer | Reached EOS | Actual generated tokens | Gains / losses from previous cap |
|---:|---:|---:|---:|---:|---:|
| 64 | 148 | 620 | 139 | 48,500 | — |
| 128 | 262 | 506 | 259 | 82,192 | 114 / 0 |
| 256 | 515 | 253 | 515 | 121,869 | 253 / 0 |
| 384 | 564 | 204 | 561 | 152,301 | 49 / 0 |

| Family, 128 roots each | 64 tokens | 128 tokens | 256 tokens | 384 tokens |
|---|---:|---:|---:|---:|
| Arithmetic | 100 | 128 | 128 | 128 |
| Boolean repair | 0 | 0 | 0 | 28 |
| Lean | 48 | 128 | 128 | 128 |
| Multihop | 0 | 0 | 3 | 24 |
| Nullspace | 0 | 2 | 128 | 128 |
| Pointer chase | 0 | 4 | 128 | 128 |

Each row uses the original greedy token stream, sliced at the stated cap or at its earlier EOS. The archived parser checks the final-answer channel and grades the exact integer against the verified world. A complete integer can precede EOS, which explains the three correct-at-cap cases at 384. The same root can in principle gain or lose correctness when a later token changes a partial integer. The table counts both directions. It measures the effect of output-token budget on dense generation. All streams used the model's fixed recurrent pass schedule.

This is a secondary descriptive analysis on the exposed Stage 0 corpus. Evaluate caps 512, 768, 1,024 and 1,536 only after checking the 207 exact capped prefixes and all 12 EOS controls. Early EOS trajectories retain their original length. Timings belong to the actual native runs; slicing a token stream supplies no per-prefix wall-clock measurement. [Operator replay protocol](STAGE0.md)

Run `stage0_budget_curve.py` with the same local tokenizer, lens sources and work directory as Stage 0. Give `--output stage0_evidence/budget-384.json` for the original curve. Add `--extended` and use `--output stage0_evidence/budget-1536.json` after the full exact replay. The script verifies input hashes, re-grades each final prefix, and reconciles the endpoints against the registered audits. Repeating it verifies the immutable result. [Source](stage0_budget_curve.py)
