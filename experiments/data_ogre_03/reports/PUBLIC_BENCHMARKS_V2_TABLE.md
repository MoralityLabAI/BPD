# DATA-OGRE-03 Non-Homebrew Public Benchmark Table (6 Benchmarks, 240 Items/Model)

- **Benchmarks (`n=40` each, seed `20261217`):** `HumanEval`, `MBPP-Sanitized`, `MATH-500`, `TheoremQA`, `MMLU-Pro STEM` (10-opt), `ARC-Challenge`.
- **Endpoint:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` | **Verified Paid Spend:** `$0.000000` -> `$0.000000`
- **Strict Train/Eval Disjoint Proof:** `{'eval_item_count': 240, 'train_item_count': 256, 'overlap_count': 0, 'disjoint_verified': True, 'pool_counts': {'mbpp_train': 64, 'math_disjoint': 64, 'stem_mc_disjoint': 64, 'theoremqa_disjoint': 64}}`

| Model | HumanEval | MBPP-San | MATH-500 | TheoremQA | MMLU-Pro STEM | ARC-C | **6-Bench Macro** | **4-Core Macro** | MATH Think Chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inkling-2-mini-untuned` | 75.0% (30/40) | 77.5% (31/40) | 82.5% (33/40) | 67.5% (27/40) | 72.5% (29/40) | 92.5% (37/40) | **77.92%** | 80.63% | 617 |
| `data-ogre-01-response` | 80.0% (32/40) | 75.0% (30/40) | 80.0% (32/40) | 67.5% (27/40) | 80.0% (32/40) | 90.0% (36/40) | **78.75%** | 82.50% | 641 |
| `data-ogre-02-r8-sft` | 75.0% (30/40) | 65.0% (26/40) | 57.5% (23/40) | 35.0% (14/40) | 75.0% (30/40) | 95.0% (38/40) | **67.08%** | 75.62% | 44 |
| `capspike05-specialist` | 82.5% (33/40) | 80.0% (32/40) | 90.0% (36/40) | 77.5% (31/40) | 80.0% (32/40) | 92.5% (37/40) | **83.75%** | 86.25% | 553 |
| `data-ogre-03-grpo-pure-r32` | 87.5% (35/40) | 77.5% (31/40) | 87.5% (35/40) | 70.0% (28/40) | 82.5% (33/40) | 92.5% (37/40) | **82.92%** | 87.50% | 602 |
| `data-ogre-03-think-star-grpo-r32` | 85.0% (34/40) | 80.0% (32/40) | 85.0% (34/40) | 65.0% (26/40) | 75.0% (30/40) | 92.5% (37/40) | **80.42%** | 84.38% | 623 |
| `data-ogre-03-budgeted-grpo-r32` | 82.5% (33/40) | 77.5% (31/40) | 87.5% (35/40) | 72.5% (29/40) | 77.5% (31/40) | 92.5% (37/40) | **81.67%** | 85.00% | 601 |
| `data-ogre-03-polished-r32` | 85.0% (34/40) | 77.5% (31/40) | 90.0% (36/40) | 67.5% (27/40) | 75.0% (30/40) | 95.0% (38/40) | **81.67%** | 86.25% | 665 |
