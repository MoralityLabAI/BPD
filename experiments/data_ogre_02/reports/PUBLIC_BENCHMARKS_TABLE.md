# DATA-OGRE-02 Standard Public Benchmark Table (Non-Homebrew)

- **Benchmarks (`n=40` each, seed `20261217`, `160` total items/model):** `HumanEval` (`openai/openai_humaneval`), `MATH-500` (`HuggingFaceH4/MATH-500`), `MMLU-Pro STEM` (`TIGER-Lab/MMLU-Pro`, 10-option), `ARC-Challenge` (`allenai/ai2_arc`).
- **Endpoint:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` | **Verified Paid Spend:** `$0.000000` -> `$0.000000`

| Model | HumanEval (pass@1) | MATH-500 | MMLU-Pro STEM (10-opt) | ARC-Challenge | **Macro Avg** | Avg Tok/Item |
|---|---:|---:|---:|---:|---:|---:|
| `inkling-2-mini-untuned` | 75.0% (30/40) | 82.5% (33/40) | 72.5% (29/40) | 92.5% (37/40) | **80.63%** | 359.8 |
| `data-ogre-02-r8-sft` | 75.0% (30/40) | 57.5% (23/40) | 75.0% (30/40) | 95.0% (38/40) | **75.62%** | 142.4 |
| `capspike05-specialist` | 82.5% (33/40) | 90.0% (36/40) | 80.0% (32/40) | 92.5% (37/40) | **86.25%** | 314.7 |
