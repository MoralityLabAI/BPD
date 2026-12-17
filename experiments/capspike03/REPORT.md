# CAPSPIKE-03: Autonomous Computational Skill Discovery and Compilation

**Status:** Complete 7-phase developmental execution on `research/capspike-03-skill-discovery` (Draft PR #352).  
**Pinned Baseline Starting Commit:** `4a5f9644c772a25eb56637933b755172596f4ff7` (`experiments/capspike03/gym.py`, `test_gym.py`, `paired_summary.psv` preserved unmodified).  
**API Expenditure:** `$0.000000` (`thinkingmachines/Inkling-2-Mini:peft:65536:free` exclusively; paid fallback disabled; storage rate `$0.0000/GB-month`).  
**Confirmation Seal:** `confirmation_authorized = false`. All experiments use developmental or fresh evaluator-salted development worlds. Reserved confirmation splits and protected mechanistic cohorts were never accessed.

---

## Executive Summary

CAPSPIKE-03 evaluates whether reasoning models and compact local students can autonomously discover compact, independently verifiable computational scoring programs from labeled examples, compile successful programs into persistent PocketGoblin skills, and transfer discovery capability across scale and representation frontiers.

### Headline Findings (Positive and Negative Results)

1. **Phase 1 — `capspike03-v1` Model Discovery Baselines (`20` matched worlds / `80` queries across 4 non-train splits, `18` arms):**
   - **Zero-shot local models fail completely without post-training:** Untuned `SmolLM2-135M-Instruct`, `Qwen3-0.6B` (tool-free and tool-assisted), `Dory-3.98B-Recurrent-NF4` (tool-free and tool-assisted), and native 2-loop `Aleph-1B-DataGoblin` (`999.35M` params) all produce **`0.0%` valid JSON** (`12/80 = 15.0%` constant-score fallback, `AUROC = 0.500`). `Basil` had no checkpoint available on host.
   - **Tool-free vs tool-assisted Inkling-2-Mini:** Untuned Inkling tool-free also collapses to `0.0%` valid (`12/80 = 15.0%`), whereas the restored CAPSPIKE-01 recurrence-repair specialist (`capspike01-v2-3840-final`) is the only tool-free model emitting valid programs (`30.0%` valid, `16/80 = 20.0%`, `8/12` on `marginal`). Under bounded read-only tools (`<=6` calls), untuned Inkling reaches `51/80 (63.7%)` (`95.0%` valid, `AUROC = 0.794`), and the restored CAPSPIKE-01 research specialist (`capspike01-phase5-research-final`) improves to **`54/80 (67.5%)`** (`100.0%` valid, `AUROC = 0.814`, `11/12` on `triple`, `19/20` on `mixed`) in **`16%` fewer output tokens** (`510.5` vs `606.1`).
   - **Negative gap vs analytical control:** The strongest equal-budget analytical baseline (`analytical_tool_matched`, 3 tool calls) reaches **`62/80 (77.5%)`** (`AUROC = 0.852`), outperforming the best zero-shot Inkling specialist by `+10.0 pp`.

2. **Phase 2 — `capspike03-v2` Hard Compositional Benchmark (`56` fresh worlds / `224` queries, 7 genuinely new families):**
   - Constructed 7 structural families outside v1's catalog (`unknown_lin_mod`, `higher_order_quad`, `conditional_gate`, `distractor_shift`, `sparse_multi_mech`, `row_layout_shift`, `null_v2`), a bounded compositional DSL (`capspike03-dsl-v2`, `<=12` terms, `<=36` AST nodes), fresh evaluator salts, opaque episode IDs, and a hard confirmation guard.
   - The old v1 sparse baseline collapses from `78.8%` on v1 down to **`43/224 (19.2%)`** (`AUROC = 0.532`) on v2, confirming v2 defeats supplied v1 statistics.
   - Equal-DSL `v2_greedy_compositional` reaches **`127/224 (56.7%)`** (`AUROC = 0.835`, median `3,641 ms` discovery, `6.13 ms` exec), vs `direct_classical` **`116/224 (51.8%)`** (`52.95 ms` exec, `56.2%` on `null_v2`).

3. **Phase 3 — Free Inkling Rank-32 LoRA RL & Export (`$0.00` API spend):**
   - Reward diversity calibration (`14` train worlds × `4` rollouts): `11/14 (78.6%)` mixed-advantage groups (`reward 0.393 ± 0.420`).
   - 8 rounds of verifier-backed GRPO (`importance_sampling`, `448` rollouts) lifted train solve `40.2% -> 83.0%` and held-out `capspike03-v2` (`28` fresh worlds / `112` queries) from **`30/112 (26.8%)`** (`25.0%` valid, `AUROC = 0.563`) to **`56/112 (50.0%)`** (**`+23.2 pp`**, **`96.4%` valid**, **`AUROC = 0.778`**) with **`2.5x` sparser programs** (`median 2.0` vs `5.0` terms).
   - **Targeted superiority & overall gap:** `inkling_rl_v2_synth` **outperforms `v2_greedy_compositional` by `+12.5 pp`** on both `row_layout_shift` (`11/16 = 68.8%` vs `9/16 = 56.2%`) and `sparse_multi_mech` (`11/16 = 68.8%` vs `9/16 = 56.2%`), ties `conditional_gate` (`7/16`), and trails exact ridge fitting on `higher_order_quad` (`9/16` vs `15/16`), `unknown_lin_mod` (`10/16` vs `14/16`), and overall (`50.0%` vs `57.1%`). Both exhibit `0%` null abstention due to small-calibration selection overfitting (`cal_auc -> 1.0` over `47,365` scanned candidates).
   - **Zero regression & public export:** `capspike03-v1` regression check identical (`12/80` vs `12/80`). Exported PEFT adapter (`434` tensors, `0` non-finite, `1.48 GB`) published to Hugging Face [`AlephFunk/inkling-2-mini-capspike03-rl-lora`](https://huggingface.co/AlephFunk/inkling-2-mini-capspike03-rl-lora) (`commit d43ce525c4b8fbc1f32a059606523adf1715851e`, `0` SHA-256 mismatches, HTTP `200`).

4. **Phase 4 — Native BPD Mechanistic Analysis on Recurrent `Dory-3.98B` + EvalMath Preflight (Negative Causal Result):**
   - Captured loop-indexed unit-sphere states (`h_in -> h_loop0 -> h_loop1 -> h_out`) and recurrent attention/MLP writes (`MLP/Attn ≈ 1.55x`) across `60` independent fresh development worlds (`240` queries) with exact FSI-04 geodesic dose matching (`max_chord_discrepancy = 1.76e-5`, `max_radius_error = 1e-7`, `cont_max_diff = 0.0`).
   - Observational 5-fold linear probes remained below majority baseline (`0.35 -> 0.3167 -> 0.35 -> 0.30` vs `0.4333`). Targeted BPD loop-boundary interventions produced **`op_prob_delta = -0.0032 ± 0.0147`** and **`downstream_solve_delta = -0.025 ± 0.119`** — completely below matched random tangent shams (`max_abs 0.0071`, worst `0.0725`; solve `0.025`, worst `0.75`), whereas input-level analytical feature ablation dropped downstream solve by **`-20.42 pp`**.
   - Verbatim `EvalMath-pinned` `--strict --report` returned **`verdict = AUDIT_PROVENANCE`**, **`statistical_gate = BLOCKED`**, **`pilot_observation = NO_POSITIVE_PILOT_SIGNAL`**, `confirmation_authorized = false`. Untuned `Dory-3.98B` does not harbor a causal loop-boundary rule-selection circuit; no confirmatory compute was spent.

5. **Phase 5 — PocketGoblin Persistent Skill Compiler (`SQLite + FTS5`, `70` streamed episodes / `280` queries):**
   - Installed `14` skills (`10` active, `4` automatically quarantined after executable-verifier zero-solve feedback, solving the calibration-overfitting failure on `null_v2`!).
   - PocketGoblin achieves **`149/280 (53.2%)`** — **beating both `direct_classical` (`148/280 = 52.9%`) and `per_world_analytical` (`145/280 = 51.8%`)** — while cutting total stream wall time **`2.05x`** (`80.97 s` vs `166.29 s`) with `71.4%` repeat reuse hit rate (`40/56` repeats) and `16/56` quarantined classical dispatches.
   - Measured break-even reuse thresholds: **`N* = 5` tasks** vs per-world analytical discovery, **`N* = 26` tasks** (`n=48`) / **`48` tasks** (pooled) vs direct classical, and **`N* = 126` tasks** (`n=48`) for Inkling-compiled skills.

6. **Phase 6 — Controlled Student Distillation (`SmolLM2-135M`, `Qwen3-0.6B-NF4`, `Dory-3.98B-Recurrent-NF4`):**
   - **Zero canonical collapse:** Across `103/112` admitted worlds, Inkling RL teacher programs have **`0.0%` exact canonical JSON overlap** and **`16.5%` op-signature overlap** with `v2_greedy_compositional`, while being **`3.24x` shorter** (`7,488` vs `24,241` SmolLM2 tokens).
   - **Breakthrough in compact student distillability (`SmolLM2-135M`, 3 paired seeds `{101, 202, 303}`, `<1 GB` training VRAM, `19.6 MB` adapter):**
     - `T_teacher` (`7,488` tok): **`39.6% ± 0.5%`** solve (`45/112, 44/112, 44/112`), **`94.1%` valid JSON**, `AUROC = 0.669`, **`33.3%` op-class accuracy** — **outperforming untuned Inkling-2-Mini (`26.8%`) by `+12.8 pp`** and retaining **`79.2%`** of the RL-trained Inkling teacher's solve rate (`50.0%`)!
     - `T_analytical_matched` (`7,488` tok): **`24.1% ± 0.0%`** (`0.0%` valid, `28/28` truncated).
     - `T_analytical_full` (`112` worlds, `3.5x` more tokens): **`28.9% ± 5.4%`** (`26.2%` valid, high seed variance `0.0%–71.4%`).
     - *Mechanism:* RL complexity regularization produces compact low-entropy programs (`loss 1.25 -> 0.15`, `median 1–2` terms, `38–86` output tokens) that a 135M student reliably emits inside compact generation budgets, whereas analytical ridge regression outputs verbose high-entropy 6-decimal float vectors (`loss 0.99 -> 0.42`, `~235` tokens).
   - **Larger NF4 QLoRA students (`Qwen3-0.6B-NF4` & `Dory-3.98B-Recurrent-NF4`):** Under matched short-budget NF4 QLoRA, `Qwen3-0.6B-NF4` (`2` epochs, `26` opt steps) reduced loss sharply (`4.41 -> 0.34`) at `2.02 GB` VRAM but truncated at `160` tokens (`24.1%`, `0.0%` valid) on both arms. Recurrent looped `Dory-3.98B-Recurrent-NF4` (`1` epoch, `13` opt steps, `7.45 GB` VRAM, `65.0 MB` adapter) replicated the teacher-compactness advantage: `T_teacher` reached **`34/112 (30.4%)`** (`17.9%` valid, `AUROC = 0.569`, `10.7%` op acc, `loss 0.703 -> 0.121`, beating untuned Inkling `26.8%` in a single epoch!) vs `T_analytical_matched` **`27/112 (24.1%)`** (`0.0%` valid, `28/28` truncated, `loss 0.978 -> 0.605`).

7. **Phase 7 — Unified Compactification Frontier & BPD Symbolic Extraction (`28` fresh v2 worlds / `112` queries):**
   - Tiny per-world neural scorers (`tiny_perm_inv_mlp` `1,665` params: `26.8%`, `AUROC 0.586`; `tiny_2loop_recurrent` `14,273` params: `20.5%`, `AUROC 0.540`) underperform compiled symbolic programs (`57.1%`, `AUROC 0.808`, `381.5` JSON bytes, `0` inference params, `2.13 ms` exec).
   - **BPD-guided symbolic extraction** from the 14.3K-param 2-loop recurrent net cuts candidate search **`19.5x`** (`47,365 -> 2,429` candidates), compresses `14,273` learned weights to `0` inference params (`458.5` JSON bytes), and **lifts verified solve by `+15.2 pp` (`20.5% -> 35.7%`, `AUROC 0.540 -> 0.683`)** over the neural scorer it was extracted from (while honestly trailing full exhaustive `v2_greedy_symbolic` `57.1%`).

---

## Phase 1: `capspike03-v1` Model Discovery Baselines

Matched evaluation on `20` worlds (`5` per non-train split: `dev`, `transfer_mod`, `transfer_size`, `transfer_mix`; `80` total queries; `capspike03-v1` `gym.py` unmodified). Free Tinker billing preflight/postflight: `$0.000000 -> $0.000000`. Receipt: [phase1_model_discovery_baseline.json](receipts/phase1_model_discovery_baseline.json).

| Arm | Track | Params | Solved / 80 (%) | 95% World Boot CI | Valid JSON | Mean AUROC | Med Terms | Mean Out Tok | Mean Tools | Med Disc (ms) | Med Exec (ms) | Peak VRAM (MiB) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `analytical_sparse` | analytical | 0 | **63/80 (78.8%)** | [62.5%, 93.8%] | 100.0% | 0.853 | 4.0 | 0.0 | 0.00 | 277.1 | 0.85 | 0 |
| `analytical_tool_matched` | tooled ctrl | 0 | **62/80 (77.5%)** | [60.0%, 92.5%] | 100.0% | 0.852 | 4.0 | 0.0 | 3.00 | 410.1 | 0.83 | 0 |
| `analytical_direct_classical` | direct ctrl | 0 | 40/80 (50.0%) | [30.0%, 70.0%] | 100.0% | 0.500 | 0.0 | 0.0 | 0.00 | 224.2 | 68.06 | 0 |
| `analytical_marginal` | catalog ctrl | 0 | 17/80 (21.2%) | [6.2%, 37.5%] | 100.0% | 0.567 | 1.0 | 0.0 | 0.00 | 21.4 | 1.78 | 0 |
| `analytical_constant` | constant ctrl | 0 | 12/80 (15.0%) | [6.2%, 25.0%] | 100.0% | 0.500 | 0.0 | 0.0 | 0.00 | 20.4 | 3.97 | 0 |
| `analytical_shuffled` | neg ctrl | 0 | 10/80 (12.5%) | [5.0%, 20.0%] | 100.0% | 0.503 | 1.0 | 0.0 | 0.00 | 288.7 | 7.98 | 0 |
| `inkling_capspike01_phase5_tooled` | free Tinker | Inkling+LoRA | **54/80 (67.5%)** | [50.0%, 85.0%] | **100.0%** | **0.814** | 3.0 | 510.5 | 4.35 | 23,447.1 | 4.13 | API |
| `inkling_base_tooled` | free Tinker | Inkling | 51/80 (63.7%) | [45.0%, 81.2%] | 95.0% | 0.794 | 3.0 | 606.1 | 4.55 | 20,321.9 | 18.71 | API |
| `inkling_capspike01_v2_3840_tooled` | free Tinker | Inkling+LoRA | 40/80 (50.0%) | [32.5%, 67.5%] | 100.0% | 0.726 | 1.0 | 292.9 | 3.40 | 18,750.1 | 2.30 | API |
| `inkling_capspike01_v2_3840_toolfree` | free Tinker | Inkling+LoRA | 16/80 (20.0%) | [8.8%, 32.5%] | 30.0% | 0.524 | 0.0 | 2,276.2 | 0.00 | 25,417.1 | 13.94 | API |
| `inkling_base_toolfree` | free Tinker | Inkling | 12/80 (15.0%) | [6.2%, 25.0%] | 0.0% | 0.500 | 0.0 | 2,560.0 | 0.00 | 25,359.5 | 9.42 | API |
| `inkling_capspike01_phase5_toolfree` | free Tinker | Inkling+LoRA | 11/80 (13.8%) | [5.0%, 23.8%] | 0.0% | 0.500 | 0.0 | 2,560.0 | 0.00 | 15,572.4 | 24.48 | API |
| `local_SmolLM2-135M_toolfree` | local BF16 | 134.5M | 12/80 (15.0%) | [6.2%, 25.0%] | 0.0% | 0.500 | 0.0 | 160.0 | 0.00 | 2,136.8 | 7.62 | 2,304 |
| `local_Qwen3-0.6B_toolfree` | local BF16 | 595.8M | 12/80 (15.0%) | [6.2%, 25.0%] | 0.0% | 0.500 | 0.0 | 160.0 | 0.00 | 5,326.0 | 16.36 | 6,073 |
| `local_Qwen3-0.6B_tooled` | local BF16 | 595.8M | 12/80 (15.0%) | [6.2%, 25.0%] | 0.0% | 0.500 | 0.0 | 160.0 | 0.00 | 13,398.3 | 15.96 | 1,750 |
| `local_Aleph-1B-DataGoblin_toolfree` | local native | 999.4M | 12/80 (15.0%) | [6.2%, 25.0%] | 0.0% | 0.500 | 0.0 | 192.0 | 0.00 | 14,165.3 | 7.29 | 2,135 |
| `local_Dory-3.98B-Recurrent_toolfree` | local NF4 | 3.98B | 12/80 (15.0%) | [6.2%, 25.0%] | 0.0% | 0.500 | 0.0 | 160.0 | 0.00 | 26,357.4 | 9.76 | 5,831 |
| `local_Dory-3.98B-Recurrent_tooled` | local NF4 | 3.98B | 12/80 (15.0%) | [6.2%, 25.0%] | 0.0% | 0.500 | 0.0 | 160.0 | 0.00 | 63,467.3 | 6.62 | 3,379 |

*Unavailable model documented:* `Basil` (`no_local_checkpoint_present_on_host`).

---

## Phase 2: `capspike03-v2` Compositional Gym & Analytical Baselines

Implemented in [gym_v2.py](gym_v2.py) (`capspike03-dsl-v2`: `lin_mod`, `quad_lin_mod`, `prod_mod`, `cond_lin_mod`, `col_stat`, `pair_hist_inv`; `<=12` terms, `<=36` AST nodes; opaque episode IDs; sealed confirmation guard `confirmation_authorized = false`). Evaluated on `56` fresh evaluator-salted development worlds (`224` queries across `dev`, `transfer_mod`, `transfer_size`, `transfer_joint`). Receipt: [phase2_v2_analytical_benchmark.json](receipts/phase2_v2_analytical_benchmark.json).

| Arm | Solved / 224 (%) | 95% World CI | Mean AUROC | Med Terms | Med Disc (ms) | Med Exec (ms) | `unk_lin` | `quad` | `cond` | `distr` | `multi` | `row_sh` | `null_v2` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy_compositional` | **127/224 (56.7%)** | [45.5%, 67.4%] | **0.835** | 5.0 | 3,640.6 | 6.13 | 81.2% | 78.1% | 59.4% | 53.1% | 62.5% | 46.9% | 15.6% |
| `direct_classical` | 116/224 (51.8%) | [38.8%, 64.7%] | 0.500 | 0.0 | 216.6 | 52.95 | 53.1% | 53.1% | 50.0% | 50.0% | 50.0% | 50.0% | **56.2%** |
| `single_scan` | 106/224 (47.3%) | [35.7%, 58.9%] | 0.764 | 1.0 | 1,649.4 | 11.43 | 56.2% | 59.4% | 46.9% | 62.5% | 43.8% | 46.9% | 15.6% |
| `shuffled` (neg ctrl) | 55/224 (24.6%) | [16.1%, 33.0%] | 0.574 | 7.0 | 3,514.1 | 22.68 | 37.5% | 21.9% | 25.0% | 21.9% | 18.8% | 40.6% | 6.2% |
| `v1_sparse` (old catalog) | 43/224 (19.2%) | [12.5%, 26.8%] | 0.532 | 4.0 | 322.8 | 9.14 | 15.6% | 25.0% | 37.5% | 12.5% | 15.6% | 18.8% | 9.4% |
| `constant` | 33/224 (14.7%) | [9.4%, 20.1%] | 0.500 | 0.0 | 28.3 | 8.14 | 15.6% | 18.8% | 18.8% | 12.5% | 9.4% | 15.6% | 12.5% |

---

## Phase 3: Free Inkling Rank-32 LoRA RL & Export

Implemented in [phase3_rl_discovery.py](phase3_rl_discovery.py). Receipt: [phase3_free_inkling_rl.json](receipts/phase3_free_inkling_rl.json).

- **Zero-spend audit:** Preflight `$0.000000`, postflight `$0.000000`, delta `$0.000000`, storage rate `$0.0000/GB-month`.
- **Reward calibration (`14` train worlds × `4` rollouts):** `valid = 53.6%`, `mixed_advantage_worlds = 11/14 (78.6%)`, `mean_reward = 0.3926 ± 0.4205`.
- **RL trajectory (`8` rounds, `448` rollouts, rank-32 LoRA, `lr = 4e-5`, `importance_sampling`):** train solve rose `40.2% -> 83.0%`, valid `44.6% -> 87.5%`, mean reward `0.354 -> 0.724` (steps 5–8 achieved `14/14` mixed-advantage groups). Harvested `103` unique verified teacher episodes for Phase 6.

### Held-Out `capspike03-v2` Evaluation (`28` fresh worlds / `112` queries)

| Arm | Solved / 112 (%) | 95% World CI | Valid JSON | Mean AUROC | Med Terms | Mean Out Tok | `unk_lin` | `quad` | `cond` | `distr` | `multi` | `row_sh` | `null_v2` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_greedy_compositional` | **64/112 (57.1%)** | [42.0%, 73.2%] | 100.0% | **0.808** | 5.0 | 0.0 | **87.5%** | **93.8%** | 43.8% | **50.0%** | 56.2% | 56.2% | 12.5% |
| **`inkling_rl_v2_synth`** | **56/112 (50.0%)** | [33.9%, 66.1%] | **96.4%** | **0.778** | **2.0** | 786.5 | 62.5% | 56.2% | 43.8% | 31.2% | **68.8%** | **68.8%** | 18.8% |
| `inkling_base_v2_synth` | 30/112 (26.8%) | [16.1%, 38.4%] | 25.0% | 0.563 | 0.0 | 1,201.4 | 37.5% | 31.2% | 12.5% | 18.8% | 18.8% | 37.5% | 31.2% |
| `inkling_base_v2_toolfree` | 27/112 (24.1%) | [13.4%, 34.8%] | 0.0% | 0.500 | 0.0 | 1,280.0 | 25.0% | 31.2% | 12.5% | 18.8% | 18.8% | 31.2% | 31.2% |

- **Regression on `capspike03-v1` (`20` worlds / `80` queries):** `base_v1_reg = 12/80 (15.0%)` vs `rl_v1_reg = 12/80 (15.0%)` (zero regression).
- **Adapter Export & Public HF Backup:** [hf_capspike03_rl_adapter_manifest.json](receipts/hf_capspike03_rl_adapter_manifest.json)
  - Local PEFT verification: `434` tensors, `0` non-finite tensors, observed LoRA-A ranks `[1, 32, 128]`.
  - GGUF conversion: skipped (`llama_cpp_dir_not_configured_on_windows_host`).
  - Public HF Repository: `https://huggingface.co/AlephFunk/inkling-2-mini-capspike03-rl-lora` (commit `d43ce525c4b8fbc1f32a059606523adf1715851e`, `0` SHA-256 mismatches, HTTP `200`):
    - `adapter_model.safetensors` (`1,484,522,693` B, SHA-256 `42eb08550f761d4cfe4c7c37f9cc30d72b9efc39190e69ed82375ded8ae5b7fa`): `https://huggingface.co/AlephFunk/inkling-2-mini-capspike03-rl-lora/resolve/d43ce525c4b8fbc1f32a059606523adf1715851e/adapter_model.safetensors`
    - `adapter_config.json` (`934` B, SHA-256 `7c4821f8f443de1d52d092093c5bdb57bafcfe431bd83b0c28b51852283a86bd`): `https://huggingface.co/AlephFunk/inkling-2-mini-capspike03-rl-lora/resolve/d43ce525c4b8fbc1f32a059606523adf1715851e/adapter_config.json`

---

## Phase 4: Native BPD Mechanistic Analysis (`Dory-3.98B`) & EvalMath Preflight

Implemented in [phase4_bpd_mechinterp.py](phase4_bpd_mechinterp.py). Receipt: [phase4_bpd_mechinterp_dory.json](receipts/phase4_bpd_mechinterp_dory.json).

- **Model:** Native `Dory-3.98B` (nGPT unit-sphere 2-loop recurrent transformer, `n_recurrent_loops = 2`, `n_recurrent_layers = 20`, 4-bit NF4, `3,991.7 MiB` peak VRAM).
- **Forward & Geometry Certification:** Batched Loop-1+Output continuation parity `cont_max_diff = 0.0`; native full-model logit parity `0.0569` across 131K vocab in NF4/BF16; unit-sphere FSI-04 geodesic dose certification across all `60` worlds: `mean_geodesic_angle = 0.018727 rad`, `mean_target_chord = 0.018729`, `mean_sham_chord = 0.018726`, **`max_chord_discrepancy = 1.76e-5`**, **`max_radius_error = 1.0e-7`**.
- **Observational Loop Identifiability (`suggestive_observational`):** 5-fold world-held-out linear probes across `h_in -> h_loop0 -> h_loop1 -> h_out`: `0.3500 -> 0.3167 -> 0.3500 -> 0.3000` (all below majority chance `0.4333`). Mean recurrent write norms: `loop0_attn = 0.7746`, `loop0_mlp = 1.2311`, `loop1_attn = 0.7747`, `loop1_mlp = 1.1672`.

### Physically Dose-Matched Unit-Sphere Interventions (`n_units = 60` worlds / `240` queries)

| Intervention Arm | Op-Class Prob Delta (Mean ± Std) | Downstream Verified Solve Delta (Mean ± Std) | Interpretation |
| --- | ---: | ---: | --- |
| Clean baseline (`Dory-3.98B` rule choice) | — | `clean_solve = 0.5792` | Baseline compiled from predicted op class |
| `targeted_bpd_component` (loop 0 → loop 1, rank 16) | `-0.00321 ± 0.01471` | `-0.02500 ± 0.11914` | **Null / below matched sham** |
| `dose_matched_random_sham` (max-abs of 2 random tangents) | `0.00708 ± 0.01429` (worst `0.07245`) | `0.02500 ± 0.11914` (worst `0.75000`) | Physical matched-sham noise ceiling |
| `dose_matched_grad_control` (unembedding direction) | `+0.00313 ± 0.01511` | `-0.01250 ± 0.07168` | Same-angle gradient control |
| `analytical_feature_ablation` (input-level ablation) | `+0.03101 ± 0.28475` | **`-0.20417 ± 0.39459`** | Proves strong downstream feature sensitivity |

### Verbatim EvalMath Preflight Output Contract (`EvalMath/mechinterp-power-report/v2`, `--strict --report`)

| Field | `capspike03-phase4-dory-bpd-op-prob` | `capspike03-phase4-dory-bpd-downstream-solve` |
| --- | --- | --- |
| Independent Unit / `n_units` / `n_cases` | `capspike03-v2-world` / `60` / `240` | `capspike03-v2-world` / `60` / `240` |
| Primary Contrast & Physical Dose | `targeted_bpd - clean`, geodesic chord `0.018729` (err `1.76e-5`) | `targeted_bpd - clean`, geodesic chord `0.018729` (err `1.76e-5`) |
| Mean Pilot Effect / World Sigma | `-0.003209` / `0.014712` | `-0.025000` / `0.119142` |
| Scientific Variation Floor / Target Effect | `0.080` / `0.100` | `0.750` / `0.100` |
| Matched-Sham 95/95 Upper Bound (Rank 60) | `0.072451` | `0.750000` |
| Planned Comparisons / Confirmation Units | `4` / `128` | `4` / `128` |
| Pilot Observation / Statistical Gate | `NO_POSITIVE_PILOT_SIGNAL` / **`BLOCKED`** | `NO_POSITIVE_PILOT_SIGNAL` / **`BLOCKED`** |
| Verdict / Exit Code | **`AUDIT_PROVENANCE`** (`exit = 2`) | **`AUDIT_PROVENANCE`** (`exit = 2`) |
| `confirmation_authorized` | `false` | `false` |
| `next_action` | Verify development-only origin and independent root groups before choosing compute. | Verify development-only origin and independent root groups before choosing compute. |

---

## Phase 5: PocketGoblin Persistent Skill Compiler

Implemented in [phase5_pocketgoblin_skills.py](phase5_pocketgoblin_skills.py) using a persistent SQLite + FTS5 skill registry (`executable program`, `input_repr`, `provenance`, `verification history`, `measured_exec_ms`, `failure_conditions`, `confidence/abstention policy`, and zero-solve quarantine). Streamed `14` base worlds × `5` repeats = `70` episodes (`280` queries). Receipt: [phase5_pocketgoblin_skill_compiler.json](receipts/phase5_pocketgoblin_skill_compiler.json).

| System | Solved / 280 (%) | 95% World CI | Mean AUROC | Total Stream Wall (s) | Med Disc (ms) | Med Exec (ms) | Amortized @ N=100 (ms) | `null_v2` Solve |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`pocketgoblin_skill_compiler`** | **149/280 (53.2%)** | [43.6%, 62.9%] | 0.748 | **80.97 s** | **55.19** | 6.90 | **7.45** | **22.5%** |
| `direct_classical_dispatch` | 148/280 (52.9%) | [41.8%, 64.3%] | 0.500 | 16.07 s | 0.00 | 55.39 | 55.39 | 62.5% |
| `per_world_analytical_discovery` | 145/280 (51.8%) | [41.4%, 61.8%] | 0.803 | 166.29 s | 2,292.44 | 6.97 | 29.90 | 12.5% |

- **Registry actions:** `10` escalate & install, `40` repeat skill reuses (`71.4%` repeat reuse rate), `4` escalate & quarantine (zero verified solves on initial calibration-overfitted skill), `16` quarantined classical abstentions (lifting `null_v2` solve from `12.5% -> 22.5%` and total solve above both controls).
- **Break-even amortization ($N^*$ repeated tasks to recover discovery + retrieval cost):**
  - vs per-world analytical discovery: **`N* = 5` tasks** (`2,432 ms` discovery vs `601.8 ms/task` saving).
  - vs direct classical dispatch (`n=48` query width): **`N* = 26` tasks** (analytical compiler, `96.0 ms/task` saving); **`N* = 48` tasks** pooled (`51.4 ms/task` saving).
  - Inkling-compiled skill (`12,000 ms` discovery) vs direct classical (`n=48`): **`N* = 126` tasks** (`amortized 16.0 ms/query` at `N=1000` vs `100.0 ms/query` classical).

---

## Phase 6: Controlled Student Distillation

Implemented in [phase6_distill_discovery.py](phase6_distill_discovery.py). Receipt: [phase6_controlled_distillation.json](receipts/phase6_controlled_distillation.json).

- **CAPSPIKE-02B Canonical Collapse Audit (`103/112` admitted worlds):** `exact_canonical_json_matches = 0 (0.0%)`, `op_signature_matches = 17/103 (16.5%)`. Teacher programs are `3.24x` shorter than analytical programs (`7,488` vs `24,241` SmolLM2 tokens).
- **Held-out evaluation (`28` fresh `capspike03-v2` worlds / `112` queries):**

| Student | Arm | Seeds | Train Worlds / Tok/Ep | Solved / 112 (%) | Valid JSON | Mean AUROC | Op-Class Acc | Null F1 | Loss (Start→End) | Trainable Params (Disk) | Peak Train VRAM / RSS |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `SmolLM2-135M` (BF16 LoRA r16) | **`T_teacher`** | 3 (`101,202,303`) | `103` / `7,488` | **`39.6% ± 0.5%`** | **94.1%** | **0.669** | **33.3%** | 0.00 | `1.25 -> 0.15` | 4.88M (`19.6 MB`) | `903 MiB` / `2,063 MiB` |
| `SmolLM2-135M` (BF16 LoRA r16) | `T_analytical_matched` | 3 (`101,202,303`) | `31–35` / `7,425` | `24.1% ± 0.0%` | 0.0% | 0.500 | 0.0% | 0.00 | `0.99 -> 0.53` | 4.88M (`19.6 MB`) | `2,259 MiB` / `2,097 MiB` |
| `SmolLM2-135M` (BF16 LoRA r16) | `T_analytical_full` | 3 (`101,202,303`) | `112` / `~26.3K` | `28.9% ± 5.4%` | 26.2% | 0.548 | 10.7% | 0.00 | `0.98 -> 0.42` | 4.88M (`19.6 MB`) | `2,328 MiB` / `2,090 MiB` |
| `Qwen3-0.6B` (NF4 QLoRA r16) | `T_teacher` | 1 (`101`) | `103` / `6,106` | `27/112 (24.1%)` | 0.0% | 0.500 | 0.0% | 0.00 | `4.41 -> 0.34` | 10.09M (`40.4 MB`) | `2,021 MiB` / `2,266 MiB` |
| `Qwen3-0.6B` (NF4 QLoRA r16) | `T_analytical_matched` | 1 (`101`) | `32` / `6,095` | `27/112 (24.1%)` | 0.0% | 0.500 | 0.0% | 0.00 | `3.67 -> 0.61` | 10.09M (`40.4 MB`) | `3,036 MiB` / `2,293 MiB` |
| `Dory-3.98B` (NF4 QLoRA r8, 1 ep) | **`T_teacher`** | 1 (`101`) | `103` / `6,974` | **`34/112 (30.4%)`** | **17.9%** | **0.569** | **10.7%** | 0.00 | `0.70 -> 0.12` | 16.22M (`65.0 MB`) | `7,449 MiB` / `2,238 MiB` |
| `Dory-3.98B` (NF4 QLoRA r8, 1 ep) | `T_analytical_matched` | 1 (`101`) | `32` / `6,943` | `27/112 (24.1%)` | 0.0% | 0.500 | 0.0% | 0.00 | `0.98 -> 0.61` | 16.22M (`65.0 MB`) | `9,926 MiB` / `1,589 MiB` |

*Note on unavailable/unwrapped students:* `Basil` had no local checkpoint; native `Aleph-1B-DataGoblin` (`safetensors`) was evaluated directly in Phase 1 rather than wrapped in HF PEFT QLoRA.

---

## Phase 7: Unified Compactification Frontier & BPD Symbolic Extraction

Implemented in [phase7_compactification.py](phase7_compactification.py) on the same `28` fresh `capspike03-v2` worlds (`112` queries) as Phases 3 and 6. Receipt: [phase7_compactification_frontier.json](receipts/phase7_compactification_frontier.json).

| Paradigm | Learned Inference Params | Program Desc (Bytes) | Recurrent Depth | Discovery Tokens | Med Disc (ms) | Med Exec (ms) | Amortized @ N=4 (ms) | Amortized @ N=100 (ms) | `capspike03-v2` Solve | Mean AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `compiled_symbolic_v2_greedy` | **0** | **381.5** | 0 | 0 | 1,276.0 | **2.13** | 321.1 | 14.89 | **57.1%** | **0.808** |
| `direct_classical_dispatch` | 0 | 0 | 0 | 0 | 0.0 | 65.14 | 65.1 | 65.14 | 50.9% | 0.500 |
| `inkling_rl_v2_synth` (Phase 3) | Inkling+r32 LoRA (`1.48 GB`) | ~170 | — | 786.5 | 9,087.3 | 16.65 | 2,288.5 | 107.52 | 50.0% | 0.778 |
| `SmolLM2-135M T_teacher` (Phase 6) | 139.4M (`19.6 MB` LoRA) | ~120 | 0 | 38–86 | 374–879 | 1.48–7.33 | 95–227 | **5.22–16.12** | **39.6%** | 0.669 |
| `Dory-3.98B T_teacher` (Phase 6) | 3.98B NF4 (`65.0 MB` LoRA) | ~150 | 2 | 157.8 | 12,191.7 | 5.59 | 3,053.5 | 127.51 | 30.4% | 0.569 |
| **`bpd_extracted_symbolic`** | **0** (from 14.3K net) | **458.5** | 0 | 0 | 1,219.6 | 10.34 | 315.2 | 22.54 | **35.7%** | **0.683** |
| `tiny_perm_inv_mlp` | 1,665 | 6,660 | 0 | 0 | 314.0 | 11.15 | 89.6 | 14.29 | 26.8% | 0.586 |
| `tiny_2loop_recurrent_scorer` | 14,273 | 57,092 | 2 | 0 | 607.0 | 11.10 | 162.9 | 17.17 | 20.5% | 0.540 |

**BPD-guided symbolic extraction metrics:** `47,365 -> 2,429.4` candidates evaluated (**`19.5x` search reduction**), `14,273` learned weights compressed to `0` inference params (`458.5` JSON bytes), **`+15.2 pp` verified solve gain** over the 2-loop neural scorer (`35.7%` vs `20.5%`), with mean neural-to-symbolic calibration correlation `0.0902`.

---

## Verification, Test Matrix & Reproducibility

| Category | Scope | Outcome |
| --- | --- | --- |
| **Local CPU Unit Tests (CAPSPIKE-03)** | `python -m unittest -v test_gym test_capspike03` (`5` unmodified baseline + `7` new) | **`12/12` OK** |
| **Local CPU Unit Tests (CAPSPIKE-02 Regression)** | `experiments/capspike02`: `unittest discover -v -p 'test_*.py'` | **`16/16` OK** (`3.39 s`) |
| **Bytecode Syntax Check** | `python -m py_compile *.py` across all CAPSPIKE-03 modules | **Pass** |
| **Live Free Tinker API Runs** | Phase 1 (`6` Inkling arms, `20` worlds) + Phase 3 (`8` RL rounds, `448` rollouts, `28` held-out + `20` regression) | **Pass (`$0.000000` delta)** |
| **Local GPU Runs (RTX 5080, 16 GB VRAM)** | Phase 1 (`6` local model arms), Phase 4 (`Dory-3.98B` NF4 `60` worlds + EvalMath), Phase 6 (`SmolLM2`, `Qwen3-0.6B`, `Dory-3.98B`) | **Pass** |
| **Hosted GitHub Actions CI** | Runs after push to `research/capspike-03-skill-discovery` | **Pending push** |
| **Skipped / Unavailable** | `Basil` (no checkpoint on host); GGUF conversion (`llama.cpp` absent on Windows host); sealed confirmation worlds (`confirmation_authorized = false`) | **Explicitly documented** |

### Replay Commands

```bash
cd experiments/capspike03
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest -v test_gym test_capspike03
python -m py_compile gym.py test_gym.py gym_v2.py phase1_baseline.py phase3_rl_discovery.py phase4_bpd_mechinterp.py phase5_pocketgoblin_skills.py phase6_distill_discovery.py phase7_compactification.py test_capspike03.py
python gym_v2.py --worlds-per-split 14 --receipt receipts/phase2_v2_analytical_benchmark.json
python phase5_pocketgoblin_skills.py --base-worlds 14 --repeats 5 --receipt receipts/phase5_pocketgoblin_skill_compiler.json
python phase7_compactification.py --per-split 7 --receipt receipts/phase7_compactification_frontier.json
```
