# CAPSPIKE-04 Final Report: Computational Coda, Recurrent Skill Discovery & Compact Distillation

- **Branch:** `research/capspike-04-computational-coda` (Draft PR #356)
- **Pinned Starting Commit:** `21ccdd1a7fbd5e9c8dc553127b3df4b60bf994d1`
- **Confirmation Seal:** `confirmation_authorized = false` (all CAPSPIKE-03 evaluation worlds treated as exposed; fresh evaluator-owned CAPSPIKE-04 development salts used exclusively; protected BPD cohorts untouched)
- **Paid API Expenditure:** **`$0.000000`** (verified preflight and postflight via Tinker `AdminClient` on `thinkingmachines/Inkling-2-Mini:peft:65536:free`)
- **Hardware & VRAM Envelope:** Local CPU + CUDA (`NVIDIA GeForce RTX 5080 Laptop GPU`, strictly constrained under the **4 GB RTX 3050 VRAM budget** — every GPU run certified `< 4,096 MiB` peak reserved; max observed `2,258.0 MiB` on `Aleph-1B-DataGoblin-Native` BF16 and `1,488.0 MiB` on `SmolLM2-135M`)

---

## Executive Summary & Target Scorecard

CAPSPIKE-04 isolates why compact distillation previously plateaued at `39.6%` on `SmolLM2-135M` and tests whether replacing autoregressive JSON generation with a structured **Computational Coda** (`program = Coda(Core^L(Prelude(candidate_table)))`) unlocks higher verified program utility at orders-of-magnitude lower parameter, token, and latency budgets.

| Target | Outcome | Measured Result |
|---|---|---|
| Exceed prior 135M student (`39.6%`) | **MET** | Autoregressive `SmolLM2-135M (D1)`: **`52.4% ± 0.5%`** (`+12.8 pp`); `SmolLM2-135M + Coda`: **`67.3%`** (`+27.7 pp`); standalone `1,065`-param `RecurrentTiedCoda`: **`69.6%`** (`L=1`) / **`67.3%`** (`L=4`) |
| Approach or exceed `50%` Inkling result | **MET** | `1,065`-param `RecurrentTiedCoda` (`67.3%–69.6%`), `SmolLM2+Coda` (`67.3%`), and `Aleph-1B-DataGoblin-Native + Coda` (`68.8%` mean, **`72.3%`** best seed) all surpass both `50%` and CAPSPIKE-04 RL-tuned Inkling (`58.0%`) |
| Teacher gains vs compact analytical | **MIXED (preserved)** | **Teacher-level positive:** free Inkling compact-ID RL (`58.0%`) beats compact analytical `B/D1` (`52.7%`, `+5.4 pp`) and full-catalog greedy (`54.5%`). **Student-distillation negative:** distilling from `D1` outperforms Inkling `D2` on both `SmolLM2-135M` (`52.4%` vs `41.7%`, `-10.7 pp`) and `RecurrentTiedCoda` (`67.3%` vs `62.2%`, `-5.1 pp`) |
| `>= 95%` valid structured outputs | **MET** | **`100.0%`** valid across standalone codas, DataGoblin+Coda, SmolLM2+Coda, autoregressive `SmolLM2 (D1/D2/C)`, and CAPSPIKE-04 RL Inkling |
| Useful recurrent head `< 64K` params | **MET** | **`1,065` parameters** (`d=8`, `L=4`, `60x` under 64K cap): **`67.3% ± 0.5%`** (`AUROC = 0.838`, `abF1 = 0.852`, `5.6 ms` CPU, `0` output tokens, `0 MiB` VRAM); at `L=1`: **`69.6% ± 1.8%`** (best `71.4%`, `1.4 ms` CPU) |
| Genuine skill-reuse savings vs direct classical | **MET** | Fresh `coda.fresh_stream` (`3,584/3,584` unique queries, `overlap_hashes = 0`): at `Q = 512`, `compact_coda_cached` achieves **`1.90x`** wall-time speedup (`8,223 ms` vs `15,602 ms`, `96.9%` solve, `N*_wall = 190.5`, `N*_per_succ = 198.7`), **`11.9x` faster amortization** than Inkling (`N*_wall = 2,258.2`) |
| Zero paid API expenditure | **MET** | **`$0.000000`** preflight and postflight |

### Key Negative & Boundary Results Preserved Honestly
1. **Candidate-table coverage bottleneck for full-catalog programs:** Only **`5/28` (`17.9%`)** of fresh eval `v2_greedy_compositional` programs (and `26/112 = 23.2%` on train) compile verbatim inside the `top_k=6` (`<=30`-candidate) packet; preserving unrepresentable failures drops strict compressed full-catalog solve rate from `54.5%` to `10.7%`. By contrast, **`100%` (`11/11` eval, `58/58` train)** of valid Inkling JSON programs compile verbatim into the table.
2. **Multiple-testing winner's curse on `null_v2`:** Selecting top-6 candidates per family out of `~2,000` inflates random noise `max(cal_auc)` on `null_v2` to `0.667–0.806` (median `0.722` vs `0.868` for signal worlds). Consequently, uncalibrated analytical selection (`0/16`), full-catalog greedy (`0/16`), and pre-RL/RL Inkling (`abF1 = 0.0`) fail to abstain on `null_v2`. Only structured codas trained with verifiable training-world abstention targets (`20/112` train worlds, zero hidden-family or eval-query access) achieve high abstention (`abF1 = 0.85–1.00`).
3. **Recurrent depth does not monotonically improve the standalone `1,065`-param coda:** At `d=8`, `L=1` (`69.6% ± 1.8%`) beats `L=2` (`67.0%`), `L=4` (`67.3% ± 0.5%`, lowest variance), and `L=8` (`65.8%`), and test-time rollout peaks at `L=4` (`67.9%`) then drops at `L=8` (`63.4%`). By contrast, looping the 1B native `Aleph-1B-DataGoblin-Native` core **does** improve pure-LM coda accuracy monotonically (`59.2% -> 61.0% -> 62.5%` across `L=1, 2, 4`).
4. **Verbatim `EvalMath --strict` blocks native causal confirmation in Phase 5:** Although physically dose-matched BPD ablation (`max_dose_err = 1.91e-6`) causes `4.8x` larger mean AUROC drop (`+0.1283` vs Sham 1 `+0.0269`) and `3.2x` larger compiled program Jaccard shift (`0.668` vs `0.209`) on `60` independent eval-difficulty worlds, sharp threshold flips on worst-case sham worlds produce `observed_worst_sham = 0.3249` AUROC (`1.0` discrete solve), so `EvalMath` returns `statistical_gate = BLOCKED`, `pilot_observation = PILOT_EFFECT_BELOW_FLOOR`, and `confirmation_authorized = false`.
5. **Distillation from Inkling (`D2`) underperforms compact analytical (`D1`)** once representation length is equalized (`41.7%` vs `52.4%` on `SmolLM2-135M`; `62.2%` vs `67.3%` on `RecurrentTiedCoda`).
6. **`Basil` unavailable locally:** Recorded explicitly as `unavailable_no_local_checkpoint_present_on_host`.

---

## Phase 0: Integration, Regression & Baseline Preservation

Receipt: [phase0_integration_smoke.json](receipts/phase0_integration_smoke.json)

- `test_coda.py`: **5/5 PASSED** (`0.001s`).
- `integration.py`: verified **`distinct_queries = 20`**, `candidate_count = 20`, `table_sha256 = 9e4e63bdb0d42cc775960aa85da1ccd4303aa387b48c99cfd70ba2a1e711b402`.
- Default `query_start=0` hash preservation verified identically across all 5 `capspike03-v2` splits (`dev`, `train`, `transfer_mod`, `transfer_size`, `transfer_joint`), with `query_start=4` strictly distinct on all 5 splits.
- Preserved unmodified fixtures: `coda.py`, `test_coda.py`, `integration.py`, and all CAPSPIKE-02 / CAPSPIKE-03 files.
- Regression suites: CAPSPIKE-03 (`test_gym` + `test_capspike03`) **12/12 PASSED**; CAPSPIKE-02 (`test_witness` + `test_capspike02b`) **16/16 PASSED**.

---

## Phase 1: Isolating Teacher Compression on `SmolLM2-135M`

Receipt: [phase1_teacher_compression.json](receipts/phase1_teacher_compression.json)

### 1.1 Codec-Only Audit (28 Fresh Eval Worlds / 112 Queries, No Silent Dropping)

| Representation / Teacher | Valid Worlds | Table Coverage | Mean Bytes | Train Mean Tokens | Eval Solve Rate | Mean AUROC |
|---|---:|---:|---:|---:|---:|---:|
| `full_catalog_greedy` (before) | 28/28 | — | 436.4 | — | `54.5%` (61/112) | 0.819 |
| `full_catalog_greedy` (strict table codec) | 5/28 | `17.9%` | 177.2 | — | `10.7%` (12/112) | 0.575 |
| **Arm A:** Table ridge full JSON | 28/28 | `100.0%` | 631.8 | `288.9` | **`60.7%`** (68/112) | **0.847** |
| **Arm B:** Compact analytical JSON (`[-8,8]`) | 28/28 | `100.0%` | 299.7 | `128.8` | `52.7%` (59/112) | 0.823 |
| **Arm D1:** Analytical IDs (`[[id,q]]`) | 28/28 | `100.0%` | 299.7* | **`18.6`** | `52.7%` (59/112) | 0.823 |
| **Arm C:** Inkling JSON (before -> strict codec) | 11/28 | `39.3%` all / `100%` valid | 82.5 -> 80.4 | `40.8` | `19.6%` (22/112) | 0.595 |
| **Arm D2:** Inkling direct IDs (`[[id,q]]`) | 22/28 | `78.6%` | 157.0* | **`11.9`** | `47.3%` (53/112) | 0.730 |

*\*Compiled DSL program bytes; serialized ID arrays are ~15 bytes.* Canonical overlap between `D1` and `D2` on the `47` matched train worlds is only `1/47`.

### 1.2 Triple-Matched `SmolLM2-135M` LoRA (`r=16`, `< 1.5 GiB` VRAM)

| Arm | World-Matched 3-Seed Mean (`47` worlds) | Valid (WM) | Output Toks (WM) | Peak VRAM Alloc/Res (MiB) | Token-Matched (`~3.2K` toks, s=101) | Step-Matched (`32` steps, s=101) |
|---|---:|---:|---:|---:|---:|---:|
| **A** (Full analytical JSON) | `8.9% ± 3.6%` (fb `46.1%`) | `33.3%` | 131.7 | `737 / 1488` | `0.0%` (3 steps) | `0.0%` (37.6K toks) |
| **B** (Compact analytical JSON) | `25.0% ± 2.4%` (fb `44.4%`) | `58.3%` | 104.1 | `692 / 1444` | `0.0%` (7 steps) | `7.1%` (16.7K toks) |
| **C** (Inkling JSON) | `31.8% ± 3.7%` | `100.0%` | 40.1 | `639 / 888` | `6.2%` (20 steps) | `25.0%` (5.3K toks) |
| **D2** (Inkling IDs) | `41.7% ± 9.6%` (best `52.7%`) | `100.0%` | 9.5 | `651 / 894` | `35.7%` (62 steps) | `39.3%` (1.6K toks, `100%` valid) |
| **D1** (Analytical IDs) | **`52.4% ± 0.5%`** | **`100.0%`** | **18.4** | `651 / 894` | **`51.8%`** (42 steps, `100%` valid) | **`41.1%`** (2.5K toks, `71.4%` valid) |
| *Control:* `D1` full 112w pool (3 seeds) | `48.5% ± 4.5%` | `100.0%` | 20.1 | `650 / 934` | — | — |

### 1.3 Decoding & Output-Budget Controls (Seed `101`, Isolating Truncation vs Syntax vs Selection)

| Arm | `unconstrained_160` (Solve / Valid / Trunc / Syntax) | `unconstrained_320` (Solve / Valid / Trunc / Syntax) | `constrained_grammar` (Solve / Valid / Trunc / Syntax) |
|---|---|---|---|
| **A** | `12.5%` / `42.9%` / `46.4%` / `10.7%` | `17.0%` / `53.6%` / `14.3%` / `32.1%` | `17.0%` / `50.0%` / `17.9%` / `32.1%` |
| **B** | `23.2%` / `60.7%` / `3.6%` / `35.7%` | `25.0%` / `64.3%` / `0.0%` / `35.7%` | `25.0%` / `64.3%` / `0.0%` / `35.7%` |
| **C** | `33.0%` / `100.0%` / `0.0%` / `0.0%` | `33.0%` / `100.0%` / `0.0%` / `0.0%` | `33.0%` / `100.0%` / `0.0%` / `0.0%` |
| **D1** | **`51.8%`** / `100.0%` / `0.0%` / `0.0%` | **`51.8%`** / `100.0%` / `0.0%` / `0.0%` | **`51.8%`** / `100.0%` / `0.0%` / `0.0%` |
| **D2** | `35.7%` / `100.0%` / `0.0%` / `0.0%` | `35.7%` / `100.0%` / `0.0%` / `0.0%` | `35.7%` / `100.0%` / `0.0%` / `0.0%` |

**Conclusion:** Doubling generation budget (`160 -> 320`) and restricting vocabulary (`constrained_grammar`) eliminate most truncation on Arm A (`46.4% -> 14.3%`) and B (`3.6% -> 0.0%`), yet `32%–36%` semantic/schema syntax failures persist on JSON while compact candidate IDs (`D1`) deliver `100%` validity, `52.4% ± 0.5%` solve rate (`99.4%` retention of the `52.7%` analytical compact oracle), and dominate across world-matched (`+43.5 pp`), completion-token-matched (`+51.8 pp`), and optimizer-step-matched (`+41.1 pp`) regimes.

---

## Phase 2: Structured Computational Coda (CPU-First, `0` Output Tokens)

Receipt: [phase2_structured_coda.json](receipts/phase2_structured_coda.json)

All structured codas ingest the `[M, 24]` support+calibration candidate matrix and `[M, M, 4]` structural/correlation tensor, emit unique candidate IDs, signed integer coefficients in `[-8, 8]\{0}`, and an explicit STOP/abstain decision, and compile deterministically via `coda.compile_ids(..., table_sha256, gym_v2.parse_program_v2)` (**100.0% valid, 0 autoregressive tokens, 0 MiB VRAM**). Controls on identical fresh eval worlds: `direct_classical = 50.0%`, `table_compact_B/D1 = 52.7%`, `full_catalog = 54.5%`, `table_ridge_A = 60.7%`.

### 2.1 Architecture Comparison (3 Paired Seeds `{101, 202, 303}`)

| Architecture | Width `d` | Depth `L` | Params | Mean Solve ± Std (Best) | Mean AUROC | Null Abstain F1 | CPU Infer (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent_mlp` | 64 | 1 | 11,284 | **`67.6% ± 1.4%`** (68.8%) | **0.852** | **1.000** | 1.03 |
| `perm_equiv_deepsets` | 48 | 1 | 13,945 | `64.0% ± 2.7%` (67.0%) | 0.837 | 0.700 | 1.52 |
| `self_attn_head` | 48 | 1 | 21,016 | `67.3% ± 3.4%` (**69.6%**) | 0.838 | 0.852 | 1.13 |
| `recurrent_tied_coda` | 48 | 4 | 21,545 | `64.3% ± 0.9%` (65.2%) | 0.826 | 0.909 | 6.90 |
| `untied_depth_control` (param-matched) | 24 | 4 | 20,936 | `63.1% ± 3.6%` (65.2%) | 0.833 | 0.926 | 5.50 |
| `untied_depth_control` (width-matched) | 48 | 4 | 78,632 | `60.7% ± 3.2%` (64.3%) | 0.829 | 0.963 | 6.38 |

### 2.2 Parameter Budget Sweep (`~1K–64K` on `RecurrentTiedCoda`, `L=4`) & Depth Sweep (`L=1,2,4,8` at `d=8`)

| Sweep | Config | Params | Mean Solve ± Std (Best) | Mean AUROC | Null Abstain F1 | CPU Infer (ms) |
|---|---|---:|---:|---:|---:|---:|
| Param Sweep (`L=4`) | `d=8` | **1,065** | **`67.3% ± 0.5%`** (67.9%) | **0.838** | 0.852 | 5.55 |
| Param Sweep (`L=4`) | `d=16` | 3,113 | `64.3% ± 3.9%` (67.0%) | 0.790 | 0.729 | 5.40 |
| Param Sweep (`L=4`) | `d=40` | 15,401 | `64.9% ± 1.0%` (66.1%) | 0.822 | 0.867 | 3.03 |
| Param Sweep (`L=4`) | `d=80` | 56,361 | `61.3% ± 1.9%` (63.4%) | 0.829 | **0.878** | 2.72 |
| Depth Sweep (`d=8`) | `L=1` | 1,065 | **`69.6% ± 1.8%`** (**71.4%**) | **0.843** | 0.753 | **1.40** |
| Depth Sweep (`d=8`) | `L=2` | 1,065 | `67.0% ± 0.9%` (67.9%) | 0.838 | 0.783 | 1.83 |
| Depth Sweep (`d=8`) | `L=4` | 1,065 | `67.3% ± 0.5%` (67.9%) | 0.838 | **0.852** | 7.09 |
| Depth Sweep (`d=8`) | `L=8` | 1,065 | `65.8% ± 2.9%` (67.9%) | 0.831 | 0.841 | 9.31 |

- **Test-time depth rollout of saved `1,065`-param `L=4` model:** `L=1: 67.0%` | `L=2: 67.0%` | **`L=4: 67.9%`** | `L=8: 63.4%`.
- **Supervision ablations (`d=8, L=4`):** `D1 without cal_surrogate` `67.6% ± 2.9%` (AUROC `0.836`) vs `D1 + cal_surrogate` `67.3% ± 0.5%` (5.5x tighter seed variance) vs `D2 Inkling IDs (99/112 coverage)` `62.2% ± 4.4%` (`-5.1 pp`).

---

## Phase 3: DataGoblin `Coda(Core^L(Prelude))` Integration & BPD-Guided Selective LoRA

Receipt: [phase3_datagoblin_integration.json](receipts/phase3_datagoblin_integration.json)

Implemented `program = Coda(Core^L(Prelude(candidate_table)))` on the native recurrent **`Aleph-1B-DataGoblin-Native`** (`999,352,320` params BF16: Prelude `blocks.0`, shared Core `blocks.1..10` looped `L` times, native coda `blocks.11..13`), strictly eliminating autoregressive generation (`0` output tokens). `Basil`: unavailable locally (`no_local_checkpoint_present_on_host`).

| System | Backbone Params | Coda Head Params | Loop Depth `L` | Peak VRAM Alloc/Res (MiB) | Backbone ms/world | Mean Solve ± Std (Best) | Null Abstain F1 | Output Toks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Aleph-1B-DataGoblin-Native` (LM-only Coda) | 999.4M | 40,249* | 1 | `2126 / 2258` | 40.1 | `59.2%` | 0.952 | **0** |
| `Aleph-1B-DataGoblin-Native` (LM-only Coda) | 999.4M | 40,249* | 2 | `2126 / 2258` | 80.2 | `61.0%` | 0.952 | **0** |
| `Aleph-1B-DataGoblin-Native` (LM-only Coda) | 999.4M | 40,249* | 4 | `2126 / 2258` | 160.4 | **`62.5%`** | 0.952 | **0** |
| `Aleph-1B-DataGoblin-Native` (Hybrid Coda) | 999.4M | 40,249 | 1 | `2126 / 2258` | 40.1 | **`68.8%`** (69.6%) | **1.000** | **0** |
| `Aleph-1B-DataGoblin-Native` (Hybrid Coda) | 999.4M | 40,249 | 2 | `2126 / 2258` | 80.2 | `68.5%` (69.6%) | 0.952 | **0** |
| `Aleph-1B-DataGoblin-Native` (Hybrid Coda) | 999.4M | 40,249 | 4 | `2126 / 2258` | 160.4 | `68.2%` (**72.3%**) | 0.889 | **0** |
| `SmolLM2-135M-Instruct` (LM-only Coda) | 134.5M | 13,753* | 1 | `486 / 676` | — | **`67.3%`** | — | **0** |
| `SmolLM2-135M-Instruct` (Hybrid Coda) | 134.5M | 13,753 | 1 | `486 / 676` | — | **`67.3%`** (69.6%) | — | **0** |

*\*Includes `Linear(hidden_size -> 16)` candidate span projection; valid program rate = `100.0%` across all rows.*

### BPD-Guided Selective LoRA Placement (Equal Trainable Parameters = `4,884,480`, `SmolLM2-135M` Arm `D1`, 3 Seeds, `< 1 GiB` VRAM)

| Placement Strategy | Layers & Rank | Trainable Params | Peak Res VRAM (MiB) | Mean Model-Only Solve (Per Seed) | Mean Valid Rate |
|---|---|---:|---:|---:|---:|
| **`bpd_top15_r32` (BPD-guided)** | Top-15 BPD write layers @ `r=32` | 4,884,480 | 958 | **`29.5%`** (`33.9%`, `7.1%`, **`47.3%`**) | **`63.1%`** (best `96.4%`) |
| `uniform_all30_r16` (equal-param control) | All 30 layers @ `r=16` | 4,884,480 | 944 | `5.4%` (`8.0%`, `0.0%`, `8.0%`) | `13.1%` |
| `bpd_bottom15_r32` (anti-salience control) | Bottom-15 BPD layers @ `r=32` | 4,884,480 | 944 | `2.7%` (`1.8%`, `0.0%`, `6.2%`) | `4.8%` |

Concentrating the exact same LoRA parameter budget onto the top-15 BPD residual-displacement layers yields **`+24.1 pp` (`5.5x`)** over uniform placement and **`+26.8 pp` (`10.9x`)** over bottom-15 placement under equal 2-epoch optimization.

---

## Phase 4: Free Inkling Compact-ID RL (`$0.000000` Paid Spend)

Receipt: [phase4_free_inkling_coda.json](receipts/phase4_free_inkling_coda.json)

Starting from the existing CAPSPIKE-03 specialist (`AlephFunk/inkling-2-mini-capspike03-rl-lora`, loaded on `thinkingmachines/Inkling-2-Mini:peft:65536:free`), reward-diversity calibration across `14` fresh train worlds × `4` rollouts yielded **`mixed = 13/14 (92.9%)`**, justifying 6 rounds of free rank-32 LoRA GRPO (`192` trajectories, `$0.000000` spend).

| Inkling Model / Format (28 Fresh Eval Worlds) | Model-Only Solve | Fallback-Inclusive Solve | Valid Rate | Mean Output Toks | Mean Prog Bytes |
|---|---:|---:|---:|---:|---:|
| Untuned Base Inkling (Compact IDs) | `3.6%` (4/112) | `50.0%` (56/112) | `3.6%` | 760.9 | 20 |
| CAPSPIKE-03 Specialist (Full JSON, Arm `C`) | `19.6%` (22/112) | `53.6%` (60/112) | `39.3%` | 869.7 | 83 |
| CAPSPIKE-03 Specialist (Compact IDs, Arm `D2`) | `47.3%` (53/112) | `52.7%` (59/112) | `78.6%` | 661.2 | 15 |
| **CAPSPIKE-04 RL Specialist (Compact IDs)** | **`58.0%`** (65/112) | **`58.0%`** (65/112) | **`100.0%`** | **`150.8`** | **15** |
| CAPSPIKE-04 RL Specialist (Full JSON transfer) | `51.8%` (58/112) | `51.8%` (58/112) | `100.0%` | 290.6 | — |
| *Competing analytical control:* `table_compact (B/D1)` | `52.7%` (59/112) | `52.7%` (59/112) | `100.0%` | 0 | 300 |

RL training progressed from Step 1 (`71.9%` train solve, `84.4%` valid, reward `0.614`) to Step 6 (`90.6%` train solve, `100.0%` valid, reward `0.755`), transferring `+32.2 pp` model-only solve even back to full JSON while shrinking ID completions by **5.76x** (`870 -> 151` tokens).

---

## Phase 5: BPD Mechanistic Analysis of `RecurrentTiedCoda` + Verbatim `EvalMath` Preflight

Receipt: [phase5_bpd_recurrent_coda.json](receipts/phase5_bpd_recurrent_coda.json)

Evaluated `best_recurrent_coda.pt` (`d=8, L=4, 1,065 params`) across `60` independent fresh eval-difficulty worlds (`dev` / `transfer_*`, `240` queries), with BPD subspace (`rank=4/8`, explaining **`92.3%`** of recurrent write variance) fitted strictly on `20` disjoint calibration worlds.

### 5.1 Observational 5-Fold World-Grouped Probes & Physical Writes Across Loops `l = 0..4`

| Loop `l` | Relevance AUROC | Distractor vs Signal AUROC | Complementarity AUROC | Coeff Sign Acc | Abstain AUROC | Intermediate Compiled Solve | Write Norms (`attn / fb / mlp / total`) | State Radius |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 0.825 | 0.979 | 0.825 | 0.724 | 1.000 | — | — | — |
| 1 | 0.827 | 0.973 | 0.827 | 0.716 | 1.000 | `68.8%` | `1.161 / 0.566 / 0.754 / 1.506` | 2.461 |
| 2 | 0.834 | 0.975 | 0.834 | 0.707 | 1.000 | **`70.8%`** | `0.729 / 0.640 / 0.786 / 1.043` | 2.781 |
| 3 | 0.844 | 0.966 | 0.844 | 0.716 | 1.000 | `67.1%` | `0.941 / 0.687 / 0.791 / 0.980` | 3.144 |
| 4 | **0.845** | 0.937 | **0.845** | 0.720 | 1.000 | `66.3%` | `1.008 / 0.707 / 0.768 / 1.037` | 3.679 |

### 5.2 Physically Dose-Matched Causal Interventions (`max_dose_err = 1.91e-6`, `100%` Valid Outputs)

| Intervention | Mean AUROC Drop (Median) | Mean Solve Drop (Median) | Mean Program Jaccard Change (Median) |
|---|---:|---:|---:|
| **BPD Subspace Ablation (`rank=4/8`)** | **`+0.1283`** (0.0339) | `+0.0417` (0.0) | **`0.6682`** (0.800) |
| Dose-Matched Orthogonal Sham 1 | `+0.0269` (0.0006) | `+0.0625` (0.0) | `0.2090` (0.000) |
| Dose-Matched Orthogonal Sham 2 | `+0.0285` (0.0029) | `+0.0125` (0.0) | `0.2401` (0.286) |
| Dose-Matched Gradient Control | `+0.0871` (0.0260) | `+0.0917` (0.0) | `0.5079` (0.414) |
| Analytical Top-Feature Ablation | `+0.0271` (0.0090) | `+0.0333` (0.0) | — |

- **Verbatim `EvalMath` (`--strict --report`) Verdict (Preserved Without Override):** `schema = EvalMath/mechinterp-power-report/v2`, `verdict = AUDIT_PROVENANCE`, `statistical_gate = BLOCKED`, `pilot_observation = PILOT_EFFECT_BELOW_FLOOR`, `confirmation_authorized = false` across `auroc_drop` (`observed_worst_sham = 0.324942`), `solve_drop` (`observed_worst_sham = 1.0`), and `program_jaccard_change`. CAPSPIKE-03's negative native Dory pilot and all protected cohort seals remain preserved.

---

## Phase 6: Corrected Fresh-Stream PocketGoblin Skill Reuse & Controlled Drift

Receipt: [phase6_fresh_stream_pocketgoblin.json](receipts/phase6_fresh_stream_pocketgoblin.json)

- **Fresh Stream Verification:** `coda.fresh_stream` across 7 latent worlds × 128 episodes (`512` queries/world) -> **`3,584 / 3,584` unique query hashes (`overlap_hashes = 0`)**.
- **Complete Cost Accounting:** Charges candidate scan, coda/analytical/Inkling discovery (measured Inkling D2 API latency `7,409.1 ms/w`), compilation, SHA-256 registry retrieval on **every** reuse (`22.3 ms` cumulative over 3,584 queries), scoring, verification, and fallback.

### 6.1 Workload Scaling (`7` Fresh Worlds × `Q` Distinct Queries)

| Workload `Q` | `direct_classical` Wall ms (Solve / ms/succ) | `cached_analytical` Wall ms (Solve / ms/succ) | **`compact_coda_cached`** Wall ms (Solve / ms/succ) | `cached_inkling` Wall ms (Solve / ms/succ) | `per_world_analytical` Wall ms |
|---:|---|---|---|---|---|
| `Q=4` (28q) | `151.8` (`100%` / 5.42) | `4,388.6` (`89.3%` / 175.5) | `4,416.2` (`100%` / 157.7) | `56,524.4` (`89.3%` / 2261) | `5,103.8` |
| `Q=20` (140q) | `721.7` (`100%` / 5.16) | `4,504.4` (`89.3%` / 36.0) | `4,563.1` (`97.9%` / 33.3) | `56,626.3` (`89.3%` / 453) | `24,098.2` |
| `Q=32` (224q) | `1,057.9` (`100%` / 4.72) | `4,578.4` (`90.6%` / 22.6) | `4,641.3` (`98.2%` / 21.1) | `56,693.0` (`90.6%` / 279) | `36,589.8` |
| `Q=128` (896q) | `4,070.8` (`100%` / 4.54) | `5,126.9` (`88.4%` / 6.47) | `5,404.0` (`98.0%` / 6.16) | `57,190.8` (`88.4%` / 72.2) | `146,211.0` |
| **`Q=512` (3,584q)** | `15,601.9` (`100%` / 4.35) | **`7,390.3`** (`87.9%` / **2.35**) | **`8,223.1`** (**`96.9%`** / **2.37**) | `59,286.2` (`87.9%` / 18.8) | `584,756.8` |

- **Complete-Cost Amortization Thresholds ($N^*$ queries/world vs `direct_classical` `4.353 ms/q`):**
  - `cached_analytical`: `disc = 622.4 ms/w`, `recur = 0.847 ms/q` -> **`N*_wall = 177.5`**, `N*_per_succ = 208.9`.
  - **`compact_coda_cached`**: `disc = 624.7 ms/w`, `recur = 1.074 ms/q` -> **`N*_wall = 190.5`**, **`N*_per_succ = 198.7`** (beats even `cached_analytical` in cost-per-verified-success break-even!).
  - `cached_inkling`: `disc = 8,070.4 ms/w`, `recur = 0.779 ms/q` -> `N*_wall = 2,258.2`, `N*_per_succ = 2,649.1` (**11.9x slower amortization** than local compact coda; does not break even by `Q=512`).

### 6.2 Separately Registered Controlled Distribution-Drift Study (16 Episodes = 64 Fresh Queries, Drift at Episode 8)

| Drift Scenario (`overlap_hashes = 0`) | Naive Static Reuse (Pre / Post of 32) | PocketGoblin Adaptive (Pre / Post of 32) | Repairs / Quarantines | Post-Drift Recovery |
|---|---:|---:|---:|---:|
| `row_layout_permutation_drift` | `32 / 9` | `32 / 24` | `1 repair / 0 quarantine` | **`+15` solves** |
| `mechanism_swap_drift` | `32 / 3` | `32 / 29` | `1 repair / 0 quarantine` | **`+26` solves** |
| `signal_to_null_decay_drift` | `32 / 10` | `32 / 18` | `0 repair / 1 quarantine` | **`+8` solves** (quarantined) |

---

## Phase 7: Unified Compactification Frontier

Receipt: [phase7_compactification_frontier.json](receipts/phase7_compactification_frontier.json) (`26` evaluated systems; `4` Pareto-optimal: `analytical_table_ridge_A`, `recurrent_coda_L4_d8_1065p`, `best_under64k_recurrent_coda_L4_1065p`, `datagoblin_1b_native_L=1_hybrid_coda`).

| System | Total Params | Learned Params | Depth `L` | Peak VRAM (MiB) | Output Toks | Valid | Solve Rate | AUROC | 512q ms/succ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct_classical` | 0 | 0 | 0 | 0 | 0 | `100%` | `50.0%` | 0.500 | 4.35 |
| `analytical_table_compact_B_D1` | 0 | 0 | 0 | 0 | 0 | `100%` | `52.7%` | 0.823 | 2.35 |
| `analytical_table_ridge_A` *(Pareto)* | 0 | 0 | 0 | 0 | 0 | `100%` | `60.7%` | 0.847 | 2.35 |
| **`recurrent_coda_d8_L4` *(Pareto)*** | **1,065** | **1,065** | **4** | **0** | **0** | **`100%`** | **`67.3%`** | **0.838** | **2.37** |
| `recurrent_coda_d8_L1` | 1,065 | 1,065 | 1 | 0 | 0 | `100%` | **`69.6%`** | 0.843 | — |
| `smollm2_135m_ar_A` | 134.5M | 4.88M | 1 | 1,488 | 131.7 | `33.3%` | `8.9%` | 0.523 | — |
| `smollm2_135m_ar_D1` | 134.5M | 4.88M | 1 | 894 | 18.4 | `100%` | `52.4%` | 0.741 | — |
| `smollm2_135m_hybrid_coda` | 134.5M | 13,753 | 1 | 676 | **0** | `100%` | `67.3%` | 0.826 | — |
| **`datagoblin_1b_native_L1_hybrid` *(Pareto)*** | 999.4M | 40,249 | 1 | 2,258 | **0** | **`100%`** | **`68.8%`** | **0.843** | — |
| `datagoblin_1b_native_L4_hybrid` | 999.4M | 40,249 | 4 | 2,258 | **0** | `100%` | `68.2%` (best **`72.3%`**) | 0.835 | — |
| `inkling_capspike04_rl_ids` (Free API) | ~8B | r=32 LoRA | 1 | 0 (API) | 150.8 | `100%` | `58.0%` | 0.779 | 18.82 |

---

## Test Status (Reported Separately)

| Suite | Environment | Result |
|---|---|---|
| `test_coda.py` | Local CPU | **5/5 PASSED** |
| `test_capspike04.py` | Local CPU | **6/6 PASSED** (codec, 5 coda architectures `<64K`, exact permutation equivariance `<1e-4`, integrated 0-token coda, BPD dose matching `<1e-5`, fresh-stream zero-overlap & drift registry) |
| `py_compile` (all `capspike04/*.py`) | Local CPU | **PASS** |
| CAPSPIKE-03 regression (`test_gym` + `test_capspike03`) | Local CPU | **12/12 PASSED** |
| CAPSPIKE-02 regression (`test_witness` + `test_capspike02b`) | Local CPU | **16/16 PASSED** |
| Phase 1 & Phase 3 live GPU experiments (`SmolLM2-135M`, `Aleph-1B-DataGoblin-Native`) | Local GPU (CUDA, `< 4 GB` VRAM certified) | **PASS** (all runs `< 2,258 MiB` reserved; zero OOM) |
| Phase 4 live free Tinker RL (`Inkling-2-Mini:peft:65536:free`) | Remote Free API (`$0.000000`) | **PASS** |
| Hosted GitHub Actions CI | Hosted CI | **Not verified locally** (triggers on push to Draft PR #356) |
| `Basil` checkpoint evaluation | Skipped | **Unavailable** (`no_local_checkpoint_present_on_host`) |
| Sealed confirmation cohorts | Unauthorized / Skipped | **`confirmation_authorized = false`** (strictly untouched) |

---

## Unresolved Limitations & Next Research Directions

1. **Candidate-table ceiling (`17.9%` full-catalog coverage):** Increasing `top_k` or adding a second-stage residual scan conditioned on the coda's loop-1 selection (`propose -> rescan -> refine`) could recover the `82%` of full-catalog multi-term programs currently outside the static `top_k=6` table.
2. **Smooth-readout causal calibration for `EvalMath`:** Discrete compiled thresholding introduces heavy-tailed sham flips (`observed_worst_sham = 0.325` AUROC); future causal confirmation work should pre-register continuous soft-program score readouts or bounded soft-selection temperatures alongside discrete compiled execution.
3. **Why `D1` beat `D2` in student distillation:** `D2` targets were harvested from pre-RL specialist completions (`67%` train validity, `11.9` mean tokens); distilling from post-RL CAPSPIKE-04 Inkling (`100%` valid, `58.0%` eval) on larger fresh corpora (`>= 500` worlds) remains an open test.

---

## Reproducibility Commands

All local private caches/checkpoints remain outside Git; scripts accept explicit CLI flags for output/model paths:

```bash
# 1. Build fresh CAPSPIKE-04 dataset bundle (112 train + 28 eval fresh worlds)
python experiments/capspike04/capspike04_dataset.py --out <PRIVATE_OUT>/fresh_bundle.json

# 2. Phase 4: Free Inkling teacher harvest & compact-ID GRPO ($0.00 spend)
python experiments/capspike04/phase4_free_inkling_coda.py \
  --bundle <PRIVATE_OUT>/fresh_bundle.json \
  --teacher-out <PRIVATE_OUT>/inkling_teacher_fresh.json \
  --receipt experiments/capspike04/receipts/phase4_free_inkling_coda.json

# 3. Phase 2: CPU-first Structured Computational Coda sweep (5 archs, ~1K-64K, L=1..8)
python experiments/capspike04/phase2_structured_coda.py \
  --bundle <PRIVATE_OUT>/fresh_bundle.json \
  --teacher <PRIVATE_OUT>/inkling_teacher_fresh.json \
  --ckpt-out <PRIVATE_OUT>/best_recurrent_coda.pt \
  --receipt experiments/capspike04/receipts/phase2_structured_coda.json

# 4. Phase 1: Teacher compression isolation (A/B/C/D1/D2) on SmolLM2-135M (<4 GB VRAM)
python experiments/capspike04/phase1_teacher_compression.py \
  --bundle <PRIVATE_OUT>/fresh_bundle.json \
  --teacher <PRIVATE_OUT>/inkling_teacher_fresh.json \
  --model-dir <SMOLLM2_135M_DIR> \
  --receipt experiments/capspike04/receipts/phase1_teacher_compression.json

# 5. Phase 3: DataGoblin Prelude-Core^L-Coda + SmolLM2 Coda + BPD Selective LoRA (<4 GB VRAM)
python experiments/capspike04/phase3_datagoblin_integration.py \
  --bundle <PRIVATE_OUT>/fresh_bundle.json \
  --datagoblin-weights <DATAGOBLIN_NATIVE_SAFETENSORS> \
  --datagoblin-tok <DATAGOBLIN_TOKENIZER_DIR> \
  --smollm2-dir <SMOLLM2_135M_DIR> \
  --receipt experiments/capspike04/receipts/phase3_datagoblin_integration.json

# 6. Phase 5: BPD mechanistic analysis & verbatim EvalMath preflight (60 independent worlds)
python experiments/capspike04/phase5_bpd_recurrent_coda.py \
  --ckpt <PRIVATE_OUT>/best_recurrent_coda.pt \
  --evalmath-script <EVALMATH_PREFLIGHT_PY> \
  --scratch-dir <PRIVATE_OUT>/evalmath_scratch \
  --receipt experiments/capspike04/receipts/phase5_bpd_recurrent_coda.json \
  --bpd-rank 4 --dose-alpha 1.0

# 7. Phase 6: Fresh-stream PocketGoblin skill reuse (4..512q) & controlled drift
python experiments/capspike04/phase6_fresh_stream_pocketgoblin.py \
  --ckpt <PRIVATE_OUT>/best_recurrent_coda.pt \
  --teacher <PRIVATE_OUT>/inkling_teacher_fresh.json \
  --receipt experiments/capspike04/receipts/phase6_fresh_stream_pocketgoblin.json

# 8. Phase 7: Compactification frontier & full CPU verification
python experiments/capspike04/phase7_frontier.py \
  --receipts-dir experiments/capspike04/receipts \
  --out experiments/capspike04/receipts/phase7_compactification_frontier.json
python -m unittest -v experiments/capspike04/test_coda.py experiments/capspike04/test_capspike04.py
```
