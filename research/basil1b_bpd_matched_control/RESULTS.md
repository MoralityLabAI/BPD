# Basil-1B Baseline Audit & Matched-Control BPD Causal Traction (RTX 3050 4 GB)

**Experiment ID**: `BASIL1B-BPD-MC`  
**Repository / Branch**: `MoralityLabAI/BPD` (`research/basil1b-bpd-matched-control`)  
**Hardware**: NVIDIA GeForce RTX 3050 Laptop GPU (`3,962 MiB` VRAM, Windows 11, PyTorch `2.10.0+cu128`)  
**Scheduler**: Genuine `vramorama` leases (`--vram 3500M --headroom 400 --owner basil1b-bpd --guard-power 30 --settle 4`)  
**Pre-Execution Gate Receipt**: Preserved intact in [`PREFLIGHT.md`](PREFLIGHT.md) (originally blocked on an RTX 5080 host; unblocked and executed cleanly on the target 4 GB RTX 3050 workstation).  
**Confirmation Cohorts**: `BASIL-GAUNTLET-01` `confirmatory_reserved` remained **100% sealed** (`confirmatory_reserved_collisions = 0`, `confirmatory_reserved_touched = false`).

---

## 1. Executive Verdicts

| Core Research Question | Direct Empirical Verdict | Quantitative Basis |
|---|---|---|
| **Part 1 — Does post-training cause retention/corpus harm?** (`Rhine-AI/basil-1b` vs. `MubitLabs/Mubit-Basil-1B-CodaGuard-1400tps`, `N = 256` tasks/model in unquantized BF16) | **No catastrophic retention collapse; slight net gain (`+1.56 pp` macro, `p = 0.644`)** driven by `+7.81 pp` on MATH-500 (`-9.38 pp` unfinished rate, `-1.64 pp` 4-gram rep) and exact `0.00 pp` parity on GSM8K, paired with `-3.12 pp` on HumanEval. | Forensic diff proves CodaGuard leaves Prelude (`P_2`) and Core (`C_5`) **100% bit-identical (`max_abs = 0.0`)** relative to `basil-1b-tsd` and puts `+11.32%` relative Frobenius edits solely into the 7 Coda MLP-2 layers (`layers.7..13.mlp.2.weight`). |
| **Part 2 Test A — Does BPD-selected core-boundary patching beat Frobenius/rank-matched B4 shams & random-source controls?** (`N = 64` strictly independent native Basil-1B roots, `rank k = 16`, visits `[2, 3]`) | **Directionally YES on continuous log-prob margin (`p <= 8e-6`), NO on clearing the strict EvalMath 95/95 worst-sham floor (`TARGET_BELOW_EFFECT_FLOOR` / `PILOT_EFFECT_BELOW_FLOOR`).** | `bpd_selected_patch` achieves `+0.1991` margin gain vs. `b4_sham_1` (`+0.0231`, `52/64` roots win, `p < 1e-6`), `b4_sham_2` (`+0.0078`, `49/64`, `p = 1e-6`), `random_source` (`+0.0887`, `48/64`, `p = 8e-6`), and antisymmetric `b4_sign_reversed` (`-0.2222`, `-15.62 pp` cell acc). Discrete cell recovery is modest (`+3.12 pp`, `3-0` vs B4-1; `0.78 pp` clean corruption), below the calibrated 95/95 worst-sham floor (`0.059` margin-prob / `0.50` discrete cell). |
| **Part 2 Test B — Does BPD-chosen visit protection + matched KL beat Random-all-visit + matched KL?** (`4` arms × `3` paired seeds, unquantized BF16, offline top-64+tail KL cache, `2,288 MiB` peak VRAM) | **NO on task capability / combined Pareto utility (`0/3` seeds, `-0.81 pp` combined tok, `-8.33 pp` combined exact, `5.5×` less adaptation CE reduction); YES only on raw KL drift clamping (`3/3` seeds, `4.0×` lower `ret_KL`).** | At identical L1 (`8.0`) & L2 (`2.4413`) mask norms and identical `kl_weight = 0.45`, clamping BPD-dominant late visits `[2, 3]` lowers held-out `ret_KL` (`0.00136` vs. `0.00547`) primarily by throttling effective output plasticity (`adapt_CE`: `0.8330` vs. `0.7512`). Replicates the `GB-V5-03 / CODA-01` negative control at native 1B scale (`EvalMath: NO_POSITIVE_PILOT_SIGNAL`). |

> **Unified Mechanistic Synthesis**: Across Basil-1B's nested recurrence $D_7(C_5^4(P_2(x)))$, Test A establishes that causal output leverage is heavily visit-concentrated (visit 3 carries `18×` the fit margin leverage of visits 0–1) and directionally structured (`p < 1e-6` over matched orthogonal shams), yet too distributed across steps/layers for a single rank-16 exit slice to clear strict worst-sham floors. Test B then demonstrates that **whole-visit clamping** of those same high-leverage late core visits `[2, 3]` acts mainly as a plasticity brake that underperforms matched random-all-visit + KL on task utility. Conversely, Part 1's forensic custody + retention audit shows that leaving the Prelude/Core completely frozen and localizing large (`+11.3%`) updates strictly inside the Coda MLP-2 layers (`layers.7..13.mlp.2`) preserves base math/code retention while improving MATH-500 completion (`+7.81 pp`).

---

## 2. Hardware Budget, Scheduler Custody & Forensic Checkpoint Diff

### 2.1 Peak VRAM, Telemetry & 4 GB Compliance Ledger

Every GPU phase ran in its own OS process under genuine `vramorama` admission (`--vram 3500M --headroom 400 --owner basil1b-bpd`), `batch_size = 1`, explicit `torch.cuda.empty_cache()` between subphases, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (note: Windows PyTorch `2.10.0+cu128` emits `UserWarning: expandable_segments not supported on this platform`, recorded honestly across all logs). **Zero OOMs and zero quantization fallbacks occurred across all five GPU stages.**

| Phase | VRAMorama Lease | Precision | Peak `max_memory_allocated` (MiB) | Peak `max_memory_reserved` (MiB) | Max GPU Temp (°C) | Wall Time (s) | Receipt |
|---|---|---|---|---|---|---|---|
| Part 1a — `Rhine-AI/basil-1b` (`256` tasks) | `4397a8c1` | BF16 (unquantized) | `2,295.60` | `2,552.00` | `84.0` | `28,580.52`* | [`part1_base_receipt.json`](receipts/part1_base_receipt.json) |
| Part 1b — `CodaGuard-1400tps` (`256` tasks) | `a0f2d353` | BF16 (unquantized) | `2,294.85` | `2,554.00` | `85.0` | `43,649.97` | [`part1_codaguard_receipt.json`](receipts/part1_codaguard_receipt.json) |
| Part 2 Test A — Core Patching (`16` fit + `64` eval) | `1e36ceee` | BF16 (unquantized) | `2,007.95` | `2,038.00` | `85.0` | `3,640.62` | [`part2_testA_core_patching_receipt.json`](receipts/part2_testA_core_patching_receipt.json) |
| Part 2 Test B (Phase B1) — Offline KL Teacher Cache | `7f105763` | BF16 (unquantized) | `2,111.96` | `2,172.00` | `84.0` | `162.95` | [`part2_testB_kl_cache_receipt.json`](receipts/part2_testB_kl_cache_receipt.json) |
| Part 2 Test B (Phase B2) — 4 Arms × 3 Seeds Train+Eval | `cc4f4d6b` | BF16 base + FP32 LoRA + CPU Adam | `2,287.82` | `2,568.00` | `85.0` | `11,395.66`* | [`part2_testB_visit_protection_receipt.json`](receipts/part2_testB_visit_protection_receipt.json) |

*\*Part 1a resumed seamlessly from atomic JSONL after a clean thermal guard stop at task `108/256` (switching to `--pace-s 1.05` P8 thermal pacing held `maxT = 84.0°C` for the remaining 148 tasks); Part 2 Test B Phase B2 resumed cleanly from JSONL after `seed=101` arms 1–2 when a concurrent host job entered the GPU.*

### 2.2 Checkpoint Custody & Exact Forensic Tensor-Region Diff

Because no local or HuggingFace 11B-token continuation checkpoint existed, the user explicitly approved comparing **`Rhine-AI/basil-1b`** (`4a6f256d`) against **`MubitLabs/Mubit-Basil-1B-CodaGuard-1400tps`** (`472133d3`) — with `Rhine-AI/basil-1b-tsd` (`d7b35d41`) audited forensically as intermediate ancestor ([`checkpoint_custody_and_diff.json`](receipts/checkpoint_custody_and_diff.json)):

| Checkpoint | HF Revision | `model.safetensors` SHA-256 (first 16 hex) | `config.json` SHA-256 (first 16 hex) |
|---|---|---|---|
| `Rhine-AI/basil-1b` (Base) | `4a6f256d268118832c62fa6e27aa2df9c3d3bd75` | `6de4d8a5f77c4c9d` (`2,000,519,952 B`) | `5092b9e905c428d4` |
| `Rhine-AI/basil-1b-tsd` (TSD ancestor) | `d7b35d413d3fcb9c174b7e52e7dcd61f161af283` | `5a071aa91ecde420` (`2,000,519,952 B`) | `97bd3543aab3394e` |
| `MubitLabs/Mubit-Basil-1B-CodaGuard-1400tps` | `472133d3e225d803ba20e97de2a4f66c4ce08177` | `77435ab37547f2e8` (`2,000,519,952 B`) | `97bd3543aab3394e` |

| Architecture Region | Tensors | `CodaGuard` vs. `TSD` (`max_abs` / `rel_frob%`) | `CodaGuard` vs. `Base` (`max_abs` / `rel_frob%`) |
|---|---|---|---|
| `prelude_embed` + `prelude_L0_L1` ($P_2$) | `21` | `0.000000` / **`0.0000%`** (bit-exact!) | `0.007812` / `0.1133%` (TSD delta) |
| `core_L2_L6` + `core_loop_infra` ($C_5$) | `53` | `0.000000` / **`0.0000%`** (bit-exact!) | `0.007812` / `0.1132%` (TSD delta) |
| **`coda_L7_L13` ($D_7$)** | `70` | **`0.164062` / `11.3143%`** (`7` MLP-2 tensors: L7 `26.95%` down to L13 `8.78%`) | **`0.164062` / `11.3152%`** |
| `coda_head_norm` | `5` | `0.000000` / `0.0000%` | `0.007812` / `0.1107%` |

*Attribution caveat (per `PREFLIGHT.md`)*: Differences between `CodaGuard` and `Base` combine the tiny `~0.11%` global TSD shift and the massive `+11.31%` Coda-only MLP-2 update; no single-corpus attribution is claimed from checkpoint diff alone.

---

## 3. Part 1 — Frozen Retention & Corpus-Harm Audit (Base vs. CodaGuard)

**Protocol**: Stratified deterministic slice of `64` tasks per benchmark (`256` tasks per model = `512` total, suite SHA-256 `5554c7738e30bdcf`, [`benchmark_manifest_256.json`](receipts/benchmark_manifest_256.json), `0` collisions with `confirmatory_reserved`), evaluated sequentially in two completely separate OS processes in unquantized **BF16**, `batch_size = 1`, `torch.inference_mode()`, with one fixed deterministic block-diffusion decoder (`gated_of`, `buckets=(1, 2, 4)`, `R = 4`, identical per-task seeds/prompts/horizons `384/512/384/384` and isolated exact arithmetic/subprocess `pass@1` verifiers).

![Part 1 Frozen BF16 Retention & Corpus-Harm Audit](plots/fig1_part1_retention_audit.svg)

| Benchmark (`N = 64` each) | Published Base Ref (H200 FP8 / BF16) | Base (`basil-1b`) Exact Acc | **Frozen Post-Trained Ref (`CodaGuard`) Exact Acc** | Paired Δ (pp) `[95% CI]` | Rescued / Regressed (McNemar `p`) | Unfinished Rate (Base → Post) | 4-Gram Rep Rate (Base → Post) |
|---|---|---|---|---|---|---|---|
| **GSM8K** (`max=384`) | `71.6` / `72.7` | `41/64` (`64.06%`) | **`41/64` (`64.06%`)** | `0.00` `[-9.38, +9.38]` | `5 / 5` (`p = 1.000`) | `1.56% → 1.56%` (`0.00`) | `3.46% → 3.44%` (`-0.02`) |
| **MATH-500** (`max=512`) | `47.6` / `44.2` | `18/64` (`28.12%`) | **`23/64` (`35.94%`)** | **`+7.81`** `[-1.56, +17.19]` | `8 / 3` (`p = 0.227`) | `48.44% → 39.06%` (`-9.38`) | `7.35% → 5.71%` (`-1.64`) |
| **HumanEval** (`max=384`) | `42.7` / `46.3` | `27/64` (`42.19%`) | **`25/64` (`39.06%`)** | `-3.12` `[-14.06, +7.81]` | `5 / 7` (`p = 0.774`) | `25.00% → 21.88%` (`-3.12`) | `5.42% → 6.46%` (`+1.04`) |
| **MBPP** (`max=384`) | `37.0` / `36.4` | `19/64` (`29.69%`) | **`20/64` (`31.25%`)** | `+1.56` `[-7.81, +10.94]` | `5 / 4` (`p = 1.000`) | `12.50% → 10.94%` (`-1.56`) | `5.38% → 5.20%` (`-0.18`) |
| **Pooled / Macro (`N = 256`)** | — | `105/256` (`41.02%`) | **`109/256` (`42.58%`)** | **`+1.56`** `[-3.52, +6.64]` | `23 / 19` (`p = 0.644`) | `21.88% → 18.36%` (`-3.52`) | `5.40% → 5.20%` (`-0.20`) |

**Frozen Post-Trained Reference Metrics (`CodaGuard`, locked in [`part1_comparison_summary.json`](receipts/part1_comparison_summary.json))**:
- Macro accuracy: **`42.58%`** (`GSM8K 64.06%`, `MATH-500 35.94%`, `HumanEval 39.06%`, `MBPP 31.25%`).
- Macro unfinished-answer rate: **`18.36%`** (down `-3.52 pp` from Base `21.88%`, led by MATH-500 dropping `-9.38 pp` as CodaGuard reaches `\boxed{}` in fewer forward passes — `45.7` vs `53.2` mean forward passes on GSM8K!).
- Macro 4-gram repetition rate: **`5.20%`** (Base `5.40%`), with **`0.0%`** degenerate loop rate on both models.
- *Horizon calibration note*: Local BF16 `HumanEval` (`42.19%`) closely tracks the published H200 FP8 operating point (`42.7%`); local `MATH-500` (`28.12%` Base / `35.94%` CodaGuard) reflects the `max_new_tokens = 512` ceiling (`48.4%` Base unfinished on Level 4–5 derivations) rather than quantization error, and is strictly matched across both checkpoints.

---

## 4. Part 2 — Nested Recurrence Handling & Pinned EvalMath Preflight

### 4.1 Nested Recurrence $D_7(C_5^4(P_2(x)))$ Parameterization
Basil-1B stacks two distinct recurrences: outer block-diffusion denoising passes ($D_7$ conditioned on noise level $t \in [0, 1]$) and inner latent core iterations ($C_5^r$, $r = 4$ visits $\tau \in \{0, 1, 2, 3\}$ of physical layers `2..6`). Following our protocol:
- **Denoising-pass bucketing/tying**: Test A ties its fit-only BPD SVD basis across 3 denoising noise buckets $t \in \{0.20, 0.50, 0.80\}$; Test B trains and anchors across matched noise-level centers $t \in \{0.25, 0.50, 0.75\}$.
- **Pass-indexed core visit importance $g_{b,p,\tau,c}$**: Preserved strictly per visit $\tau \in \{0, 1, 2, 3\}$ at the core exit boundary (`post-layers.6`) in Test A and via explicit `tau`-indexed `PassIndexedVisitLoRALinear` (`layers.2..6.attn_out`, verified bit-exact across reverse-order gradient checkpointing recomputation) in Test B.

### 4.2 Pinned EvalMath Strict Preflight Declarations & Verdicts
- **Pinned script**: `MoralityLabAI/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py` (Git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`), run with `--strict --report`.
- **Holm multiplicity family**: `planned_comparisons = 2` (Primary Test A: BPD vs. B4 sham; Primary Test B: BPD vs. Random-all-visit + matched KL).
- **Independent root units**:
  - Test A: `N = 64` strictly unique, disjoint native problem roots across 4 reasoning families (`storyworld_binary`, `fsm_parity`, `boolean_gate`, `arithmetic_word`) — exceeding the `N >= 59` threshold required for a calibrated non-parametric 95/95 sham tolerance bound!
  - Test B: `n = 3` independently initialized, paired training seed runs (`101, 202, 303`) evaluated across `12` held-out retention roots and `12` held-out adaptation roots (honestly flagged by EvalMath as `n = 3 < 59` uncalibrated for formal confirmation).

| EvalMath Preflight Receipt | Independent Units (`N`) | Mean Pilot Effect | 95/95 Sham Floor / Worst Sham | Exit Code | Verdict | Confirmation Authorized? |
|---|---|---|---|---|---|---|
| [`evalmath_preflight_testA_cell_recovery.json`](receipts/evalmath_preflight_testA_cell_recovery.json) | `64` (calibrated `>= 59`) | `+0.03125` (`+3.125 pp`) | `0.500` (single 2-cell sham flip) | `2` | **`TARGET_BELOW_EFFECT_FLOOR`** | `false` |
| [`evalmath_preflight_testA_margin_prob.json`](receipts/evalmath_preflight_testA_margin_prob.json) | `64` (calibrated `>= 59`) | `+0.04070` | `0.059` (`approx_worlds_80pct = 6`) | `2` | **`PILOT_EFFECT_BELOW_FLOOR`** | `false` |
| [`evalmath_preflight_testB_combined_tok.json`](receipts/evalmath_preflight_testB_combined_tok.json) | `3` (uncalibrated `< 59`) | `-0.00800` (`-0.80 pp`) | uncalibrated (`n = 3`) | `2` | **`NO_POSITIVE_PILOT_SIGNAL`** | `false` |
| [`evalmath_preflight_testB_kl_drift.json`](receipts/evalmath_preflight_testB_kl_drift.json) | `3` (uncalibrated `< 59`) | `+0.00410` (KL drop) | uncalibrated (`n = 3`) | `2` | **`CALIBRATE_SHAMS`** | `false` |

---

## 5. Part 2 Test A — Core-Boundary Causal Patching (`no_grad`, CPU-Offloaded)

**Protocol**: `batch_size = 1`, unquantized BF16 on `Rhine-AI/basil-1b`, immediate CPU activation offloading (`tensor.detach().cpu()`), streaming only the active visit patch slice onto GPU. Zero-patch parity verified bit-exact: **`zero_patch_parity_max_abs_err = 0.0`**. Peak VRAM: **`2,007.95 MiB` allocated** (`2,038 MiB` reserved).

### 5.1 Fit-Only Pass-Indexed Visit Importance (`N_fit = 16` disjoint roots)
| Core Visit $\tau$ | Fit Mean Margin Gain | Fit Top-16 SVD Energy Fraction | Fit-Locked Rank | Selected? |
|---|---|---|---|---|
| Visit `0` | `+0.0137` | `97.81%` | 3rd | No |
| Visit `1` | `+0.0117` | `98.13%` | 4th | No |
| **Visit `2`** | **`+0.0352`** | `98.16%` | **2nd** | **Yes** |
| **Visit `3`** | **`+0.2461`** (`18×` visits 0–1) | `98.14%` | **1st** | **Yes** |

### 5.2 Fresh 64-Root Matched-Control Patching Evaluation (`rank k = 16`, Visits `[2, 3]`)

![Part 2 Test A Core-Boundary Causal Patching vs. B4 Shams](plots/fig2_part2_testA_patching_vs_b4.svg)

| Patching Arm (`N = 64` native roots) | Target-Cell Exact Acc (%) | Recovery vs. No-Op (pp) | Mean Log-Prob Margin Gain | Clean-Run Preservation (%) | Induced Clean Corruption (pp) | Realized BF16 Rel. Disp. | State-Radius Ratio |
|---|---|---|---|---|---|---|---|
| `corrupted_noop` | `39.84%` | `0.00` | `0.0000` | `63.02%` | `0.00` | `0.00000` | `1.00000` |
| **`bpd_selected_patch`** | **`42.97%`** | **`+3.12`** | **`+0.1991`** | **`63.02%`** | **`0.78`** | `0.10646` | **`1.00039`** |
| `b4_sham_1` (orth. complement) | `39.84%` | `0.00` | `+0.0231` | `63.02%` | `0.00` | `0.10750` | `1.01441` |
| `b4_sham_2` (orth. complement) | `39.06%` | `-0.78` | `+0.0078` | `63.02%` | `0.00` | `0.10773` | `1.01452` |
| `random_source_control` (unrelated donor in $Q_{\text{BPD}}$) | `39.06%` | `-0.78` | `+0.0887` | `62.24%` | `0.78` | `0.10669` | `1.01646` |
| `b4_sign_reversed` ($-\Delta_{\text{BPD}}$) | `24.22%` | `-15.62` | `-0.2222` | `59.11%` | `3.91` | `0.10717` | `1.02898` |

**Paired 64-Root Contrasts** ([`part2_testA_core_patching_receipt.json`](receipts/part2_testA_core_patching_receipt.json)):
- **`bpd_selected_patch` vs. `b4_sham_1`**: Margin `Δ = +0.1760` (`52` wins / `10` losses / `2` ties, exact two-sided sign test **`p < 1e-6`**); Exact cell `Δ = +3.12 pp` (`3 / 0 / 61`, `p = 0.250`).
- **`bpd_selected_patch` vs. `b4_sham_2`**: Margin `Δ = +0.1912` (`49 / 11 / 4`, **`p = 1e-6`**); Exact cell `Δ = +3.91 pp` (`4 / 0 / 60`, `p = 0.125`).
- **`bpd_selected_patch` vs. `random_source_control`**: Margin `Δ = +0.1104` (`48 / 13 / 3`, **`p = 8e-6`**); Exact cell `Δ = +3.91 pp` (`4 / 0 / 60`, `p = 0.125`).
- **`bpd_selected_patch` vs. `b4_sign_reversed`**: Margin `Δ = +0.4212` (`53 / 9 / 2`, **`p < 1e-6`**); Exact cell `Δ = +18.75 pp` (`19 / 0 / 45`, **`p = 4e-6`**).
- **Null calibration sanity check (`b4_sham_1` vs. `b4_sham_2`)**: Margin `Δ = +0.0153` (`23 / 18 / 23`, `p = 0.533`), exact cell `Δ = +0.78 pp` (`1 / 0 / 63`, `p = 1.000`).

**Test A Verdict**: BPD-selected core-boundary patching clearly beats every Frobenius/rank-matched B4 sham and random-source control on directional log-prob margin (`p <= 8e-6`) with tighter state-radius preservation (`1.00039` vs. `1.014–1.029`) and low clean-run corruption (`0.78 pp << 5 pp`), while exact discrete recovery (`+3.12 pp`) and continuous margin-prob (`+0.0407`) stay below the strict calibrated 95/95 worst-sham EvalMath floor (`0.50` / `0.059`).

---

## 6. Part 2 Test B — Matched-Control Visit Protection (4 GB-Safe, Zero Dual-Model VRAM)

**Protocol**:
1. **Phase B1 (Offline Teacher KL Cache)**: Frozen `Rhine-AI/basil-1b` ran alone (`2,111.96 MiB` peak allocated VRAM, `162.95s`) to cache top-`K = 64` log-probabilities **plus exact residual tail log-mass** $\log(1 - \sum_{j \le 64} p_j)$ across all `16` retention-train and `12` retention-eval batches (`1.367 MiB` cache on disk, `mean_topk_probability_mass = 0.91437`, SHA-256 `a5a623bf385aee8a`, [`part2_testB_kl_cache_receipt.json`](receipts/part2_testB_kl_cache_receipt.json)), then exited cleanly.
2. **Phase B2 (4 Matched Arms × 3 Independent Paired Seeds)**: Single unquantized BF16 `Rhine-AI/basil-1b` loaded with rank-`4` `PassIndexedVisitLoRALinear` on core blocks `layers.2..6.attn_out` (`81,920` FP32 trainable params), gradient checkpointing with explicit core-visit index propagation (`_explicit_tau`), CPU-offloaded FP32 Adam (`0 MiB` GPU optimizer state), `batch_size = 1`, `seq_len <= 256`, `steps = 12`, `lr = 4.5e-4`, `kl_weight = 0.45` (anchored arms). Peak training VRAM: **`2,287.82 MiB` allocated** (`2,568 MiB` reserved) — **no 4-bit quantization fallback required!** Zero-anchor parity verified exact (`ret_kl_drift = 0.00000` on all `12/12` held-out retention roots).

![Part 2 Test B Matched-Control Visit Protection](plots/fig3_part2_testB_visit_protection.svg)

| Arm (`3` Paired Seeds: `101, 202, 303`) | Mask L1 / L2 Dose | KL Weight | Held-Out `ret_KL` (↓) | `ret_tok` (%) | `ret_exact` (`6` tasks) | `adapt_CE` (↓) | `adapt_tok` (%) | `combined_tok` (%) | `combined_exact` (%) | Peak Train VRAM (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| Frozen Base (0-anchor) | — | — | `0.00000` | `74.31%` | `50.00%` (`3/6`) | `0.8513` | `85.39%` | `79.85%` | `25.00%` | — |
| **`bpd_visit_kl`** (visits `[2, 3]` clamped `0.15`, `[0, 1]` `0.85`) | `8.0 / 2.4413` | `0.45` | **`0.00136 ± 0.00074`** | `74.61%` | `27.78%` | `0.8330` | `85.38%` | `80.00%` | `13.89%` | `2,287.82` |
| **`random_all_visit_kl`** (exact multiset permutation) | `8.0 / 2.4413` | `0.45` | `0.00547 ± 0.00240` | **`75.77%`** | **`44.44%`** | **`0.7512`** | **`85.84%`** | **`80.81%`** | **`22.22%`** | `2,287.82` |
| `uniform_all_visit_kl` (uniform `0.50`) | `8.0 / 2.0000` | `0.45` | `0.00560 ± 0.00055` | `75.69%` | `38.89%` | `0.7582` | `85.82%` | `80.75%` | `19.45%` | `2,287.82` |
| `unprotected_baseline` (all `1.00`, no KL) | `16.0 / 4.0000` | `0.00` | `0.05881 ± 0.00971` | `76.98%` | `72.22%` | `0.6346` | `87.60%` | `82.29%` | `36.11%` | `2,287.82` |

**Primary Paired Seed-Matched Contrast (`bpd_visit_kl` vs. `random_all_visit_kl`, [`part2_testB_visit_protection_receipt.json`](receipts/part2_testB_visit_protection_receipt.json))**:
- Held-out retention KL drift: **`Δ = -0.00411`** (`3/3` seeds lower drift; `4.0×` smaller KL drift than random-all-visit).
- Held-out retention token accuracy: **`Δ = -1.15 pp`** (`74.61%` vs. `75.77%`).
- Held-out adaptation token accuracy: **`Δ = -0.46 pp`** (`85.38%` vs. `85.84%`), with `5.5×` less held-out CE reduction (`-0.0183` vs. `-0.1001`).
- Combined token accuracy: **`Δ = -0.81 pp` (`0/3` seeds better)**.
- Combined exact-verifier accuracy: **`Δ = -8.33 pp` (`0/3` seeds better)**.

**Test B Verdict**: **BPD-chosen whole-visit protection does NOT beat Random-all-visit + matched KL on task capability or combined retention-plasticity trade-off** (`0/3` seeds on combined token and exact accuracy; EvalMath `NO_POSITIVE_PILOT_SIGNAL`). It reduces raw KL drift by `4.0×` (`3/3` seeds) specifically because visits `[2, 3]` dominate output logits (Test A), so clamping them to `0.15` acts mainly as an effective step-size brake while pushing updates into early core visits `[0, 1]`. Because FSM-NoThink and Storyworld share constructive state-tracking circuitry, unrestricted or random-visit plasticity + KL dominates whole-visit BPD clamping — cleanly replicating the `GB-V5-03 / CODA-01` matched-control finding on native Basil-1B.

---

## 7. Exact Commands & Reproducibility Bundle

All GPU commands were executed via `vramorama` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`:

```powershell
# Part 2 Test A (16 fit + 64 independent eval roots + pinned EvalMath preflight)
vramorama run --vram 3500M --headroom 400 --owner basil1b-bpd --guard-power 30 --settle 4 -- python -m research.basil1b_bpd_matched_control.part2_testA_core_patching --n-fit 16 --n-eval 64 --rank-k 16

# Part 2 Test B Phase B1 (offline top-64 + residual tail KL teacher cache, exits before training)
vramorama run --vram 3500M --headroom 400 --owner basil1b-bpd --guard-power 30 --settle 4 -- python -m research.basil1b_bpd_matched_control.part2_testB_visit_protection --phase cache_kl

# Part 2 Test B Phase B2 (4 strictly dose-matched arms x 3 paired seeds, BF16 + CPU Adam)
vramorama run --vram 3500M --headroom 400 --owner basil1b-bpd --guard-power 30 --settle 4 -- python -m research.basil1b_bpd_matched_control.part2_testB_visit_protection --phase train_arms --steps 12 --eval-gen-n 6

# Part 1a Base & Part 1b CodaGuard (sequential separate OS processes, 256 tasks each, BF16)
vramorama run --vram 3500M --headroom 400 --owner basil1b-bpd --guard-power 30 --settle 4 -- python -m research.basil1b_bpd_matched_control.part1_retention_audit --model-key base --limit 64 --pace-s 1.05
vramorama run --vram 3500M --headroom 400 --owner basil1b-bpd --guard-power 30 --settle 4 -- python -m research.basil1b_bpd_matched_control.part1_retention_audit --model-key codaguard --limit 64 --pace-s 1.05
python -m research.basil1b_bpd_matched_control.part1_retention_audit --model-key compare

# Plots & CPU-only unit/scrubbing test suite
python research/basil1b_bpd_matched_control/make_plots.py
python -m unittest discover -s research/basil1b_bpd_matched_control -p "test_*.py" -v
```

Full SHA-256 inventory of every tracked source file, receipt, and figure is recorded in [`BUNDLE_MANIFEST.json`](BUNDLE_MANIFEST.json). Model weights, raw task rows, teacher KL `.pt` caches, and local path maps remain strictly outside Git.
