# CAPSPIKE-02B: Verified Arithmetic & Search Certificates, Controlled Distillation, Dimensions 48–128 Solvers, and BPD-Guided Selective LoRA

Date: 2026-12-10 / 2026-12-11
Branch: `research/capspike-02-20261210` (Draft PR #346)
Base CAPSPIKE-02A commit: `f22dd407eeea3d6dd36b05f51523da595451234b`
Manifest preservation: `capspike02-v1` manifest SHA-256 unchanged (`30028aa1b49eec20b443fbfa0969e5abdd740cf78309170ec2df0a158010b592`); `witness.py`, `test_witness.py`, and `timings.csv` unmodified.
Paid API spend: **`$0.000000`** (strictly enforced preflight + postflight on `thinkingmachines/Inkling-2-Mini:peft:65536:free`; `0` permanent Tinker checkpoints added).
Protected BPD cohorts: none accessed, read, or evaluated.

---

## Executive Summary of Positive and Negative Findings

1. **Free Tinker Explicit Certificate Harvest (`$0.00`, `0` new checkpoints):** Loading the existing rank-32 specialized Inkling adapter (`capspike01-phase5-research-final`) via `create_training_client_from_state` + ephemeral `save_weights_and_get_sampling_client()` yielded **`182/384` (`47.40%`)** strictly verified train arithmetic certificates (`n=4`: `96/96 = 100.0%`, `n=8`: `84/96 = 87.5%`, `n=12`: `2/96 = 2.1%`, `n=16`: `0/96 = 0.0%`). Completed-response certificate precision was **`182/184` (`98.91%`)**; **`200/202` (`99.0%`)** of rejections were 2048-token thinking-budget truncations, confirmed by a follow-up probe where raising `max_tokens` from `2048` to `4096` lifted `n=12` acceptance **10.5×** (`2.1% -> 21.9%`, `7/32`). On paired `dev`, specialized Inkling gained **`+18.75 pp`** over base free Inkling on `n=8` (`87.5%` vs `68.75%`), while both truncated on `n=12, 16`.
2. **Extended Search-Decision Certificate Verifier (`capspike02-search-cert/v1`):** Implemented a zero-solver independent proof checker (`search_cert.py`) verifying `branch`, `propagate_row`, `eliminate_linear` (Gaussian row combinations over $\mathbb{Z}_p$), `eliminate_budget`, `eliminate_rem1`, `conflict_row`, `conflict_linear`, `conflict_weight_zero`, `backtrack`, `sat` branch-residue agreement, and `unsat` root refutation (all 7 adversarial forged-proof classes rejected in unit tests). On live free Tinker Inkling (`$0.00`), implicit schema instructions yielded `0/16` valid search traces despite `12/16` valid masks, whereas explicit per-op schema specification jumped acceptance to **`11/16` (`68.75%`; `n=4`: `87.5%`, `n=8`: `50.0%`)**, with all 5 rejections isolated to `step_0:branch_residue_mismatch`.
3. **Controlled Root-Matched & Token-Matched `SmolLM2-135M-Instruct` Distillation — Key Negative & Confound-Isolation Findings:**
   - **Canonical Collapse (`D - C = 0.00 pp`, negative result vs `+10 pp` target):** `181/182` (`99.45%`) admitted teacher arithmetic certificates collapsed to canonical ascending column order and `182/182` (`100.0%`) matched `witness.mitm`'s witness. Across 3 independent paired fit seeds (`101, 202, 303`), `D - C` was **`+0.00 pp`** (`95% CI [0.00, 0.00]`, `p_holm=1.0000`) on both `dev` and `transfer_mod` strict certificate accuracy (`-0.69 pp` dev mask / `+0.69 pp` transfer_mod mask).
   - **Root-Selection / Survivorship Confound (`C - B`, positive confound isolation):** Even with identical `(n, p, k, r, solver_difficulty_tercile)` counts, teacher-selected roots (`Arm C`) significantly outperformed a random solver-stratified train population (`Arm B`) on `dev` strict certificate accuracy by **`+3.47 pp`** (`95% CI [+0.69, +6.94]`, `p_holm=0.0400`), demonstrating why un-isolated teacher-selected SFT confounds survivorship bias with trace quality.
   - **Token-Matching Shrinks `D - A`:** Matching actual supervised completion tokens (`A_tok`: `6,186` tokens vs `D`: `6,152` tokens) narrowed the `dev` mask advantage of certificate SFT over mask SFT from `+2.08 pp` down to `+0.69 pp`, while `D` retained `+2.08 pp` on `transfer_mod` (`6.94%` vs `4.86%`) plus machine-verifiable certificate output.
   - **Arm F Failure Dilution (negative result):** Appending 41 hard on-policy failures (`85.4%` failure rate on disjoint train pool, dominated by `n=12, 16`) degraded 1-epoch 135M performance (`F - F_oracle_comp = -2.08 pp` dev mask, `0.00%` vs `2.08%` vs `8.33%` for Arm D).
   - **Zero-Shot Size Transfer Failure:** All 135M distillation arms scored **`0.00%`** on `transfer_dim (n=24)` and `transfer_joint (n=24)`.
4. **Dimensions `48–128` Under Bounded Classical Budgets vs Neural Proposal-Assisted Search:**
   - **Unstructured Uniform Regime (`capspike02-large-v1`, negative result for neural proposals):** On uniform i.i.d. $C \in \mathbb{Z}_p^{r \times n}$, a GPU-trained permutation-equivariant `NeuralColumnProposer` (`67,841` params) remained at chance (**`AUROC 0.459–0.514`**) across `n=48..128`, `p in {5, 7}`. Under a `100 ms` total wall-clock budget (charging neural inference latency), neural-guided Lee-Brickell ISD solved **`0%`**, losing to unguided classical ISD (`8%` at `n=48`). Direct optimized Lee-Brickell ISD (`1000 ms` cap) solved `92%` (`n=48, p=5`), `58%` (`n=48, p=7`), `17%` (`n=64, p=5`), `8%` (`n=64, p=7`), and `0%` (`n=96, 128`).
   - **Structured Fault-Signature Regime (`capspike02-large-structured-v1`, positive regime + zero-shot `p=5->7` transfer):** On identical hard modular constraints $Cm = b \pmod p, \operatorname{wt}(m) \le k$ where active fault columns carry a noisy statistical signature, the exact same 67.8K-param proposer achieved **`AUROC 0.980–1.000`** on `p=5` and transferred zero-shot to `p=7` at **`AUROC 0.993–1.000`**, enabling neural-guided ISD to solve **`100%` (12/12)** across **all `n=48, 64, 96, 128` (`p=5` and `p=7`) within `100 ms`** (`37.8 ms` median total at `n=128` vs `0%` for `1000 ms` direct classical dispatch).
   - **Quantitative AUROC Crossover (`100 ms` budget):** Crossover from classical dominance to neural-assisted speedup occurs at **`AUROC ~0.72`** (`n=48`: `83%` in `12.9 ms`), **`~0.86`** (`n=64`: `92%` in `5.4 ms`), **`~0.89`** (`n=96`: `83%` in `16.1 ms`), and **`~0.87–0.96`** (`n=128`: `58% -> 100%` in `46.5 -> 16.7 ms`).
5. **BPD-Guided Selective LoRA Across Ranks `4, 8, 16, 32` (`SmolLM2-135M-Instruct`, exact `0`-parameter discrepancy):**
   - *Claim scope:* Functional efficiency result only — NOT a native mechanistic causal claim (per `AGENTS.md` and `README.md`).
   - Respecting tied embeddings (`embed_tokens`/`lm_head` excluded and deduplicated via `data_ptr`), every strategy matched exact trainable parameters (`R=4`: `1,221,120`; `R=8`: `2,442,240`; `R=16`: `4,884,480`; `R=32`: `9,768,960`).
   - **Genuine Resident Training VRAM & Speed Savings (positive result):** Selective 50%-module allocation saved **`~975 MiB` (`-27%`)** peak CUDA training VRAM for `bpd_guided` (`2,635.8` vs `3,612.4 MiB` at `R=16`) and **`~1,511 MiB` (`-42%`)** for upper-depth `analytical` (`2,101.6 MiB`) by eliminating stored autograd activations in skipped early layers (`0–4` for BPD; `0–14` for analytical), while training `22–44%` faster.
   - **Accuracy Comparison (mixed/negative vs uniform):** At `R=16`, `bpd_guided` (`dev cert=6.2%`, `t_mod cert=4.2%`) strongly beat equal-budget `random` (`0.0% / 0.0%`) and beat `grad_mag` on `transfer_mod` (`4.2%` vs `2.1%`), and at `R=32` achieved the highest `transfer_mod` mask accuracy (`8.3%`). However, full-layer **`r16_uniform`** achieved the highest overall score (`dev mask=10.4%/cert=6.2%`, `t_mod mask=6.2%/cert=6.2%`), and `bpd_guided` did not outperform `uniform` or `analytical` overall.
6. **Complete PocketGoblin End-to-End Execution Latency & Actual Resident Memory:**
   - **Resident Memory (`SmolLM2-135M-Instruct` BF16 + `r16_uniform` on RTX 5080):** Base load `256.59 MiB` CUDA alloc (`840.18 MiB` RSS) -> Adapter attach `275.22 MiB` CUDA alloc (`872.95 MiB` RSS) -> Peak inference **`422.66 MiB` CUDA alloc (`486.0 MiB` reserved), `1,678.86 MiB` Process RSS** (leaving `>15.4 GiB` of 16 GiB VRAM free).
   - **End-to-End Latency (decisive negative result for small-`n` LLM routing):** Across `n=4..32`, `direct_solver_dispatch` (`mitm` + independent certificate check + SQLite FTS5 ledger write) completed in **`0.28–1.34 ms`** (`n=4..16`), **`13.83–23.01 ms`** (`n=24`), and **`413.66–580.38 ms`** (`n=32`) at **`100%` verified accuracy**, beating `student_then_fallback` (`1,511–17,920 ms`, `0–50%` student cert hit rate) by **`24×–8,000×`**. Neural inference dominated `>96%` of `student_then_fallback` wall time (`pack`: `1.2–6.8 ms`, `verify`: `0.05–0.16 ms`, SQLite FTS5 `ledger`: `0.23–0.59 ms`).

---

## 1. Free Tinker Arithmetic & Search Certificate Harvest

Receipts: [teacher_certificate_harvest.json](receipts/teacher_certificate_harvest.json), [teacher_certificate_followup.json](receipts/teacher_certificate_followup.json).
Model: `thinkingmachines/Inkling-2-Mini:peft:65536:free`. Specialized adapter: `capspike01-phase5-research-final` (rank-32 LoRA, loaded from `external_weights` into an ephemeral sampling snapshot; `checkpoint_count_delta = 0`, `billing_delta_usd = 0.0`). Private raw ledger (valid + invalid submissions retained without oracle repair) kept outside Git.

### 1.1 Arithmetic Certificate Acceptance & Attrition (`effort=0.25, max_tokens=2048, temp=0.2`)

| Stage | Split / Dim | Roots | Completed | Valid Mask | Strict Cert Valid | Truncated | Valid Mask / Bad Arith | Invalid Mask | Mean Out Toks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Specialized Inkling | `train / n=4` | 96 | 96 (100.0%) | 96 (100.0%) | **96 (100.0%)** | 0 | 0 | 0 | 443.9 |
| Specialized Inkling | `train / n=8` | 96 | 86 (89.6%) | 85 (88.5%) | **84 (87.5%)** | 10 | 1 | 1 | 1520.6 |
| Specialized Inkling | `train / n=12` | 96 | 2 (2.1%) | 2 (2.1%) | **2 (2.1%)** | 94 | 0 | 0 | 2039.6 |
| Specialized Inkling | `train / n=16` | 96 | 0 (0.0%) | 0 (0.0%) | **0 (0.0%)** | 96 | 0 | 0 | 2048.0 |
| **Specialized Inkling** | **`train` Total** | **384** | **184 (47.9%)** | **183 (47.7%)** | **182 (47.4%)** | **200** | **1** | **1** | **1513.0** |
| Specialized Inkling | `dev / n=4,8,12,16` | 64 | 30 (46.9%) | 30 (46.9%) | **30 (46.9%)** | 34 | 0 | 0 | 1542.6 |
| Base Free Inkling | `dev / n=4,8,12,16` | 64 | 29 (45.3%) | 29 (45.3%) | **29 (45.3%)** | 35 | 0 | 0 | 1570.8 |
| Specialized (`max_tokens=4096`) | `train / n=12` probe | 32 | 8 (25.0%) | 7 (21.9%) | **7 (21.9%)** | 24 | 0 | 1 | 3803.3 |

On paired `dev`, specialized vs base breakdown was: `n=4` (`16/16` vs `16/16`), `n=8` (**`14/16 = 87.5%`** vs `11/16 = 68.75%`, `+18.75 pp`), `n=12` (`0/16` vs `2/16`), `n=16` (`0/16` vs `0/16`).

### 1.2 Extended Search-Decision Certificate Language (`capspike02-search-cert/v1`)

`search_cert.py` defines an independently verifiable proof system checking every step without invoking a solver:
- Decisions & updates: `branch`, `backtrack` (strictly requires verified prior conflict on popped frame, flipping assignment or propagating conflict to parent).
- Partial constraint propagation: `propagate_row` (unique remaining nonzero undecided variable in row $i$ inverted mod $p$), `eliminate_linear` (validated linear row combination $\sum \alpha_i R_i \pmod p$ yielding a unit constraint).
- Candidate elimination: `eliminate_budget` (remaining Hamming weight $=0 \implies x_j=0$), `eliminate_rem1` (remaining weight $=1$ and $(cur_i + C_{i,j}) \bmod p \ne b_i \implies x_j=0$).
- Sound refutations: `conflict_row`, `conflict_linear`, `conflict_weight_zero`, plus exact `sat` active-branch residue agreement and `unsat` root refutation.

Live free Tinker pilot on `specialized` Inkling (`$0.00`, `n=4, 8`):
- Implicit op-names prompt (`n=4, 8`, 16 roots): `12/16` valid masks, **`0/16` (`0.0%`)** valid search traces (schema/key mismatch).
- Explicit per-op JSON schema prompt (`n=4, 8`, 16 disjoint roots): `16/16` (`100%`) completed & valid masks, **`11/16` (`68.75%`)** independently verified `capspike02-search-cert/v1` certificates (`n=4`: **`7/8 = 87.5%`**, `n=8`: **`4/8 = 50.0%`**); all `5/5` rejected traces failed specifically at `step_0:branch_residue_mismatch`.

---

## 2. Controlled Root-Matched & Token-Matched Distillation (`SmolLM2-135M-Instruct`)

Receipt: [controlled_distillation_smollm2_135m.json](receipts/controlled_distillation_smollm2_135m.json).
Pinned student: `HuggingFaceTB/SmolLM2-135M-Instruct`, rank-16 uniform LoRA (`4,884,480` trainable params), AdamW (`lr=1.4e-3`, `batch_size=8`, `1` epoch on `182` roots, `3` independent paired fit seeds `{101, 202, 303}`), evaluated on `120` fresh public-dev/transfer roots per checkpoint (`dev=48`, `transfer_mod=48`, `transfer_dim n=24=12`, `transfer_joint n=24=12`).

Admitted corpus canonical-collapse audit (`n=182`: `n=4: 96`, `n=8: 84`, `n=12: 2`, `n=16: 0`):
- Teacher column order differs from ascending canonical order: **`1/182` (`0.55%`)**
- Teacher witness differs from `witness.mitm`: **`0/182` (`0.00%`)**
- Byte-identical Arm C vs Arm D completions: **`181/182` (`99.45%`)**

### 2.1 Mean Accuracy Across 3 Paired Fit Seeds (`Mean ± Seed Std`)

| Arm / Schedule | Completion Toks | `dev` Mask | `dev` Cert | `transfer_mod` Mask | `transfer_mod` Cert | `transfer_dim` (n=24) | `transfer_joint` (n=24) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `SmolLM2-135M` (zero-shot) | 0 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Arm A (oracle mask, root-matched) | 1,990 | 6.25% ± 0.00% | 0.00% | 4.17% ± 0.00% | 0.00% | 0.00% | 0.00% |
| Arm `A_tok` (oracle mask, token-matched) | 6,186 | 7.64% ± 1.20% | 0.00% | 4.86% ± 3.18% | 0.00% | 0.00% | 0.00% |
| Arm B (stratified solver-matched oracle cert) | 6,152 | 6.94% ± 1.20% | 0.00% ± 0.00% | 5.56% ± 2.41% | 0.00% ± 0.00% | 0.00% | 0.00% |
| Arm C (oracle cert on teacher roots/witness) | 6,152 | 9.03% ± 1.21% | 3.47% ± 6.02% | 6.25% ± 2.08% | 1.39% ± 2.41% | 0.00% | 0.00% |
| Arm D (teacher cert on identical roots as C) | 6,152 | 8.33% ± 2.09% | 3.47% ± 6.02% | 6.94% ± 2.41% | 1.39% ± 2.41% | 0.00% | 0.00% |
| Arm F (student on-policy failures, +41 roots) | 8,885 | 0.00% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% | 0.00% | 0.00% |
| Arm `F_oracle_comp` (matched stratum +41 roots) | 8,885 | 2.08% ± 3.61% | 0.00% ± 0.00% | 0.69% ± 1.20% | 0.00% ± 0.00% | 0.00% | 0.00% |

### 2.2 Paired Contrasts (Root-Clustered 95% Bootstrap CI, Fit-Seed Std, Holm-Bonferroni)

| Contrast | Split | Metric | Mean Delta (pp) | Root-Clustered 95% CI (pp) | Fit-Seed Std (pp) | $p_{\text{Holm}}$ |
| --- | --- | --- | ---: | --- | ---: | ---: |
| `D - C` (teacher vs oracle cert, identical roots) | `dev` | `cert` | **+0.00** | `[0.00, 0.00]` | 0.00 | 1.0000 |
| `D - C` (teacher vs oracle cert, identical roots) | `transfer_mod` | `cert` | **+0.00** | `[0.00, 0.00]` | 0.00 | 1.0000 |
| `D - C` (teacher vs oracle cert, identical roots) | `dev` | `mask` | **-0.69** | `[-2.08, 0.00]` | 1.20 | 1.0000 |
| `D - C` (teacher vs oracle cert, identical roots) | `transfer_mod` | `mask` | **+0.69** | `[0.00, 2.08]` | 1.20 | 1.0000 |
| `C - B` (root selection / survivorship confound) | `dev` | `cert` | **+3.47** | `[+0.69, +6.94]` | 6.01 | **0.0400** |
| `C - B` (root selection / survivorship confound) | `transfer_mod` | `cert` | **+1.39** | `[0.00, +3.47]` | 2.41 | 0.7410 |
| `D - A` (cert vs mask, root-matched) | `dev` | `mask` | +2.08 | `[-4.86, +8.33]` | 2.08 | 1.0000 |
| `D - A_tok` (cert vs mask, actual-token-matched) | `dev` | `mask` | +0.69 | `[-2.08, +4.17]` | 1.20 | 1.0000 |
| `D - A_tok` (cert vs mask, actual-token-matched) | `transfer_mod` | `mask` | +2.08 | `[-1.39, +5.56]` | 5.51 | 1.0000 |
| `F - F_oracle_comp` (on-policy failure vs oracle) | `dev` | `mask` | **-2.08** | `[-4.86, 0.00]` | 3.61 | 0.3720 |

On-policy rollout cost for Arm F: `49.04 s` across `48` disjoint train roots (`41/48 = 85.4%` student failures).

---

## 3. Dimensions `48–128` Under Bounded Classical Budgets vs Neural-Assisted Search

Receipt: [large_dim_48_128_benchmark.json](receipts/large_dim_48_128_benchmark.json).
`capspike02-large-v1` manifest SHA-256: `497f301606074de78deb3a699a86e8317907c454c63a4d041b1abb27bc042051`.
Evaluated `12` roots per `(split, n)` across `n in {48, 64, 96, 128}` and `p in {5, 7}` (`192` total eval instances across Regimes U and S), charging full GPU forward-pass wall time against the exact same `25 / 100 / 500 ms` wall budgets.

### 3.1 Regime U (`capspike02-large-v1`, Unstructured Uniform $C$) vs Regime S (`capspike02-large-structured-v1`, Fault-Signature $C$)

| Regime | Split / $n$ / $p$ | Proposer AUROC | Top-$r$ Recall | Neural Infer (ms) | 100 ms Unguided ISD | 100 ms Neural+ISD | 100 ms DPLL Cert | Direct ISD (1000 ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform (U) | `dev / 48 / 5` | 0.494 | 0.486 | 47.8 | 8.3% | **0.0%** | 0.0% | **91.7%** |
| Uniform (U) | `dev / 64 / 5` | 0.459 | 0.474 | 52.4 | 0.0% | 0.0% | 0.0% | **16.7%** |
| Uniform (U) | `dev / 96 / 5` | 0.471 | 0.483 | 97.3 | 0.0% | 0.0% | 0.0% | 0.0% |
| Uniform (U) | `dev / 128 / 5` | 0.483 | 0.469 | 48.4 | 0.0% | 0.0% | 0.0% | 0.0% |
| Uniform (U) | `t_mod / 48 / 7` | 0.476 | 0.458 | 79.0 | 8.3% | **0.0%** | 0.0% | **58.3%** |
| Uniform (U) | `t_mod / 64 / 7` | 0.504 | 0.531 | 49.5 | 0.0% | 0.0% | 0.0% | **8.3%** |
| Uniform (U) | `t_mod / 96..128 / 7` | 0.481–0.514 | 0.469–0.535 | 80–81 | 0.0% | 0.0% | 0.0% | 0.0% |
| Structured (S) | `dev / 48 / 5` | 0.980 | 0.993 | 50.3 | 0.0% | **100.0%** (54.9 ms) | 0.0% | 75.0% |
| Structured (S) | `dev / 64 / 5` | 0.994 | 1.000 | 46.8 | 0.0% | **100.0%** (49.1 ms) | 0.0% | 25.0% |
| Structured (S) | `dev / 96 / 5` | 1.000 | 1.000 | 7.3 | 0.0% | **100.0%** | 0.0% | 0.0% |
| Structured (S) | `dev / 128 / 5` | 1.000 | 1.000 | 32.0 | 0.0% | **100.0%** (37.8 ms) | 0.0% | 0.0% |
| Structured (S) | `t_mod / 48 / 7` | 0.993 | 1.000 | 6.4 | 33.3% | **100.0%** | 0.0% | 100.0% |
| Structured (S) | `t_mod / 64 / 7` | 0.998 | 1.000 | 7.0 | 0.0% | **100.0%** | 0.0% | 33.3% |
| Structured (S) | `t_mod / 96 / 7` | 0.999 | 1.000 | 14.7 | 0.0% | **100.0%** | 0.0% | 0.0% |
| Structured (S) | `t_mod / 128 / 7` | 1.000 | 1.000 | 28.7 | 0.0% | **100.0%** | 0.0% | 0.0% |

### 3.2 Controlled Proposal-AUROC Crossover (`100 ms` Budget Including `2.0 ms` Neural Overhead)

| $n$ | Chance (`~0.51`) | Weak (`~0.72`) | Medium (`~0.87`) | Strong (`~0.96`) | Very Strong (`~0.99`) |
| ---: | --- | --- | --- | --- | --- |
| 48 | 8.3% (101.7 ms) | **83.3% (12.9 ms)** | **100.0% (4.2 ms)** | 100.0% (3.9 ms) | 100.0% (3.8 ms) |
| 64 | 0.0% (103.5 ms) | 41.7% (101.4 ms) | **91.7% (5.4 ms)** | **100.0% (4.2 ms)** | 100.0% (3.7 ms) |
| 96 | 0.0% (103.8 ms) | 8.3% (105.2 ms) | **83.3% (16.1 ms)** | **100.0% (16.4 ms)** | 100.0% (5.6 ms) |
| 128 | 0.0% (114.1 ms) | 0.0% (106.0 ms) | **58.3% (46.5 ms)** | **100.0% (16.7 ms)** | 100.0% (16.4 ms) |

---

## 4. BPD-Guided Selective LoRA Placement (`SmolLM2-135M-Instruct`, Ranks 4, 8, 16, 32)

Receipt: [bpd_selective_lora_smollm2_135m.json](receipts/bpd_selective_lora_smollm2_135m.json).
Train-only BPD counterfactual displacement sensitivity (`24` train pairs, zero transfer-split access) selected `105/210` matrices (`53/105` overlap with `grad_mag`, `88/105` with upper-depth `analytical`, `51/105` with `random`), skipping layers `0–4` completely and concentrating on layers `14–29` plus routing projections in layers `5, 6, 8, 10–12`. All 5 placements per rank share **bit-for-bit identical trainable parameters** (`0`-parameter discrepancy verified). All runs trained 3 epochs (`batch_size=8, lr=8e-4, seed=101`) on RTX 5080.

| Rank | Strategy | Trainable Params | BF16 Adapter / AdamW FP32 / Ternary (Separate) | Peak Train VRAM | Eval VRAM | Train Time | `dev` Mask / Cert | `t_mod` Mask / Cert | `t_dim24` |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | `uniform` | 1,221,120 | 2.44 / 9.77 / 0.24 MB | 3,548.9 MiB | 316.5 MiB | 365.3 s* | 6.2% / 0.0% | 6.2% / 0.0% | 0.0% |
| 4 | `bpd_guided` | 1,221,120 | 2.44 / 9.77 / 0.24 MB | **2,575.7 MiB** | 317.6 MiB | 484.1 s* | 6.2% / 0.0% | 4.2% / 0.0% | 0.0% |
| 4 | `grad_mag` | 1,221,120 | 2.44 / 9.77 / 0.24 MB | 2,835.8 MiB | 317.9 MiB | 527.8 s* | 6.2% / **2.1%** | 6.2% / 0.0% | 0.0% |
| 4 | `analytical` | 1,221,120 | 2.44 / 9.77 / 0.24 MB | **2,037.1 MiB** | 317.7 MiB | 419.2 s* | 6.2% / 0.0% | 6.2% / 0.0% | 0.0% |
| 4 | `random` | 1,221,120 | 2.44 / 9.77 / 0.24 MB | 2,819.6 MiB | 316.5 MiB | 19.0 s | 6.2% / 0.0% | 4.2% / 0.0% | 0.0% |
| 8 | `uniform` | 2,442,240 | 4.88 / 19.54 / 0.48 MB | 3,572.3 MiB | 327.0 MiB | 28.0 s | 6.2% / 0.0% | 4.2% / 2.1% | 0.0% |
| 8 | `bpd_guided` | 2,442,240 | 4.88 / 19.54 / 0.48 MB | **2,595.7 MiB** | 326.9 MiB | **18.7 s** | 6.2% / 0.0% | 6.2% / 0.0% | 0.0% |
| 8 | `grad_mag` | 2,442,240 | 4.88 / 19.54 / 0.48 MB | 2,855.8 MiB | 327.2 MiB | 24.7 s | 6.2% / 0.0% | 4.2% / 2.1% | 0.0% |
| 8 | `analytical` | 2,442,240 | 4.88 / 19.54 / 0.48 MB | **2,061.6 MiB** | 327.5 MiB | 20.2 s | 6.2% / 0.0% | 6.2% / 0.0% | 0.0% |
| 8 | `random` | 2,442,240 | 4.88 / 19.54 / 0.48 MB | 2,845.8 MiB | 326.9 MiB | 338.0 s* | 6.2% / **2.1%** | 4.2% / **2.1%** | 0.0% |
| 16 | **`uniform`** | 4,884,480 | 9.77 / 39.08 / 0.96 MB | 3,612.4 MiB | 345.7 MiB | 33.3 s | **10.4% / 6.2%** | **6.2% / 6.2%** | 0.0% |
| 16 | `bpd_guided` | 4,884,480 | 9.77 / 39.08 / 0.96 MB | **2,635.8 MiB** | 345.6 MiB | **21.6 s** | 6.2% / **6.2%** | 4.2% / 4.2% | 0.0% |
| 16 | `grad_mag` | 4,884,480 | 9.77 / 39.08 / 0.96 MB | 2,895.8 MiB | 345.9 MiB | 22.6 s | 6.2% / **6.2%** | 2.1% / 2.1% | 0.0% |
| 16 | `analytical` | 4,884,480 | 9.77 / 39.08 / 0.96 MB | **2,101.6 MiB** | 346.2 MiB | **18.7 s** | 6.2% / **6.2%** | **6.2% / 4.2%** | 0.0% |
| 16 | `random` | 4,884,480 | 9.77 / 39.08 / 0.96 MB | 2,885.8 MiB | 345.6 MiB | 23.4 s | 6.2% / 0.0% | 4.2% / 0.0% | 0.0% |
| 32 | `uniform` | 9,768,960 | 19.54 / 78.15 / 1.93 MB | 3,692.5 MiB | 382.9 MiB | 30.6 s | **8.3%** / 4.2% | 4.2% / 2.1% | 0.0% |
| 32 | `bpd_guided` | 9,768,960 | 19.54 / 78.15 / 1.93 MB | **2,715.9 MiB** | 382.8 MiB | **23.8 s** | 6.2% / 0.0% | **8.3%** / 2.1% | 0.0% |
| 32 | `grad_mag` | 9,768,960 | 19.54 / 78.15 / 1.93 MB | 2,975.9 MiB | 383.1 MiB | 120.8 s* | 6.2% / **6.2%** | 4.2% / **4.2%** | 0.0% |
| 32 | `analytical` | 9,768,960 | 19.54 / 78.15 / 1.93 MB | **2,181.7 MiB** | 383.4 MiB | **19.0 s** | 6.2% / 2.1% | 4.2% / 2.1% | 0.0% |
| 32 | `random` | 9,768,960 | 19.54 / 78.15 / 1.93 MB | 2,965.9 MiB | 382.8 MiB | 24.1 s | 6.2% / 0.0% | 4.2% / 2.1% | 0.0% |

*\*Wall times marked with `*` occurred during shared-host laptop GPU `P8 (180 MHz / 15 W)` thermal/power throttling; uncontended full-power timings are `18.7–33.3 s`. All peak VRAM measurements are hardware-deterministic PyTorch allocator maxima.*

---

## 5. Complete PocketGoblin Execution Latency, Resident Memory, and Structural Transfer

Receipt: [pocketgoblin_e2e_latency_memory.json](receipts/pocketgoblin_e2e_latency_memory.json).
Winning student adapter: `r16_uniform` on `SmolLM2-135M-Instruct` (BF16, merged via `merge_and_unload()` after measuring live PEFT attach overhead), RTX 5080 Laptop GPU, real private SQLite + FTS5 experience ledger outside Git, `$0.00` paid API spend.

### 5.1 Actual Resident Memory Timeline

| Stage | CUDA Allocated | CUDA Reserved | `nvidia-smi` GPU Used | Process RSS (`GetProcessMemoryInfo`) | Load/Attach Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before model load | 0.00 MiB | — | 1,300 MiB | 695.89 MiB | — |
| After `SmolLM2-135M` BF16 load | 256.59 MiB | 288.00 MiB | 1,779 MiB | 840.18 MiB | 1.465 s |
| After `r16_uniform` LoRA attach | 275.22 MiB | 324.00 MiB | 1,851 MiB | 872.95 MiB | 2.384 s |
| Peak during end-to-end inference | **422.66 MiB** | **486.00 MiB** | 1,779 MiB | **1,678.86 MiB** | — |

### 5.2 Per-Stage End-to-End PocketGoblin Latency (Median ms, 4 roots/lane)

| Lane | Student Cert Hit | Pack+Tok (ms) | Student Infer (ms) | Verify (ms) | Fallback (ms) | SQLite FTS5 (ms) | `student+fallback` E2E | `direct_solver` E2E | Direct Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev / n=4` | 50.0% | 6.50 | 10,770.7 | 0.134 | 0.07 | 0.56 | 10,777.4 ms | **0.43 ms** | 100% |
| `dev / n=8` | 0.0% | 6.81 | 17,913.4 | 0.155 | 0.16 | 0.39 | 17,919.8 ms | **0.37 ms** | 100% |
| `dev / n=12` | 0.0% | 2.76 | 10,455.6 | 0.065 | 0.27 | 0.25 | 10,458.8 ms | **0.49 ms** | 100% |
| `dev / n=16` | 0.0% | 2.13 | 10,999.4 | 0.080 | 0.81 | 0.32 | 11,002.7 ms | **0.95 ms** | 100% |
| `transfer_mod / n=4` | 25.0% | 1.24 | 1,509.4 | 0.064 | 0.05 | 0.29 | 1,511.3 ms | **0.36 ms** | 100% |
| `transfer_mod / n=8` | 0.0% | 1.42 | 2,240.3 | 0.070 | 0.13 | 0.35 | 2,242.2 ms | **0.28 ms** | 100% |
| `transfer_mod / n=12` | 0.0% | 1.22 | 5,509.5 | 0.051 | 0.23 | 0.25 | 5,511.4 ms | **0.31 ms** | 100% |
| `transfer_mod / n=16` | 0.0% | 1.37 | 7,236.7 | 0.068 | 1.11 | 0.28 | 7,239.6 ms | **1.34 ms** | 100% |
| `transfer_dim / n=24` | 0.0% | 2.04 | 11,146.3 | 0.058 | 20.85 | 0.26 | 11,170.0 ms | **23.01 ms** | 100% |
| `transfer_dim / n=32` | 0.0% | 3.44 | 16,271.2 | 0.073 | 694.98 | 0.38 | 16,877.3 ms | **580.38 ms** | 100% |
| `transfer_joint / n=24` | 0.0% | 1.94 | 8,875.7 | 0.048 | 11.26 | 0.23 | 8,891.1 ms | **13.83 ms** | 100% |
| `transfer_joint / n=32` | 0.0% | 2.82 | 13,652.6 | 0.056 | 389.24 | 0.38 | 14,045.6 ms | **413.66 ms** | 100% |
| `large_dev / n=48` | — | — | — | 0.128 | 140.91 | 0.55 | — | **141.54 ms** | **75%** |
| `large_dev / n=64..128` | — | — | — | 0.000 | 200.7–206.4 | 0.57–0.59 | — | 201.2–206.9 ms | 0% |

*Operational conclusion for PocketGoblin routing:* For `n <= 32`, routing directly to the deterministic classical solver + zero-solver certificate verifier beats autoregressive LLM routing by `24×–8,000×` at `100%` verified accuracy. Neural assistance only earns net wall-clock speedup at `n >= 48` when (a) the neural model is a compact non-autoregressive column-proposal head (`~68K` params, `6–50 ms`) rather than autoregressive JSON decoding, AND (b) the problem domain carries statistical column structure achieving `AUROC >= 0.72` (`n=48`) to `>= 0.89` (`n=96..128`).

---

## 6. Verification, Replay, and Scope Gates

- **Unit Tests:** `python -m unittest -v test_witness test_capspike02b` -> **`16/16` passed** (includes all 6 original CAPSPIKE-02A tests + `capspike02-v1` manifest hash check, SAT/UNSAT/linear-elimination/adversarial-forged search-cert tests, `n=48..128` ISD tests, zero-oracle-substitution attrition classifier tests, and exact 0-param-delta BPD rank 4/8/16/32 allocation tests).
- **Syntax Compile:** `python -m py_compile witness.py test_witness.py search_cert.py solver_large.py harvest_certificates.py bench_large.py distill_controls.py bpd_lora.py bench_pocketgoblin.py test_capspike02b.py` -> passed.
- **Scrub Audit:** `0` local paths, `0` credentials/tokens, `0` private checkpoint URIs, `0` external contributor tags, `0` protected BPD cohort references.
- **Evidence Scope & Confirmation Gate:** All roots (`capspike02-v1`, `capspike02-large-v1`, `capspike02-large-structured-v1`) are public exposed development roots (`confirmation_authorized=false`). No native mechanistic causal claims are asserted from BPD-LoRA functional placement alone.
