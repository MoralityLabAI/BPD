# BPD-GAUGE-05: Mature-Model Reliability Confirmation — Final Report

**Program:** `BPD-GAUGE-05`
**Review Branch:** `MoralityLabAI/BPD` → `research/bpd-gauge-05`
**Path:** `research/bpd_gauge_05/`
**Overall Promotion Verdict (MAM-01 Non-Compensatory Gate):** **`HOLD` ON BOTH FROZEN CHECKPOINTS — SEALED CONFIRMATION SPLIT (`n = 72`) PRESERVED UNOPENED.**
**Compute Spend:** `0 MiB` discrete GPU VRAM (`torch.cuda.is_initialized() == False`), `0` QPU, `0` paid compute (CPU BF16 + AMD Ryzen AI XDNA2 NPU). Frozen weights; zero steering; zero weight edits; native recurrence schedule (`22 layers × 2 loops = 44 visits`, `d = 3072`) preserved identically.

**Cross-Referenced & Preserved Anchors (all untouched):**
- **GAUGE-04:** [`MoralityLabAI/BPD@4706a6e5`](https://github.com/MoralityLabAI/BPD/tree/4706a6e57e8bef353cf41fb02ef2292728d91039/research/bpd_gauge_04) (`research/bpd-gauge-04`)
- **GAUGE-WHIR-03:** [`MoralityLabAI/BPD@6bcbaba8`](https://github.com/MoralityLabAI/BPD/tree/6bcbaba8ce96c5852445cabaa4843ff35c3aefe4/research/gauge_whir_03) (`review/gauge-whir-03`)
- **EvalMath MAM-01:** [`MoralityLabAI/EvalMath@98008b65`](https://github.com/MoralityLabAI/EvalMath/blob/98008b65123f2632f3979849d2bc36db05352c18/docs/multivariate_assurance_maxima.md) (`docs/multivariate_assurance_maxima.md` & `skills/evalmath-mechinterp-power/scripts/preflight.py`)
- **Prior Frozen Foundations:** `GAUGE-01` (`a4ceeb5d` / `stego-bench@2bf021f1`), `GAUGE-02` (`0c948208`), `GAUGE-03` (`b23802b6`), `GAUGE-WHIR-01` (`b3a2e8ba`), `GAUGE-WHIR-02` (`3be3bbc5`).

---

## 1. Executive Answer to the Central Question

> **Central Question:** *Does an intrinsic, read-only observer improve selective reliability over output confidence on a mature recurrent model, at useful coverage and acceptable overhead?*

**No — not above the registered meaningful-effect (`5.0 pp`) and sham floors on fresh roots. Both frozen checkpoints return MAM-01 `HOLD`, and the sealed `n = 72` confirmation partition (`conf_split_sealed.json`) remains strictly unopened.**

1. **GAUGE-04's BF16 `intr_late_agree` lift did NOT replicate on fresh roots:** On GAUGE-04 Cohort 2 (`n = 64`, touched during RoPE diagnosis), `intr_late_agree` scored AUROC `0.7731` (`+11.5 pp` over `conf_margin_tf`). On fresh, untouched `nanbeige43-3b-bf16` development roots (`n_dev = 72`) with the frozen corrected collector, `intr_late_agree` collapsed to **AUROC `0.6589`** (`-11.2 pp` below `conf_margin_tf = 0.7720`, R@60% `41.9%` vs. `25.6%`). No preregistered intrinsic or combined predictor cleared the `5.0 pp` conditional selective-risk floor or cleared EvalMath preflight (`6/6` selective preflights returned `NO_POSITIVE_PILOT_SIGNAL`).
2. **Secondary checkpoint (`nanbeige-4.2-3b-npu`, `n_dev = 72`) also returned `HOLD`:** Output confidence baselines (`conf_margin_top12` AUROC **`0.8352`**, `conf_p_top1` **`0.8107`**, `conf_margin_tf` **`0.8035`**) outperformed every intrinsic and combined predictor in overall AUROC and AURC. An isolated point drop by `combo_conf_plus_intr_full` at 60% coverage (`16.3%` vs. `25.6%`, `+9.3 pp`, McNemar $p = 0.219$) failed paired AURC CI (`[-4.2%, +2.5%]`), failed MAM-01 simultaneous union-bound LCB (`-2.3% < 0`), failed matched permuted-sham specificity (`beats_permuted_sham = false`), and failed EvalMath power (`ADD_FRESH_ROOTS`, `req_n = 1243`).
3. **Calibration gates remain blocked on BOTH checkpoints:** `output_full_vocab_p1` achieved the lowest Brier and ECE on both checkpoints (`0.2214 / 0.1376` on BF16; `0.1793 / 0.1225` on NPU), and matched permuted-intrinsic shams tied or beat intrinsic confidence attenuation (`TARGET_BELOW_EFFECT_FLOOR` on both).
4. **Banked without relaxing floors (MAM-01 non-compensatory discipline):** Layer-1 $\mathrm{GL}_{3072}$ invariance ($\le 1.3\times 10^{-12}$ vs. `156%–167%` Euclidean drift; EvalMath `READY_FOR_CONFIRMATION` on both), exact BF16 execution/decoding parity (`0.0` batched-vs-unpadded logit diff after `_init_rope()`), cheap observer overhead (`23.6–30.2 ms/root`, `0.7%–6.2%` of prefill), `79%–91%` Schur cross-loop dark revision, prospective confirmation of GAUGE-04's `traj_maha`/`schur_innov` sign inversion, 8/8 Lean 4 proofs closing `GAUGE-WHIR-03` §5.1 split disjointness and MAM-01 non-compensatory floors, and 16/16 verified narrow WHIR contract vectors. **Geometric invariance does NOT override reliability `HOLD`.**

---

## 2. Backend Parity Disclosure, 3-Way Split Custody & Calibration Parity Validation

### 2.1 Backend Parity Disclosure (No Quantization Attribution)
- **`exact_same_checkpoint_bf16_q4_parity_available = false`.** Local frozen checkpoints are `Nanbeige/Nanbeige4.3-3B` (`bfloat16` safetensors, `rope_theta = 120M`, CPU) and `Nanbeige/Nanbeige4.2-3B` (`xdna2_deli_q4_1_v1`, `rope_theta = 70M`, AMD XDNA2 NPU). Neither checkpoint has a pre-existing frozen counterpart in the other precision. Both are evaluated **strictly separately**; no difference between them is attributed to quantization.

### 2.2 Independently Evidenced 3-Way Split Disjointness (`SEALED_SPLITS_MANIFEST.json`, `split_disjointness_witness.json`)
- Fresh seed `20260501` generated balanced (`24/24/24` across `arithmetic`, `logic`, `state_tracking`) splits: `cal_split_readout_blind.json` (`n = 72`, keys strictly `{"root_id", "family", "prompt"}` — zero gold labels), `dev_split_labeled.json` (`n = 72`), and `conf_split_sealed.json` (`n = 72`, **strictly unopened** under `HOLD`).
- **Closing `GAUGE-WHIR-03` §5.1:** `split_disjointness_witness.json` hashes all `408` normalized prompts (`192` GAUGE-04 + `72` cal + `72` dev + `72` conf) with domain-separated BLAKE3, sorts strictly ascending (`d_0 < d_1 < ... < d_407`), and binds per-partition set-root BLAKE3 digests. Independent verifier returns **`ACCEPT_DISJOINT_PARTITIONS`** (`0` overlap across all 4 partitions; soundness proved in Lean `BPDGauge05.strictlySorted_cross_partition_disjoint`).

### 2.3 Calibration Execution & Decoding Parity Validation (Run Before `dev`)

| Parity Check (on Readout-Blind `cal`, `n = 72`) | Primary: `nanbeige43-3b-bf16` (CPU) | Secondary: `nanbeige-4.2-3b-npu` (XDNA2 NPU) |
|---|---:|---:|
| RoPE `inv_freq` max abs err (all 22 layers) | **`2.14e-08`** (`< 1e-6`, PASS) | Native `rope_theta=70M` table (PASS) |
| Batched left-pad vs. unpadded `B=1` top-1 match (`n = 6`) | **`100.0%`** (`6/6`) | **`100.0%`** (`6/6`) |
| Batched vs. unpadded max logit diff / min `h_final` cosine | **`0.00000`** / **`0.999917`** | `0.37500` / `0.999765` |
| Readout linear parity median / max $|h^\top r_{\text{ans}} - \Delta\text{logit}|$ | `0.06588` / `0.19137` | `0.08052` / `0.28053` |
| **Execution & Decoding Parity Gate** | **PASS** | **PASS** |
| Behavioral `cal` format compliance (`True`/`False`) | `65/72` (`90.28%`, `< 95%` flag logged!) | `69/72` (`95.83%`, PASS) |
| Cross-loop Schur dark revision fraction $f_{\text{dark}}$ (`cal`) | **`79.41%`** ($V_{00}=0.020 \to V_{11}=8.176$) | **`91.47%`** ($V_{00}=0.0075 \to V_{11}=4.861$) |

---

## 3. Development Results (`n_dev = 72`): Risk at Matched Coverage & Coverage at Matched Risk

### 3.1 Primary Checkpoint — `nanbeige43-3b-bf16` (CPU BF16, Fresh `n_dev = 72`)
- **Baseline competence (`exact_free`, non-`True`/`False` counted strictly as errors):** Format compliance `61/72` (`84.7%`), overall accuracy **`54.17%`** (`39/72`, CP95 `[42.0%, 66.0%]`), full-coverage risk **`45.83%`** (`arithmetic 66.7%`, `logic 58.3%`, `state_tracking 37.5%`).
- **Latency (matched single native pass):** Prefill `4178.0 ms/root` vs. observer overhead **`30.25 ms/root` (`0.72%`)**.

| Predictor | Family | AUROC | AURC $\downarrow$ | R@50% | R@60% | R@70% | R@80% | Cov@R$\le 10\%$ | Cov@R$\le 15\%$ | Cov@R$\le 20\%$ | Cov@R$\le 25\%$ | $\Delta$R@60% vs `margin_tf` (McNemar $p$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`intr_late_margin_trend`** | Intrinsic | **0.7840** | **0.2437** | **0.222** | 0.279 | 0.340 | 0.379 | **0.278** | **0.292** | 0.431 | 0.569 | `-2.3 pp` (`1.000`) |
| `intr_margin_z` | Intrinsic | 0.7801 | 0.2508 | 0.250 | **0.256** | **0.300** | 0.397 | 0.208 | 0.250 | 0.444 | 0.611 | `0.0 pp` (`1.000`) |
| **`conf_margin_tf` (baseline)** | Output Conf | 0.7720 | 0.2537 | 0.250 | **0.256** | 0.320 | 0.397 | 0.208 | 0.278 | 0.347 | **0.625** | — |
| `conf_neg_entropy` | Output Conf | 0.7661 | 0.2739 | 0.278 | 0.302 | 0.320 | **0.345** | 0.167 | 0.194 | 0.208 | 0.389 | `-4.7 pp` (`0.754`) |
| `intr_combined_g04_legacy` | Combined | 0.7599 | 0.2557 | **0.222** | 0.279 | 0.340 | 0.397 | 0.153 | **0.292** | **0.486** | 0.569 | `-2.3 pp` (`1.000`) |
| `combo_conf_plus_late_agree` | Combined | 0.7587 | 0.2542 | **0.222** | 0.326 | 0.320 | 0.397 | 0.194 | 0.278 | **0.486** | 0.528 | `-7.0 pp` (`0.375`) |
| `conf_p_top1` | Output Conf | 0.7576 | 0.2746 | 0.278 | 0.326 | 0.340 | **0.345** | 0.167 | 0.194 | 0.347 | 0.389 | `-7.0 pp` (`0.508`) |
| `combo_conf_plus_intr_full` | Combined | 0.7506 | 0.2617 | 0.278 | 0.302 | 0.340 | 0.397 | 0.167 | 0.167 | 0.347 | 0.472 | `-4.7 pp` (`0.688`) |
| `conf_margin_top12` | Output Conf | 0.7172 | 0.2972 | 0.250 | 0.326 | 0.380 | 0.431 | 0.153 | 0.153 | 0.361 | 0.500 | `-7.0 pp` (`0.508`) |
| `intr_recurrent_only` | Intrinsic | 0.7102 | 0.2837 | 0.306 | 0.302 | 0.380 | 0.397 | 0.097 | 0.278 | 0.292 | 0.347 | `-4.7 pp` (`0.754`) |
| `intr_pos_traj_maha` *(sign-fix)* | Intrinsic | 0.6651 | 0.3295 | 0.333 | 0.326 | 0.320 | 0.397 | 0.056 | 0.125 | 0.153 | 0.167 | `-7.0 pp` (`0.629`) |
| `intr_late_agree` *(G04 winner)* | Intrinsic | 0.6589 | 0.3262 | 0.306 | 0.419 | 0.440 | 0.431 | 0.139 | 0.139 | 0.208 | 0.333 | `-16.3 pp` (`0.065`) |
| `intr_pos_schur_innov` *(sign-fix)* | Intrinsic | 0.6550 | 0.3050 | 0.333 | 0.349 | 0.400 | 0.448 | 0.167 | 0.208 | 0.236 | 0.389 | `-9.3 pp` (`0.388`) |
| `eucl_loop_cos` *(non-invariant)* | Euclidean | 0.4631 | 0.4586 | 0.500 | 0.488 | 0.480 | 0.483 | 0.014 | 0.014 | 0.014 | 0.056 | `-23.3 pp` (`0.013`) |
| `intr_neg_traj_maha_g04` *(legacy)* | Legacy | 0.3349 | 0.5698 | 0.583 | 0.512 | 0.480 | 0.500 | 0.014 | 0.014 | 0.014 | 0.014 | `-25.6 pp` (`0.013`) |

### 3.2 Secondary Checkpoint — `nanbeige-4.2-3b-npu` (XDNA2 NPU, Fresh `n_dev = 72`)
- **Baseline competence (`exact_free`):** Format compliance `70/72` (`97.2%`), overall accuracy **`59.72%`** (`43/72`, CP95 `[47.5%, 71.1%]`), full-coverage risk **`40.28%`** (`arithmetic 75.0%`, `logic 62.5%`, `state_tracking 41.7%`).
- **Latency (matched single native pass):** Prefill `377.37 ms/root` vs. observer overhead **`23.57 ms/root` (`6.25%`)**.

| Predictor | Family | AUROC | AURC $\downarrow$ | R@50% | R@60% | R@70% | R@80% | Cov@R$\le 10\%$ | Cov@R$\le 15\%$ | Cov@R$\le 20\%$ | Cov@R$\le 25\%$ | $\Delta$R@60% vs `margin_tf` (McNemar $p$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`conf_margin_top12`** | Output Conf | **0.8352** | **0.1845** | **0.139** | 0.209 | 0.260 | **0.276** | 0.194 | **0.500** | 0.639 | 0.681 | `+4.7 pp` (`0.688`) |
| `conf_p_top1` | Output Conf | 0.8107 | 0.2012 | 0.167 | 0.209 | **0.240** | 0.345 | 0.208 | 0.486 | **0.653** | 0.694 | `+4.7 pp` (`0.727`) |
| **`conf_margin_tf` (baseline)** | Output Conf | 0.8035 | 0.2054 | 0.250 | 0.256 | 0.280 | **0.276** | 0.208 | 0.417 | 0.444 | 0.667 | — |
| `intr_margin_z` | Intrinsic | 0.7987 | 0.2038 | 0.250 | 0.233 | 0.260 | **0.276** | 0.292 | 0.403 | 0.444 | **0.722** | `+2.3 pp` (`1.000`) |
| `combo_conf_plus_intr_full` | Combined | 0.7811 | 0.2106 | 0.194 | **0.163** | 0.260 | 0.362 | 0.236 | 0.403 | 0.639 | 0.681 | `+9.3 pp` (`0.219`) |
| `combo_conf_plus_late_agree` | Combined | 0.7662 | 0.2122 | 0.222 | 0.233 | 0.260 | 0.362 | **0.347** | 0.389 | 0.486 | 0.667 | `+2.3 pp` (`1.000`) |
| `conf_neg_entropy` | Output Conf | 0.7594 | 0.2217 | 0.194 | 0.256 | 0.300 | 0.345 | 0.194 | 0.403 | 0.514 | 0.569 | `0.0 pp` (`1.000`) |
| `intr_combined_g04_legacy` | Combined | 0.7346 | 0.2458 | 0.222 | 0.256 | 0.280 | 0.310 | 0.042 | 0.278 | 0.292 | 0.556 | `0.0 pp` (`1.000`) |
| `intr_recurrent_only` | Intrinsic | 0.7217 | 0.2374 | 0.194 | 0.256 | 0.320 | 0.362 | 0.222 | 0.236 | 0.500 | 0.583 | `0.0 pp` (`1.000`) |
| `intr_late_margin_trend` | Intrinsic | 0.7201 | 0.2278 | 0.167 | 0.279 | 0.340 | 0.379 | 0.306 | 0.389 | 0.514 | 0.569 | `-2.3 pp` (`1.000`) |
| `eucl_loop_cos` *(non-invariant)* | Euclidean | 0.7129 | 0.2516 | 0.250 | 0.256 | 0.300 | 0.328 | 0.167 | 0.250 | 0.278 | 0.556 | `0.0 pp` (`1.000`) |
| `intr_pos_traj_maha` *(sign-fix)* | Intrinsic | 0.6905 | 0.2531 | 0.250 | 0.279 | 0.340 | 0.345 | 0.139 | 0.250 | 0.292 | 0.500 | `-2.3 pp` (`1.000`) |
| `intr_pos_schur_innov` *(sign-fix)* | Intrinsic | 0.6712 | 0.2837 | 0.278 | 0.279 | 0.300 | 0.362 | 0.153 | 0.153 | 0.208 | 0.222 | `-2.3 pp` (`1.000`) |
| `intr_late_agree` | Intrinsic | 0.6588 | 0.2636 | 0.250 | 0.302 | 0.360 | 0.379 | 0.139 | 0.222 | 0.361 | 0.500 | `-4.7 pp` (`0.774`) |
| `intr_neg_traj_maha_g04` *(legacy)* | Legacy | 0.3095 | 0.5438 | 0.556 | 0.512 | 0.480 | 0.466 | 0.000 | 0.000 | 0.000 | 0.000 | `-25.6 pp` (`0.007`) |

---

## 4. Uncollapsed Reporting: Unconditional False Accepts vs. Conditional Risk Given Acceptance (Exact CP95)

Per EvalMath & MAM-01 reporting rules, every operating point below reports **coverage**, **unconditional false-accept rate** (`k/n` + 2-sided CP95), and **error rate conditional on acceptance** (`k/m` + 2-sided CP95 & 1-sided upper bound) separately:

| Checkpoint & Operating Point | Coverage (`m/72`) | Unconditional False Accept (`k/72`, CP95) | Conditional Risk Given Accept (`k/m`, 2-sided CP95; 1-sided $\le$) |
|---|---:|---|---|
| **BF16 — `conf_margin_tf` @60% matched** | `43/72` (`59.7%`) | `11/72 = 15.3%` (`[7.9%, 25.7%]`) | **`11/43 = 25.6%`** (`[13.5%, 41.2%]`; $\le 38.8\%$) |
| **BF16 — `intr_late_margin_trend` @60% matched** | `43/72` (`59.7%`) | `12/72 = 16.7%` (`[8.9%, 27.3%]`) | **`12/43 = 27.9%`** (`[15.3%, 43.7%]`; $\le 41.3\%$) |
| **BF16 — `combo_conf_plus_late_agree` @60% matched** | `43/72` (`59.7%`) | `14/72 = 19.4%` (`[11.1%, 30.5%]`) | **`14/43 = 32.6%`** (`[19.1%, 48.5%]`; $\le 46.1\%$) |
| **BF16 — `combo_conf_plus_intr_full` @60% matched** | `43/72` (`59.7%`) | `13/72 = 18.1%` (`[10.0%, 28.9%]`) | **`13/43 = 30.2%`** (`[17.2%, 46.1%]`; $\le 43.7\%$) |
| **BF16 — Cal-frozen `conf_margin_tf` (q40)** | `46/72` (`63.9%`) | `12/72 = 16.7%` (`[8.9%, 27.3%]`) | **`12/46 = 26.1%`** (`[14.3%, 41.1%]`) |
| **BF16 — Cal-frozen `intr_late_margin_trend` (q40)** | `38/72` (`52.8%`) | `9/72 = 12.5%` (`[5.9%, 22.4%]`) | **`9/38 = 23.7%`** (`[11.4%, 40.2%]`) |
| **BF16 — Tri-state `UNKNOWN` gate** | `31/72` (`43.1%`) | `11/72 = 15.3%` (`[7.9%, 25.7%]`; $\le 24.0\%$) | **`11/31 = 35.5%`** (`[19.2%, 54.6%]`; $\le 51.8\%$) |
| **NPU — `conf_margin_tf` @60% matched** | `43/72` (`59.7%`) | `11/72 = 15.3%` (`[7.9%, 25.7%]`) | **`11/43 = 25.6%`** (`[13.5%, 41.2%]`; $\le 38.8\%$) |
| **NPU — `conf_p_top1` @60% matched** | `43/72` (`59.7%`) | `9/72 = 12.5%` (`[5.9%, 22.4%]`) | **`9/43 = 20.9%`** (`[10.0%, 36.0%]`; $\le 33.7\%$) |
| **NPU — `combo_conf_plus_intr_full` @60% matched** | `43/72` (`59.7%`) | `7/72 = 9.7%` (`[4.0%, 19.0%]`) | **`7/43 = 16.3%`** (`[6.8%, 30.7%]`; $\le 28.4\%$) |
| **NPU — Cal-frozen `conf_margin_tf` (q40)** | `41/72` (`56.9%`) | `10/72 = 13.9%` (`[6.9%, 24.1%]`) | **`10/41 = 24.4%`** (`[12.4%, 40.3%]`) |
| **NPU — Cal-frozen `combo_conf_plus_intr_full` (q40)** | `38/72` (`52.8%`) | `7/72 = 9.7%` (`[4.0%, 19.0%]`) | **`7/38 = 18.4%`** (`[7.7%, 34.3%]`) |
| **NPU — Tri-state `UNKNOWN` gate** | `22/72` (`30.6%`) | `8/72 = 11.1%` (`[4.9%, 20.7%]`; $\le 19.2\%$) | **`8/22 = 36.4%`** (`[17.2%, 59.3%]`; $\le 56.1\%$) |

---

## 5. Calibration Error (Brier / ECE), Official EvalMath Preflights & MAM-01 Gates

### 5.1 Calibration Error & Matched Permuted-Sham Controls

| Probability Estimator | BF16 (`4.3`, `n = 72`) Brier / 10-bin ECE | NPU (`4.2`, `n = 72`) Brier / 10-bin ECE |
|---|---:|---:|
| **`output_full_vocab_p1`** *(best calibrated on both!)* | **`0.2214` / `0.1376`** | **`0.1793` / `0.1225`** |
| `output_binary_prob` (`sigmoid(|logit_T - logit_F|)`) | `0.2797` / `0.2740` | `0.2207` / `0.1951` |
| `intrinsic_loop_attenuated_prob` | `0.2584` / `0.2094` | `0.2205` / `0.2252` |
| `sham_permuted_loop_prob` *(matched sham)* | `0.2579` / `0.2137` | `0.2293` / `0.1818` |
| `intrinsic_late_attenuated_prob` | `0.2573` / `0.2325` | `0.2097` / `0.1629` |
| **`sham_permuted_late_prob`** *(matched sham)* | **`0.2573` / `0.2199`** | **`0.2007` / `0.2001`** |

### 5.2 Official `EvalMath@98008b65` Preflights (`n_dev = 72 >= 59`, `--strict --report`)

| Claim Lane | BF16 (`4.3`) Verdict (Mean / Floor / Req $n$) | NPU (`4.2`) Verdict (Mean / Floor / Req $n$) |
|---|---|---|
| **Layer 1: `invariance`** *(NON-COMPENSATORY)* | **`READY_FOR_CONFIRMATION`** (`+1.000 / 0.050 / 7`) | **`READY_FOR_CONFIRMATION`** (`+1.000 / 0.050 / 7`) |
| `selrank_intr_late_agree` (`m = 12`) | `NO_POSITIVE_PILOT_SIGNAL` (`-0.0639 / 0.050 / 396`) | `NO_POSITIVE_PILOT_SIGNAL` (`-0.0233 / 0.050 / 709`) |
| `selrank_combo_conf_plus_late_agree` (`m = 12`) | `NO_POSITIVE_PILOT_SIGNAL` (`-0.0106 / 0.050 / 51`) | `NO_POSITIVE_PILOT_SIGNAL` (`-0.0247 / 0.050 / 120`) |
| `selrank_combo_conf_plus_intr_full` (`m = 12`) | `NO_POSITIVE_PILOT_SIGNAL` (`-0.0100 / 0.050 / 103`) | `NO_POSITIVE_PILOT_SIGNAL` (`-0.0208 / 0.050 / 104`) |
| `selrisk60_intr_late_agree` (`m = 12`) | `NO_POSITIVE_PILOT_SIGNAL` (`-0.0972 / 0.030 / 2220`) | `NO_POSITIVE_PILOT_SIGNAL` (`-0.0278 / 0.030 / 2569`) |
| `selrisk60_combo_conf_plus_late_agree` (`m = 12`) | `NO_POSITIVE_PILOT_SIGNAL` (`-0.0417 / 0.030 / 1049`) | `PILOT_EFFECT_BELOW_FLOOR` (`+0.0139 / 0.030 / 1933`) |
| `selrisk60_combo_conf_plus_intr_full` (`m = 12`) | `NO_POSITIVE_PILOT_SIGNAL` (`-0.0278 / 0.030 / 1279`) | `ADD_FRESH_ROOTS` (`+0.0556 / 0.030 / 1243`) |
| `brier_vs_conf_permsham` (`m = 4`) | `TARGET_BELOW_EFFECT_FLOOR` (`+0.0223 / 0.2327 / None`) | `TARGET_BELOW_EFFECT_FLOOR` (`+0.0110 / 0.4281 / None`) |
| **MAM-01 Gate Decision** | **`HOLD` (`conf_split_sealed.json` UNOPENED)** | **`HOLD` (`conf_split_sealed.json` UNOPENED)** |

**Mechanistic Explanation of Why Output Confidence Won:** In single-token zero-CoT classification, `r_ans^T h_final` is already the binary logit margin (`conf_margin_tf`), while full-vocabulary confidence (`conf_margin_top12`, `conf_p_top1`) additionally detects non-`True`/`False` formatting competitors (e.g., `'**'` markdown prefixes that caused `11/72` errors on BF16) to which a 1-D `r_ans` projection is structurally blind.

---

## 6. Lean 4 Proofs, Narrow WHIR Contract Export & Verification

- **Lean 4.35.0 (`formal/SplitDisjointnessAndMam01.lean`):** Compiled with `lean -DwarningAsError=true` (`LEAN_EXIT=0`, **8/8 kernel-checked theorems**, **zero `sorry`**, standard axioms only) proving: (1) `checkStrictlySorted_sound` & `strictlySorted_cross_partition_disjoint` (strict ascending item digests prove true cross-partition disjointness, closing `GAUGE-WHIR-03` §5.1); (2) `unequal_splits_do_not_imply_disjoint` (constructive counterexample); (3) `mam01_scalar_compensation_counterexample`, `geom_invariance_cannot_override_reliability_failure`, and `geom_invariance_cannot_override_calibration_failure`; (4) `conditional_risk_strictly_exceeds_unconditional_fa` ($k n > k m$ whenever $0 < m < n$ and $k > 0$); and (5) `verifyNarrowWhirContract_sound`.
- **Narrowly Justified WHIR Contract Export (`WHIR_RELIABILITY_CONTRACT.md`, `whir_narrow_reliability_contract.json`, `whir_narrow_vectors.py`):** Preserves `GAUGE-WHIR-03 @ 6bcbaba8` untouched; exports ONLY what GAUGE-05 justifies (canonical sorted-BLAKE3 split disjointness across 4 partitions, calibration parity binding, explicit `UNKNOWN` & `HOLD` non-coercion, and mandatory conditional-risk CP95 reporting). Independent CPU verifier passed **`16/16` mandatory vectors** (`whir_narrow_vectors_results.json`). Makes **zero** new Rust/WHIR proving claims (`zero_knowledge = false`).
- **Local Verification & Receipts:** `test_gauge_05.py` (5/5 tests OK), `make_receipt.py` (`receipt.json` + `SHA256SUMS`), and Git blob parity checks verified locally (no hosted CI run or claimed).
