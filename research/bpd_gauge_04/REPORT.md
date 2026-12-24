# BPD-GAUGE-04: Mature Recurrent-Model Measurement Qualification — Final Report

**Program:** `BPD-GAUGE-04`
**Review Branch:** `MoralityLabAI/BPD` → `research/bpd-gauge-04`
**Path:** `research/bpd_gauge_04/`
**Hardware & Compute Spend:** `0 MiB` discrete GPU VRAM (`torch.cuda.is_initialized() == False`), `0` QPU spend, `0` paid compute — AMD Ryzen AI XDNA2 NPU (Cohort 1) + CPU BF16 (Cohort 2). Zero steering; zero weight modifications; native recurrence schedule (`22 layers × 2 loops = 44 visits`, `d = 3072`) preserved identically on both frozen checkpoints.

**Cross-Referenced Anchors (all preserved untouched):**
- **GAUGE-03:** [`MoralityLabAI/BPD@b23802b6`](https://github.com/MoralityLabAI/BPD/tree/b23802b6961d734485a60e55fd5ee488cc9454c1/research/bpd_pknt_gauge_03) (`research/bpd-pknt-gauge-03`)
- **GAUGE-WHIR-02:** [`MoralityLabAI/BPD@3be3bbc5`](https://github.com/MoralityLabAI/BPD/tree/3be3bbc5ee1e906b72f0551e54d50981fc2249fb/research/gauge_whir_02) (`review/gauge-whir-02`)
- **GAUGE-02:** [`MoralityLabAI/BPD@0c948208`](https://github.com/MoralityLabAI/BPD/tree/0c948208545f6224abb8d35f57463b6675ba2a61/research/bpd_pknt_gauge_02) (`research/bpd-pknt-gauge-02`)
- **GAUGE-WHIR-01:** [`MoralityLabAI/BPD@b3a2e8ba`](https://github.com/MoralityLabAI/BPD/tree/b3a2e8bacec7ade36e205012206180fdef679534/research/gauge_whir_01) (`review/gauge-whir-01`)
- **Frozen GAUGE-01 Foundation:** [`MoralityLabAI/BPD@a4ceeb5d`](https://github.com/MoralityLabAI/BPD/tree/a4ceeb5dd5639e7f2fd751b6f4f05304cfa6b88a/research/bpd_pknt_gauge_01) & [`patrickdugan/stego-bench@2bf021f1`](https://github.com/patrickdugan/stego-bench/tree/2bf021f1b6f73db906fa05934c144d2a2e394296/antiStego/PianoKeyNeckTie/gauge)

---

## 1. Executive Verdict: Strict Separation of Proven Invariance vs. Empirical Reliability

**Preregistered Hypothesis:** *Independently calibrated intrinsic observables on frozen Nanbeige checkpoints can provide useful, coordinate-consistent estimates of reasoning reliability beyond conventional output confidence.*

We evaluate two frozen 3B looped checkpoints **strictly separately** (never pooled across checkpoints, visits, or arms) on balanced fresh benign **logic**, **arithmetic**, and **state-tracking** roots:
- **Cohort 1 (`nanbeige-4.2-3b-npu`):** Quantized `xdna2_deli_q4_1_v1` on AMD Ryzen AI XDNA2 NPU (`rope_theta = 70M`), `96` readout-blind calibration roots + `96` sealed eval roots + `8` perturbation audit roots (`n = 96 >= 59`).
- **Cohort 2 (`nanbeige43-3b-bf16`):** Unquantized `bfloat16` safetensors on CPU (`rope_theta = 120M`), `64` readout-blind calibration roots + `64` sealed eval roots (`n = 64 >= 59`).

### Summary Outcome by Epistemic Layer

| Epistemic Layer | Cohort 1: `nanbeige-4.2-3b-npu` (`n = 96`, Q4_1 NPU) | Cohort 2: `nanbeige43-3b-bf16` (`n = 64`, BF16 CPU) | Status |
|---|---|---|---|
| **Layer 1: Proven $\mathrm{GL}_{3072}$ Coordinate Invariance** | Max rel err $\le 3.20\times 10^{-12}$ (Schur $5.49\times 10^{-15}$); Euclidean norm drifts **`264.6%`**, ad hoc ridge drifts **`19.9%`**. EvalMath: **`READY_FOR_CONFIRMATION`** (`rank 95/96`) | Max rel err $\le 9.39\times 10^{-13}$ (Schur $1.19\times 10^{-14}$); Euclidean norm drifts **`258.3%`**, ad hoc ridge drifts **`12.9%`**. EvalMath: **`READY_FOR_CONFIRMATION`** (`rank 64/64`) | **PROVEN** (Algebra + Lean 4 + Live Audits) |
| **Layer 2: Formal Multi-Step Enclosure & Contract Soundness** | Live Loop-1 perturbation (`n = 8`): tangent linearity ratios `0.1063` (`1e-2/1e-3`) & `0.3316` (`5e-2/1e-2`); **`100%` formal worst-case `UNKNOWN`** at $\varepsilon \ge 10^{-2}$. | `10/10` Lean 4 theorems (zero `sorry`), `18/18` `GAUGE-WHIR-03` contract vectors passed; `UNKNOWN` preserved without coercion. | **PROVEN LIMIT** (Do not equate stability with correctness) |
| **Layer 3A: Empirical Selective Risk vs. Output Confidence** | **NO LIFT:** `intr_combined` AUROC `0.6946` vs `conf_margin_tf` `0.7278` (paired $\Delta\text{AUROC} = -0.0331$, CI95 `[-0.0880, +0.0160]`; $\Delta\text{AURC}$ CI95 `[-0.0569, +0.0156]`). `intr_margin_z` matches output (`0.7321`). | **SIGNIFICANT AURC LIFT (at 50–60% cov):** `intr_combined` AUROC **`0.7485`** vs `conf_margin_tf` `0.6579` (paired $\Delta\text{AUROC} = +0.0911$, CI95 `[-0.0176, +0.2035]`; **$\Delta\text{AURC}$ CI95 `[+0.0069, +0.1201]`**). `intr_late_agree` hits **`0.7731`** (R50 **`6.2%`**). Ties/trails at 70–80% cov. | **MIXED / CHECKPOINT-DEPENDENT** |
| **Layer 3B: Calibration (Brier/ECE) Beyond Matched Sham** | `Brier 0.2051` vs output `0.2311`, **BUT permuted sham gets `0.2098` (ECE `0.0709` < `0.0884`)**. EvalMath: **`TARGET_BELOW_EFFECT_FLOOR` / `BLOCKED`** | `Brier 0.1854` vs output `0.2179`, **BUT permuted sham gets `0.1970` (ECE `0.0637` < `0.0682`)**. EvalMath: **`TARGET_BELOW_EFFECT_FLOOR` / `BLOCKED`** | **NOT RESOLVED ABOVE SHAM** |
| **Layer 3C: Tri-State Fail-Closed `UNKNOWN` Gate** | `19/96` (`19.8%` cov) certified at **`89.47%`** acc (`2/96 = 2.08%` FA, CP95 $\le 6.41\%$; `31/33 = 93.9%` errors abstained) | `16/64` (`25.0%` cov) certified at **`87.50%`** acc (`2/64 = 3.13%` FA, CP95 $\le 9.51\%$; `17/19 = 89.5%` errors abstained) | **HIGH PRECISION / LOW COVERAGE** |

**Bottom Line:** Coordinate-free contravariant observables **provably eliminate** the `258%–265%` basis distortion of Euclidean norms and `13%–20%` distortion of ad hoc Euclidean ridge on 3072-D looped transformers while costing only `53–64 ms/root` on CPU. Empirically, however, **predictive lift beyond conventional output confidence is NOT universal**: it is **null-to-negative** on quantized `nanbeige-4.2-3b-npu` (`n = 96`), **strongly positive in AURC and 50%–60% selective risk** (especially via $\mathrm{GL}_{3072}$-invariant late-Loop-1 sign agreement `intr_late_agree`, AUROC `0.7731`, R50 `6.2%`) on unquantized `nanbeige43-3b-bf16` (`n = 64`), and **blocked by the matched permuted-loop sham** on Brier/ECE calibration across both checkpoints.

---

## 2. Frozen Baseline Competence, Split Custody & Runtime Audit

### 2.1 Disjoint Readout-Blind Split Custody (`SEALED_SPLITS_MANIFEST.json`)
- **Task families:** Balanced across `logic` (4-variable boolean formulas with nested `AND`/`OR`/`XOR`/`NOT`), `arithmetic` (`(a + b) > (c + d)` inequalities), and `state_tracking` (2-step lamp toggle/swap/set transitions), all under exact single-token `True`/`False` answer IDs (`5702` / `8457`, verified via `tok.decode([5702]) == "True"` and `tok.decode([8457]) == "False"`).
- **Zero leakage:** `96` calibration roots (`32/32/32`, keys strictly `{"root_id", "family", "prompt"}` — zero gold labels, SHA-256 `9cc7648d...`) and `96` sealed eval roots (`32/32/32`, `0` prompt overlap, SHA-256 `11e2d143...`). Cohort 2 uses the balanced 64-root prefix (`21` arithmetic, `22` logic, `21` state tracking; SHA-256 `821c0f0d...` / `841b77ad...`), preserving EvalMath's $n \ge 59$ independent-unit threshold without pooling.

### 2.2 Baseline Competence & Readout Parity (Separate Checkpoints)

| Checkpoint | Device & Format | `n_eval` | Strict `True`/`False` Format | Overall Acc | Arithmetic Acc | Logic Acc | State-Tracking Acc | Readout Linear Parity Med / Max $|h^\top r_{\text{ans}} - \Delta\text{logit}|$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`nanbeige-4.2-3b-npu`** | XDNA2 NPU (`Q4_1` + `Q8_0`) | 96 | `96/96` (`100.0%`) | `65.63%` | `68.75%` | `65.63%` | `62.50%` | `0.0729` / `0.2146` |
| **`nanbeige43-3b-bf16`** | CPU (`bfloat16` safetensors) | 64 | `63/64` (`98.4%`) | `70.31%` | `61.90%` | `59.09%` | `90.48%` | `0.0859` / `0.2245` |

> **Engineering Audit Note (`transformers 5.24.1` meta-init RoPE bug):** Loading `nanbeige43-3b-bf16` via `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` under `transformers 5.24.1` silently left the non-persistent buffer `rotary_emb.inv_freq` (`persistent=False` in upstream `modeling_nanbeige.py`) as uninitialized heap memory (`[-2.96e-11, 1.87e-42, 0, ...]`), collapsing free-form compliance to `0/64` (`\n`/`<unk>`). Calling the model's own deterministic `layer.self_attn._init_rope()` after load (zero weight edits; asserting `inv_freq[0] == 1.0`) and passing explicit left-pad `position_ids` restored `63/64` (`98.4%`) compliance and `70.31%` accuracy (`90.5%` on state tracking).

---

## 3. Readout-Blind Calibration Geometry by Native Visit ($N_{\text{cal}} \ll d = 3072$)

Because $N_{\text{cal}} \in \{96, 64\} \ll d = 3072$, every full visit covariance $\hat{\Sigma}_v \in \mathbb{S}^{3072}_{+}$ is strictly rank-deficient ($\mathrm{rank}(\hat{\Sigma}_v) \le N_{\text{cal}} - 1$, full condition number $\infty$). We reject ad hoc Euclidean ridge (**FC-1**), Moore–Penrose pseudoinverse (**FC-5**), and Euclidean eigenvalue support cutoffs (**FC-7**), and report exact thin-SVD diagnostics plus $\mathrm{GL}_{3072}$-invariant contravariant readout variance $r_{\text{ans}}^\top \hat{\Sigma}_v r_{\text{ans}}$ with 200-replicate root-level bootstrap 95% CIs (`calibration_visit_diagnostics_readout_blind`):

### 3.1 Cohort 1 (`nanbeige-4.2-3b-npu`, `N_cal = 96`, max rank = `95`)

| Native Visit | Num. Rank | Supp. Rank ($10^{-4}$) | $\kappa_{\text{supp}}$ | $d_{\text{eff}}^{\text{PR}}$ | $d_{95}$ | $d_{99}$ | Contravariant Var $r^\top \hat{\Sigma}_v r$ | Boot 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `visit_00_L0_layer00` | 95 | 44 | 9694.1 | 1.891 | 4 | 14 | 0.00038 | `[0.00032, 0.00045]` |
| `visit_05_L0_layer05` | 95 | 67 | 9763.0 | 1.839 | 2 | 15 | 0.01888 | `[0.01577, 0.02124]` |
| `visit_10_L0_layer10` | 95 | 86 | 9809.7 | 2.048 | 3 | 22 | 0.07335 | `[0.05450, 0.08816]` |
| `visit_15_L0_layer15` | 95 | 81 | 9921.8 | 1.939 | 3 | 21 | 1.87787 | `[1.52940, 2.09341]` |
| `visit_21_L0_layer21` | 95 | 19 | 9286.9 | 1.140 | 2 | 3 | 1.66521 | `[1.20558, 2.23371]` |
| **`loop0_exit` (post-norm)** | **95** | **87** | **9845.6** | **1.941** | **3** | **22** | **0.00935** | **`[0.00680, 0.01202]`** |
| `visit_22_L1_layer00` | 95 | 86 | 9656.2 | 1.936 | 3 | 22 | 0.03669 | `[0.02943, 0.04365]` |
| `visit_27_L1_layer05` | 95 | 94 | 9523.4 | 1.984 | 4 | 30 | 0.02130 | `[0.01590, 0.02770]` |
| `visit_32_L1_layer10` | 95 | 95 | 8058.4 | 2.202 | 6 | 36 | 0.08073 | `[0.06312, 0.09912]` |
| `visit_37_L1_layer15` | 95 | 95 | 4193.5 | **3.723** | 22 | 56 | 12.47356 | `[9.11824, 15.49587]` |
| `visit_43_L1_layer21` | 95 | 92 | 9625.8 | 2.372 | 12 | 43 | 228.63405 | `[167.16977, 291.53231]` |
| **`loop1_exit` / `final_norm`** | **95** | **95** | **6166.3** | **3.145** | **17** | **50** | **6.59243** | **`[4.89528, 8.37603]`** |

### 3.2 Cohort 2 (`nanbeige43-3b-bf16`, `N_cal = 64`, max rank = `63`)

| Native Visit | Num. Rank | Supp. Rank ($10^{-4}$) | $\kappa_{\text{supp}}$ | $d_{\text{eff}}^{\text{PR}}$ | $d_{95}$ | $d_{99}$ | Contravariant Var $r^\top \hat{\Sigma}_v r$ | Boot 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `visit_00_L0_layer00` | 63 | 27 | 9332.3 | 1.714 | 3 | 8 | 0.00096 | `[0.00078, 0.00111]` |
| `visit_05_L0_layer05` | 63 | 36 | 9859.4 | 1.921 | 2 | 7 | 0.00433 | `[0.00308, 0.00553]` |
| `visit_10_L0_layer10` | 63 | 42 | 9868.5 | 2.086 | 2 | 9 | 0.41943 | `[0.33240, 0.48203]` |
| `visit_15_L0_layer15` | 63 | 59 | 9474.5 | 2.283 | 4 | 18 | 5.92870 | `[4.58449, 6.71557]` |
| `visit_21_L0_layer21` | 63 | 54 | 9706.0 | 2.228 | 4 | 15 | 2.68581 | `[1.47913, 3.77390]` |
| **`loop0_exit` (post-norm)** | **63** | **57** | **9635.3** | **2.102** | **3** | **16** | **0.01270** | **`[0.00809, 0.01830]`** |
| `visit_22_L1_layer00` | 63 | 58 | 9398.7 | 2.121 | 4 | 17 | 0.04917 | `[0.03493, 0.06235]` |
| `visit_27_L1_layer05` | 63 | 63 | 9333.6 | 2.283 | 5 | 19 | 0.05048 | `[0.03965, 0.05830]` |
| `visit_32_L1_layer10` | 63 | 63 | 6479.9 | 2.468 | 6 | 24 | 0.11045 | `[0.08341, 0.13551]` |
| `visit_37_L1_layer15` | 63 | 63 | 3784.2 | **3.768** | 13 | 33 | 6.50925 | `[3.92916, 9.28858]` |
| `visit_43_L1_layer21` | 63 | 63 | 7383.2 | 3.309 | 13 | 32 | 308.38371 | `[214.32483, 399.23385]` |
| **`loop1_exit` / `final_norm`** | **63** | **63** | **6773.3** | **3.344** | **13** | **31** | **13.72825** | **`[8.67197, 18.56355]`** |

### 3.3 Cross-Loop Schur Dark Variance & 44-Visit Trajectory Support (Both Checkpoints)

| Intrinsic Calibration Quantity | Cohort 1 (`nanbeige-4.2-3b-npu`) | Cohort 2 (`nanbeige43-3b-bf16`) | Structural Finding |
|---|---:|---:|---|
| Loop-0 exit readout var $V_{00}$ | `0.00935` | `0.01270` | Answer contrast barely excited at Loop-0 exit |
| Loop-1 exit readout var $V_{11}$ | `6.59243` (`705×` $V_{00}$) | `13.72825` (`1081×` $V_{00}$) | Loop 1 amplifies answer readout by `~10^3×` |
| **Schur dark variance $S_{\text{dark}}^{\text{L0}\to\text{L1}}$** | **`5.01121`** (`CI95 [3.731, 6.070]`) | **`9.43235`** (`CI95 [6.813, 11.847]`) | Strict $\mathrm{GL}_{3072}$ invariant (`rel err <= 1.2e-14`) |
| **Dark revision fraction $f_{\text{dark}} = S_{\text{dark}}/V_{11}$** | **`76.01%`** | **`68.71%`** | Loop 1 synthesizes ~69–76% of answer variance |
| 44-visit trajectory cov $\hat{\Sigma}_Z$: $k_{\text{supp}}$ / $d_{\text{eff}}^{\text{PR}}$ / $d_{99}$ | `6` / `1.076` / `3` ($\kappa = 678.4$) | `6` / `1.076` / `3` ($\kappa = 900.4$) | Nearly identical low-dim projected trajectory across models |

---

## 4. Layer 1 Audit: Exact $\mathrm{GL}_{3072}$ Invariance vs. Euclidean & Ridge Breakdown

Applying a genuinely non-orthogonal block-$\mathrm{GL}_{3072}$ shear+scale gauge ($768$ anisotropic $4\times 4$ blocks with singular scale ratios $16\times$ and off-diagonal shears $\pm 1.0\text{--}1.5$, exact $G^{-1}$ to $< 10^{-13}$) simultaneously to all calibration and sealed eval visits (`h' = G h`, `r' = G^{-T} r`), plus an independent orthogonal $O(3072)$ sham $Q$:

| Measurement Family | Metric | Cohort 1 (`4.2-NPU`, `n = 96`) | Cohort 2 (`4.3-BF16`, `n = 64`) | Contract Status |
|---|---|---:|---:|---|
| **Intrinsic (Proven)** | `intr_margin_z` max rel err | `3.20e-12` | `9.39e-13` | **INVARIANT** |
| **Intrinsic (Proven)** | `intr_traj_maha_44` max rel err | `8.79e-14` | `7.67e-14` | **INVARIANT** |
| **Intrinsic (Proven)** | `intr_combined` max rel err | `2.50e-12` | `3.39e-13` | **INVARIANT** |
| **Intrinsic (Proven)** | `schur_cross_loop_dark_var` rel err | `5.49e-15` | `1.19e-14` | **INVARIANT** |
| **Orthogonal Sham** | `O(3072)` `intr_combined` max rel err | `1.83e-13` | `3.25e-14` | **ZERO SHAM DRIFT** |
| **Euclidean (Broken)** | `eucl_exit_norm` med / max rel err | **`2.646`** / `2.665` | **`2.583`** / `2.617` | **FAILS $\mathrm{GL}_{3072}$** |
| **Euclidean (Broken)** | `eucl_loop_delta` med / max rel err | **`2.641`** / `2.661` | **`2.580`** / `2.610` | **FAILS $\mathrm{GL}_{3072}$** |
| **Euclidean (Broken)** | `eucl_loop_cos` med / max abs drift | `0.0025` / `0.0182` | `0.0087` / `0.0188` | **FAILS $\mathrm{GL}_{3072}$** |
| **Ad Hoc Ridge (FC-1)** | $r^\top(\hat{\Sigma}+0.1 I)r$ med / max rel err | **`0.1990`** / `0.1990` | **`0.1292`** / `0.1292` | **REJECTED (FC-1)** |

---

## 5. Layer 3 Audit: Sealed-Root Empirical Reliability, Selective Risk, Calibration & Latency

All predictors below were frozen strictly before opening sealed eval labels (`mature_intrinsic_observer.py`). Checkpoints are reported **strictly separately**.

### 5.1 Cohort 1 (`nanbeige-4.2-3b-npu`, `n = 96`, Full-Coverage Risk = `34.38%`)

| Predictor | Family | AUROC (All) | Arith | Logic | State | AURC $\downarrow$ | R@50% | R@60% | R@70% | R@80% | R@90% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`conf_p_top1`** | Output Conf | **0.7350** | 0.686 | **0.788** | 0.829 | **0.1694** | 0.208 | **0.207** | 0.254 | **0.299** | 0.337 |
| **`intr_margin_z`** | Intrinsic | 0.7321 | 0.686 | 0.766 | **0.838** | 0.1759 | 0.208 | 0.224 | 0.239 | **0.299** | 0.326 |
| `conf_margin_top12` | Output Conf | 0.7304 | 0.679 | 0.775 | 0.831 | 0.1738 | 0.208 | 0.224 | **0.224** | 0.325 | **0.314** |
| `conf_margin_tf` | Output Conf | 0.7278 | 0.682 | 0.775 | 0.831 | 0.1769 | 0.208 | 0.224 | **0.224** | 0.325 | **0.314** |
| `conf_neg_entropy` | Output Conf | 0.7133 | 0.677 | 0.771 | 0.829 | 0.1776 | **0.167** | 0.241 | 0.299 | 0.312 | 0.337 |
| **`intr_combined`** *(prereg)* | Intrinsic | 0.6946 | 0.577 | 0.745 | 0.787 | 0.1956 | 0.188 | 0.241 | 0.269 | 0.325 | 0.337 |
| `intr_late_agree` | Intrinsic | 0.5984 | 0.534 | 0.545 | 0.725 | 0.2274 | 0.250 | 0.276 | 0.284 | 0.312 | 0.360 |
| `eucl_loop_cos_can` | Euclidean | 0.5734 | 0.827 | 0.545 | 0.517 | 0.2747 | 0.271 | 0.328 | 0.343 | 0.338 | 0.360 |
| `eucl_loop_cos_gauged` | Euclidean ($\mathrm{GL}$) | 0.5633 | 0.855 | 0.571 | 0.421 | 0.2663 | 0.354 | 0.310 | 0.313 | 0.351 | 0.349 |
| `eucl_neg_loop_delta_can` | Euclidean | 0.5185 | 0.723 | 0.589 | 0.575 | 0.3184 | 0.354 | 0.345 | 0.343 | 0.325 | 0.314 |
| `eucl_neg_exit_norm_can` | Euclidean | 0.5137 | 0.709 | 0.597 | 0.575 | 0.3224 | 0.333 | 0.362 | 0.328 | 0.338 | 0.314 |
| `intr_loop_consensus` | Intrinsic | 0.4892 | 0.582 | 0.498 | 0.308 | 0.2818 | 0.354 | 0.379 | 0.403 | 0.403 | 0.372 |
| `intr_recurrent_only` | Intrinsic | 0.4425 | 0.527 | 0.398 | 0.275 | 0.3181 | 0.417 | 0.414 | 0.433 | 0.390 | 0.360 |
| `intr_neg_schur_innov` *(sign-inv!)* | Intrinsic | 0.3040 | 0.400 | 0.234 | 0.258 | 0.4592 | 0.438 | 0.466 | 0.448 | 0.416 | 0.384 |
| `intr_neg_traj_maha` *(sign-inv!)* | Intrinsic | 0.2703 | 0.282 | 0.277 | 0.246 | 0.4812 | 0.500 | 0.483 | 0.448 | 0.403 | 0.384 |

### 5.2 Cohort 2 (`nanbeige43-3b-bf16`, `n = 64`, Full-Coverage Risk = `29.69%`)

| Predictor | Family | AUROC (All) | Arith | Logic | State | AURC $\downarrow$ | R@50% | R@60% | R@70% | R@80% | R@90% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`intr_late_agree`** | Intrinsic | **0.7731** | **0.683** | 0.722 | **0.921** | **0.1233** | **0.062** | **0.132** | 0.222 | 0.294 | 0.293 |
| **`intr_combined`** *(prereg)* | Intrinsic | 0.7485 | **0.683** | 0.709 | 0.895 | 0.1319 | 0.125 | 0.184 | 0.222 | 0.255 | 0.293 |
| `eucl_loop_cos_can` | Euclidean | 0.7310 | 0.635 | 0.632 | 0.553 | 0.1567 | **0.062** | 0.184 | 0.244 | 0.255 | 0.276 |
| `eucl_loop_cos_gauged` *(drifts!)* | Euclidean ($\mathrm{GL}$) | 0.7088 | 0.615 | 0.632 | 0.395 | 0.1741 | 0.125 | 0.184 | 0.222 | 0.255 | 0.276 |
| `eucl_neg_loop_delta_can` | Euclidean | 0.7170 | 0.663 | 0.581 | 0.447 | 0.1773 | 0.125 | **0.132** | **0.200** | 0.294 | 0.293 |
| `eucl_neg_exit_norm_can` | Euclidean | 0.7123 | 0.683 | 0.556 | 0.447 | 0.1802 | 0.125 | 0.158 | **0.200** | 0.275 | 0.293 |
| `intr_margin_z` | Intrinsic | 0.6713 | 0.654 | **0.803** | **0.921** | 0.1839 | 0.188 | 0.211 | 0.222 | **0.216** | 0.293 |
| `intr_recurrent_only` | Intrinsic | 0.6678 | 0.404 | 0.701 | 0.842 | 0.1646 | 0.250 | 0.237 | 0.244 | 0.275 | 0.310 |
| `conf_margin_tf` | Output Conf | 0.6579 | 0.649 | 0.778 | 0.895 | 0.1899 | 0.188 | 0.263 | 0.222 | **0.216** | **0.276** |
| `intr_loop_consensus` | Intrinsic | 0.6386 | 0.356 | 0.786 | 0.684 | 0.1714 | 0.219 | 0.263 | 0.267 | 0.294 | 0.328 |
| `conf_neg_entropy` | Output Conf | 0.6035 | 0.654 | 0.709 | 0.895 | 0.2221 | 0.219 | 0.263 | 0.267 | 0.255 | **0.276** |
| `conf_p_top1` | Output Conf | 0.6012 | 0.654 | 0.735 | 0.842 | 0.2219 | 0.250 | 0.263 | 0.267 | 0.235 | **0.276** |
| `conf_margin_top12` | Output Conf | 0.6012 | 0.630 | 0.782 | 0.789 | 0.2295 | 0.219 | 0.263 | 0.222 | 0.235 | 0.293 |
| `intr_neg_schur_innov` *(sign-inv!)* | Intrinsic | 0.4585 | 0.490 | 0.419 | 0.579 | 0.3201 | 0.281 | 0.289 | 0.333 | 0.314 | 0.293 |
| `intr_neg_traj_maha` *(sign-inv!)* | Intrinsic | 0.3205 | 0.413 | 0.333 | 0.316 | 0.3716 | 0.406 | 0.421 | 0.356 | 0.373 | 0.328 |

### 5.3 Paired Reliability, Calibration (Brier/ECE), Latency & Mechanistic Findings

| Paired / Calibration / Latency Metric | Cohort 1 (`nanbeige-4.2-3b-npu`, `n = 96`) | Cohort 2 (`nanbeige43-3b-bf16`, `n = 64`) |
|---|---|---|
| Paired `intr_combined` vs `conf_margin_tf`: $\Delta\text{AUROC}$ (boot mean, CI95) | `-0.0331` (`[-0.0880, +0.0160]`) | `+0.0911` (`[-0.0176, +0.2035]`) |
| Paired `intr_combined` vs `conf_margin_tf`: $\Delta\text{AURC}$ reduction CI95 (+ better) | `[-0.0569, +0.0156]` (null) | **`[+0.0069, +0.1201]`** (strictly positive!) |
| Paired risk reduction @70% cov (`only_intr` vs `only_conf` errors caught) | `-4.48 pp` (`1` vs `4` errors) | `0.00 pp` (`2` vs `2` errors) |
| Paired risk reduction @80% cov (`only_intr` vs `only_conf` errors caught) | `0.00 pp` (`2` vs `2` errors) | `-3.92 pp` (`3` vs `5` errors) |
| `output_binary_prob` Brier / 10-bin ECE | `0.2311` / `0.1764` | `0.2179` / `0.2040` |
| `output_full_vocab_p1` Brier / 10-bin ECE | `0.2222` / `0.1732` | `0.2205` / `0.1440` |
| `intrinsic_loop_attenuated_prob` Brier / 10-bin ECE | `0.2051` / `0.0884` | `0.1854` / `0.0682` |
| **`sham_permuted_loop_prob` (matched sham) Brier / ECE** | **`0.2098` / `0.0709`** | **`0.1970` / `0.0637`** |
| Model load / cal prefill / eval prefill wall time | `15.27s` / `88.04s` / `66.57s` | `33.12s` / `148.98s` / `175.39s` |
| Prefill latency vs. Intrinsic observer overhead (`ms/root`) | `693.45` ms vs. **`53.02` ms** (`+7.6%`) | `2740.44` ms vs. **`64.08` ms** (`+2.3%`) |

**Three High-Signal Empirical & Mechanistic Diagnostics (Explicitly Labeled Post-Hoc Where Applicable):**
1. **Preregistered Sign Inversion of `-traj_maha` & `-schur_innov` (Replicated on Both Checkpoints!):** Both `-traj_maha` (`AUROC 0.2703` on C1, `0.3205` on C2) and `-schur_innov` (`0.3040` on C1, `0.4585` on C2) are strongly *below* `0.50` — meaning **larger** 44-visit trajectory Mahalanobis distance (`+traj_maha`: `0.7297` on C1, `0.6795` on C2) and **larger** Schur Loop-1 innovation (`+schur_innov`: `0.6960` on C1, `0.5415` on C2) predict *correctness*, NOT errors! Because the balanced calibration mean $\mu_Z$ sits near the neutral `True`/`False` decision boundary, confident/correct computations travel *far* from $\mu_Z$ during Loop 1 (`f_dark = 69–76%`), whereas ambiguous prompts stall near $\mu_Z$. We deliberately preserved the preregistered negative sign (zero p-hacking), which pulled `intr_combined` downward on Cohort 1.
2. **Coordinate-Fragile Euclidean Diagnostics vs. Invariant Late-Loop Agreement on Cohort 2:** On `nanbeige43-3b-bf16`, canonical `eucl_loop_cos_can` appears strong (`AUROC 0.7310`, `R50 6.2%`), yet under a legal $\mathrm{GL}_{3072}$ change of basis its `state_tracking` AUROC drops from `0.553` to `0.395` and its 50%-coverage risk **doubles** (`6.2% → 12.5%`). By contrast, strictly $\mathrm{GL}_{3072}$-invariant `intr_late_agree` (sign stability across visits `36..43`) achieves **AUROC `0.7731`** (`AURC 0.1233`, `R50 6.2%`) with drift $\le 3.39\times 10^{-13}$.
3. **Matched-Sham Control Prevents Calibration Overclaiming:** Naive inspection of `intrinsic_loop_attenuated_prob` shows an apparent `10–14 pp` ECE drop on both cohorts (`0.176 → 0.088` on C1; `0.204 → 0.068` on C2). The matched independent permuted-loop sham immediately exposes that generic confidence-attenuation shrinkage achieves equal-or-better ECE (`0.0709` on C1; `0.0637` on C2), rightly blocking any overclaim of calibration lift.

---

## 6. Mathematical Multi-Step Enclosure Limits, Lean 4 Proofs & Live Perturbation Audit

### 6.1 Lean 4 Formalization (`formal/MatureEnclosureTheory.lean`)
Compiled cleanly with `lean -DwarningAsError=true` (`LEAN_EXIT=0`, **10/10 kernel-checked theorems**, **zero `sorry`**, standard Lean kernel axioms only):
1. `scalarTube_closed_form` & `scalar_lipschitz_recurrence_closed_form`: exact closed form $r_k = \frac{1}{2} H \rho^2 \sum_{j=0}^{k-1} L^{k-1+j}$.
2. `scalar_lipschitz_exponential_lower_bound`: proves $2 r_{k+1} \ge H \rho^2 L^{2k}$ — explaining why step-by-step scalar Lipschitz bounds explode exponentially over 44 native visits (even $L = 1.25 \implies 1.25^{86} > 2.1\times 10^8$).
3. `cx_nonnormal_transient_amplification_gap`: constructive nilpotent counterexample $J = \begin{pmatrix}0 & K \\ 0 & 0\end{pmatrix}$ where $\|J\| = K$ yet $J^2 = 0$, proving scalar step-by-step bounds fail even when 2-step sensitivity is identically zero.
4. `composite_term_tightens_scalar` & `enclosure_radius_ceiling_forces_unknown`: proves composite sensitivity strictly dominates scalar recursion, yet **even the tightest quadratic enclosure forces `UNKNOWN`** whenever $\rho \ge \rho^* := 2(g_{\text{lin}} - \tau)/H_{\text{eff}}$.
5. `projected_visit_trajectory_exact_invariant` & `schur_cross_loop_dark_nonneg`: proves bit-exact $\mathrm{GL}_d$ invariance of $Z(x) \in \mathbb{R}^{44}$ and exact cleared-denominator nonnegativity $V_{00} V_{11} - V_{01}^2 \ge 0$ via Lagrange's identity.
6. `local_stability_does_not_imply_semantic_correctness`: proves for **every** stability radius $\rho > 0$ and **every** certified margin $\gamma > 0$, there exists a strictly locally stable, coordinate-invariant model with `pred != gold`.
7. `verifyGaugeWhir03Cert_sound`: soundness of the decidable `GAUGE-WHIR-03` projected measurement checker.

### 6.2 Live Empirical Loop-1 Perturbation Audit (Cohort 1 NPU, `n = 8` Calibration Roots)
Injecting read-only relative perturbations $\varepsilon_{\text{rel}} \in \{10^{-3}, 10^{-2}, 5\times 10^{-2}\}$ along the top calibration-supported PC at `loop_entry(loop=1)` on `nanbeige-4.2-3b-npu` (`35.96 s` wall time, zero weight edits):
- **Non-linear tangent saturation confirmed directly:** median linearity ratio $\| \Delta h(10^{-2}) \| / (10 \| \Delta h(10^{-3}) \|) = \mathbf{0.1063}$, and $\| \Delta h(5\times 10^{-2}) \| / (5 \| \Delta h(10^{-2}) \|) = \mathbf{0.3316}$ (ideal linear regime = `1.0`), driven by Q4_1 quantization floor + RMSNorm saturation (`median_output_gain_at_1e2 = 0.0`, `0/8` sign flips at $\varepsilon = 0.05$).
- **Formal worst-case enclosure status:** **100% `UNKNOWN`** at $\varepsilon \ge 10^{-2}$, directly matching Lean Theorems 3 & 6. We retain `UNKNOWN` wherever enclosure or margin bounds are insufficient.

---

## 7. Official EvalMath Independent-Unit Preflights ($n \ge 59$, Zero Pooling)

All four official `evalmath_preflight.py --strict --report` verdicts (independent unit = `sealed_fresh_task_root`, never pooling visits, arms, or checkpoints):

| Preflight File | Checkpoint | Independent Roots $n$ | Order Stat Rank | Mean Pilot Effect | Upper Sham Quantile | Verdict |
|---|---|---:|---:|---:|---:|---|
| `evalmath_c1_invariance_output.json` | `nanbeige-4.2-3b-npu` | 96 | 95 | `1.0000` | `0.0000` | **`READY_FOR_CONFIRMATION`** |
| `evalmath_c2_invariance_output.json` | `nanbeige43-3b-bf16` | 64 | 64 | `1.0000` | `0.0000` | **`READY_FOR_CONFIRMATION`** |
| `evalmath_c1_reliability_output.json` | `nanbeige-4.2-3b-npu` | 96 | 95 | `0.0260` | `0.3970` | **`TARGET_BELOW_EFFECT_FLOOR` (`BLOCKED`)** |
| `evalmath_c2_reliability_output.json` | `nanbeige43-3b-bf16` | 64 | 64 | `0.0325` | `0.4324` | **`TARGET_BELOW_EFFECT_FLOOR` (`BLOCKED`)** |

---

## 8. Exported `GAUGE-WHIR-03` Measurement Contract & Verification Summary

- **Contract Specification:** [`GAUGE_WHIR_03_CONTRACT.md`](GAUGE_WHIR_03_CONTRACT.md) and [`gauge_whir_03_measurement_contract.json`](gauge_whir_03_measurement_contract.json) (`gauge-whir-03/measurement-contract/v1`, extending `GAUGE-WHIR-02 @ 3be3bbc5`, `zero_knowledge: false`, Goldilocks `p = 2^64 - 2^32 + 1`, `p3-whir` + LogUp, 6 degree-$\le 2$ projected contravariant/Schur/$LDL^\top$ gadgets avoiding $3072\times 3072$ matrix circuits).
- **Independent CPU Vector Verification (`whir_03_vectors.py` → `whir_03_vectors_results.json`):** **`18/18` vectors matched** (`2` valid, `12` fail-closed `REJECT_*`, `4` fail-closed `UNKNOWN_*`; `all_16_mandatory_covered: true`).
- **Explicit Non-Claim:** This deliverable specifies and vector-tests the `GAUGE-WHIR-03` statement contract **only**; it makes **zero** end-to-end Rust/WHIR-03 proving, proof-size, or cryptographic verifier-latency claims.
- **Reproducibility & Verification:** Verified locally via `lean -DwarningAsError=true formal/MatureEnclosureTheory.lean`, `python -B -m unittest discover -s . -p "test_*.py" -v`, `make_receipt.py` (`receipt.json`, `SHA256SUMS`), and Git blob parity checks (see [`CROSS_REFERENCES.json`](CROSS_REFERENCES.json) and [`receipt.json`](receipt.json)).
