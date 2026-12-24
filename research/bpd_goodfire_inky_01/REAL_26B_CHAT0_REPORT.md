# `BPD-GOODFIRE-INKY-01` — Live Official `26.4B` In-Distribution (`Thinking effort level: 0`) Report

**Campaign:** `BPD-GOODFIRE-INKY-01` (`research/bpd-goodfire-inky-01`)  
**Date:** `2026-12-24`  
**Evidence Class (`EvalMath CLV-01`):** `live_official_26b_phase12_dev_readonly` (Official `chat_template.jinja`, `Thinking effort level: 0`)  
**Overall Verdict (`MAM-01` Non-Compensatory Gate):** **`HOLD_CONF_SPLIT_SEALED`** (`7/7` official `EvalMath@98008b65 --strict --report` lanes `exit=2 / BLOCKED` at `n = 80 >= 59` with exact 95/95 sham quantiles; `splits/conf_split_sealed.jsonl` `n = 80` **STRICTLY UNOPENED**)  
**Compute & Storage Receipt:** CPU-only (`peak_cuda_mib = 0.0`; `0` active `vramorama` leases disturbed; `$0.00` paid compute; `0` unqualified quantization; `0` deletions), executed via zero-commit `DirectSafetensorsReader` dual-arm layer-first streaming (`5,323.72 s` = `88.7 min` for all `480` `cal + dev` prompts across Stock & QK-Neurons simultaneously) from exact SHA-256-verified local official shards.

---

## 1. Executive Summary & Resolution of the Raw-Prompt Confound

The companion report [REAL_26B_REPORT.md](REAL_26B_REPORT.md) evaluated `thinkingmachines/Inkling-2-Mini@5703cc20` vs. `Goodfire/Inkling-2-Mini-QK-Neurons@272377ff` using **raw bare completion prompts** (`pos -1` `'Answer: '` and `pos -2` `'Answer:'`), where Stock achieved only `57.5%` option-restricted clean accuracy (`28.7%` full-vocab top-1) because `Inkling-2-Mini` is an instruction-tuned conversational checkpoint (`base_model: Inkling-2-Mini-Base`). That left a critical scientific question open:

> *Were QK-Neurons' behavioral regressions (`-7.5 pp` clean, `-13.75 pp` paraphrase, `KL = 0.2434`), readout losses, and selective-reliability failures merely an out-of-distribution artifact of raw non-chat prompting?*

To settle this cleanly, we qualified Inkling-2-Mini's official `chat_template.jinja` (`Thinking effort level: 0` system message, direct `<|im_start|>assistant\n` boundary) on 4 readout-blind `cal` roots (lifting Stock full-vocab exact top-1 from `0/4` raw to **`4/4`** chat-0), then executed the complete paired `26.4B` Phase 1 & Phase 2 evaluation (`run_26b_phase12.py --chat-wrap`) across all `480` `cal + dev` prompts and all `48` logical visits (`v0..v47`).

**Verdict: Bringing `Inkling-2-Mini` in-distribution DOES NOT rescue Goodfire QK-Neurons — it sharpens and strengthens the negative result across every primary axis:**

1. **Stock competence jumps `+16.25 pp` (`57.5% -> 73.75%`, `0%` prose leakage), while QK-Neurons' regression MORE THAN DOUBLES (`-7.50 pp -> -17.50 pp`, `p = 0.0013`):**
   - Clean `A`: Stock **`59/80` (`73.75%`)** vs. QK-Neurons **`45/80` (`56.25%`)** -> **`-17.50 pp`** (discordant `2–16`, exact McNemar **`p = 0.00131`**), with `full_vocab_clean_a_acc` identically `73.75%` vs. `56.25%`.
   - Flip `B`: Stock **`61/80` (`76.25%`)** vs. QK-Neurons **`48/80` (`60.00%`)** -> **`-16.25 pp`** (discordant `1–14`, **`p = 0.000977`**).
   - Flip-Pair Joint `A & B`: Stock **`50/80` (`62.50%`)** vs. QK-Neurons **`39/80` (`48.75%`)** -> **`-13.75 pp`** (discordant **`0–11` — zero QK-only wins!**, **`p = 0.000977`**).
   - Paraphrase Joint `A & A_var`: Stock **`48/80` (`60.00%`)** vs. QK-Neurons **`39/80` (`48.75%`)** -> **`-11.25 pp`** (discordant `4–13`, **`p = 0.0490`**).
   - Option-space `Stock -> QK` KL rose from `0.2434` (raw) to **`0.26293`** (chat-0; option & full-vocab top-1 agreement **`75.83%`**).
   - `factual` reached **`100% / 100% / 100%`** (`20/20` on `A`, `B`, `A_var`) on BOTH models, proving the chat-0 interface works cleanly — while `numeric_register` (`state_tracking`) collapsed from Stock **`8/10` (`80%`)** to QK **`1/10` (`10%`)** on clean `A`, `logic` fell `-20 pp` (`75% -> 55%`), and `annotation` fell `-25 pp` (`50% -> 25%`, untagged distractor picks `10 -> 15/20`).
2. **Unified `n = 80` OOF Readout — `qk_sparse_neurons` loses to Stock AND `sham_rand_sparse_relu` (`-16.25 pp`):**
   - Across all `80` independent `dev` roots (strict nested root-grouped 5-fold CV over all 48 visits), `qk_sparse_neurons` scored **`44.17%`** (`inter` 3-prompt root mean; `25.0%` paraphrase, `20.0%` `state_tracking`) vs. `stock_qk_dense` **`54.58%`** (`-10.42 pp`), `stock_resid` **`57.92%`** (`-13.75 pp`), and equal-sparsity `sham_rand_sparse_relu` **`60.42%`** (`-16.25 pp`). On `gold` labels, `qk_sparse_neurons` (`62.08%`) likewise trailed `stock_resid` (`73.33%`), `sham_rand_sparse_relu` (`72.08%`), and `stock_qk_dense` (`71.67%`).
3. **Exploratory H1 (`d_2027`/Pass-Clock Debiasing) gives a real `+5.00 pp` lift — still short of Stock and `BLOCKED` by `EvalMath`:**
   - Projecting out the `cal`-fitted pass-clock (`d_2027` + pass indicator) from `qk_sparse_neurons` lifted `inter` 3-prompt OOF accuracy **`44.17% -> 49.17%` (`+5.00 pp`)** (`state_tracking 20.0% -> 30.0%`, `annotation 50.0% -> 60.0%`, paraphrase `25.0% -> 33.75%`) and `gold` **`62.08% -> 65.00%` (`+2.92 pp`)**, validating the directional H1 hypothesis from our static weight audit — yet it still trailed `stock_qk_dense` (`54.58%`) and returned `EvalMath BLOCKED / TARGET_BELOW_EFFECT_FLOOR`.
4. **In-Distribution Output Confidence Crushes Every Internal Observer (`AUROC 0.9215`, `0/48` Errors at 60% Coverage):**
   - Once in-distribution, Stock's plain output uncertainty is extraordinarily strong: `conf_opt_p_top1` (**AUROC `0.9215`**, **AURC `0.0507`**, **`0/48` (`0.0%`) errors at 60% coverage**, `CP95 [0.0, 4.5%]`) and `conf_full_neg_entropy` (**AUROC `0.9189`**, **Brier `0.1144`**, `0/48` at 60%) dramatically outperform every internal observer (`bpd_resid_maha_v41 0.5884`, `bpd_loop_cos_v29_v41 0.1096`, `qk_probe_margin 0.7222`) and hurt when combined (`combo_conf_plus_qk` drops to `0.8783`, `4/48` errors at 60%).
   - On QK-Neurons, plain `conf_opt_margin`/`conf_full_margin` achieved **AUROC `0.8653`, AURC `0.0936`, `R@60% = 8.33%` (`4/48`)**, while `qk_probe_margin` fell below chance (**AUROC `0.4628`** < `sham_perm_qk_only 0.4978`) and **`combo_conf_plus_qk` (`0.7195`, Brier `0.2008`, `R@60% 16.67%`) lost to `sham_perm_combo` (`0.7775`, Brier `0.1804`, `R@60% 14.58%`)**.
5. **Paraphrase-Flip Behavioral Coupling & Cross-Pass Multiplexing Replicate Under Chat-0:**
   - `stock_resid_v41` paraphrase drift predicted Stock behavioral flips (`25/80`) with **`Spearman ρ = -0.6452, p < 1e-10, AUROC = 0.9018`** (`all48` `ρ = -0.3638, p = 0.0009, AUROC = 0.7265`), whereas `qk_sparse_all48` drift (`ρ = -0.1407, p = 0.2131`) and Pass-3 active-support Jaccard (`ρ = +0.0567, p = 0.6171`) remained statistically uncoupled from QK's `28/80` paraphrase flips.
   - Same-physical-layer QK active-neuron Jaccard across `L6..L17` remained strongly multiplexed (`P1–P2 = 0.3140`, `L06 = 0.0811`; `P2–P3 = 0.1921`, `L17 = 0.1674`; `P1–P3 = 0.0899`, `L06 = 0.0441`), vs. Stock dense Q/K cosine `0.7659 / 0.6774 / 0.5074`.
   - Key sparsity again exceeded `7%` (`k_mean_rate = 7.79%`, **`34/48` visits > `7%`**, peaking `12.42%` at `L05` and `12.59%` at `L23`; `q_mean_rate = 4.91%`, `0/48 > 7%`), with **`0.00%` all-zero sparse-vector dropout** across all 48 visits.

---

## 2. Side-by-Side Comparison: Raw Completion (`ca2d6738`) vs. Official `Thinking effort level: 0` (This Study)

| Axis (`dev`, `n = 80` independent roots) | Raw Completion `pos -1` ([REAL_26B_REPORT.md](REAL_26B_REPORT.md)) | Official Chat-0 (`Thinking effort level: 0`) (This Study) | Scientific Implication |
|---|---|---|---|
| Stock Clean `A` (Option / Full-Vocab Top-1) | `57.50% / 28.75%` (`46/80`) | **`73.75% / 73.75%` (`59/80`)** | Official chat-0 eliminates format/prose leakage (`+45 pp` full-vocab top-1!) |
| QK-Neurons Clean `A` (Option / Full-Vocab) | `50.00% / 25.00%` (`40/80`) | **`56.25% / 56.25%` (`45/80`)** | QK recovers much less competence than Stock |
| Clean `A` Paired Drop (`QK − Stock`, McNemar) | `-7.50 pp` (`8–14`, `p = 0.286`) | **`-17.50 pp` (`2–16`, `p = 0.00131`)** | **Regression more than doubles when Stock is in-distribution!** |
| Flip-Pair `A & B` (`Stock -> QK`, McNemar) | `38.75% -> 31.25%` (`-7.50 pp`) | **`62.50% -> 48.75%` (`-13.75 pp`, `0–11`, `p = 0.00098`)** | Zero QK-only flip-pair wins vs. `11` Stock-only wins |
| `factual` (`A / B / A_var`, Stock vs QK) | `45/50/50%` vs `45/50/50%` | **`100/100/100%` vs `100/100/100%`** | Cleanly confirms chat-0 validity and intact factual recall |
| `Stock -> QK` Mean KL / Top-1 Agree | `0.2434` / `73.33%` | **`0.26293` / `75.83%`** | Large short-boundary KL persists in-distribution |
| Best Output Conf AUROC (Stock / QK `dev_var`) | `0.6348` / `0.6864` | **`0.9215` / `0.8653`** | Plain output confidence becomes near-optimal (`0/48` errors @ 60% on Stock!) |
| Internal Combo AUROC vs. `sham_perm_combo` (QK) | `0.5701` vs. `0.6009` (loses) | **`0.7195` vs. `0.7775` (loses)** | Passive internal features hurt selective risk in BOTH regimes |
| `stock_resid` vs `qk_sparse` Flip Coupling (`ρ`, `p`) | `-0.299 (p=0.007)` vs `-0.031 (p=0.785)` | **`-0.645 (p<1e-10)` vs `-0.141 (p=0.213)`** | Stock residual drift strongly tracks flips; QK-sparse does not |
| Mean Q / K Firing Rate (`>7%` visits / `zero_vec`) | `5.22% / 8.25%` (`40/48` / `0.00%`) | **`4.91% / 7.79%` (`34/48` / `0.00%`)** | Replicates K-sparsity hinge overshoot & `0%` dropout |
| Cross-Pass Jaccard `L6..L17` (`P1–P2 / P2–P3 / P1–P3`) | `0.151 / 0.265 / 0.076` | **`0.314 / 0.192 / 0.090`** | Phase-disjoint multiplexing persists across regimes |
| `EvalMath@98008b65 --strict` Lanes (`exit=2`) | `7/7 BLOCKED` (`2` at `n=40 < 59`) | **`7/7 BLOCKED` (ALL `7` at `n=80 >= 59`, exact 95/95 sham)** | Unanimous `HOLD_CONF_SPLIT_SEALED` |

---

## 3. Cryptographic Provenance, Parity & Trace Archive

| Check | Exact Value / Verification |
|---|---|
| Stock checkpoint | `thinkingmachines/Inkling-2-Mini@5703cc202c340ac1bfcaa761345d5fd4cfc1d21c` (`19,526,019,168 B`, full SHA-256 **`65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`**, header SHA-256 `4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2`, tokenizer SHA-256 `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6`) |
| Modified checkpoint | `Goodfire/Inkling-2-Mini-QK-Neurons@272377ffb77459d7a369b01a90b8f3e68657ed00` (`qk_neurons.safetensors` `956,707,376 B`, full SHA-256 **`a11dc8f0f66ef98c9e60aaa6fd549e503d0407eb69c5ce6f994f5a7aa8118f80`**, header SHA-256 `6619a1313b8e1d4b253d5ba5bdd8595a8f710c762255eedbf18f51cc738b686d`) |
| Runner parity (`test_01` & `test_02`) | Bit-exact `torch.equal` `NVFP4/MXFP8` dequantization; `< 1e-4` Stock, QK-Neurons & `forward_batch_layer_first` parity vs. `transformers 5.24.1`; `< 1e-5` `forward_dual_stock_and_qk_layer_first` shared-expert parity (`8/8` tests PASS) |
| Live `d_2027` outlier ratio (`|x_2027|/RMS`, Stock / QK) | `B1`: `3.98× / 3.58×` -> `P1`: **`17.45× / 18.89×`**, `P2`: **`24.24× / 23.56×`**, `P3`: **`19.44× / 19.43×`** -> `B4`: `10.02× / 10.46×` (signed `L17`: `+103.9 P1`, `+118.0 P2`, **`-44.4 P3`** cleanup!) |
| Raw `chat0` `cal + dev` trace archive (`> 100 MB`, HF-hosted) | [`AlephFunk/bpd-goodfire-inky-01-traces@7edc7faa`](https://huggingface.co/datasets/AlephFunk/bpd-goodfire-inky-01-traces/tree/7edc7faaac71664ab0e7777cc16ce6314c14de35/chat0_thinking_effort_0) (`977.24 MB`, `3` files; manifest: [HF_TRACE_MANIFEST_CHAT0.json](real_26b_phase12_artifacts/HF_TRACE_MANIFEST_CHAT0.json); `conf_split_sealed.jsonl` strictly excluded and unopened) |

---

## 4. Phase 1A — Behavioral Competence & Per-Family Breakdown (`dev`, `n = 80`)

| Arm | Clean `A` (`CP95`) | Flip `B` | Flip-Pair `A & B` (`CP95`) | Paraphrase `A_var` (`CP95`) | Joint `A & A_var` | Cond. Retain `A_var \| A` | Full-Vocab `A / A_var` | Raw Opt Brier / ECE | `annot` Untagged (`A/B/V` of `20`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock (`chat0`)** | **`59/80` (`73.75%`, `[62.7, 83.0]`)** | **`61/80` (`76.25%`)** | **`50/80` (`62.50%`, `[51.0, 73.1]`)** | **`61/80` (`76.25%`, `[65.4, 85.1]`)** | **`48/80` (`60.00%`)** | `81.36%` (`48/59`) | **`73.75% / 75.00%`** | **`0.1188 / 0.1081`** | `10 / 11 / 0` |
| **QK-Neurons (`chat0`)** | `45/80` (`56.25%`, `[44.7, 67.3]`) | `48/80` (`60.00%`) | `39/80` (`48.75%`, `[37.4, 60.2]`) | `56/80` (`70.00%`, `[58.7, 79.7]`) | `39/80` (`48.75%`) | `86.67%` (`39/45`) | `56.25% / 70.00%` | `0.1467 / 0.0848` | **`15 / 16 / 3`** |
| *Paired McNemar (`QK − Stock`)* | **`2–16` (`-17.50 pp`, `p = 0.00131`)** | **`1–14` (`-16.25 pp`, `p = 0.00098`)** | **`0–11` (`-13.75 pp`, `p = 0.00098`)** | `7–12` (`-6.25 pp`, `p = 0.359`) | **`4–13` (`-11.25 pp`, `p = 0.0490`)** | `+5.31 pp` *(smaller denom)* | — | — | — |

**Per-Family Breakdown (`A / B / A_var`, `n = 20` each):**
- `factual`: Stock **`20 / 20 / 20` (`100%`)** vs. QK **`20 / 20 / 20` (`100%`)** (exact tie).
- `logic`: Stock **`15 / 18 / 15` (`75% / 90% / 75%`)** vs. QK `11 / 15 / 12` (`55% / 75% / 60%`).
- `state_tracking`: Stock **`14 / 14 / 6` (`70% / 70% / 30%`)** vs. QK `9 / 9 / 8` (`45% / 45% / 40%`):
  - `numeric_register` (`n = 10`): Stock **`8 / 7 / 4`** vs. QK **`1 / 4 / 5`** (`-70 pp` on Clean `A`!).
  - `symbolic_swap` (`n = 10`): Stock `6 / 7 / 2` vs. QK `8 / 5 / 3`.
- `annotation`: Stock **`10 / 9 / 20` (`50% / 45% / 100%`)** vs. QK `5 / 4 / 16` (`25% / 20% / 80%`).

---

## 5. Phase 1B — Unified `n = 80` Nested Root-Grouped 5-Fold OOF Readout (All `48` Visits)

*(Best single visit `v*` selected strictly inside each outer training fold via inner 4-fold CV; zero root leakage. `LB` = `NDIF-P2-04` layer-blind unweighted plurality over all 48 visits; `perm` = label-permutation sham.)*

| Representation | Target | Fold `v*` | Clean `A` (`CP95`) | `3`-Prompt Root Mean | Flip-Pair `A&B` | Paraphrase | `LB` 3p | `perm` 3p | By-Family 3p (`log / st / fac / ann`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **`sham_rand_sparse_relu`** (`cal` `0.07`) | `inter` | `45` (×5) | **`60.0%`** `[48.4, 70.8]` | **`60.42%`** | **`47.50%`** | `43.75%` | `52.92%` | `31.25%` | `90.0 / 48.3 / 25.0 / 78.3%` |
| `stock_resid` | `inter` | `41` (×5) | `58.8%` `[47.2, 69.7]` | `57.92%` | `46.25%` | **`46.25%`** | `52.08%` | `34.17%` | `90.0 / 38.3 / 35.0 / 68.3%` |
| `stock_qk_dense` | `inter` | `43–47` | `55.0%` `[43.5, 66.2]` | `54.58%` | `43.75%` | `40.00%` | `48.33%` | `42.50%` | `88.3 / 36.7 / 26.7 / 66.7%` |
| `qk_resid` | `inter` | `41–42` | `53.8%` `[42.2, 65.0]` | `53.75%` | `37.50%` | `36.25%` | `50.42%` | `28.75%` | `90.0 / 35.0 / 31.7 / 58.3%` |
| `qk_dense_output` | `inter` | `34–47` | `47.5%` `[36.2, 59.0]` | `49.58%` | `33.75%` | `33.75%` | `50.00%` | `34.17%` | `88.3 / 33.3 / 26.7 / 50.0%` |
| **`qk_sparse_neurons`** | `inter` | `39–47` | `47.5%` `[36.2, 59.0]` | **`44.17%`** | `33.75%` | **`25.00%`** | `50.00%` | `34.58%` | `83.3 /` **`20.0`** `/ 23.3 / 50.0%` |
| **`qk_sparse_clock_debiased_h1`** | `inter` | `44–47` | `50.0%` `[38.6, 61.4]` | **`49.17%`** *(+5.0 pp)* | `33.75%` | **`33.75%`** | `51.25%` | `40.83%` | `85.0 /` **`30.0`** `/ 21.7 /` **`60.0%`** |
| **`stock_resid`** | `gold` | `44–45` | **`73.8%`** `[62.7, 83.0]` | **`73.33%`** | **`62.50%`** | **`62.50%`** | `63.75%` | `27.92%` | `88.3 / 48.3 / 93.3 / 63.3%` |
| `sham_rand_sparse_relu` | `gold` | `45–46` | `71.2%` `[60.1, 80.8]` | `72.08%` | `61.25%` | `57.50%` | `70.00%` | `27.50%` | `90.0 / 41.7 / 86.7 / 70.0%` |
| `stock_qk_dense` | `gold` | `45–46` | `70.0%` `[58.7, 79.7]` | `71.67%` | `58.75%` | `60.00%` | `62.92%` | `32.92%` | `88.3 / 38.3 / 88.3 / 71.7%` |
| `qk_resid` / `qk_dense_output` | `gold` | `41–47` | `70.0% / 71.2%` | `67.92% / 67.92%` | `58.75%` | `53.8 / 51.2%` | `55.8 / 55.0%` | `26.2 / 25.8%` | `83.3–85.0 / 50–52 / 87–92 / 45–50%` |
| **`qk_sparse_neurons`** | `gold` | `45–46` | `65.0%` `[53.5, 75.3]` | **`62.08%`** | `48.75%` | `43.75%` | `56.67%` | `36.67%` | `85.0 /` **`31.7`** `/ 78.3 / 53.3%` |
| **`qk_sparse_clock_debiased_h1`** | `gold` | `46` (×5) | `65.0%` `[53.5, 75.3]` | **`65.00%`** *(+2.9 pp)* | `52.50%` | `46.25%` | `60.00%` | `25.83%` | `88.3 /` **`41.7`** `/ 80.0 / 50.0%` |

---

## 6. Phase 1C — Selective Reliability & Calibration (`dev_var`, `n = 80`, Root-Grouped 5-Fold CV Platt)

| Arm (`n_err / 80`) & Predictor | AUROC ↑ | AURC ↓ | Cond. `R@60%` (`m=48`, `CP95`) | Uncond. `FA@60%` (`k/80`, `CP95`) | Cond. `R@80%` | Cal. Brier ↓ | Cal. ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock (`19/80`) — `conf_opt_p_top1`** | **`0.9215`** | **`0.0507`** | **`0.00%`** `[0.0, 7.4]` | **`0.00%` (`0/80`)** `[0.0, 4.5]` | `12.50%` | `0.1174` | `0.1642` |
| **Stock — `conf_full_neg_entropy`** | **`0.9189`** | **`0.0509`** | **`0.00%`** `[0.0, 7.4]` | **`0.00%` (`0/80`)** `[0.0, 4.5]` | **`10.94%`** | **`0.1144`** | `0.1399` |
| **Stock — `conf_opt_neg_entropy`** | **`0.9172`** | **`0.0513`** | **`0.00%`** `[0.0, 7.4]` | **`0.00%` (`0/80`)** `[0.0, 4.5]` | **`10.94%`** | **`0.1137`** | `0.1566` |
| Stock — `conf_opt_margin` / `conf_full_margin` | `0.9146` | `0.0520` | `0.00%` | `0.00%` (`0/80`) | `12.50%` | `0.1276 / 0.1213` | `0.0888 / 0.0986` |
| Stock — `bpd_resid_maha_v41` / `bpd_loop_cos_v29_v41` | `0.5884 / 0.1096` | `0.1844 / 0.4541` | `20.83% / 39.58%` | `12.50% / 23.75%` | `20.31% / 29.69%` | `0.1792 / 0.1308` | `0.1070 / 0.1219` |
| Stock — `qk_probe_margin` / `combo_conf_plus_qk` | `0.7222 / 0.8783` | `0.1275 / 0.0637` | `14.58% / 8.33%` | `8.75% / 5.00%` | `15.62% / 14.06%` | `0.1757 / 0.1384` | `0.1009 / 0.1024` |
| Stock — `sham_perm_qk_only` / `sham_perm_combo` | `0.4702 / 0.8102` | `0.1994 / 0.0794` | `29.17% / 10.42%` | `17.50% / 6.25%` | `29.69% / 18.75%` | `0.1869 / 0.1584` | `0.0459 / 0.1347` |
| **QK (`24/80`) — `conf_opt_margin` / `conf_full_margin`** | **`0.8653`** | **`0.0936`** | **`8.33%`** `[2.3, 20.0]` | **`5.00%` (`4/80`)** `[1.4, 12.3]` | **`21.88%`** | `0.1660 / 0.1611` | `0.1030 / 0.0918` |
| QK — `conf_opt_p_top1` / `conf_opt_neg_entropy` | `0.8482 / 0.8251` | `0.0989 / 0.1070` | `8.33% / 10.42%` | `5.00% / 6.25%` | `21.88% / 21.88%` | **`0.1585`** `/ 0.1730` | `0.1279 / 0.1376` |
| QK — `bpd_resid_maha_v41` / `bpd_loop_cos_v29_v41` | `0.5439 / 0.2604` | `0.2506 / 0.4463` | `31.25% / 43.75%` | `18.75% / 26.25%` | `28.12% / 34.38%` | `0.2147 / 0.1839` | `0.0323 / 0.1320` |
| QK — **`qk_probe_margin`** | **`0.4628`** | `0.2834` | `33.33%` | `20.00%` (`16/80`) | `34.38%` | `0.2155` | `0.0613` |
| QK — **`combo_conf_plus_qk`** | **`0.7195`** | `0.1573` | `16.67%` `[7.5, 30.2]` | `10.00%` (`8/80`) | `29.69%` | `0.2008` | `0.1467` |
| QK — `sham_perm_qk_only` / **`sham_perm_combo`** | `0.4978 /` **`0.7775`** | `0.2767 /` **`0.1271`** | `31.25% /` **`14.58%`** | `18.75% /` **`8.75%` (`7/80`)** | `31.25% /` **`25.00%`** | `0.2147 /` **`0.1804`** | `0.0405 / 0.1045` |

---

## 7. Phase 2 — Stability, Cross-Pass Multiplexing & Official `EvalMath@98008b65` Receipts

### 7.1 Representation Stability Across All `48` Visits (`dev`, `n = 80`)

| Representation (`all 48 visits`) | Benign `drift_var` ↓ | Benign `cos_var` ↑ | Flip `drift_flip` ↑ | `bounded_snr` ↑ | `zero_vec` (`A / var / flip`) | `jaccard_var` (`B1 / P1 / P2 / P3 / B4`) |
|---|---:|---:|---:|---:|---:|---|
| `stock_resid` | `0.1345` | `0.9592` | `0.0680` | `-0.4637` | `0.0 / 0.0 / 0.0%` | n/a |
| **`stock_qk_dense`** | **`0.1311`** | **`0.9607`** | `0.0592` | `-0.4830` | `0.0 / 0.0 / 0.0%` | n/a |
| `qk_resid` | `0.1378` | `0.9576` | `0.0579` | `-0.5287` | `0.0 / 0.0 / 0.0%` | n/a |
| `qk_dense_output` | `0.1349` | `0.9569` | `0.0532` | `-0.5408` | `0.0 / 0.0 / 0.0%` | n/a |
| **`qk_sparse_neurons`** | `0.1614` | **`0.9372`** | `0.0619` | `-0.5465` | **`0.0 / 0.0 / 0.0%`** | **`0.890 / 0.819 / 0.686 / 0.644 / 0.614`** |
| `qk_sparse_clock_debiased_h1` | `0.1851` | `0.9191` | `0.0715` | `-0.5321` | `0.0 / 0.0 / 0.0%` | n/a |
| `sham_rand_sparse_relu` (`cal` `0.07`) | `0.6752` | `0.1373` | `0.3986` | `-0.2784` | `2.08%` (`16.7%` in `B1`) | `0.203 / 0.051 / 0.065 / 0.125 / 0.232` |

### 7.2 Official Pinned `EvalMath@98008b65 --strict --report` Preflights (`7/7` Lanes, ALL `n = 80 >= 59`)

All 14 input/output JSON files are preserved in [real_26b_phase12_artifacts/](real_26b_phase12_artifacts/). Unlike the raw-completion `n = 40` subset lanes, **every single one of the 7 lanes here operates at `n = 80 >= 59` with exact 95/95 sham order-statistic floors (`upper_sham_quantile != None`)**:

| EvalMath Claim Lane (`n = 80`) | Exit | Gate | Verdict | Mean Pilot Effect | Pilot $\sigma$ | `sham_q` (95/95) | Compute Allocation |
|---|---:|---|---|---:|---:|---:|---|
| `inter_readout_qk_vs_stock_qk` | **`2`** | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | **`-0.1042`** | `0.3028` | `1.0000` | `REDESIGN_INTERVENTION` |
| `inter_readout_qk_vs_stock_resid` | **`2`** | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | **`-0.1375`** | `0.2938` | `1.0000` | `REDESIGN_INTERVENTION` |
| `benign_var_stability_cos_qk_vs_stock` | **`2`** | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | **`-0.0232`** | `0.0122` | `0.9166` | `REDESIGN_INTERVENTION` |
| `semantic_to_nuisance_snr_qk_vs_stock` | **`2`** | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | **`-0.0348`** | `0.0454` | `0.1716` | `REDESIGN_INTERVENTION` |
| `brier_combo_vs_conf_qk_arm` | **`2`** | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | **`-0.0347`** | `0.1017` | `0.2719` | `REDESIGN_INTERVENTION` |
| `behavior_delta_qk_vs_stock` | **`2`** | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | **`-0.1333`** | `0.2836` | `1.0000` | `REDESIGN_INTERVENTION` |
| `clock_debias_readout_delta_h1` | **`2`** | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | **`+0.0500`** | `0.2318` | `1.0000` | `REDESIGN_INTERVENTION` |

---

## 8. Reproducibility & Next-Step Recommendation

- **Exact Local Replay Command (CPU-only, `0 MiB` VRAM, from verified official shards):**
  ```bash
  python research/bpd_goodfire_inky_01/run_26b_phase12.py \
    --model-dir <official_5703cc20_dir> \
    --trace-dir <trace_cache_dir> \
    --out-dir research/bpd_goodfire_inky_01/real_26b_phase12_artifacts \
    --evalmath-preflight <evalmath_98008b65_preflight.py> \
    --chat-wrap
  ```
- **Exact Analysis-Only Replay (from the committed HF trace archive `AlephFunk/bpd-goodfire-inky-01-traces@7edc7faa`):**
  Download the `3` files in `chat0_thinking_effort_0/` (verified via [HF_TRACE_MANIFEST_CHAT0.json](real_26b_phase12_artifacts/HF_TRACE_MANIFEST_CHAT0.json)) and rerun `run_26b_phase12.py --chat-wrap --analyze-only` (`< 2 min` CPU).
- **Recommendation:** Keep `splits/conf_split_sealed.jsonl` **STRICTLY UNOPENED** and do **NOT** promote `Goodfire/Inkling-2-Mini-QK-Neurons@272377ff` as a drop-in safety monitor for `thinkingmachines/Inkling-2-Mini`. The combination of both raw and official `Thinking effort level: 0` live `26.4B` receipts provides an airtight, publication-grade negative baseline motivating **pass-separated / `d_2027`-conditioned QK-neuron training** and **multi-step CoT fidelity evaluation** as the next BlueDot pilot phase.
