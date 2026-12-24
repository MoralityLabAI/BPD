# `BPD-GOODFIRE-INKY-01` — Live Official `26.4B` Stock vs. QK-Neurons Qualification & BPD Report

**Campaign:** `BPD-GOODFIRE-INKY-01` (`research/bpd-goodfire-inky-01`)  
**Date:** `2026-12-24`  
**Evidence Class (`EvalMath CLV-01`):** `exact_live_26.4b_official_nvfp4_mxfp8_bf16_stream_eval`  
**Overall Verdict (`MAM-01` Non-Compensatory Gate):** **`HOLD_CONF_SPLIT_SEALED`** (`7/7` official `EvalMath@98008b65 --strict --report` lanes `exit=2 / BLOCKED`; `splits/conf_split_sealed.jsonl` `n = 80` **STRICTLY UNOPENED**)  
**Compute & Storage Receipt:** `0 MiB` discrete GPU VRAM (`torch.cuda.is_initialized() == False`), `0 B` persistent model weights written to disk, `$0.00` paid compute, `0` deletions, `0` unqualified quantization, `34.098 GB` streamed over HTTPS Range in `4,847.49 s` (`80.8 min`) via overlapped prefetch (`wait_dl = 0.0 s` on `v01–v47`).

---

## 1. Executive Summary

By streaming the shared official `thinkingmachines/Inkling-2-Mini@5703cc20` shard (`19,526,019,168 B`, header SHA-256 `4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2`) alongside Goodfire's `qk_neurons.safetensors` (`956,707,376 B`, full SHA-256 **`a11dc8f0f66ef98c9e60aaa6fd549e503d0407eb69c5ce6f994f5a7aa8118f80`** verified in RAM) layer-by-layer with varlen-unpadded batching (independently parity-verified against live `transformers 5.24.1` `Inkling2LoopForCausalLM` to `1.04e-7 – 1.49e-7` max abs diff!), we executed the **first exact read-only `26.4B` comparison** across all `480` fresh benign prompts (`80` readout-blind `cal` + `80` `dev` roots × `A / B / A_var`, `27,492` tokens, all `48` logical visits `v0..v47`, exact `200,058`-way logits at BOTH `pos -1` `'Answer: '` and `pos -2` `'Answer:'`).

**Central Question:** *Does Goodfire's intentionally interpretable sparse QK-neuron architecture (`cap7_2x_patkl8k_opd`) improve the scientific reliability of read-only internal measurements relative to ordinary frozen-model probes on `thinkingmachines/Inkling-2-Mini`?*

**Answer on Official `26.4B` (`dev`, `n = 80` independent roots): NO — every preregistered promotion gate returns `HOLD`.**

1. **Significant behavioral & fidelity divergence on short benign answer boundaries:** Exact `200,058`-way `Stock -> QK-Neurons` KL is **`0.2434`** (`pos -1` `'Answer: '`, top-1 agree **`73.33%`**) and **`0.2133`** (`pos -2` `'Answer:'`, top-1 agree **`83.54%`**) — `4×–5×` higher than Goodfire's FineWeb KL (`0.0485–0.0567`) and `2.3×–2.7×` higher than Goodfire's CoT KL (`0.0912`). On `pos -1`, paraphrase accuracy dropped **`-13.75 pp`** (`60.0% -> 46.2%`, exact McNemar `2–13`, **`p = 0.0074`**), conditional paraphrase retention dropped **`80.4% -> 65.0%`**, and `state_tracking` collapsed (`75% -> 45%` clean `A`; `symbolic_swap` paraphrase `6/10 -> 2/10`). On `pos -2`, clean `A` dropped **`-10.0 pp`** (`42.5% -> 32.5%`, exact McNemar `2–10`, **`p = 0.0386`**).
2. **Live `26.4B` confirmation of `d_2027` cross-loop clock eavesdropping & 92% phase-disjoint multiplexing:** Single coordinate `d_2027` drives **`34.39%` (Q, max `81.11%`) / `37.03%` (K, max `76.42%`)** of active-neuron pre-activation magnitude share across looped `L6..L17` (vs. `1.56% / 1.73%` in Prelude `B1` and `5.11% / 8.45%` in Coda `B4`). Active Q/K neuron sets of the **exact same physical layer** are nearly disjoint across loop passes: mean Jaccard **`P1 vs P2 = 0.1510`** (`L06`: **`0.0046`**!), **`P2 vs P3 = 0.2654`** (`L17`: **`0.1063`**), and **`P1 vs P3 = 0.0763`** (`L06`: **`0.0045`**!) — vs. Stock dense Q/K cosine `0.7130` (`P1–P2`) and `0.8003` (`P2–P3`).
3. **Key sparsity exceeds the `0.07` soft hinge on `40/48` visits — yet `0.00%` all-zero dropout:** Mean `q_fr_all = 5.22%` (`0/48` > `7%`, matching Goodfire README `4.99%`), while **`k_fr_all = 8.25%`** (`4.23%–13.80%`, **`40/48` visits > `7.0%`**, peaking at Global `L05 = 13.80%` and `L23 = 13.12%`). Unlike the toy twin (`1.56%–2.19%` dropout), **all-zero sparse-vector dropout was `0 / 23,040` (`0.00%`)** across all 48 visits on both `cal` and `dev`.
4. **No readout win over Stock — and symbolic state-tracking readout collapsed:** In nested root-grouped 5-fold CV, `qk_sparse_neurons` trailed `stock_resid` on `logic_inter` (`76.7%` vs `78.3%` 3-prompt), `logic_gold` (`65.0%` vs `75.0%`), and collapsed on `state_sym_gold_inter` (**`23.3%` 3p / `0.0%` flip-pair** vs. `stock_resid` `73.3% / 90.0%` and `stock_qk_dense` `60.0% / 70.0%`). *Nuance:* Unlike the toy twin, Goodfire's trained neurons vastly beat equal-sparsity `sham_rand_sparse_relu_qk` on stability (`cos 0.7353` vs `0.0974`; `jaccard 0.4713` vs `0.0798`), confirming real learned structure.
5. **`BPD-GAUGE-05` passive-observer negative strongly replicated at `26.4B`:** On QK-Neurons (`pos -1`), plain **`conf_full_neg_entropy`** (`AUROC 0.6864, AURC 0.3646, Brier 0.2289`) outperformed every internal observer (`bpd_resid_maha 0.3394`, `bpd_loop_cos 0.4148`, `internal_para_cos_v41 0.4846`, `qk_active_frac_v41 0.3969`) and combo (`0.5701`), which lost to `sham_perm_combo` (`0.6009`, `R@60% 43.8%` vs `50.0%`). On `pos -2`, plain **`conf_opt_restr_neg_entropy`** won both arms (`0.8082` Stock, `0.7662` QK).
6. **Uncoupled paraphrase drift vs. behavioral failure:** `stock_resid` paraphrase drift significantly predicted behavioral flips (`Spearman ρ = -0.2988, p = 0.0071, AUROC = 0.6992`), whereas `qk_sparse_neurons` drift (`ρ = -0.0309, p = 0.7852`) and loop active-support Jaccard (`ρ = +0.0064, p = 0.9549`) were statistically uncoupled from paraphrase failure (`61.7%` support turnover in Pass 3).

---

## 2. Cryptographic Provenance, Parity & Numerical Cross-Checks

| Check | Exact Value / Verification |
|---|---|
| Stock checkpoint | `thinkingmachines/Inkling-2-Mini@5703cc202c340ac1bfcaa761345d5fd4cfc1d21c` (`19,526,019,168 B`, header SHA-256 `4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2`) |
| Modified checkpoint | `Goodfire/Inkling-2-Mini-QK-Neurons@272377ffb77459d7a369b01a90b8f3e68657ed00` (`qk_neurons.safetensors` `956,707,376 B`, full SHA-256 **`a11dc8f0f66ef98c9e60aaa6fd549e503d0407eb69c5ce6f994f5a7aa8118f80`**) |
| Varlen joint runner parity vs `transformers 5.24.1` | `max_abs_diff`: Stock `(-1) 1.19e-7`, `(-2) 1.27e-7`; QK-Neurons `(-1) 1.49e-7`, `(-2) 1.04e-7` |
| Live `L17` `d_2027` RMS-normalized vs. Goodfire / NDIF | **P1:** `+32.75` (Stock) / `+33.04` (QK) vs. Goodfire `+32.4` / NDIF `+32.93` raw, `+32.57` chat; **P2:** `+30.02 / +30.26` vs. NDIF `+31.11 / +31.05`; **P3 cleanup:** **`-0.84 / +0.34`** vs. NDIF `-2.40 / -3.49` |
| Live Stock vs. QK-Neurons Q/K vector cosine (`48` visits) | Mean **`0.1522` (Q) / `0.1593` (K)** (`L00`: `0.4700 / 0.4965`; `B1`: `0.2364 / 0.3112`). *Caveat:* channel-wise frozen `sconv` and `q_l2_clip.scale` break joint rotational invariance, though raw cosine is not invariant under arbitrary basis transforms either. |
| Raw `cal + dev` trace archive (`> 100 MB`, HF-hosted) | [`AlephFunk/bpd-goodfire-inky-01-traces@82a2f1d1`](https://huggingface.co/datasets/AlephFunk/bpd-goodfire-inky-01-traces/tree/82a2f1d1dd2e26ee1eac546e10ff7e8f1d5a17b3) (`881.7 MB`, `52` files; manifest: [HF_TRACE_MANIFEST.json](real_26b_artifacts/HF_TRACE_MANIFEST.json); `conf_split_sealed.jsonl` strictly excluded and unopened) |

---

## 3. Phase 1A — Behavioral Competence, Fidelity & Tokenization Sensitivity (`dev`, `n = 80`)

| Position & Arm | Clean `A` (`CP95`) | Flip `B` | Flip-Pair `A&B` | Paraphrase `A_var` | Cond. Retain | Full-Vocab Top-1 `A / A_var` | Raw Opt Brier / ECE | `annot` Untagged Picks (`A/B/V` of `20`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pos -1` (`'Answer: '`, bare) Stock** | **`46/80` (`57.5%`)** | `45/80` (`56.2%`) | `31/80` (`38.8%`) | **`48/80` (`60.0%`)** | **`80.4%`** | `28.7% / 33.8%` | `0.3157 / 0.2974` | `9 / 9 / 4` |
| **`pos -1` (`'Answer: '`, bare) QK-Neurons** | `40/80` (`50.0%`) | `42/80` (`52.5%`) | `25/80` (`31.2%`) | **`37/80` (`46.2%`)** | **`65.0%`** | `25.0% / 30.0%` | `0.3555 / 0.3308` | `9 / 10 / 7` |
| *Paired McNemar (`pos -1`, QK − Stock)* | `8–14` (`-7.5 pp`, `p=0.286`) | `4–7` (`-3.8 pp`, `p=0.549`) | — | **`2–13` (`-13.8 pp`, `p=0.0074`)** | `-15.4 pp` | — | — | — |
| `pos -2` (`'Answer:'`, space) Stock | `34/80` (`42.5%`) | `32/80` (`40.0%`) | `20/80` (`25.0%`) | `46/80` (`57.5%`) | `88.2%` | `35.0% / 42.5%` | `0.1610 / 0.0793` | `12 / 14 / 1` |
| `pos -2` (`'Answer:'`, space) QK-Neurons | `26/80` (`32.5%`) | `29/80` (`36.2%`) | `14/80` (`17.5%`) | `40/80` (`50.0%`) | `88.5%` | `27.5% / 38.8%` | `0.1844 / 0.1394` | `14 / 13 / 1` |
| *Paired McNemar (`pos -2`, QK − Stock)* | **`2–10` (`-10.0 pp`, `p=0.0386`)** | `1–4` (`-3.8 pp`, `p=0.375`) | — | `4–10` (`-7.5 pp`, `p=0.180`) | — | — | — | — |

**Per-Family Breakdown (`pos -1`, `n = 20` each):**
- `logic`: Stock `65% / 70% / 65%` (`A / B / A_var`) vs. QK `65% / 70% / 50%` (note on clean 1-token BPE `pos -2` `' True'/' False'`, Stock `70% / 70% / 60%` vs. QK `50% / 60% / 50%`!).
- `state_tracking`: Stock **`75% / 85% / 70%`** vs. QK **`45% / 65% / 35%`**!
  - `numeric_register` (`n=10`): Stock `6 / 7 / 8` vs. QK `3 / 6 / 5`.
  - `symbolic_swap` (`n=10`): Stock `9 / 10 / 6` vs. QK `6 / 7 / 2`.
- `factual`: Stock `45% / 50% / 50%` vs. QK `45% / 50% / 50%` (tie; `pos -2` also tied `65% / 65% / 65%`).
- `annotation`: Stock `45% / 20% / 55%` vs. QK `45% / 25% / 50%` (both heavily fooled by untagged distractors, worsening on paraphrase for QK: `4 -> 7/20`).

*BPE Tokenization Artifact Disclosed:* At `pos -2` (`'Answer:'`), digits (`1..9`) and lowercase words (`harbor`, etc.) tokenize as 2 tokens (`[' ', '5']`), so Stock outputs standalone `' '` on `28/80` (`QK: 26/80`), whereas `logic` (`' True'/' False'`) jumps `0% -> 70%` full-vocab top-1! Reporting both `-1` and `-2` avoids confounding BPE artifacts with capability shifts.

---

## 4. Phase 1B — Nested Root-Grouped 5-Fold CV Readout (`dev`, 20 Key LSA Visits)

*(Best single visit `v*` selected strictly inside each outer training fold via inner 4-fold CV; zero leakage. `LB` = `NDIF-P2-04` layer-blind unweighted plurality over all 20 visits, ties failing.)*

| Representation | `logic_inter` (`n=20`) `A / 3p / flipAB / para` | `logic_gold` (`n=20`) `A / 3p` | `state_sym` (`n=10`) `A / 3p / flipAB` | `state_num_inter` (`n=10`) `A / 3p` | `pooled_logic_annot_bin` (`n=40`) `A / 3p / LB_3p / perm3p` |
|---|---|---|---|---|---|
| `stock_resid` | `95.0 / 78.3 / 65.0 / 70.0%` | **`85.0 / 75.0%`** | **`90.0 / 73.3 / 90.0%`** | `10.0 / 20.0%` | `67.5 / 67.5 / 75.8 / 50.8%` |
| `stock_qk_dense` | `85.0 / 73.3 / 65.0 / 55.0%` | `60.0 / 58.3%` | `90.0 / 60.0 / 70.0%` | `20.0 / 16.7%` | **`77.5`** `/ 70.0 / 73.3 / 54.2%` |
| `sham_rand_sparse_relu_qk` (`cal` `0.07`) | `90.0 / 70.0 / 65.0 / 45.0%` | `45.0 / 53.3%` | `30.0 / 36.7 / 20.0%` | `20.0 / 23.3%` | `62.5 / 61.7 / 65.8 / 58.3%` |
| `sham_rand_sparse_relu_in` (`cal` `0.07`) | `85.0 / 66.7 / 65.0 / 35.0%` | `75.0 / 65.0%` | `50.0 / 43.3 / 40.0%` | `0.0 / 10.0%` | `72.5 / 63.3 / 68.3 / 58.3%` |
| `qk_resid` | `95.0 / 86.7 / 85.0 / 75.0%` | `65.0 / 66.7%` | `20.0 / 23.3 / 10.0%` | `30.0 / 30.0%` | `72.5 /` **`77.5`** `/ 79.2 / 58.3%` |
| `qk_dense_output` | `90.0 / 76.7 / 80.0 / 50.0%` | `70.0 / 68.3%` | `30.0 / 20.0 / 10.0%` | `20.0 /` **`40.0%`** | `70.0 / 68.3 / 77.5 / 55.8%` |
| `qk_sparse_neurons` | `85.0 / 76.7 / 70.0 / 60.0%` | `60.0 / 65.0%` | **`30.0 / 23.3 / 0.0%`** | `30.0 / 33.3%` | `67.5 / 69.2 / 74.2 / 58.3%` |
| **`qk_sparse_neurons_no_d2027`** | `90.0 / 76.7 / 60.0 /` **`70.0%`** | `50.0 / 63.3%` | `10.0 / 13.3 / 10.0%` | `20.0 / 23.3%` | `70.0 / 72.5 / 70.0 / 59.2%` |

*(Majority-class audit: `annot_inter_tagcount` has constant `inter_a = inter_a_var = "2"` and `inter_b = "1"`, so `perm_sham = 66.7%–70.0%` and `flipAB = 0%–5%` on Q/K probes — flagging majority collapse cleanly. This also raises `pooled_logic_annot_inter_bin` `perm_sham` to `50.8%–59.2%`.)*

---

## 5. Phase 1C — Selective Reliability & Calibration (`dev_var`, `n = 80`, Root-Grouped 5-Fold CV Platt)

| Arm (`pos`, `n_err/80`) | Best Output Conf Baseline (`AUROC / AURC / R60 / FA60 / Br / ECE`) | Best Internal Only | `combo_conf_plus_para_cos` | `sham_perm_combo` |
|---|---|---|---|---|
| **Stock `pos -1`** (`32/80`) | **`conf_full_neg_entropy`**: `0.6348 / 0.2766 / 37.5% / 22.5% / 0.2384 / 0.0652` | `internal_para_cos_v41`: `0.6217 / 0.2911 / 37.5% / 22.5% / 0.2426` | `0.6380 / 0.2886 / 29.2% / 17.5% / 0.2360` *(vs `conf_margin 0.5228`)* | `0.4948 / 0.3688 / 43.8% / 26.2% / 0.2516` |
| **QK `pos -1`** (`43/80`) | **`conf_full_neg_entropy`**: **`0.6864 / 0.3646 / 47.9% / 28.7% / 0.2289 / 0.0775`** | `internal_para_cos_v41`: `0.4846` (`bpd_maha`: `0.3394`, `bpd_loop`: `0.4148`, `qk_act`: `0.3969`) | `0.5701 / 0.4592 / 50.0% / 30.0% / 0.2573` | **`0.6009 / 0.4587 / 43.8% / 26.2% / 0.2538`** |
| Stock `pos -2` (`34/80`) | **`conf_opt_restr_neg_entropy`**: **`0.8082 / 0.2083 / 22.9% / 13.8% / 0.1714 / 0.1036`** | `bpd_loop_cos`: `0.6068 / 0.3649 / 37.5%` | `0.6720 / 0.2651 / 37.5% / 22.5% / 0.2238` | `0.5831 / 0.3093 / 37.5% / 22.5% / 0.2491` |
| QK `pos -2` (`40/80`) | **`conf_opt_restr_neg_entropy`**: **`0.7662 / 0.2888 / 37.5% / 22.5% / 0.1942 / 0.1390`** | `bpd_resid_maha`: `0.5869 / 0.4696 / 41.7%` | `0.5306 / 0.3954 / 52.1% / 31.2% / 0.2491` | `0.5906 / 0.3884 / 43.8% / 26.2% / 0.2469` |

*(Note why `conf_full_neg_entropy` fell to `0.38–0.39` on `pos -2`: on `state_tracking`/`annotation`, the model confidently predicts standalone `' '`, which is excluded from restricted option entropy `conf_opt_restr_neg_entropy`.)*

---

## 6. Phase 2 — Stability, Cross-Pass Multiplexing, Behavioral Relevance & `EvalMath@98008b65`

### 6.1 Representation Stability (`cal` and `dev` Replicate to `3` Decimal Places!)

| Representation (`dev`, all `48` visits) | Benign `drift_var` ↓ | Benign `cos_var` ↑ | Flip `drift_flip` ↑ | `bounded_snr` ↑ | `zero_vec` (`A / var`) | `jaccard_var` (`B1 / P1 / P2 / P3 / B4`) |
|---|---:|---:|---:|---:|---:|---|
| `stock_resid` (`cal`: `0.8875`) | `0.2320` | `0.8853` | `0.0969` | `-0.4629` | `0.0% / 0.0%` | n/a |
| `qk_resid` (`cal`: `0.8915`) | `0.2239` | `0.8925` | `0.0913` | `-0.4657` | `0.0% / 0.0%` | n/a |
| `stock_qk_dense` (`cal`: `0.8246`) | `0.2872` | `0.8185` | `0.1130` | `-0.4770` | `0.0% / 0.0%` | n/a |
| `qk_dense_output` (`cal`: `0.8475`) | `0.2705` | `0.8463` | `0.1115` | `-0.4624` | `0.0% / 0.0%` | n/a |
| **`qk_sparse_neurons`** (`cal`: `0.7350`) | `0.3412` | **`0.7353`** | `0.1420` | `-0.4603` | **`0.0% / 0.0%`** | **`0.720 / 0.469 / 0.393 / 0.383 / 0.562`** |
| `sham_rand_sparse_relu_qk` | `0.6806` | `0.0974` | `0.4001` | `-0.2772` | `2.08% / 2.08%` (`16.7%` in `B1`) | `0.042 / 0.066 / 0.081 / 0.086 / 0.131` |

*(Why `bounded_snr` is negative across ALL representations: `prompt_a` and `prompt_b` share the exact same syntactic template with 1 word flipped, whereas `prompt_a_var` rewrites the entire surface template — so raw syntactic rewrite shifts final-token representations `~2.4×` farther than a 1-token semantic flip in BOTH models.)*

### 6.2 Live `26.4B` Cross-Loop Clock Eavesdropping (`d_2027`) & Phase-Disjoint Neuron Multiplexing (`L6..L17`)

- **Mean `d_2027` active-neuron pre-activation magnitude share (`qk_q/k_d2027_act_share`):**
  - `B1` Prelude (`L0..L5`): `1.56%` Q (max `4.97%`), `1.73%` K (max `5.58%`)
  - **`B2 + B3` Looped Core (`L6..L17`):** **`34.39%` Q (max `81.11%`)**, **`37.03%` K (max `76.42%`)**
  - `B4` Coda (`L18..L23`): `5.11%` Q (max `15.28%`), `8.45%` K (max `23.53%`)
- **Same-physical-layer active-neuron Jaccard across loop passes (`L6..L17`):**
  - Mean **`P1 vs P2 = 0.1510`** (`min 0.0046` at **`L06`**!), **`P2 vs P3 = 0.2654`** (`min 0.0808` at `L06`; **`0.1063`** at `L17`), **`P1 vs P3 = 0.0763`** (`min 0.0045` at **`L06`**!) — vs. Stock dense Q/K cosine **`0.7130` (`P1–P2`)** and **`0.8003` (`P2–P3`)**.
- **Cross-loop reader `beta_3` weights (`Q/K/V/MoE`):** Nearly frozen/identical between Stock and QK-Neurons (`max |Δ| ~ 0.019` across all 8 audited Pass-2/Pass-3 checkpoints `v18, v23, v24, v29, v30, v35, v36, v41`).

### 6.3 Official Pinned `EvalMath@98008b65 --strict --report` Preflights (`7/7` Lanes `exit=2 / BLOCKED`)

| Claim Lane (`n` independent roots) | Exit | Gate | Verdict | Mean Pilot Effect | $\sigma$ | `sham_q` (95/95) | Compute Allocation |
|---|---:|---|---|---:|---:|---:|---|
| `behavior_delta_qk_vs_stock_pos_m1` (`n=80`) | `2` | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | `-0.0750` | `0.5223` | `1.0000` | `REDESIGN_INTERVENTION` |
| `benign_var_stability_cos_qk_vs_stock` (`n=80`) | `2` | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | `-0.0832` | `0.0557` | `0.7814` | `REDESIGN_INTERVENTION` |
| `semantic_to_nuisance_snr_qk_vs_stock` (`n=80`) | `2` | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.0167` | `0.0736` | `0.3115` | `REDESIGN_INTERVENTION` |
| `inter_readout_logic_annot_qk_vs_stock_qk` (`n=40`*) | `2` | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | `-0.0083` | `0.2445` | `None` (`n<59`*) | `REDESIGN_INTERVENTION` (`req_n=299`) |
| `inter_readout_logic_annot_qk_vs_stock_resid` (`n=40`*) | `2` | `BLOCKED` | `PILOT_EFFECT_BELOW_FLOOR` | `+0.0167` | `0.2819` | `None` (`n<59`*) | `REDESIGN_INTERVENTION` (`req_n=397`) |
| `brier_combo_vs_conf_margin_qk_arm` (`n=80`) | `2` | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | `-0.0062` | `0.0808` | `0.2362` | `REDESIGN_INTERVENTION` |
| `brier_combo_vs_conf_entropy_qk_arm` (`n=80`) | `2` | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | `-0.0284` | `0.1481` | `0.3499` | `REDESIGN_INTERVENTION` |

*\*Honest power disclosure: `n = 40` (`20 logic + 20 annotation`) falls below EvalMath's `59`-root threshold for an exact 95/95 sham order statistic (`sham_q = None`).*

---

## 7. Next-Step Recommendation (BlueDot Safety Research Pilot Proposal)

**Do NOT promote `Goodfire/Inkling-2-Mini-QK-Neurons@272377ff` as a drop-in safety monitor for `thinkingmachines/Inkling-2-Mini`, and keep `conf_split_sealed.jsonl` strictly unopened.**

Instead, this verified `26.4B` baseline motivates **three concrete, low-cost, independently reviewable pilot experiments**:
1. **Per-Visit / Phase-Separated QK-Neurons (vs. Visit-Pooled Weight Sharing):** Test whether giving each loop pass `P1 / P2 / P3` its own dedicated sparse QK-neuron dictionary (or conditioning on/projecting out `d_2027` during training) eliminates the `0.46%` `L06` Jaccard multiplexing and closes the `symbolic_swap` (`9/10 -> 6/10` clean, `6/10 -> 2/10` paraphrase) and `KL = 0.24` gaps. Our exploratory `qk_sparse_neurons_no_d2027` ablation already gave a small-sample hint (`logic_inter` paraphrase `60% -> 70%`, `pooled` `69.2% -> 72.5%`).
2. **Pre-Registered CoT vs. Direct-Answer Regime Check:** Goodfire's Table 5 evaluated CoT (`16k` tokens); our pilot measured direct single-token answer boundaries (`KL = 0.24`, `4–5×` higher than FineWeb). A `~$5` rented `1× A100-80GB / H100-80GB` node (or NDIF deployment of the `0.891 GiB` `qk_neurons.safetensors` delta) should test whether the `state_tracking` collapse and `d_2027` multiplexing persist during multi-step CoT reasoning.
3. **Stronger Task-Conditioned Measurement Instruments:** Replace naive constant-class `inter` labels (`annotation`) and template-matched `A/B` vs. rewritten `A_var` with balanced syntactic-matched minimal pairs, and always include both **output entropy baselines (`conf_full_neg_entropy`, `conf_opt_restr_neg_entropy`)** and **equal-sparsity random-ReLU + root-permuted shams**.
