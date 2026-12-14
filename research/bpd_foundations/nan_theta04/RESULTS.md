# NAN-THETA-04 Results: Complete Recurrent Synergy, Robust Internal Routing, Autonomous Sequential LoopMoLE, and NPU Delegation

**Campaign ID:** `NAN-THETA-04`  
**Repository / Branch:** `MoralityLabAI/BPD` · `research/nan-theta04-router-synergy`  
**Starting Commit:** `39aeedfaee71fc0b25cd3439004adf5de7f1b5bf`  
**Base Model:** `Nanbeige/Nanbeige4.3-3B` (revision `e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de`)  
**Evidence Tier:** `native_development_only_sealed_partitions_untouched` (`n_model_roots = 1`, `sealed_cohorts_accessed = false`, `confirmation_authorized = false`)  
**Hardware & Expenditure:** Local **NVIDIA GeForce RTX 5080 Laptop GPU** (`4.333 h` active GPU wall time, peak `9.59 GiB` VRAM, **`0` Colab CUs**, `7.24 h` total campaign elapsed inside the `8.0 h` ceiling) + concurrent **AMD Ryzen AI XDNA2 NPU (`aie2p`)** (`2,110.3 s`, `0 MiB` discrete GPU VRAM, `cuda_initialized = false`).

---

## Executive Verdict

| Priority | Primary Question | Empirical Outcome (Fresh Development Worlds) | Protocol Targets / Gate |
|---|---|---|---|
| **P0** | Does Loop-0 × Loop-1 show genuine recurrent synergy once the missing cell (`both_adapters_off_bg_on`) is measured and shams are repaired? | **Partial / Mechanistic discovery.** Completing `p00 = 41.88%` (`+13.13 pp` over Base `28.75%`, `p_Holm = 0.0041`, driven by the `0.78M`-param `InterLoopBridge` MLP alone at `41.25%`) flips the exact 2×2 interaction from `-4.38 pp` (invalid Base proxy) to **`+8.75 pp`** (stratified 95% CI `[-2.50, +20.00] pp`, `38/25/97`, `p = 0.130`, `p_Holm = 0.520`), with strong positive synergy on `bool_circuit` (`+31.25 pp`, `p = 0.0386`, `100.0%` joint). All 5 repaired same-background shams match physical RMS displacement within `0.00%–1.68%` OOS (`<=10%`) and collapse to `1.88%–10.62%` vs `61.88%` full v2 (`p_Holm = 1.5e-27`). | Point estimate clears `+8 pp` floor (`+8.75 pp`), 95% CI crosses 0; all 5 shams repaired (`<=1.68%` OOS). |
| **P1** | Can an internal router eliminate over-abstention while guaranteeing `<2%` wrong-expert and `<5%` OOD 95% UCB? | **Routing solved (`100.0%` ID, `0/130` OOD); expert novel-domain ceiling bounds task gain.** Locked primary `hidden_L10_raw_centroid` achieves **`100.0%` (`360/360`)** ID routing across canonical (`160`), paraphrase (`160`), and novel templates (`40`), **`-56.5 pp`** abstention vs tuned original (`56.5%`), **`0.0%`** wrong-expert, and **`0/130`** independent OOD false activations (95% Clopper-Pearson UCB **`2.28%`**, including `0/30` logic lookalikes where frozen original failed `6/30` / UCB `8.91%`, `0.0 pp` retention loss). Task accuracy on `para+novel (200)` reaches **`46.50%` == `100.0%` of Oracle ceiling (`46.50%`)**, `+12.00 pp` over Base (`p = 0.0056`), and `+4.00 pp` vs tuned original (`42.50%`) — short of `+8 pp` strictly because frozen v2 experts score `45.0%` vs Base `47.5%` on unseen `novel_40` surface domains. `lexical_tfidf_len` nearly ties (`99.0%` ID, `0/130` OOD, `46.50%` acc). | 3/4 targets cleared (`-56.5 pp >= 20 pp`, `0.0% < 2%`, `2.28% < 5%`); `+4.0 pp` hits Oracle ceiling (`+8 pp` impossible without stronger experts). |
| **P2** | Can autonomous sequential LoopMoLE (zero metadata) beat compute-matched two-stage Base inference? | **Yes — decisively.** On `72` fresh mixed worlds across 3 compositions (`bool_then_constraint`, `prop_then_syllogism`, new `bool_then_syllogism`) with exact adapter-switch prefix recomputation (`16/16` exact token parity, `max_abs = 0.25` vs stale-KV `13.125`) and explicit malformed Stage-1 BASE fallback: **`autonomous_parser_seq_p1 = 47.22%`** (**`+26.39 pp`** vs compute-matched `two_stage_base_base` `20.83%`, CI `[+11.11, +40.28] pp`, `26/7`, `p = 0.00132`, **`p_Holm = 0.0132`**) and **`autonomous_lm_planner_seq_p1 = 41.67%`** (`72/72` Base-LM self-decompositions parsed, **`+20.83 pp`**, CI `[+6.94, +34.72] pp`, `21/6`, `p = 0.00593`, **`p_Holm = 0.0474`**). Both also beat `two_stage_same_expert_static` (`19.44%`), `two_stage_same_expert_e1_e1` (`29.17%`), 1-shot Base/P1 (`33.33%`), and best static 1-shot (`36.11%`). | Primary target (`>= +8 pp` vs `two_stage_base_base`) cleared by both autonomous planners (`+26.39 pp`, `+20.83 pp`, Holm-significant). |
| **P3** | Does `V_grad` decoupled 16/16 + `L21` curvature scaling beat tied 32 in the positive-gain regime (DataGoblin transfer)? | **Partial — GPU training deferred by 8-hour cutoff after VRAMorama contention.** Completed shared train-only Base STaR/SimPO pool (`p3_shared_train_pool.json`: `constraint_order` `26/192` base ok, `166` negs, `12` STaR; `syllogism_fol` `118/192` base ok, `74` negs, `33` STaR) and AMD XDNA2 NPU `Theta-1B` weight-space priors (`p3_theta1b_npu_priors.pt`, `0 MiB` GPU VRAM). All 18 matched training arms were cleanly skipped at deadline (zero sibling GPU jobs disturbed). | **`DO_NOT_PORT_TO_DATAGOBLIN_YET`** (requires completing matched positive-gain runs and a second independent model root). |
| **NPU** | Delegate `Qwen3-Embedding-8B` & `Theta-1B` to local AMD XDNA2 NPU (`0 MiB` GPU VRAM). | **Complete.** `Qwen3-Embedding-8B` embedded `1,280` P1 prompts (`213,377` tok, `105–133 tok/s`, `2.29 GB` RSS) + live 512-d Theta LAPE (`91.9 tok/s`); `Theta-1B` encoded & description-decoded 5 Nanbeige4.3 core matrices (`L21`/`L14`, `null_recon_cos = 0.761–0.767`, `2.12 GB` RSS), concurrently with RTX 5080 runs at **`0 MiB` discrete GPU VRAM**. | Verified in `receipts/npu_qwen3_theta_receipt.json`. |

---

## Frozen Dataset Provenance & Integrity

All evaluations used a fresh frozen development benchmark (`worlds04_frozen.json`, namespace `nan_theta04_dev_20261214_v1`, SHA-256 `8dbfcc641f207d58e01661a128f861eaff2f30850d651889ff7f23481eab522d`, manifest in `receipts/worlds04_manifest.json`) verified at generation time to have **`0` prompt overlap** with all `1,904` prompts from prior campaigns (`nan_theta02` + `nan_theta03`), **`0` cross-split world leakage**, and **`100%` gold-trace verification**.

- **Original 4 preparation files untouched:** `AUDIT.json`, `audit.mjs`, `OVERNIGHT.md`, and `router_reference.mjs` remain byte-identical to commit `39aeedfa`.
- **Preparation & reference test parity:** `node audit.mjs --test` (`7/7`), `node router_reference.mjs --test` (`8/8`), exact `audit.mjs` replay vs `AUDIT.json` (`True`), `test_nan_theta04.py` (`6/6`, including cross-language Node–Python router parity `<1e-12`), and `test_nan_theta03.py` (`5/5`).

---

## Priority 0: Complete 2×2 Recurrent Synergy Factorial & Repaired Same-Background Shams

Full receipts: `receipts/p0_factorial_summary.json`, `receipts/p0_paired_predictions.json`.

### BF16 Batching Parity Audit (`n = 32` OOD arithmetic worlds)
- Accuracies: `bs=1: 100.0%`, `bs=8: 100.0%`, `bs=16: 100.0%`.
- Itemwise accuracy agreement: **`32/32`** (`bs1 vs bs8`) and **`32/32`** (`bs8 vs bs16`).
- Exact text string agreement: `22/32` (`bs1 vs bs8`), `30/32` (`bs8 vs bs16`). Standardized `eval_batch_size = 8` across all paired P0/P1/P2 comparisons.

### Complete 2×2 Factorial Table (`n = 160` Fresh Canonical Logic Worlds + `32` OOD Arithmetic)

| Condition | Loop-0 Adapters | Loop-1 Adapters | Saved Bridge+Gates | Logic Acc (`160`) | Proof Valid | OOD Arith (`32`) | `h0` RMS vs `p00` | `h1` RMS vs `p00` |
|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|
| `base_unmodified` | OFF | OFF | OFF | `28.75%` | `28.75%` | `100.0%` | `0.0410` | `0.8034` |
| **`both_adapters_off_bg_on` (`p00`)** | OFF | OFF | **ON** | **`41.88%`** | `41.25%` | `100.0%` | `0.0000` | `0.0000` |
| `both_adapters_off_bridge_mlp_only` | OFF | OFF | MLP only | `41.25%` | `40.62%` | `100.0%` | `0.0218` | `0.1678` |
| `no_loop1_adapters` (`p10`, Loop-0 only) | **ON** | OFF | **ON** | `44.38%` | `44.38%` | `100.0%` | `0.2054` | `1.3531` |
| `no_loop0_adapters` (`p01`, Loop-1 only) | OFF | **ON** | **ON** | `50.62%` | `50.62%` | `100.0%` | `0.0000` | `2.1871` |
| **`full_v2_routed` (`p11`)** | **ON** | **ON** | **ON** | **`61.88%`** | `60.00%` | `100.0%` | `0.2054` | `2.6566` |
| `no_bridge_all` | ON | ON | OFF (all) | `63.75%` | `63.12%` | `100.0%` | `0.2032` | `2.2511` |
| `no_bridge_mlp_only` | ON | ON | gamma+gates | `60.62%` | `60.62%` | `100.0%` | `0.2022` | `2.3934` |
| `no_loop1_gates` | ON | ON | bridge only | `60.00%` | `58.13%` | `100.0%` | `0.2054` | `2.6562` |
| `sham_both_bg_on_s1` | Sham L0 | Sham L1 | **ON** | **`3.12%`** | `1.25%` | `100.0%` | `0.2050` | `2.6120` |
| `sham_both_bg_on_s2` | Sham L0 | Sham L1 | **ON** | **`1.88%`** | `0.00%` | `100.0%` | `0.2054` | `2.6866` |
| `sham_loop1_bg_on_s1` | OFF | Sham L1 | **ON** | **`10.62%`** | `3.75%` | `100.0%` | `0.0000` | `2.2010` |
| `sham_loop1_bg_on_s2` | OFF | Sham L1 | **ON** | **`6.25%`** | `5.00%` | `100.0%` | `0.0000` | `2.1851` |
| `sham_loop0_bg_on_s1` | Sham L0 | OFF | **ON** | **`33.75%`** | `33.12%` | `100.0%` | `0.2064` | `0.5902` |

### Key P0 Mechanistic & Statistical Findings (15-Contrast Holm-Bonferroni Family)
1. **Exact paired 2×2 interaction `d_w = y11 - y10 - y01 + y00`:** **`+8.75 pp`** (stratified 95% CI `[-2.50, +20.00] pp`, unstratified `[-3.13, +20.63] pp`, world SD `74.72 pp`, `38` positive / `25` negative / `97` ties, exact two-sided sign `p = 0.1299`, `p_Holm15 = 0.5197`). Substituting `base_unmodified` for `p00` would have inverted the apparent sign to **`-4.38 pp`**, proving the missing cell was essential.
2. **Per-family interaction heterogeneity (`32` worlds/family):**
   - `bool_circuit`: `p00 = 62.50%`, `p10 = 46.88%`, `p01 = 84.38%`, `p11 = 100.00%` → **`+31.25 pp`** (`10/2`, exact sign **`p = 0.0386`**).
   - `knights_knaves`: `p00 = 9.38%`, `p10 = 6.25%`, `p01 = 12.50%`, `p11 = 25.00%` → `+15.63 pp` (`7/2`, `p = 0.180`).
   - `prop_deduction`: `p00 = 78.13%`, `p10 = 81.25%`, `p01 = 65.63%`, `p11 = 78.13%` → `+9.38 pp` (`8/6`, `p = 0.791`).
   - `syllogism_fol`: `p00 = 50.00%`, `p10 = 68.75%`, `p01 = 56.25%`, `p11 = 71.88%` → `-3.13 pp` (`10/10`, `p = 1.0`).
   - `constraint_order`: `p00 = 9.38%`, `p10 = 18.75%`, `p01 = 34.38%`, `p11 = 34.38%` → `-9.38 pp` (`3/5`, `p = 0.727`).
3. **InterLoopBridge MLP standalone discovery:** Preserving ONLY the trained `0.78M`-param `InterLoopBridge` MLP + gates with both loop adapters OFF (`p00 = 41.88%`) raises logic accuracy **`+13.13 pp`** over Base (`28.75%`, CI `[+6.25, +20.00] pp`, `28/7`, `p_Holm15 = 0.00407`); `bridge_mlp_only` alone achieves **`41.25%`** (`+12.50 pp`, `p_Holm15 = 0.0116`). Conversely, removing the bridge when both loop adapters are ON (`no_bridge_all = 63.75%`, `+1.88 pp`, `p_Holm15 = 1.0`) causes no drop — establishing partial functional redundancy between the bridge MLP and dual-loop adapters when both loops are active, while both loops remain individually necessary (`remove_loop0 = -11.25 pp`, `p_Holm15 = 0.0176`; `remove_loop1 = -17.50 pp`, `p_Holm15 = 0.00211`; `full_v2 vs p00 = +20.00 pp`, `p_Holm15 = 1.83e-5`).
4. **Repaired same-background shams (`<=10%` dose contract):** Every sham was calibrated on `40` train-only prompts (`<=0.39%` train-only relative RMS error) and audited out-of-sample on `160` fresh canonical worlds against `p00` (`0.02%–1.68%` OOS relative mismatch on active passes; `within_10pct_oos = true` for all 5 shams). Full v2 beats `sham_both_bg_on` s1/s2 by **`+58.75 / +60.00 pp`** (`94/0`, `97/1`, `p_Holm15 = 1.5e-27 / 8.7e-27`), `loop1_only` beats `sham_loop1` s1/s2 by **`+40.00 / +44.38 pp`** (`p_Holm15 = 5.5e-15 / 1.3e-17`), and `loop0_only` beats `sham_loop0` s1 by **`+10.63 pp`** (`27/10`, `p_Holm15 = 0.0382`).

---

## Priority 1: Robust Internal Semantic Router & Independent 130-World OOD Risk Audit

Full receipts: `ROUTER_RISK.json`, `receipts/p1_router_predictions.json`, `receipts/p1_locked_router_policy.json`.

- **Strict anti-leakage protocol:** `960` train worlds (`2,880` canonical+paraphrase prompts) → `180` disjoint tune worlds (`120` logic across canonical/para/novel + `60` OOD including lookalikes; `3,150` threshold-margin candidates evaluated strictly on tune) → policy locked BEFORE touching `360` ID readout items (`160` canonical + `160` paraphrase + `40` novel unseen-domain templates) and `130` independent OOD audit worlds (`35` arithmetic, `35` code trace, `30` word/text, `30` adversarial logic lookalikes, canonical+paraphrase = `260` items; **`0` retuning after audit**).
- **Locked primary router:** **`hidden_L10_raw_centroid`** (frozen Base Loop-0 Layer-10 last-token state, `11/44` logical layers = `25%` of a full looped prefill, `~25 ms/prompt`, Base KV prefix reusable on OOD abstention; locked threshold `score = 0.996, margin = 0.00`).

### All 11 Locked Routers (Fresh ID Readout & Independent 130-World OOD Audit)

| Router Family | Locked `(s, m)` | Canon Route (`160`) | Para+Novel Route (`200`) | Abstain (`200`) | Wrong-Exp (`200`) | Para+Novel Acc (`200`) | OOD False Act (`130`) | OOD 95% UCB | Lookalike (`30`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Base Unmodified* | — | — | — | `100.0%` | `0.0%` | `34.50%` | `0/130` | `2.28%` | `0/30` |
| *Oracle Expert Ceiling* | — | `100.0%` | `100.0%` | `0.0%` | `0.0%` | `46.50%` | `0/130` | `2.28%` | `0/30` |
| `orig_v2_frozen` | `(0.966, 0.00)` | `100.0%` | `58.0%` | `42.0%` | `0.0%` | `46.00%` | **`6/130`** | **`8.91%`** | **`6/30`** |
| `orig_embed_recalibrated` | `(0.973, 0.02)` | `100.0%` | `43.5%` | `56.5%` | `0.0%` | `42.50%` | `0/130` | `2.28%` | `0/30` |
| `embed_para_centroid` | `(0.978, 0.02)` | `95.0%` | `83.0%` | `17.0%` | `0.0%` | `47.50%` | `0/130` | `2.28%` | `0/30` |
| `lexical_tfidf_len` | `(0.457, 0.16)` | `100.0%` | `99.0%` | `1.0%` | `0.0%` | `46.50%` | `0/130` | `2.28%` | `0/30` |
| **`hidden_L10_raw_centroid` (Primary)** | `(0.996, 0.00)` | **`100.0%`** | **`100.0%`** | **`0.0%`** | **`0.0%`** | **`46.50%`** | **`0/130`** | **`2.28%`** | **`0/30`** |
| `hidden_L14_raw_centroid` | `(0.993, 0.00)` | `100.0%` | `98.5%` | `1.5%` | `0.0%` | `46.50%` | `0/130` | `2.28%` | `0/30` |
| `hidden_L10_centered_centroid` | `(0.729, 0.06)` | `96.9%` | `86.0%` | `14.0%` | `0.0%` | `46.00%` | `0/130` | `2.28%` | `0/30` |
| `hidden_L14_centered_centroid` | `(0.732, 0.12)` | `98.1%` | `87.0%` | `13.0%` | `0.0%` | `46.00%` | `0/130` | `2.28%` | `0/30` |
| `concat_embed_L14_centered_centroid` | `(0.496, 0.16)` | `100.0%` | `100.0%` | `0.0%` | `0.0%` | `46.50%` | `0/130` | `2.28%` | `0/30` |
| `qwen3_8b_npu_raw_centroid` (XDNA2 NPU) | `(0.860, 0.02)` | `100.0%` | `92.5%` | `7.5%` | `0.0%` | `46.00%` | `0/130` | `2.28%` | `0/30` |
| `qwen3_8b_npu_centered_centroid` (XDNA2 NPU) | `(0.659, 0.16)` | `100.0%` | `87.0%` | `13.0%` | `0.0%` | `47.00%` | `0/130` | `2.28%` | `0/30` |

### Key P1 Findings
- **Over-abstention eliminated without OOD risk:** `hidden_L10_raw_centroid` cuts abstention by **`-56.5 pp`** vs `orig_embed_recalibrated` (`56.5% -> 0.0%`) and **`-42.0 pp`** vs `orig_v2_frozen` (`42.0% -> 0.0%`), with `0.0%` wrong-expert (`<2%`), **`0/130`** OOD false activations (95% UCB **`2.28%`** across all 130 worlds and **`2.95%`** across 100 unrelated worlds, both `<5%`), and **`0.0 pp`** OOD retention loss (`98.46%` vs Base `98.46%`).
- **Why `+4.0 pp` misses the `+8.0 pp` task-accuracy target:** `hidden_L10_raw_centroid` achieves **`100.0%` of the Oracle expert ceiling (`46.50%` vs `46.50%`)**, beating Base by **`+12.00 pp`** (CI `[+4.0, +20.0] pp`, `47/23`, `p = 0.00558`). On `paraphrase_160`, it gains `+5.63 pp` over tuned original (`46.88%` vs `41.25%`); on `novel_40`, the frozen v2 experts themselves score **`45.00%`** vs Base **`47.50%`** (`-2.5 pp`), so routing into experts on `novel_40` cannot exceed `45.0%`. Thus routing is solved, while expert generalization to novel surface templates is the true remaining ceiling.
- **Strong cheap comparator:** `lexical_tfidf_len` (`0.93 s` CPU fit+transform total) reaches `99.0%` para+novel routing, `0/130` OOD, and identical `46.50%` task accuracy — confirming that surface-form + semantic diversity in `worlds04` is cleanly separable even cheaply, while `hidden_L10_raw_centroid` eliminates the final `1.0%` abstention and beats external 8B NPU embeddings (`92.5%` / `87.0%`) on paraphrase/novel ID recall.

---

## Priority 2: Autonomous Sequential LoopMoLE (Zero Generator Metadata)

Full receipts: `SEQUENTIAL_HANDOFF.json`, `receipts/p2_sequential_predictions.json`.

### Cache-Switch Correctness Verification (`E3 -> E0` Switch)
- **Prefix recomputation under new active expert:** `recomputed_prefix_16tok_exact_match = true`, `recomputed_prefix_top1_match = true`, `recomputed_prefix_last_logit_max_abs = 0.25` (BF16 numerical tolerance).
- **Stale-KV negative diagnostic (reusing E3 KV under E0):** `max_abs_error = 13.125`, confirming prefix recomputation is mandatory when switching experts.

### Nine-Arm Comparison on `72` Fresh Mixed Multi-Regime Worlds
Compositions: `24` `mixed_bool_ord` (`bool_circuit -> constraint_order`), `24` `mixed_prop_syl` (`prop_deduction -> syllogism_fol`), and `24` new `mixed_bool_syl` (`bool_circuit -> syllogism_fol`). Zero generator metadata passed to any autonomous arm; malformed Stage-1 outputs explicitly fall back to `BASE` on the full prompt (never coerced to `0`/`FALSE`).

| Arm | ITT Acc (`72`) | Proof Valid | `bool->ord` (`24`) | `bool->syl` (`24`) | `prop->syl` (`24`) | Stage-1 Acc | Malformed Fallback | Calls / World | Total Tokens | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_shot_base` | `33.33%` | `33.33%` | `12.50%` | `33.33%` | `54.17%` | — | — | `1.000` | `41,063` | `225.9` |
| `single_shot_p1_routed` | `33.33%` | `33.33%` | `12.50%` | `33.33%` | `54.17%` | — | — | `1.000` | `40,590` | `327.2` |
| `best_static_expert_1shot` (`E4`) | `36.11%` | `36.11%` | `12.50%` | `41.67%` | `54.17%` | — | — | `1.000` | `38,796` | `306.1` |
| **`two_stage_base_base` (Compute-Matched Ref)** | **`20.83%`** | `20.83%` | `4.17%` | `25.00%` | `33.33%` | `77.78%` | `4.17%` | `1.958` | `51,809` | `223.3` |
| `two_stage_same_expert_e1_e1` | `29.17%` | `26.39%` | `0.00%` | `33.33%` | `54.17%` | `65.28%` | `29.17%` | `1.708` | `44,464` | `249.7` |
| `two_stage_same_expert_static` (`E4->E4`) | `19.44%` | `18.06%` | `0.00%` | `29.17%` | `29.17%` | `90.28%` | `4.17%` | `1.958` | `51,970` | `439.4` |
| **`autonomous_parser_seq_p1` (Primary)** | **`47.22%`** | **`45.83%`** | **`62.50%`** | `25.00%` | **`54.17%`** | `65.28%` | `29.17%` | `1.708` | `42,260` | `467.4` |
| **`autonomous_lm_planner_seq_p1` (Base-LM Self-Decomp)** | **`41.67%`** | `40.28%` | **`54.17%`** | `20.83%` | `50.00%` | `55.56%` | `29.17%` | `2.708` | `87,497` | `234.0` |
| `oracle_decomp_oracle_route` | `40.28%` | `34.72%` | `62.50%` | `29.17%` | `29.17%` | `98.61%` | `1.39%` | `1.986` | `48,958` | `415.7` |

### Key P2 Contrasts (10-Contrast Holm-Bonferroni Family)
- **`autonomous_parser_seq_p1` vs `two_stage_base_base` (Primary):** **`+26.39 pp`** (`47.22%` vs `20.83%`, 95% CI `[+11.11, +40.28] pp`, `26/7`, exact sign `p = 0.00132`, **`p_Holm10 = 0.0132`**) using **18.4% fewer total tokens** (`42,260` vs `51,809`) and `1.708` vs `1.958` calls/world!
- **`autonomous_lm_planner_seq_p1` vs `two_stage_base_base`:** **`+20.83 pp`** (`41.67%` vs `20.83%`, 95% CI `[+6.94, +34.72] pp`, `21/6`, `p = 0.00593`, **`p_Holm10 = 0.0474`**) with **`72/72` (`100%`)** valid Base-LM self-decompositions directly from raw prompt text (`+39,707` planner tokens included in full cost accounting).
- **`autonomous_parser_seq_p1` vs `two_stage_same_expert_static` (`E4->E4`):** **`+27.78 pp`** (`31/11`, `p = 0.00289`, **`p_Holm10 = 0.0260`**).
- **Mechanistic insight on `mixed_bool_ord` vs `mixed_prop_syl`:** On `mixed_bool_ord`, sequential handoff into `E0` drives a massive **`+58.33 pp`** surge over `two_stage_base_base` (`62.50%` vs `4.17%`) and **`+50.00 pp`** over 1-shot Base (`12.50%`). Conversely, on `mixed_prop_syl`, `oracle_decomp_oracle_route` scored `29.17%` because `E1` struggled on 4-premise mixed syllogisms, whereas the autonomous planners' explicit BASE fallback on malformed Stage-1 outputs recovered `54.17%` / `50.00%` — demonstrating that strict malformed-output BASE fallback is an essential safety mechanism rather than a cosmetic detail.

---

## Priority 3: Positive-Gain Gradient Geometry & DataGoblin Transfer Gate (Partial — Preserved Honestly)

Full receipt: `receipts/p3_positive_gain_summary.json`.

### Completed P3 Assets
1. **Shared train-only Base STaR/SimPO pool (`p3_shared_train_pool.json`, uploaded to HF):** Built once in `40.9 min` GPU wall time (`13:15–13:56+08:00`) for all matched arms:
   - `constraint_order` (`n = 192`): Base greedy `26/192` (`13.54%`), `166` verified SimPO negative traces, `12` self-verified Base STaR traces.
   - `syllogism_fol` (`n = 192`): Base greedy `118/192` (`61.46%`), `74` verified SimPO negative traces, `33` self-verified Base STaR traces.
2. **AMD XDNA2 NPU `Theta-1B` weight-space priors (`p3_theta1b_npu_priors.pt`, uploaded to HF, `0 MiB` GPU VRAM):** Encoded and description-decoded 5 Nanbeige4.3-3B core BPD matrices (`L21`/`L14` `down_proj`, `up_proj`, `q_proj`; `null_recon_cos = 0.7607–0.7673`, anchored description shift `2.72%–2.95%`, principal subspace overlap `0.0054–0.0186` vs historical GPU Theta-1B Qwen8B priors — `3.6×` to `9.5×` above random expectation).
3. **Exact-parameter-matched P3 runner (`phase_p3_positive_gain.py`):** Locks `22,577,152` trainable parameters (`bridge_mlp` ON, `bridge_gamma` OFF & frozen at 0, `loop1_gates` OFF), train-only `V_grad` decoupled `(16,16)` vs tied `(32)` from `g_tied = g0 + g1`, exact rank-16 factored curvature line search (zero dense SVD), dual `fixed_final` + `val_selected` evaluation, and OOD routed evaluation.

### Deferred Arms & Exact Cause
- All `18` scheduled training runs across Blocks 1–3 (`VGRAD_DECOUPLED`, `VGRAD_TIED`, `VGRAD_DECOUPLED_CURV`, `VGRAD_DECOUPLED_SFTONLY`, `VGRAD_TIED_SFTONLY`, `RANDORTH_DECOUPLED` across seeds `30391`/`30491` and both families) were cleanly preserved in `skipped_due_to_deadline`.
- **Exact cause:** During `13:56–14:07+08:00`, a dense `[2560, 10496]` CPU SVD inside `_eval_train_audit_nll` bottlenecked curvature line search. We replaced it with the mathematically identical exact rank-16 factored update `(b_unit * eps) @ a_unit` (zero SVD) and re-queued via VRAMorama at `14:08+08:00`; a concurrent sibling session's long-queued GPU lease (`nan04_phase_c_v3`, `12,500 MiB`) was legitimately admitted first in VRAMorama FIFO and held the RTX 5080 past the `14:47+08:00` cutoff. Zero sibling processes were interrupted.
- **DataGoblin transfer verdict:** **`DO_NOT_PORT_TO_DATAGOBLIN_YET`** (`single_root_positive_gain_cleared_ge_8pp_both_base_and_tied = false`, `second_model_root_tested = false`).

---

## AMD Ryzen AI XDNA2 NPU Delegation (`0 MiB` Discrete GPU VRAM)

Full receipt: `receipts/npu_qwen3_theta_receipt.json`. Executed concurrently with RTX 5080 CUDA runs (`cuda_initialized_in_npu_process = false`, `discrete_gpu_vram_mib = 0`):

- **`Qwen3-Embedding-8B` (`qwen3-embedding-8b-npu`):** Load `16.66 s`, peak host RSS `2.29 GB`, live 512-d Theta LAPE `91.9 tok/s` (`144` NPU dispatches), family descriptions `70.9–75.5 tok/s`, and `1,280` P1 router comparator prompts (`213,377` tokens across `train_sub`, `tune`, `readout_canon/para/novel`, and `ood_audit` at `105.3–132.7 tok/s`, `82,368` NPU dispatches).
- **`Theta-1B` (`theta-1b-npu`):** Load `2.20 s`, peak host RSS `2.12 GB`, encode `9.34–10.68 s`/window, null decode `9.84–10.19 s`/window, description decode `9.41–10.69 s`/window (`264` NPU dispatches/pass) across all 5 core Nanbeige4.3 BPD matrices.

---

## Pinned EvalMath Strict Preflight Verdicts

Exact verified blob SHA-1: `bc45006d675378ab963aae42dd3270939e25e150` (`preflight.py --strict --report`). All 6 reports are preserved verbatim in `receipts/evalmath_report_*.json`:

| Preflight Report | Exit | Verdict | Gate | Mean Effect | Var. Floor | `uq_sham` | Min Roots | Verbatim Reasons |
|---|---:|---|---|---:|---:|---:|---:|---|
| `evalmath_report_p0_factorial_160.json` (`d_w / 2`) | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `0.0437` | `0.5000` | `0.5000` | `9` | `heldout_unsealed`, `target_below_mechanistic_variation_floor`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |
| `evalmath_report_p0_same_bg_80pairs.json` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `0.2000` | `1.0000` | `1.0000` | `9` | `heldout_unsealed`, `target_below_mechanistic_variation_floor`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |
| `evalmath_report_p0_loop1_160.json` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `0.0875` | `1.0000` | `1.0000` | `9` | `heldout_unsealed`, `target_below_mechanistic_variation_floor`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |
| `evalmath_report_p1_router_200.json` | `2` | `PILOT_EFFECT_BELOW_FLOOR` | `BLOCKED` | `0.0400` | `0.0800` | `0.0000` | `8` | `heldout_unsealed`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |
| `evalmath_report_p2_sequential_72.json` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `0.2639` | `1.0000` | `1.0000` | `8` | `heldout_unsealed`, `target_below_mechanistic_variation_floor`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |
| `evalmath_report_p2_lm_planner_72.json` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `0.2083` | `1.0000` | `1.0000` | `8` | `heldout_unsealed`, `target_below_mechanistic_variation_floor`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |

**Note on EvalMath's `upper_sham_quantile = 1.0`:** Pinned `preflight.py` computes `max(abs(sham))` per binary world/pair. Because physically dose-matched random shams in P0 *destroy* accuracy (`41.88% -> 1.88%`, i.e., `sham = -1.0` on solved worlds) and single binary worlds in P2 placebo arms flip by `+-1.0`, EvalMath's undirected `|sham|` quantile hits `1.0` even when trained interventions move strongly in the positive direction (`+20.0 pp` in P0, `+26.39 pp` in P2). All gates remain strictly `BLOCKED` and `confirmation_authorized = false`.

---

## Compute Expenditure, Statistical Limitations & Artifacts

- **Actual compute expenditure (`COMPUTE_RECEIPT.json`):**
  - Local RTX 5080 Laptop GPU active compute: **`15,599.8 s` (`4.333 h`)** across P0 (`7,765.7 s`, `9.28 GiB` peak), P1 (`1,344.9 s`, `9.37 GiB` peak), P2 (`3,386.2 s`, `9.59 GiB` peak), and P3 partial pool+attempt (`3,103.0 s`).
  - Local AMD Ryzen AI XDNA2 NPU (`aie2p`): **`2,110.3 s`** (`0 MiB` discrete GPU VRAM, concurrent with GPU).
  - Total campaign wall clock: **`7.24 h`** (`07:32:24` to `14:46:58+08:00`, within the `8.0 h` budget).
  - **Colab expenditure: `0` CUs.**
- **Statistical limitations:**
  - `n_model_roots = 1` (`Nanbeige/Nanbeige4.3-3B`); all world-level p-values and bootstrap CIs are conditional on one base model and one published v2 checkpoint root, NOT multi-root confirmation.
  - All confirmation partitions (`ARG-03-N`, `NC09`, `AMM03-11`, `FSI04`, sealed DataGoblin partitions) remain strictly untouched.
  - P0's `+8.75 pp` pooled 2×2 interaction has wide world-level variance (SD `74.72 pp`, CI `[-2.50, +20.00] pp`), reflecting strong positive synergy in `bool_circuit` (`+31.25 pp`) offset by weak/negative interaction in `constraint_order` (`-9.38 pp`).
  - P3's matched training tournament did not complete within the 8-hour window due to VRAMorama FIFO contention.
- **Artifact storage:**
  - Compact code, reports, manifests, and scrubbed JSON receipts (`~4.5 MiB`, well under `100 MiB`): committed directly in `research/bpd_foundations/nan_theta04/` with SHA-256 verification in `SHA256SUMS.txt`.
  - Large binary artifacts (`2,226.86 MiB` total: `p0_repaired_shams.pt`, `p1_features_cache.npz`, `p1_qwen3_8b_npu_features.npz`, `p3_theta1b_npu_priors.pt`, full `worlds04_frozen.json`, `p3_shared_train_pool.json`): uploaded to Hugging Face dataset `AlephFunk/nan-theta04-router-synergy` at immutable revision `65b5f8d81afc7dfdb05e7adb2a405e039c88bff9`, indexed in `HF_ARTIFACTS_MANIFEST.json`.

---

## Next Justified Research Decision

**Resume Priority 3 Block 1 (`VGRAD_DECOUPLED` vs `VGRAD_TIED` + `VGRAD_DECOUPLED_CURV`, `6` runs, ~30–35 min GPU) directly from the already-cached `p3_shared_train_pool.json` using the fixed rank-16 factored `phase_p3_positive_gain.py` once the RTX 5080 queue clears, AND pair that single-root positive-gain verdict with a second independent model root before any DataGoblin port.** In parallel, deploy `hidden_L10_raw_centroid` (alongside the deterministic text parser + strict BASE fallback from P2) as the default LoopMoLE routing layer on development benchmarks, and train stronger paraphrase/novel-template experts (`novel_40` generalization) rather than tuning the already Oracle-saturated router.
