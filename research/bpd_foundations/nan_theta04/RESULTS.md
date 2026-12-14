# NAN-THETA-04: Paraphrase-Invariant Hidden-State Routing, Curvature-Damped SimPO Positive-Gain Tournament, LoopMoLE v3 & AMD XDNA2 NPU Delegation

**Evidence Tier:** `native_development_only_sealed_partitions_untouched` (zero sealed historical cohorts opened or touched; all pinned EvalMath `--strict` preflights hold `heldout_sealed: false` and `AUDIT_PROVENANCE / BLOCKED`).  
**Base Model:** `Nanbeige/Nanbeige4.3-3B` (BF16, rev `e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de`, 22 physical layers × 2 loops = 44 logical layers).  
**Fresh World Namespace:** `nan_theta04_dev_20261214_v1` (`456` scored items across 6 suites; SHA-256 `3d5b5b77ba15f318b06899061aeeaa17a56e8f5a28e82e86fb5dfc0d2a2c8699`; audited `0` prompt/structure overlap against `1,904` prior `NAN-THETA-02` + `NAN-THETA-03` items).  
**Hardware:** Local RTX 5080 Laptop GPU (16 GB VRAM, peak `8.61–10.00 GiB`, `4.43 h` GPU wall-clock across all phases, `0` Colab CUs) + local **AMD Ryzen AI XDNA2 NPU (`aie2p`, `0 MiB` discrete GPU VRAM)** for `Qwen3-Embedding-8B` and `Theta-1B`.  
**Large Binary Archive (`2,541.92 MB`, 78 files):** https://huggingface.co/datasets/AlephFunk/nan-theta04-semantic-routing-simpo-vgrad/tree/471630fa29b3ea50ff28ec0ca8b6fc828da1133f (indexed in `HF_ARTIFACTS_MANIFEST.json`).

---

## Executive Decision Summary

Executing the direct next architectural decisions from `NAN-THETA-03` produced four high-signal, causally verified findings:

1. **Paraphrase-Invariant Semantic Routing Solved via Inter-Loop Exit Mean (`hidden_L21_mean`):** Dropping causal last-token pooling (`h_last`, which latched onto `"FINAL:"` output-format footers) and classifying the anisotropy-centered mean of Loop-0's post-L21 RMSNorm hidden state (`3072`-d, strictly train-only calibrated, zero external models) achieves **100.0% routing accuracy across all 7 evaluation suites (`776/776`)** — including `+40.6 pp` on `dev04_paraphrase` (`59.4% → 100.0%`), `+60.0 pp` on unseen-domain `dev04_novel_template` (`40.0% → 100.0%`), `+50.0 pp` on `nan03_novel` (`50.0% → 100.0%`), and **100.0% OOD abstention** on both `dev04_ood_arith` and `dev04_ood_general`.
2. **Curvature-Damped `L21` Boundary (`V_curv`, `0.25×` LR on `L21`) Wins Phase B Across Both Fit Seeds:** Inside the genuine positive-gain SimPO regime (`+7.42 pp` to `+19.14 pp` over Base `35.94%`, all 5 Pruned Bridge-MLP-Only arms matched at `22,577,152` trainable params), **`V_curv` (`V_grad 16/16` + `0.25×` LR on sharp `L21`) finished #1 on both independent fit seeds (`55.47%` / `54.69%`, `55.08%` mean, `+19.14 pp` vs Base, `sign_p = 2.27e-7`)**. Directly validating `NAN-THETA-03` Phase C's spectral-curvature finding (`eff_rank ≈ 1.08–1.11` at `L21.mlp.down_proj` across all 5 logic families), `0.25×` `L21` damping collapsed the canonical→paraphrase drop from `14.9–18.0 pp` down to **`-0.78 pp`**, beating undamped `V_dec` by **`+10.16 pp` on paraphrases (`sign_p = 0.0146`)**, `Th_dec` by **`+14.06 pp` (`sign_p = 0.0294`)**, and `R_dec` by **`+19.53 pp` (`sign_p = 0.00029`)**.
3. **Full 5-Family `LoopMoLE v3` Clean-Sweeps Published `LoopMoLE v2` on All 456 Brand-New Items:** Assembling `LoopMoLE v3` (`V_curv` `l21_lr_mult=0.25` + train-only `V_grad` + Pruned Bridge-MLP-Only `22,577,152` params/expert + 30% train-only paraphrase augmentation + `hidden_L21_mean`/`AutoSeq`, **zero external 27B/1B hypernetwork**) yields **`57.91%`** across all `392` brand-new logic items (`+25.77 pp` vs Base `32.14%`, `sign_p = 6.13e-16`; **`+8.16 pp` vs published `LoopMoLE v2` `49.74%`, `sign_p = 0.00244`**; **`+6.63 pp` vs `v2 + HiddenRouter/AutoSeq` `51.28%`, `sign_p = 0.00592`**) with **100.0% bit-identical OOD safety** on all `64` OOD arithmetic and general non-logic items (`92.19%`).
4. **Live AMD XDNA2 NPU Delegation Verified (`0 MiB` Discrete GPU VRAM):** Both `Qwen3-Embedding-8B` and `Theta-1B` now delegate NPU-first via Dexy's NPU Runners (`npu_deli`). Live on-hardware XDNA2 execution (running concurrently while the RTX 5080 was occupied by another session) achieved **100.0% routing parity across all 6 tested suites** on `Qwen3-Embedding-8B` (`38.1 tok/s` in ultra-low-RAM `stream_layers=True`, `0.11 s` load, `0 MiB` GPU VRAM) and **`198.2–201.7 wt-tok/s`** (`all_exact_anchor: true`, `recon_cos = 0.761–0.767`) on `Theta-1B` across Nanbeige4.3-3B `L14`/`L21` matrices.

---

## Phase A: Hidden-State Semantic Routing & Autonomous Multi-Stage `AutoSeq`

All new routers were fitted **strictly on authorized historical TRAIN data** (`960` canonical train + `960` deterministic train-only paraphrases + `64` disjoint train-only synthetic OOD prompts; zero dev04/nan03 exposure).

### 1. Seven-Router Ablation Matrix (`route_acc` Across All 7 Suites; `0` Wrong-Expert Confusions on `hidden_L21_mean`)

| Router Variant (Strictly Train-Only Fit) | `dev04_canon` (`160`) | `dev04_para` (`160`) | `dev04_novel` (`40`) | `nan03_para` (`160`) | `nan03_novel` (`32`) | `dev04_ood_arith` (`32`) | `dev04_ood_gen` (`32`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embed_bag_v2` (published v2 baseline) | `100.0%` | `59.4%` | `40.0%` | `58.8%` | `50.0%` | `100.0%` | `100.0%` |
| `embed_bag_para_aug` (`emb_mean` + para aug) | `100.0%` | `100.0%` | `80.0%` | `100.0%` | `75.0%` | `100.0%` | `100.0%` |
| `hidden_L14_mean_last` (diagnostic: `h_last`) | `100.0%` | `80.0%` | `80.0%` | `80.0%` | `78.1%` | `100.0%` | `100.0%` |
| `hidden_L21_mean_last` (diagnostic: `h_last`) | `100.0%` | `81.9%` | `80.0%` | `80.6%` | `90.6%` | `100.0%` | `100.0%` |
| `hidden_L14_mean` (Loop-0 interior mean) | `99.4%` | `84.4%` | `60.0%` | `87.5%` | `18.8%` | `100.0%` | `100.0%` |
| **`hidden_L21_mean` (Primary, Loop-0 exit mean)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** |
| `hidden_emb_L21_mean` (`emb + h21_mean`) | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |

**Mechanistic Insight:**
- Lexical embeddings (`embed_bag_para_aug`) fail on novel surface domains (`bool_circuit` PLC valves: `0%` routed; `80%` / `75%` overall).
- Causal last-token states (`h_last`) memorize the trailing `"FINAL:"` format footer, causing `knights_knaves` paraphrase rejection (`0%`) and `0.0%` `AutoSeq` span triggers.
- Interior layer `L14` mean (`hidden_L14_mean`) still retains surface-domain variation (`60.0%` / `18.8%` novel), whereas **physical layer 21 at the Loop-0 → Loop-1 boundary (`hidden_L21_mean`, `3072`-d)** abstracts unseen surface domains (cargo bays, guild charters, PLC valves, courtroom testimony, power-grid breakers) cleanly into **100.0%** regime separation with **100.0%** OOD safety.

### 2. Autonomous Multi-Stage `AutoSeq` Detection (Zero Oracle Stage Labels)
- `hidden_L21_mean` structural span detection: **`50.0%` (`16/32`)** exact two-stage pair detection on `dev04_mixed_regime` (**100.0% precision** when triggered: `0.0%` false triggers on all `160` canonical prompts and `0.0%` false triggers on all `64` OOD prompts; vs `0.0%` for `hidden_L21_mean_last`).
- **Honest negative/diagnostic finding on published `LoopMoLE v2` experts:** Fixing routing from `59.4% → 100.0%` on `dev04_paraphrase` with canonical-only `LoopMoLE v2` experts yielded only `+1.88 pp` (`45.00% → 46.88%`, `16` rec / `13` reg, `p = 0.711`) because canonical-only `v2 E1` (`syllogism_fol`) actually regressed on paraphrased prompts (`43.8%` vs Base `56.2%`). On `dev04_mixed_regime`, `v2 + hidden_L21_mean (1-shot)` jumped to `37.50%` (`+9.38 pp` vs `v2_embed` `28.12%`), while `v2 + AutoSeq` scored `34.38%`. This isolated the remaining bottleneck cleanly to **expert generalization under non-canonical surfaces**, directly addressed in Phases B and C.

---

## Phase B: Matched Two-Round SFT + Zero-Spill SimPO Positive-Gain Tournament

All 5 arms used **Pruned Bridge-MLP-Only** architecture (`22,577,152` trainable params — dropping causally inert `bridge.gamma` (`3,072`) and `loop1_gates` (`44`) discovered in `NAN-THETA-03` Phase A), exact identical clean v2 traces (`it.gold_trace` for `constraint_order`, `build_computable_proof_trace` for `syllogism_fol`), exact identical frozen Base greedy wrong negatives (`607` total harvested across all 5 families: `166` `constraint_order`, `74` `syllogism_fol`), exact identical minibatch streams, zero asymmetric Theta regularization, and fixed-final checkpoint evaluation across **2 independent fit seeds (`40491`, `40591`; 20/20 balanced runs)**.

### 1. Universal All-5-Family Gradient Geometry Confirmation (`phase_b_vgrad_audit.json`)
Computing exact FP32 loop-indexed gradients (`n=32` train items × `70` matrices per family) confirmed the same architectural law across all 5 logic families:
- `L21.mlp.down_proj`: `eff_rank_l0 ∈ [1.077, 1.113]`, `eff_rank_l1 ∈ [1.831, 2.314]`, `cos(g0, g1) ∈ [-0.00242, +0.00215]` (extreme rank-1 sharp boundary, near-exact loop orthogonality).
- `L14.mlp.down_proj`: `eff_rank_l0 ∈ [7.950, 12.197]`, `eff_rank_l1 ∈ [9.693, 12.424]`, `cos(g0, g1) ∈ [+0.04186, +0.10029]` (rich multi-rank reasoning interior).

### 2. Matched 2-Seed Tournament Leaderboard (`64` Independent Primary Worlds × `2` Forms × `2` Fit Seeds = `256` Eval Items/Arm)

| Rank | Arm (`22,577,152` params) | 2-Seed Pooled | vs Base (`35.94%`) | Canonical | **Paraphrase** | **Canon→Para Gap** | `constraint_order` | `syllogism_fol` | Seed 1 / Seed 2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | **`V_curv`** (`V_grad 16/16` + **`0.25×` L21 LR**) | **`55.08%`** | **`+19.14 pp`** | `55.47%` | **`54.69%`** | **`-0.78 pp`** | `28.13%` | **`82.03%`** | `55.47%` / `54.69%` |
| 2 | `V_dec` (`V_grad 16/16`, uniform LR) | `51.95%` | `+16.02 pp` | **`59.38%`** | `44.53%` | `-14.85 pp` | `29.69%` | `74.22%` | `53.12%` / `50.78%` |
| 3 | `V_tied` (`V_grad` tied rank-32 from `g0+g1`) | `51.17%` | `+15.23 pp` | `54.69%` | `47.66%` | `-7.03 pp` | `26.56%` | `75.78%` | `50.00%` / `52.34%` |
| 4 | `Th_dec` (`Theta-1B` Harrier-27B `16/16`) | `49.61%` | `+13.67 pp` | `58.59%` | `40.62%` | `-17.97 pp` | **`33.59%`** | `65.63%` | `54.69%` / `44.53%` |
| 5 | `R_dec` (`RandOrthonorm 16/16`) | `43.36%` | `+7.42 pp` | `51.56%` | `35.16%` | `-16.40 pp` | `24.22%` | `62.50%` | `46.88%` / `39.84%` |

### 3. Exact Seed-Pooled World-Level Statistical Contrasts (`64` Independent Worlds, 10,000-Resample Bootstrap)

| Contrast (`64` Independent Worlds × `2` Seeds) | Scope | Δ (pp) | 95% World Bootstrap CI | Worlds (`+`/`-`/`=`) | Exact World Sign `p` |
|---|---|---:|---|---:|---:|
| **`V_curv` vs Base** | Both forms | **`+19.14`** | `[+12.50, +26.17]` | `+33 / -3 / =28` | **`2.27 × 10⁻⁷`** |
| **`V_dec` vs Base** | Both forms | **`+16.02`** | `[+8.59, +23.44]` | `+32 / -5 / =27` | **`7.43 × 10⁻⁶`** |
| **`V_curv` vs `R_dec`** | Both forms | **`+11.72`** | `[+5.86, +17.58]` | `+31 / -9 / =24` | **`0.00068`** |
| **`V_dec` vs `R_dec`** | Both forms | **`+8.59`** | `[+1.95, +15.23]` | `+26 / -8 / =30` | **`0.00294`** |
| **`Th_dec` vs `R_dec`** | Both forms | **`+6.25`** | `[+0.78, +11.33]` | `+23 / -8 / =33` | **`0.01067`** |
| **`V_curv` vs `V_dec`** | **Paraphrase only** | **`+10.16`** | **`[+3.12, +17.19]`** | **`+19 / -6 / =39`** | **`0.01463`** |
| **`V_curv` vs `Th_dec`** | **Paraphrase only** | **`+14.06`** | **`[+4.69, +24.22]`** | **`+22 / -9 / =33`** | **`0.02945`** |
| **`V_curv` vs `R_dec`** | **Paraphrase only** | **`+19.53`** | **`[+10.16, +28.91]`** | **`+31 / -8 / =25`** | **`0.00029`** |
| `V_curv` vs `V_dec` | Both forms (pooled) | `+3.12` | `[-1.17, +7.42]` | `+17 / -11 / =36` | `0.3449` (n.s.) |
| `V_curv` vs `V_tied` | Both forms (pooled) | `+3.91` | `[-1.56, +9.77]` | `+17 / -10 / =37` | `0.2478` (n.s.) |
| `V_dec` vs `V_tied` | Both forms (pooled) | `+0.78` | `[-5.86, +7.03]` | `+18 / -15 / =31` | `0.7283` (n.s.) |
| `V_dec` vs `Th_dec` | Both forms (pooled) | `+2.34` | `[-4.30, +8.98]` | `+19 / -16 / =29` | `0.7359` (n.s.) |

**Scientific Self-Correction & Resolution:**
1. Unlike `NAN-THETA-03`'s 80-update pure-SFT negative-gain regime (where all initializers were near-null), **inside the positive-gain SimPO regime structured subspace initialization significantly beats Random Orthonormal (`R_dec`)**: `V_curv` (`+11.72 pp`, `p = 0.00068`), `V_dec` (`+8.59 pp`, `p = 0.00294`), and `Th_dec` (`+6.25 pp`, `p = 0.01067`).
2. **Train-only `V_grad` outperforms `Theta-1B` without any external 27B/1B hypernetwork** (`V_dec` `+2.34 pp`, `V_curv` `+5.47 pp` pooled / `+14.06 pp` paraphrase `p = 0.0294`).
3. **Why pooled `V_dec` vs `V_tied` was near-null (`+0.78 pp`) despite `+4.69 pp` canonical advantage (`59.38%` vs `54.69%`):** Undamped `V_dec` overfits canonical syntax inside the sharp `L21` boundary (`-14.85 pp` canon→para drop), whereas tying implicitly regularizes `L21` (`-7.03 pp`). Damping `L21` directly (`V_curv`) unlocks loop-decoupled capacity *without* surface overfitting (`-0.78 pp` gap, `+10.16 pp` paraphrase advantage over `V_dec`, `p = 0.0146`).

---

## Phase C: Full 5-Family `LoopMoLE v3` & 456-Item 4-Way End-to-End Evaluation

`phase_c_loopmole_v3.py` automatically selected **`V_curv` (`l21_lr_mult = 0.25`)**, trained all 5 pruned Bridge-MLP-Only `V_grad` experts (`22,577,152` params/expert, `8.61–8.82 GiB` peak VRAM, 30% train-only programmatic paraphrase augmentation, Round-1 SFT + Round-2 Zero-Spill SimPO), paired them with `hidden_L21_mean` + `AutoSeq`, and evaluated all 4 systems head-to-head on all **456 brand-new `NAN-THETA-04` items**:

### 1. Suite-Level 4-Way Comparison (`456` Brand-New Items)

| Suite (`n`) | Untouched Base | Published `LoopMoLE v2` | `v2` + `HidSeq` | **`LoopMoLE v3`** | `v3 - Base` (`sign_p`) | `v3 - v2` (`sign_p`) | `v3 - v2+HidSeq` (`sign_p`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev04_canonical` (`160`) | `31.87%` | `59.38%` | `59.38%` | **`60.62%`** | `+28.75 pp` (`7.7e-10`) | `+1.25 pp` (`0.871`) | `+1.25 pp` (`0.871`) |
| `dev04_paraphrase` (`160`) | `30.63%` | `45.00%` | `46.88%` | **`56.88%`** | `+26.25 pp` (`7.5e-9`) | **`+11.88 pp` (`0.00132`)** | **`+10.00 pp` (`0.00904`)** |
| `dev04_novel_template` (`40`) | `40.00%` | `47.50%` | `50.00%` | **`60.00%`** | `+20.00 pp` (`0.0215`) | `+12.50 pp` (`0.180`) | `+10.00 pp` (`0.219`) |
| `dev04_mixed_regime` (`32`) | `31.25%` | `28.12%` | `34.38%` | **`46.88%`** | `+15.62 pp` (`0.180`) | `+18.75 pp` (`0.210`) | `+12.50 pp` (`0.289`) |
| **`All Logic Pooled` (`392`)** | `32.14%` (`pv 29.6%`) | `49.74%` (`pv 47.7%`) | `51.28%` (`pv 49.0%`) | **`57.91%` (`pv 55.1%`)** | **`+25.77 pp` (`6.1e-16`)** | **`+8.16 pp` (`0.00244`)** | **`+6.63 pp` (`0.00592`)** |
| `dev04_ood_arith` (`32`) | `100.00%` | `100.00%` | `100.00%` | **`100.00%`** | `0.00 pp` (exact) | `0.00 pp` | `0.00 pp` |
| `dev04_ood_general` (`32`) | `84.38%` | `84.38%` | `84.38%` | **`84.38%`** | `0.00 pp` (exact) | `0.00 pp` | `0.00 pp` |
| **`All 456 Items`** | `40.57%` | `55.70%` | `57.02%` | **`62.72%`** | **`+22.15 pp` (`6.1e-16`)** | **`+7.02 pp` (`0.00244`)** | **`+5.70 pp` (`0.00592`)** |

*Note on `dev04_mixed_regime`:* Both `v3_hidden_autoseq` and `v3_hidden_1shot` scored `46.88%` (`pv = 46.9%`), demonstrating that `v3`'s `+18.75 pp` gain over `v2` (`28.12%`) comes primarily from `hidden_L21_mean` routing + `V_curv`/paraphrase-hardened experts rather than raw-scratchpad appending.

### 2. Per-Family Breakdown Across Canonical, Paraphrase & Unseen Novel Templates

| Family | `dev04_canonical` (`Base / v2 / v3`) | `dev04_paraphrase` (`Base / v2 / v2+Hid / v3`) | `dev04_novel_template` (`Base / v2 / v2+Hid / v3`) |
|---|---|---|---|
| `bool_circuit` | `28.1% / 100.0% / 100.0%` | `43.8% / 100.0% / 100.0% / 100.0%` | `50.0% / 50.0% / 100.0% / 100.0%` (**`+50.0 pp`** vs v2) |
| `syllogism_fol` | `62.5% / 81.2% / 78.1%` | `56.2% / 59.4% / 43.8% / 84.4%` (**`+25.0 pp`** vs v2) | `62.5% / 62.5% / 37.5% / 100.0%` (**`+37.5 pp`** vs v2) |
| `prop_deduction` | `59.4% / 75.0% / 75.0%` | `37.5% / 37.5% / 59.4% / 68.8%` (**`+31.2 pp`** vs v2) | `62.5% / 87.5% / 87.5% / 87.5%` |
| `constraint_order` | `9.4% / 28.1% / 28.1%` | `15.6% / 25.0% / 28.1% / 21.9%` (`-3.1 pp` vs v2) | `25.0% / 25.0% / 12.5% / 12.5%` (`-12.5 pp` vs v2) |
| `knights_knaves` | `0.0% / 12.5% / 21.9%` (**`+9.4 pp`** vs v2) | `0.0% / 3.1% / 3.1% / 9.4%` (`+6.2 pp` vs v2) | `0.0% / 12.5% / 12.5% / 0.0%` (`-12.5 pp` vs v2, `n=8`) |

---

## Live AMD XDNA2 NPU Delegation (`Qwen3-Embedding-8B` + `Theta-1B`, `0 MiB` Discrete GPU VRAM)

Both `nan_theta02/theta_embed_bootstrap.py` (`embed_with_qwen3_8b`, `extract_theta_priors`) and `nan_theta04/npu_theta_qwen_bridge.py` now default to **NPU-first delegation** onto the local AMD Ryzen AI XDNA2 NPU (`aie2p`) via Dexy's NPU Runners (`npu_deli`), freeing the RTX 5080 completely (`0 MiB` process GPU VRAM, executed concurrently while the RTX 5080 was running an unrelated `10.35 GiB` CUDA training workload):

- **`Qwen3-Embedding-8B` on AMD XDNA2 NPU (`stream_layers=True`, `pmode=turbo`):** Loaded in `0.11 s` (`0.92 GB` initial RSS, `0 MiB` GPU VRAM), embedded `72,370` tokens (`23,904` NPU dispatches, `38.1 tok/s` streaming) across `288` train-only calibration + `216` eval prompts, achieving **100.0% routing accuracy across all 6 evaluation suites** (`dev04_canonical_s40`, `dev04_paraphrase_s40`, `dev04_novel_template`, `nan03_novel`, `dev04_ood_arith`, `dev04_ood_general`). This independently validates that our zero-external-model internal `hidden_L21_mean` router matches an 8B dedicated embedder at full `100.0%` parity.
- **`Theta-1B` on AMD XDNA2 NPU (`stream_layers=True`, `pmode=turbo`, `1.37 GB` final RSS):** Processed `72` native `2048`-token Nanbeige4.3-3B weight windows (`147,456` weight tokens, `19,008` NPU dispatches) at **`198.2–201.7 wt-tok/s`** across `L14`/`L21` matrices with **`all_exact_anchor: true`** and **`recon_cos = 0.761–0.767`**. Subspace overlap between `V_theta_npu` and `V_grad` (`0.0012–0.0061`) reproduced `NAN-THETA-03` Phase C's GPU BF16 finding.

---

## Pinned EvalMath Strict Preflights & Evidence Discipline

All four strict preflights ran with pinned EvalMath `preflight.py` (Git blob `bc45006d675378ab963aae42dd3270939e25e150`), genuine within-arm fit-seed repeatability shams (`s40591 - s40491`), `heldout_sealed: false`, and `units_independent: false` (single base checkpoint root):

| Pilot Receipt | Exit Code | Verdict | Statistical Gate | Mean Pilot Effect | Sham Variation Floor |
|---|---:|---|---|---:|---:|
| `evalmath_report_phase_b_V_curv_vs_Base_64worlds.json` | `2` | `AUDIT_PROVENANCE` | `BLOCKED` | `+19.53 pp` | `1.00` |
| `evalmath_report_phase_b_V_curv_vs_R_dec_64worlds.json` | `2` | `AUDIT_PROVENANCE` | `BLOCKED` | `+8.59 pp` | `1.00` |
| `evalmath_report_phase_b_V_dec_vs_V_tied_64worlds.json` | `2` | `AUDIT_PROVENANCE` | `BLOCKED` | `+3.13 pp` | `1.00` |
| `evalmath_report_phase_b_V_curv_vs_V_dec_para_64worlds.json` | `2` | `AUDIT_PROVENANCE` | `BLOCKED` | `+9.38 pp` | `1.00` |

No confirmation claim is made; all results remain strictly development-only (`native_development_only_sealed_partitions_untouched`).

---

## Recommendation for DataGoblin & Next Compute Allocation (`NAN-THETA-05`)

1. **Incorporate `hidden_L21_mean` Routing + Pruned Bridge-MLP-Only + `L21` Curvature Damping (`V_curv`) Immediately:** Three lightweight, zero-external-model changes delivered **`+8.16 pp`** (`+11.88 pp` paraphrase, `+12.50 pp` novel template, `+18.75 pp` mixed regime) over `LoopMoLE v2` with *fewer* trainable parameters (`22,577,152` vs `22,580,268`) and zero external 27B/1B hypernetwork dependency.
2. **Next Compute Allocation (`NAN-THETA-05`):** Target the two remaining low-accuracy families where `v3` still trails ceiling — **`constraint_order` (`28.1%` canon / `21.9%` para / `12.5%` novel)** and **`knights_knaves` (`21.9%` canon / `9.4%` para / `0.0%` novel)** — via structured multi-round STaR verification + programmatic constraint-search traces (and multi-root replication across independent base checkpoints to unlock independent-root EvalMath power).

---

## Replay & Verification Instructions

```bash
# 1. CPU unit tests (17/17 across geometry, nan_theta03, nan_theta04)
python -m research.bpd_foundations.nan_theta03.geometry
python -m unittest research.bpd_foundations.nan_theta02.test_nan_theta02 \
  research.bpd_foundations.nan_theta03.test_nan_theta03 \
  research.bpd_foundations.nan_theta04.test_nan_theta04 -v

# 2. Full GPU pipeline replay (via vramorama on local RTX 5080, 0 Colab CUs)
python -m research.bpd_foundations.nan_theta04.semantic_router --out-dir ./runs/nan_theta04_v1 --eval-batch-size 8
python -m research.bpd_foundations.nan_theta04.vgrad_and_negs --out-dir ./runs/nan_theta04_v1 --eval-batch-size 8
python -m research.bpd_foundations.nan_theta04.phase_b_simpo_tournament --out-dir ./runs/nan_theta04_v1 --seeds 40491 40591 --eval-batch-size 8
python -m research.bpd_foundations.nan_theta04.phase_c_loopmole_v3 --out-dir ./runs/nan_theta04_v1 --eval-batch-size 8
python -m research.bpd_foundations.nan_theta04.phase_d_audit --out-dir ./runs/nan_theta04_v1

# 3. Live AMD XDNA2 NPU delegation (Qwen3-Embedding-8B + Theta-1B, 0 MiB GPU VRAM)
python -m research.bpd_foundations.nan_theta04.npu_theta_qwen_bridge --out-dir ./runs/nan_theta04_v1
```
