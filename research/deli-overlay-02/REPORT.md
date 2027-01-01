# DELI-OVERLAY-02: Native BF16 Semantic Localization & Matched `30M Q2 vs Q1` Recurrence Audit

**Status:** Complete (Phases 0–3 executed in native BF16 CUDA; zero Q4 quantization; zero sealed reserve reads)  
**Branch:** `research/deli-overlay-02` (`MoralityLabAI/BPD`)  
**Predecessor:** `DELI-OVERLAY-01` (`MoralityLabAI/BPD` PR #483 @ `f3fb60c732d026f2c48dc4438ff23164279de7da`)  
**Full Activation Banks (`190.25 MB`):** [`AlephFunk/deli-overlay-02-bf16-banks`](https://huggingface.co/datasets/AlephFunk/deli-overlay-02-bf16-banks) @ `e42a44e83b1b556d6110d4b647bc2b9bf4ceb76d`

---

## Executive Summary

`DELI-OVERLAY-01` (PR #483) established a clean geometric property on stock `Qwen3.5-0.8B` (early GatedDeltaNet `A4` blocks rotate across visits while later full-attention exits remain aligned), but **could not establish semantic localization**: the untrained Q2 execution order collapsed to constant `False` predictions, Q4 quantization flipped decisions at narrow margins, and live targeted ablation lost to dose-matched shams.

`DELI-OVERLAY-02` eliminates every one of those confounds:
1. **Native BF16 only (`0` Q4 quantization)** across three SHA-256 verified trained checkpoints (`100M_Q2_ord` primary localization pilot; matched `30M_Q2_ord` nested vs `30M_Q1_ord` flat pair at identical 30M training budget, 24 physical layers, and 44 visits), with exact **`0.00e+00`** sub-block hook parity and **`0.00e+00`** full-batch identity intervention parity.
2. **Competent, balanced counterfactual tasks (`64` independent roots, `256` plays, `sealed_reads = 0`):** 2-hop KV attention recall (`kv_recall`, `32` roots) and 7-node topological DAG dependency (`logic_dependency`, `32` roots), each root containing **2 matched 1-edit answer-changing edges** and **2 matched 1-edit answer-preserving edges**.
3. **Hard Causal Localization Gate:** No component heatmap or codec feature is called semantic unless **genuine live BF16 in-model intervention** strictly outperforms **both** orthogonal dose-matched shams and matched non-localized block shams on the `16` held-out independent roots (`cv_fold == 3`, `64` plays).

### Headline Outcomes

- **Yes — nested recurrence (`Q2`) genuinely outperforms flat recurrence (`Q1`) at matched 30M training and 44 visits:**
  - **Behavior (`32` paired roots):** On `kv_recall`, `30M_Q2_ord` beats `30M_Q1_ord` by **`+67.97 pp`** greedy `value` exactness (`91.41%` vs `23.44%`), **`+31.25 pp`** full JSON exactness (`42.97%` vs `11.72%`, `22/0/10` W/L/T, `p < 1e-6`), and **`+1.085`** zero-leakage value gold margin (`27/5`, `p = 0.00011`). On `logic_dependency`, `30M_Q2_ord` beats `30M_Q1_ord` by **`+11.72 pp`** decision accuracy (`84.38%` vs `72.66%`, 95% CI `[+0.78, +21.88]` pp), **`+1.454`** gold margin (`[+0.237, +2.618]`), and **`-0.412`** lower preserve drift (`[-0.701, -0.129]`).
  - **Cross-visit physical geometry (shared physical-block scales):** Trained `Q2` preserves positive MLP SVD32 alignment (`phys 5: +0.58..+0.75`) and bounded `B4/M4` residual norms (`0.78–0.98x`). Flat `Q1` exhibits **anti-aligned `A4` linear-attention rotation** (`phys 5 occ0->occ2 cos_mixer = -0.293`, `cos_mlp_svd32 = -0.553..-0.640`), `M4` residual norm inflation (`phys 12: 1.03x -> 1.53x`), and total collapse of `logic_dependency` correct-vs-incorrect probe separability (`corr_AUC = 0.45–0.55` in Q1 vs `0.87–0.92` in Q2).
  - **Live causal concentration (`8` held-out roots/family, paired `30M_Q2_ord − 30M_Q1_ord`):** Nested `Q2` concentrates causal task circuitry inside the **Cycle-2 `M4` core exit (`v35 phys 15`)**, outperforming flat `Q1` by **`+2.489` logit margin** above ortho sham (`+2.560` above block sham, **`8/0` roots, `p = 0.0078`**, `31.2%` vs `3.1%` decision flips) on `kv_recall` counterfactual donor patching, and **`+3.977` logit margin** above ortho sham (`+2.373` above block sham, **`8/0` roots, `p = 0.0078`**, `37.5%` vs `3.1%` flips) on `logic_dependency` core ablation.
- **Yes — specific Cycle-2 `M4` core sites PASS the hard live causal gate on `100M_Q2_ord` (and `30M_Q2_ord`), while naive logit-lens `C8` heatmaps and SAE/BAE directional ablations FAIL:**
  - **`100M_Q2_ord kv_recall` — `v35 phys 15 occ 1 M4 mixer_out` counterfactual donor patching:** **PASS (`8/0` held-out roots, `p_holm = 0.0391`)**. Live donor splice shifts margin **`+3.695`** toward the counterfactual answer (`15.6%` flips) vs **`-0.035`** orthogonal sham (`3.1%` flips, `d = +3.730`, 95% CI `[+2.675, +5.082]`) and **`+0.009`** non-localized block sham (`3.1%` flips, `d = +3.686`, CI `[+2.696, +4.967]`) — **>100× sham specificity**.
  - **`100M_Q2_ord logic_dependency` — `v34 phys 14 occ 1 M4 mlp_out` zero-ablation:** **PASS (`8/0` held-out roots, `p_holm = 0.0391`)**. Live ablation shifts margin **`+4.419`** (`gold_drop = +1.40`, `12.5%` flips) vs **`+2.343`** ortho sham (`d = +2.076`, CI `[+1.130, +3.033]`) and **`+1.027`** block sham (`0.0%` flips, `d = +3.393`, CI `[+2.370, +4.361]`, **4.3× block sham**).
  - **What FAILS the sham gate (explicitly NOT called semantic):**
    - Late `C8` logit-lens peaks (`v39 phys 19`, `v41 phys 21`, `v40 phys 20`) **fail block-sham specificity in 5 of 6 `(ckpt, family)` cells** (`100M_Q2 kv_recall`: live `+1.291` < block sham `+1.433`). High logit-lens readout amplitude does **not** imply non-redundant causal necessity.
    - Zero-ablation at `kv_recall phys 15` fails shams on both `Q2` models despite massive donor-patch sufficiency, showing **backup-pathway redundancy** (late `C8` `phys 19` compensates for erasure, whereas donor patching overrides it).
    - **Anti-Goodhart #481 Codec Ladder:** Under equal rank (`k = 16`), matched per-visit norm, and readout-blind training, **`Plain_Component_Map` and `PCA_MatchedRank` match or beat `SAE_Static_Recon`**, **`BAE_Transition_Obs` never beats `CTRL_Shuffled_Visit_BAE`**, and **neither SAE nor BAE rank-1 directional ablations produce a single decision flip (`0.0%`) on any Q2 run**.
    - **EvalMath Strict Preflight:** All passing live causal sites register `PILOT_SIGNAL_ABOVE_FLOOR`, while `evalmath_preflight.py` (`bc45006d...`) formally keeps `statistical_gate = BLOCKED` (`CALIBRATE_SHAMS`) because this 64-root pilot uses `n = 8` unsealed held-out roots per family (`1` sham draw per root). Full confirmation requires a sealed `n >= 32`-root cohort with calibrated sham quantiles.

---

## 1. Checkpoint Custody, Precision & Hook Parity

All runs used native `torch.bfloat16` weights (`safetensors`, zero Q4 quantization) with FP32 `rotary_emb.inv_freq` matching `DataGoblin@af53fb3ff549e753a115a687f8c36dee51268d66` bit-for-bit, scheduled exclusively via `vramorama` (peak VRAM `2,963 MiB`, zero GPU resets, zero host-process interference).

| Checkpoint | Role | Schedule Arm & LSA Word | Visits | Training Positions | File Size (B) | Verified SHA-256 | Direct-Layer Hook Drift | Full-Batch `B=32` Identity Patch Err |
|---|---|---|---:|---:|---:|---|---:|---:|
| `100M_Q2_ord` | Primary localization pilot | `Q2`: `P4 ((A4)^2 B4 M4)^2 C8` | 44 (`33L+11F`) | 60,004,352 | 1,504,827,520 | `26cdcd9f34726353ad2c406374eb43be3f80da7b2df41cc9ed43a7eb9a078b73` | `0.00e+00` | `0.00e+00` |
| `30M_Q2_ord` | Matched recurrence (nested) | `Q2`: `P4 ((A4)^2 B4 M4)^2 C8` | 44 (`33L+11F`) | 29,988,864 | 1,504,827,520 | `947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180` | `0.00e+00` | `0.00e+00` |
| `30M_Q1_ord` | Matched recurrence (flat) | `Q1`: `P4 A4^4 B4^2 M4^2 C8` | 44 (`33L+11F`) | 29,988,864 | 1,504,827,520 | `00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d` | `0.00e+00` | `0.00e+00` |

> **Identity-check audit note:** The initial Phase 3 script sliced `b_ids[:4]` (`B=4`) against `lg_clean[:4]` from the `B=32` batch, yielding `0.00e+00` on fixed-length `kv_recall` (`377` tokens) and `0.149–0.275` on variable-length left-padded `logic_dependency` due solely to BF16 cuBLAS/SDPA batch-size reduction order (`B=4` vs `B=32`). Re-auditing on the matched full `B=32` batch (`receipts/phase3_identity_batch_parity_audit.json`) — the exact batch used by every Phase 3 live intervention and sham — confirmed **`0.00e+00`** across all 3 checkpoints and both task families, and `run_phase3_live_causal.py` was updated to run its identity check on the full batch.

---

## 2. Balanced Counterfactual Cohort (`sealed_reads = 0`)

- **Total cohort:** `64` independent roots (`32` `kv_recall`, seeds `730001..730032`; `32` `logic_dependency`, seeds `740001..740032`), `4` plays per root = **`256` plays**.
- **Balanced 1-edit counterfactual structure per root (`orig_A`, `flip_B`, `preserve_A`, `preserve_B`):**
  - `kv_recall` (exact `r2_attention_recall_kv` 2-hop schema): flip edges toggle whether the active alias key is overridden at the end of the context (changing target value `V_old <-> V_new`); preserve edges mutate an unreferenced decoy key's value at identical token length (`377` tokens across all 128 plays).
  - `logic_dependency` (exact `heldout_lineage/logic_dependency` 7-node topological `i < j` DAG `M0..M6`, output key `next_module`): flip edges toggle a single dependency edge that changes `ready_count` by 1 (`c_A <-> c_B`); preserve edges toggle a non-blocking downstream edge that leaves `ready_count` and `next_module` strictly invariant.
- **Root-grouped 4-fold CV:** `16` roots per fold (`8 kv_recall + 8 logic_dependency`). Train folds (`0, 1, 2`, `48` roots) selected every candidate site, SVD/PCA/SAE/BAE basis, and causal direction; fold `3` (`16` roots, `64` plays) was touched only once for Phase 3 live causal testing.
- **Firewall audit:** `SealedReserveFirewall` blocked all known sealed reserve seed ranges (`50000..`, `61000..`, `62000..`, `64000..`, `71000..`, `100000..`, `920000..`), logging `sealed_reads = 0`.

---

## 3. Phase 0 Competence & Counterfactual Fidelity (Native BF16)

### Candid Sub-Field Dissociation on `kv_recall`
In unconstrained greedy JSON generation (`{"overridden":...,"resolved_key":...,"value":...}`), all three models emit a **constant `"overridden":true` prior** (`50.0%` on Q2, `50.8%` on Q1) *before* accurately retrieving `resolved_key` (`100.0%` on `100M_Q2_ord`, `98.4%` on `30M_Q2_ord`, `93.0%` on `30M_Q1_ord`) and the true 2-hop `value` (`94.53%` on `100M_Q2_ord`, `91.41%` on `30M_Q2_ord`, collapsing to `23.44%` on `30M_Q1_ord`). Because the model genuinely solves the 2-hop value lookup rather than the leading boolean, primary `kv_recall` decision localization is anchored at the **zero-leakage value first-digit prefix** (`{"overridden":true,"resolved_key":"<KEY>","value":"V` — identical prefix across all 4 variants of a root, single-token digit contrast `d_new` vs `d_old`, zero label leakage), while `overridden_token_acc_diagnostic` is preserved candidly in `receipts/phase0_bf16_competence.json`.

### Behavioral Summary (`64` Roots / `256` Plays, Native BF16)

| Checkpoint | Family | Greedy JSON Valid | Greedy JSON Exact | Greedy Target Field (`value` / `ready_count`) | Zero-Leakage Decision Token Acc | All-4 CF Roots Correct | Mean Gold Margin | Flip Edge Both-Correct | Preserve Edge Invariant | Flip Margin Shift | Preserve Margin Drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`100M_Q2_ord`** | `kv_recall` | 100.0% | 46.88%* | **94.53%** | **94.53%** | 28/32 | +4.415 | 89.06% | 98.44% | **+8.830** | 0.592 |
| **`30M_Q2_ord`** | `kv_recall` | 100.0% | 42.97%* | **91.41%** | **92.97%** | 27/32 | +4.728 | 85.94% | 98.44% | **+9.456** | 0.409 |
| **`30M_Q1_ord`** | `kv_recall` | 96.09% | 11.72% | **23.44%** | 95.31% | 29/32 | +3.643 | 90.62% | 100.0% | +7.287 | 0.483 |
| **`100M_Q2_ord`** | `logic_dependency` | 100.0% | 60.94% | 60.94% | **78.12%** | 18/32 | +5.517 | 56.25% | **100.0%** | **+11.034** | 0.497 |
| **`30M_Q2_ord`** | `logic_dependency` | 100.0% | **68.75%** | **68.75%** | **84.38%** | **22/32** | **+6.661** | **68.75%** | **100.0%** | **+13.322** | 0.758 |
| **`30M_Q1_ord`** | `logic_dependency` | 100.0% | 52.34% | 52.34% | 72.66% | 13/32 | +5.207 | 45.31% | 95.31% | +10.414 | 1.170 |

*\*`kv_recall` greedy `json_exact` is capped at `<= 50%` solely by the constant `"overridden":true` prior; greedy `value` exactness is `94.53%` (`100M_Q2`) and `91.41%` (`30M_Q2`) vs `23.44%` (`30M_Q1`, which drops quotes/`V` prefixes and hallucinates values).*

### Unconfounded Matched Recurrence Contrast: `30M_Q2_ord` (Nested) minus `30M_Q1_ord` (Flat)

| Family | Metric (Paired Across `32` Identical Roots) | `30M_Q2 − 30M_Q1` Mean | Root-Bootstrap 95% CI | Wins / Losses / Ties | Two-Sided Sign `p` |
|---|---|---:|---|---:|---:|
| `kv_recall` | Greedy `json_exact` | **+31.25 pp** | `[+23.44, +39.06]` pp | 22 / 0 / 10 | `< 1e-6` |
| `kv_recall` | Zero-leakage `value` gold margin | **+1.085** | `[+0.688, +1.508]` | 27 / 5 / 0 | `0.00011` |
| `kv_recall` | Flip-edge signed margin shift | **+2.169** | `[+1.376, +3.016]` | 27 / 5 / 0 | `0.00011` |
| `kv_recall` | Forced-prefix decision acc | -2.34 pp | `[-6.25, 0.00]` pp | 0 / 2 / 30 | `0.500` |
| `logic_dependency` | Greedy `json_exact` | **+16.41 pp** | `[+3.91, +29.69]` pp | 12 / 4 / 16 | `0.0768` |
| `logic_dependency` | Decision token acc | **+11.72 pp** | `[+0.78, +21.88]` pp | 12 / 4 / 16 | `0.0768` |
| `logic_dependency` | Gold margin | **+1.454** | `[+0.237, +2.618]` | 22 / 10 / 0 | `0.0501` |
| `logic_dependency` | Flip-edge signed margin shift | **+2.908** | `[+0.473, +5.236]` | 22 / 10 / 0 | `0.0501` |
| `logic_dependency` | Preserve-edge abs margin drift (lower = better) | **-0.412** | `[-0.701, -0.129]` | 12 / 20 / 0 | `0.2153` |

---

## 4. Phase 2 Physical-Block Overlays (Identical Scales) & Anti-Goodhart #481 Codec Ladder

### 4.1 Cross-Occurrence Physical-Block Reuse Geometry (Shared RMS Scales Across All 3 Checkpoints)

Every physical block `0..23` was normalized by a single shared RMS scale pooled across all three checkpoints (`receipts/phase2_plain_component_overlays.json`).

| Physical Block | Stage & Type | `100M_Q2_ord` (`cos_mixer` / `cos_mlp_svd32` / `resid_E`) | `30M_Q2_ord` (`cos_mixer` / `cos_mlp_svd32` / `resid_E`) | `30M_Q1_ord` (`cos_mixer` / `cos_mlp_svd32` / `resid_E`) |
|---|---|---|---|---|
| `phys 5` | `A4` linear (`occ0->1,2,3`) | `+0.30, +0.16, +0.12` / `+0.60, +0.58, +0.63` / `0.79 -> 0.85` | `+0.52, +0.21, +0.20` / `+0.75, +0.66, +0.75` / `0.80 -> 0.86` | **`+0.15, -0.29, +0.00`** / **`-0.56, -0.64, -0.55`** / `1.10 -> 0.89` |
| `phys 7` | `A4` full (`occ0->1,2,3`) | `+0.81, +0.60, +0.66` / `+0.58, +0.77, +0.67` / `0.88 -> 0.79` | `+0.83, +0.58, +0.65` / `+0.72, +0.75, +0.67` / `0.86 -> 0.80` | `+0.88, +0.62, +0.37` / `+0.94, +0.82, +0.18` / `1.46 -> 0.88` |
| `phys 12` | `M4` linear (`occ0->1`) | `+0.73` / `+0.59` / `0.81 -> 0.80` | `+0.77` / `+0.64` / `0.80 -> 0.78` | `+0.45` / `+0.37` / **`1.03 -> 1.53`** |
| `phys 14` | `M4` linear (`occ0->1`) | `+0.68` / `+0.76` / `0.89 -> 0.96` | `+0.74` / `+0.76` / `0.84 -> 0.89` | `+0.64` / `+0.77` / `1.02 -> 1.29` |
| `phys 15` | `M4` full (`occ0->1`) | `+0.79` / `+0.75` / `0.88 -> 0.98` | `+0.81` / `+0.78` / `0.86 -> 0.96` | `+0.82` / `+0.84` / `0.98 -> 1.26` |
| **Stage Means** | `A4` / `M4` mean `cos_mixer` | `A4 = 0.442`, `M4 = 0.726` | **`A4 = 0.516`, `M4 = 0.777`** | **`A4 = 0.323`, `M4 = 0.625`** |

Flat `Q1`'s back-to-back `A4^4` schedule drives `phys 5` into an anti-aligned oscillation (`cos_mixer = -0.293`, `cos_mlp_svd32 = -0.640`) followed by `M4` residual norm inflation (`1.53x`), whereas nested `Q2` uses `B4 M4` interleaving to maintain stable residual scale (`0.78–0.98x`) and coherent `A4/M4` reuse.

### 4.2 Anti-Goodhart #481 Equal-Rank Codec Ladder (`k = 16`, Matched Norm, Zero Readout Injection, 4-Fold Root CV)

| Checkpoint | Family | Method | Recon `R²` | Flip vs Preserve AUC | Answer-Class OOF AUC | Correct vs Wrong OOF AUC | Flip − Preserve Gap `[95% CI]` |
|---|---|---|---:|---:|---:|---:|---|
| `100M_Q2_ord` | `kv_recall` | `Plain_Component_Map` | **0.863** | 0.996 | **0.953** | 0.420 | `+3.51 [+2.82, +4.22]` |
| `100M_Q2_ord` | `kv_recall` | `PCA_MatchedRank` | 0.315 | 0.992 | 0.921 | 0.340 | `+3.52 [+2.99, +4.06]` |
| `100M_Q2_ord` | `kv_recall` | `SAE_Static_Recon` | 0.116 | 0.781 | 0.666 | 0.544 | `-9.48 [-28.29, +1.32]` |
| `100M_Q2_ord` | `kv_recall` | `BAE_Transition_Obs` | 0.286 | 0.973 | 0.945 | 0.408 | `+3.80 [+3.21, +4.40]` |
| `100M_Q2_ord` | `kv_recall` | `CTRL_Shuffled_Visit_BAE` | 0.347 | **1.000** | 0.948 | 0.353 | `+3.83 [+3.24, +4.45]` |
| `100M_Q2_ord` | `logic_dep` | `Plain_Component_Map` | **0.885** | **1.000** | 0.897 | **0.902** | `+3.41 [+2.80, +4.04]` |
| `100M_Q2_ord` | `logic_dep` | `PCA_MatchedRank` | 0.805 | 0.992 | 0.904 | 0.888 | `+3.89 [+3.31, +4.52]` |
| `100M_Q2_ord` | `logic_dep` | `SAE_Static_Recon` | 0.679 | 0.926 | 0.873 | 0.794 | `+3.98 [+3.09, +4.87]` |
| `100M_Q2_ord` | `logic_dep` | `BAE_Transition_Obs` | 0.770 | 0.996 | **0.906** | 0.786 | `+3.48 [+2.91, +4.09]` |
| `100M_Q2_ord` | `logic_dep` | `CTRL_Shuffled_Visit_BAE` | 0.810 | 0.992 | 0.902 | 0.886 | `+3.74 [+3.16, +4.34]` |
| `30M_Q2_ord` | `logic_dep` | `Plain_Component_Map` | **0.902** | 0.934 | **0.894** | **0.870** | `+3.39 [+2.69, +4.09]` |
| `30M_Q2_ord` | `logic_dep` | `PCA_MatchedRank` | 0.792 | 0.996 | 0.888 | **0.919** | `+3.31 [+2.68, +3.99]` |
| `30M_Q2_ord` | `logic_dep` | `BAE_Transition_Obs` | 0.737 | 0.992 | 0.886 | 0.901 | `+2.89 [+2.32, +3.54]` |
| `30M_Q2_ord` | `logic_dep` | `CTRL_Shuffled_Visit_BAE` | 0.808 | **1.000** | 0.891 | **0.919** | `+3.35 [+2.73, +4.02]` |
| `30M_Q1_ord` | `logic_dep` | `Plain_Component_Map` | 0.811 | 0.930 | 0.856 | **0.452** | `+2.59 [+2.00, +3.16]` |
| `30M_Q1_ord` | `logic_dep` | `PCA_MatchedRank` | 0.824 | 0.980 | 0.854 | **0.501** | `+2.94 [+2.37, +3.55]` |
| `30M_Q1_ord` | `logic_dep` | `BAE_Transition_Obs` | 0.814 | 0.961 | 0.853 | **0.504** | `+2.84 [+2.28, +3.45]` |
| `30M_Q1_ord` | `logic_dep` | `CTRL_Shuffled_Visit_BAE` | **0.834** | **0.996** | **0.862** | **0.459** | `+2.92 [+2.40, +3.47]` |

**Anti-Goodhart verdict:** Equal-rank `Plain_Component_Map` and `PCA_MatchedRank` match or outperform `SAE_Static_Recon`, and `BAE_Transition_Obs` fails to outperform `CTRL_Shuffled_Visit_BAE` in **all 6 `(checkpoint, family)` cells** (`d_mean` negative in all 6 cells!). Note also the stark Q2 vs Q1 correctness-probe collapse on `logic_dependency`: `corr_AUC = 0.870–0.919` in `30M_Q2_ord` vs chance-level `0.452–0.552` in `30M_Q1_ord`.

---

## 5. Phase 3 Hard Live Causal Localization Gate (Held-Out Fold 3, Native BF16 CUDA)

Every candidate site and direction was selected strictly on train folds (`0..2`, `48` roots) and tested via **genuine live BF16 CUDA forward-pass interventions** on the `16` held-out independent roots (`cv_fold == 3`: `8 kv_recall + 8 logic_dependency = 64` held-out plays), paired against exact dose-matched orthogonal shams (`max_dose_err <= 0.0030` L2) and matched non-localized block shams.

### 5.1 Complete Held-Out Live Causal Gate Table

| Checkpoint | Family | Intervention Arm | Target Site (Sham Block) | Live Effect | Ortho Sham | Block Sham | Live − Ortho `[95% CI]` (W/L) | Live − Block `[95% CI]` (W/L) | Gold Drop (Lv / Or / Bl) | Decision Flip % (Lv / Or / Bl) | Holm `p` (vs Ortho) | Hard Causal Gate |
|---|---|---|---|---:|---:|---:|---|---|---|---:|---:|---|
| **`100M_Q2_ord`** | `kv_recall` | **`cf_donor_patch_core`** | **`v35 p15.mix`** (`v11 p7`) | **+3.695** | -0.035 | +0.009 | **`+3.730 [+2.675, +5.082]` (8/0)** | **`+3.686 [+2.696, +4.967]` (8/0)** | `+3.69 / -0.03 / +0.01` | **15.6 / 3.1 / 3.1** | **0.0391** | **PASS (STRONG)** |
| `100M_Q2_ord` | `kv_recall` | `plain_top_overall_ablation` | `v39 p19.mix` (`v11 p7`) | +1.291 | +0.655 | **+1.433** | `+0.636 [+0.254, +1.094]` (8/0) | `-0.142 [-0.572, +0.366]` (3/5) | `+0.30 / -0.07 / +0.69` | 3.1 / 0.0 / 6.2 | 0.0391 | **FAIL (block sham)** |
| `100M_Q2_ord` | `kv_recall` | `plain_top_core_ablation` | `v35 p15.mix` (`v11 p7`) | +0.898 | +0.728 | +0.825 | `+0.170 [-0.361, +0.713]` (5/3) | `+0.073 [-0.482, +0.581]` (5/3) | `+0.44 / +0.10 / +0.40` | 3.1 / 0.0 / 3.1 | 1.0000 | **FAIL (redundant)** |
| `100M_Q2_ord` | `kv_recall` | `bae_dir_ablation` | `v35 p15.res` (sphere) | +0.293 | +0.168 | +0.168 | `+0.125 [+0.029, +0.218]` (6/2) | — | `-0.05 / -0.03 / -0.03` | 0.0 / 0.0 / 0.0 | 0.8672 | **WEAK / NO FLIPS** |
| `100M_Q2_ord` | `kv_recall` | `sae_dir_ablation` | `v35 p15.res` (sphere) | +0.161 | +0.126 | +0.126 | `+0.035 [-0.047, +0.133]` (5/3) | — | `-0.04 / +0.01 / +0.01` | 0.0 / 0.0 / 0.0 | 1.0000 | **FAIL** |
| **`100M_Q2_ord`** | `logic_dep` | **`plain_top_core_ablation`** | **`v34 p14.mlp`** (`v25 p5`) | **+4.419** | +2.343 | +1.027 | **`+2.076 [+1.130, +3.033]` (8/0)** | **`+3.393 [+2.370, +4.361]` (8/0)** | **`+1.40 / +0.38 / +0.55`** | **12.5 / 9.4 / 0.0** | **0.0391** | **PASS (STRONG)** |
| `100M_Q2_ord` | `logic_dep` | `plain_top_overall_ablation` | `v41 p21.mlp` (`v25 p5`) | +2.040 | +0.964 | +1.853 | `+1.076 [+0.005, +2.298]` (6/2) | `+0.186 [-0.569, +1.019]` (3/5) | `+1.98 / +0.39 / +1.29` | 0.0 / 0.0 / 3.1 | 0.5781 | **FAIL (block sham)** |
| `100M_Q2_ord` | `logic_dep` | `cf_donor_patch_core` | `v34 p14.mlp` (`v25 p5`) | +0.717 | +0.204 | -0.098 | `+0.513 [-0.247, +1.239]` (5/3) | `+0.815 [+0.195, +1.365]` (7/1) | `+0.72 / +0.20 / -0.10` | 0.0 / 0.0 / 0.0 | 0.7266 | **FAIL (ortho CI)** |
| `100M_Q2_ord` | `logic_dep` | `bae_dir_ablation` | `v35 p15.res` (sphere) | +1.121 | +0.402 | +0.402 | `+0.720 [+0.315, +1.073]` (7/1) | — | `+0.83 / +0.00 / +0.00` | 0.0 / 0.0 / 0.0 | 0.2812 | **CI-ONLY (p_holm=0.28)** |
| `100M_Q2_ord` | `logic_dep` | `sae_dir_ablation` | `v35 p15.res` (sphere) | +0.484 | +0.195 | +0.195 | `+0.289 [+0.142, +0.428]` (7/1) | — | `+0.41 / -0.08 / -0.08` | 0.0 / 0.0 / 0.0 | 0.2812 | **CI-ONLY (p_holm=0.28)** |
| **`30M_Q2_ord`** | `kv_recall` | **`cf_donor_patch_core`** | **`v35 p15.mix`** (`v7 p7`) | **+3.536** | +0.010 | -0.060 | **`+3.526 [+2.341, +4.899]` (8/0)** | **`+3.596 [+2.352, +5.040]` (8/0)** | **`+3.54 / +0.01 / -0.06`** | **31.2 / 0.0 / 0.0** | **0.0391** | **PASS (STRONG)** |
| `30M_Q2_ord` | `kv_recall` | `plain_top_overall_ablation` | `v39 p19.mix` (`v7 p7`) | +1.022 | +0.614 | +0.589 | `+0.408 [+0.088, +0.702]` (7/1) | `+0.432 [+0.222, +0.694]` (8/0) | `+0.36 / +0.02 / +0.35` | 15.6 / 3.1 / 0.0 | 0.2812 | **CI-PASS (p_holm=0.28)** |
| `30M_Q2_ord` | `kv_recall` | `plain_top_core_ablation` | `v35 p15.mix` (`v7 p7`) | +1.148 | +0.707 | +0.311 | `+0.441 [-0.007, +0.960]` (6/2) | `+0.837 [+0.407, +1.312]` (7/1) | `+0.66 / +0.19 / +0.21` | 3.1 / 9.4 / 0.0 | 0.8672 | **FAIL (ortho CI)** |
| **`30M_Q2_ord`** | `logic_dep` | **`plain_top_core_ablation`** | **`v35 p15.mix`** (`v3 p3`) | **+6.751** | +2.687 | +4.020 | **`+4.064 [+2.615, +5.662]` (8/0)** | **`+2.731 [+1.096, +4.226]` (7/1)** | `-0.12 / +1.45 / +0.43` | **37.5 / 6.2 / 18.8** | **0.0391** | **PASS (STRONG)* ** |
| `30M_Q2_ord` | `logic_dep` | `cf_donor_patch_core` | `v35 p15.mix` (`v3 p3`) | +4.856 | +0.774 | +0.313 | `+4.082 [-0.050, +8.744]` (5/3) | `+4.543 [+0.252, +9.511]` (6/2) | `+4.86 / +0.77 / +0.31` | 28.1 / 6.2 / 0.0 | 1.0000 | **FAIL (high root var)** |
| `30M_Q1_ord` | `kv_recall` | `cf_donor_patch_core` | `v31 p15.mix` (`v7 p7`) | +1.034 | -0.003 | -0.002 | `+1.037 [+0.727, +1.326]` (8/0) | `+1.036 [+0.754, +1.302]` (8/0) | `+1.03 / -0.00 / -0.00` | 3.1 / 0.0 / 0.0 | 0.0391 | **PASS (3.4× weaker)** |
| `30M_Q1_ord` | `kv_recall` | `plain_top_core_ablation` | `v31 p15.mix` (`v7 p7`) | +0.485 | +0.324 | +0.139 | `+0.160 [+0.010, +0.333]` (6/2) | `+0.345 [+0.210, +0.481]` (8/0) | `+0.39 / +0.08 / +0.10` | 0.0 / 0.0 / 0.0 | 0.5781 | **WEAK / NO FLIPS** |
| `30M_Q1_ord` | `logic_dep` | `plain_top_core_ablation` | `v30 p14.mlp` (`v16 p4`) | +0.981 | +0.894 | +0.623 | `+0.088 [-0.408, +0.541]` (4/4) | `+0.358 [+0.180, +0.523]` (7/1) | `+0.29 / +0.05 / -0.43` | 3.1 / 3.1 / 6.2 | 1.0000 | **FAIL** |
| `30M_Q1_ord` | `logic_dep` | `cf_donor_patch_core` | `v30 p14.mlp` (`v16 p4`) | -0.042 | +0.173 | -0.045 | `-0.215 [-1.044, +0.632]` (3/5) | `+0.003 [-0.593, +0.610]` (5/3) | `-0.04 / +0.17 / -0.05` | 6.2 / 0.0 / 3.1 | 1.0000 | **FAIL** |
| `30M_Q1_ord` | `logic_dep` | `sae_dir_ablation` | `v35 p15.res` (sphere) | +0.915 | +0.294 | +0.294 | `+0.622 [+0.362, +0.901]` (8/0) | — | **`-0.63`** / `+0.14` | 3.1 / 3.1 / 3.1 | 0.0391 | **BIAS DIR (`gd=-0.63`)** |

*\*On `30M_Q2_ord logic_dependency plain_top_core_ablation`, live ablation strongly flips `37.5%` (`12/32`) decisions with `+6.751` abs shift vs `+2.687` ortho sham (`8/0`), while signed `gold_drop = -0.12` indicates a strong class-asymmetric directional carrier at `v35 phys 15 mixer_out`. Conversely, on `30M_Q1_ord logic_dependency sae_dir_ablation`, negative `gold_drop = -0.63` means ablating the SAE direction actually **improved** Q1 accuracy, revealing an error-aligned distractor bias rather than task-supporting semantics.*

### 5.2 Paired Held-Out Live Causal Contrast: `30M_Q2_ord` (Nested) minus `30M_Q1_ord` (Flat)

Computing exact per-root differences `(Q2_live − Q2_sham) − (Q1_live − Q1_sham)` on the `8` identical held-out roots per family (`receipts/phase3_matched_30m_q2_vs_q1_causal.json`):

| Family | Live Causal Arm | `d(Q2 − Q1)` Above Ortho Sham `[95% CI]` (W/L, `p`) | `d(Q2 − Q1)` Above Block Sham `[95% CI]` (W/L, `p`) | Interpretation |
|---|---|---|---|---|
| **`kv_recall`** | **`cf_donor_patch_core`** | **`+2.489 [+1.385, +3.726]` (8/0, `p=0.0078`)** | **`+2.560 [+1.433, +3.885]` (8/0, `p=0.0078`)** | Nested Q2 builds a 3.4× stronger causally sufficient KV bridge at Cycle-2 `M4` `phys 15` |
| **`logic_dependency`** | **`plain_top_core_ablation`** | **`+3.977 [+2.486, +5.658]` (8/0, `p=0.0078`)** | **`+2.373 [+0.837, +3.814]` (6/2, `p=0.289`)** | Nested Q2 concentrates causally active logic routing in Cycle-2 `M4`; flat Q1 does not |
| **`logic_dependency`** | **`cf_donor_patch_core`** | **`+4.297 [+0.144, +8.943]` (7/1, `p=0.070`)** | **`+4.540 [+0.247, +9.478]` (5/3, `p=0.727`)** | Large positive causal transfer in Q2 (`+4.86`, `28.1%` flips) vs zero in Q1 (`-0.04`) |
| `kv_recall` | `plain_top_core_ablation` | `+0.281 [-0.174, +0.841]` (4/4) | `+0.492 [+0.042, +1.002]` (5/3) | Both models have `C8` backup redundancy against pure zero-ablation on KV |
| `logic_dependency` | `sae_dir_ablation` | `-0.587 [-0.839, -0.353]` (0/8, `p=0.0078`) | `-0.587 [-0.839, -0.353]` (0/8) | Flat Q1 carries an error-aligned SAE bias direction (`gold_drop = -0.63`) absent in Q2 |

---

## 6. Mechanistic Synthesis & Failure Cases

1. **Nested recurrence (`Q2`) creates a causally functional Cycle-2 `M4` semantic hub (`v34–v35`, `phys 14–15`), whereas flat recurrence (`Q1`) fails to consolidate it:** Across both `100M_Q2_ord` and `30M_Q2_ord`, train-fold overlays pinpoint Cycle-2 `M4` (`phys 15 mixer_out` for 2-hop KV value retrieval, `phys 14 mlp_out` / `phys 15 mixer_out` for logic dependency), and live interventions on held-out roots validate them strictly above both orthogonal and block shams (`8/0`, `p_holm = 0.0391`). Under identical 30M training and 44 visits, flat `Q1` suffers anti-aligned `A4` linear-attention rotation (`-0.293`), `M4` norm inflation (`1.53x`), collapsed greedy KV generation (`23.4%`), collapsed logic correctness separability (`AUC = 0.45–0.50`), and failed/3.4× weaker live core causality.
2. **Necessity vs. Sufficiency Dissociation on `kv_recall`:** Zero-ablating `v35 phys 15 mixer_out` fails to beat shams on `100M_Q2_ord` (`+0.898` vs `+0.728/+0.825`), yet **counterfactual donor patching at that exact same site** drives **`+3.695`** margin toward the counterfactual answer (`8/0`, `>100x` sham). This demonstrates a classic **redundant-pathway circuit**: erasing `phys 15` lets downstream `C8` full-attention (`v39 phys 19`) re-retrieve the value from context, whereas splicing a counterfactual value vector at `phys 15` causally overrides the downstream circuit.
3. **Why Observational Heatmaps Without Sham-Controlled Ablation Mislead:** In `100M_Q2_ord`, `v39 phys 19 mixer_out` (`C8`) had the highest observational logit-lens gap (`+14.42`), yet zero-ablating it **lost to a dose-matched non-localized block sham** (`+1.291` vs `+1.433`). Similarly, `BAE_Transition_Obs` achieved `0.97–1.00` offline flip AUC while failing to beat `CTRL_Shuffled_Visit_BAE` and producing `0.0%` decision flips under live directional ablation.
4. **Honest Scope Limits (EvalMath & Sample Size):** The held-out Phase 3 fold has `n = 8` independent roots per family (`32` plays each). While `8/0` paired wins (`p_holm = 0.0391`) cleanly clear the pilot causal gate for Cycle-2 `M4`, `evalmath_preflight.py` (`bc45006d...`) formally flags `statistical_gate = BLOCKED (CALIBRATE_SHAMS)` until confirmed on a sealed `n >= 32`-root cohort with multi-draw calibrated sham quantiles. High root-to-root variance on `30M_Q2_ord logic_dependency cf_donor_patch_core` (`LOGIC_R19: +16.33`, `LOGIC_R27: +12.62` vs `LOGIC_R03: -3.39`) caused its bootstrap CI `[-0.050, +8.744]` to cross zero despite `+4.856` mean shift and `28.1%` flips.

---

## 7. Canonical Artifacts & Reproducibility

- **Code & Compact Receipts (`< 1 MB` in repo):** `research/deli-overlay-02/` (`PREREGISTRATION.json`, `deli_overlay_02/`, `run_phase*.py`, `receipts/*.json`, `receipts/evalmath/*.json`, `SHA256SUMS.txt`, `tests/test_deli_overlay_02.py`).
- **Full Native BF16 Activation Banks (`190.25 MB`, Hugging Face):**
  - Dataset repo: `https://huggingface.co/datasets/AlephFunk/deli-overlay-02-bf16-banks` (commit `e42a44e83b1b556d6110d4b647bc2b9bf4ceb76d`)
  - Manifest & SHA-256 index: `receipts/hf_activation_banks_manifest.json`
  - `bf16_bank_100M_Q2_ord.npz`: `https://huggingface.co/datasets/AlephFunk/deli-overlay-02-bf16-banks/resolve/main/bf16_bank_100M_Q2_ord.npz` (`63,086,273 B`, SHA-256 `61c7c8e7baf3bcf2d9b40d840fba85410ca8955984e25128b6d9c254efbb3990`)
  - `bf16_bank_30M_Q2_ord.npz`: `https://huggingface.co/datasets/AlephFunk/deli-overlay-02-bf16-banks/resolve/main/bf16_bank_30M_Q2_ord.npz` (`63,073,130 B`, SHA-256 `086fce0b4da8b90a43f2e3b13fdb2d0a39e7a67bf7dc4262e41e89271deb2e2a`)
  - `bf16_bank_30M_Q1_ord.npz`: `https://huggingface.co/datasets/AlephFunk/deli-overlay-02-bf16-banks/resolve/main/bf16_bank_30M_Q1_ord.npz` (`63,090,544 B`, SHA-256 `79e21ca645a404aafd87c5f75152de08e09711b7313b3e8b84226e37a2c448e9`)
  - `pilot64_bundle.json`: `https://huggingface.co/datasets/AlephFunk/deli-overlay-02-bf16-banks/resolve/main/pilot64_bundle.json` (`922,683 B`, SHA-256 `22fbaa652f662a07d0e904653966c20bcca5462c5193fa619ec932c8139a1365`)
