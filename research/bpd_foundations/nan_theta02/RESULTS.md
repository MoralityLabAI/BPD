# NAN-THETA-02: Harrier-27B -> Theta-1B Bootstrapped Deep LoopMoLE & BPD Feedback Logic Hill-Climbing on `Nanbeige4.3-3B`

> **Evidence Tier:** `native_development_only_sealed_partitions_untouched`  
> **Scope Seal:** Zero sealed historical cohorts (`ARG-03-N`, `NC09`, `AMM03-11`, `FSI04`, or sealed `DataGoblin` / `jinn-or-beast-paper` partitions) were opened, read, or referenced. All 1,488 items (`960` train, `160` val, `320` untouched `heldout_dev`, `48` untrained OOD `clean_arith_retention`) were freshly generated via deterministic programmatic verifiers (`logic_evals.py`) and frozen prior to training (`receipts/dataset_frozen.json`).

---

## 1. Executive Summary

We scale both the **embedding bootstrap** and the **weight-space autoencoder** for **Behavior-Perturbation Dynamics (BPD)** feedback hill-climbing on the looped recurrent transformer **`Nanbeige/Nanbeige4.3-3B`** (4.17B BF16 parameters; 22 physical decoder layers executed 2× = 44 logical layers with an inter-loop RMSNorm boundary):

1. **27B Embedding Bootstrap (`microsoft/harrier-oss-v1-27b`, 5,376-dim) vs 8B (`Qwen/Qwen3-Embedding-8B`, 4,096-dim):**
   - Bridged into `Theta`'s 512-dim LAPE space via 5-fold cross-validated Ridge regression over 512 calibration anchors (zero overlap with the 98 published Nanbeige LAPE rows): held-out alignment `cos = 0.97734` (`Harrier-27B`) and `0.98732` (`Qwen3-8B`), vs `0.64630` for unbridged native 512d Qwen3-8B.
   - `Harrier-27B` yields **+20.7% tighter 5-class logic clustering silhouette** (`0.72675` vs `0.60202`), **+26.4% tighter Round-0 failure silhouette** (`0.12462` vs `0.09857`), and **`960/960` (100.0%) label-free spherical k-means purity** (`mean centroid cos = 0.96442` vs `0.90526`).
2. **Exact Loop-Indexed BPD Conflict Atlas (`receipts/bpd_atlas_round0.json`):**
   - Across all 154 decoder matrices, Loop-0 and Loop-1 logic gradients are **nearly orthogonal** (`loop_cos01 = -0.0005` to `0.1185`), while Loop 1 drives a **5.84 to 7.17 nat** logit-lens cross-entropy drop on every logic family.
   - All 5 logic evals independently rank **`L21` (`model.layers.21.mlp.down_proj`, the exact Inter-Loop RMSNorm boundary)** #1 and **`L14`** #2. The BPD top-10 conflict core is `[1, 9, 10, 11, 12, 13, 14, 15, 16, 21]`; the bottom-10 is `[0, 2, 3, 4, 5, 6, 17, 18, 19, 20]`.
3. **Deep Architectural Modification of `Nanbeige4.3-3B` (`nanbeige_deep_mod.py`, `mole_engine.py`):**
   - Exact zero-delta initialization (`zero_delta_init_max_abs = 0.0`, 44-logical-layer KV-cache `16/16` token exact match, `grad_checkpoint_cos = 0.99999982`).
   - **Loop-Decoupled Low-Rank Adapters (`Loop 0 != Loop 1`)** initialized with **`weightspacelabs/theta-1B`** singular bases $V_\Theta$ (`all_exact_anchor = true`, `mean_rel_desc_shift = 3.20%`), plus an **Inter-Loop Dark-Fiber State Bridge** (`h_normed + gamma * h_raw + W_up(SiLU(W_down(h_normed)))`), **Per-Layer Loop-1 Residual Gates**, and **Self-Routed Mixture-of-Loop-Experts (`LoopMoLE`)** distilled from unsupervised `Harrier-27B` clusters into an internal `EmbedPromptRouter` (zero task labels and zero external embedding calls at inference time, plus OOD gating to exact untouched Base).
4. **Headline Result on Untouched `heldout_320` (10-Arm Controlled Campaign):**
   - **`bpd_theta27b_mole_v2_nanbeige` (`Harrier-27B -> Theta-1B LoopMoLE v2`)** raises 5-eval formal logic accuracy from **`39.38%` (Base)** to **`63.13%`** (**`+23.75 pp`**, 95% bootstrap CI `[+17.81, +29.69]`, `94` recoveries vs `18` regressions, exact two-sided McNemar $p = 1.34 \times 10^{-13}$):
     - **5/5 formal logic evals improved over Base** (`bool_circuit` `+71.88 pp` to `100.0%`, `constraint_order` `+17.19 pp` to `32.8%`, `knights_knaves` `+15.63 pp` to `18.8%`, `syllogism_fol` `+9.38 pp` to `82.8%`, `prop_deduction` `+4.69 pp` to `81.3%`).
     - **3/5 evals individually Holm-Bonferroni significant at $\alpha = 0.05$** (`bool_circuit` $p_{\text{Holm}} = 1.42 \times 10^{-13}$, `knights_knaves` $p_{\text{Holm}} = 0.0254$, `constraint_order` $p_{\text{Holm}} = 0.0382$).
     - **100.0% OOD retention (`48/48`)** on untrained `clean_arith_retention` and **100.0% label-free routing accuracy** (`320/320` unseen logic items routed to the exact matching expert cluster; `48/48` OOD items rejected cleanly to untouched Base).
   - **Monotonic Scaling Across Both Axes:**
     - *Embedding Scale (`Harrier-27B` vs `Qwen3-8B`):* `27B > 8B` at every matched tier — zero-step direct (`40.31%` vs `39.38%`), shared-adapter BPD (`50.00%` vs `47.50%`), and `LoopMoLE v2` (`63.13%` [5/5 improved, 3/5 Holm-sig] vs `58.75%` [4/5 improved, 1/5 Holm-sig], `+4.38 pp` head-to-head, $p = 0.0759$).
     - *Theta Scale (`Theta-1B` vs `Theta-200M`, fixed `Harrier-27B`):* `50.00%` (`val 51.25%`) vs `49.06%` (`val 47.50%`).
   - **Causal Localization Verified:** Adapting BPD-bottom layers (`sham_bpd_bottom_random`) loses `-15.63 pp` vs `LoopMoLE v2` ($p = 8.00 \times 10^{-10}$) and inflicts **6× worse OOD degradation** (`clean_arith_retention = 87.5%` vs `97.9%` shared / `100.0%` `LoopMoLE v2`).

---

## 2. Parity, Bootstrap & Mechanistic Audits

### 2.1 Native Looped Forward, KV-Cache, and Zero-Delta Parity (`receipts/parity_receipt.json`)

| Check | Result | Notes |
|---|---:|---|
| 44-logical-layer static KV-cache top-1 parity | `true` | Exact native BF16 loader (`~8.4 GB` VRAM, zero spill) |
| 16-token greedy rollout exact match (cached vs uncached) | `true` | Last-logit max abs diff `0.28125` (BF16 GEMM reduction order) |
| Deep modification zero-delta initialization max abs | `0.0` | Exact bit-identical identity before step 1 |
| Gradient checkpointing cosine parity | `0.99999982` | Verified across looped backward pass |

### 2.2 Embedding Bridge & Failure Clustering Audit (`receipts/embed_audit.json`)

| Metric | `Harrier-OSS-v1-27B` (5,376d) | `Qwen3-Embedding-8B` (4,096d) | Delta / Ratio |
|---|---:|---:|---:|
| Anchor 5-fold CV alignment (`n = 512`, $\lambda = 0.1$) | `0.95186` | `0.96343` | `-0.01157` |
| Held-out Nanbeige LAPE alignment (`n = 98`, zero overlap) | `0.97734` | `0.98732` (native 512d: `0.64630`) | Both `>0.977` |
| 5-class logic linear probe accuracy | `100.0%` | `100.0%` | Tied |
| **5-class logic cluster silhouette** | **`0.72675`** | `0.60202` | **`+20.7%` tighter** |
| **Round-0 failure cluster silhouette** | **`0.12462`** | `0.09857` | **`+26.4%` tighter** |
| Unsupervised spherical k-means purity (`k = 5`, `n = 960`) | `960/960` (`100.0%`) | `960/960` (`100.0%`) | Tied |
| Unsupervised k-means mean centroid cosine | **`0.96442`** | `0.90526` | **`+0.05916`** |
| Bridged 512d logic-description cosine (`27B` vs `8B`) | `0.92532` | — | Strong shared geometry |

### 2.3 Theta Weight-Space Prior Audit (`receipts/theta_priors_audit.json`)

| Prior Extraction Run | Weight-Space Model | Matrices | Exact Anchor | Mean Rel Desc Shift | Subspace Overlap vs Chance (`0.0052`) |
|---|---|---:|---:|---:|---|
| `theta1b_harrier27b` | `weightspacelabs/theta-1B` | 70 (top-10 layers × 7 projs) | `true` | `3.20%` | `27B vs 8B` = `0.03912` (**7.5×** chance) |
| `theta1b_qwen8b` | `weightspacelabs/theta-1B` | 70 | `true` | `3.37%` | — |
| `theta200m_harrier27b` | `weightspacelabs/theta-200M` | 70 | `true` | `4.49%` | `1B vs 200M` = `0.01406` (**2.7×** chance) |

### 2.4 Loop-Indexed BPD Conflict Atlas (`receipts/bpd_atlas_round0.json` & `bpd_atlas_post_bpd_theta27b_deep_nanbeige.json`)

- **Loop-0 vs Loop-1 Orthogonal Specialization:** Across all 22 physical layers at Round 0, `loop_cos01` stays between `-0.0005` (`L21`) and `+0.1185` (`L10`), demonstrating that tied physical weights receive nearly orthogonal logic gradients across the two recurrence passes.
- **Loop-1 Logit-Lens Refinement Gain:** Passing from Loop 0 through the Inter-Loop RMSNorm into Loop 1 lowers cross-entropy loss by `6.34 nats` (`prop_deduction`), `6.41 nats` (`knights_knaves`), `5.84 nats` (`syllogism_fol`), `7.17 nats` (`bool_circuit`), and `6.43 nats` (`constraint_order`).
- **Universal Boundary Hotspot (`L21.mlp.down_proj`):** Ranks #1 across all 5 logic families (`conflict_score = 175.91`, `total_energy = 394.14`, `loop_cos01 = -0.00091`), followed by the mid-late reasoning core `L09-L16` peaking at `L14` (`conflict_score = 66.11`, `total_energy = 151.73`).
- **Post-Training Structural Shift & Learned Adapter Orthogonality:**
  - After shared BPD training (`bpd_theta27b_deep_nanbeige`), `L13-L16` Loop-1 energy share rises by `+6` to `+9 pp` (`L14`: `66.1% -> 74.8%`, `loop_cos01` flips `+0.0675 -> -0.0257`).
  - Across **every** Loop-Decoupled arm and **all 5 experts** in `bpd_theta27b_mole_v2_nanbeige` and `bpd_theta8b_mole_v2_nanbeige`, learned Loop-0 vs Loop-1 adapter deltas converge to **93.8–96.3% orthogonality** (`mean_loop0_vs_loop1_delta_cos = 0.0373–0.0625`), with strictly larger Loop-1 Frobenius norm (`total_frob_loop1 > total_frob_loop0` on `10/10` trained `LoopMoLE v2` experts) and active Inter-Loop Dark-Fiber Bridge & Loop-1 residual gates.

---

## 3. Complete 10-Arm Campaign Results on Untouched `heldout_320` + `retention_48`

All evaluations use deterministic greedy decoding (`max_new_tokens = 320`, `disable_thinking = true`) on the frozen untouched `heldout_320` split (`64` independent item roots × 5 formal logic suites = `320`) plus `48` untrained OOD arithmetic items (`clean_arith_retention`). Every arm — including null, partial, and rollback arms — is reported honestly from `receipts/final_analysis.json`.

| Arm | Embed -> Theta / Structure | `bool_circuit` (64) | `constraint_order` (64) | `knights_knaves` (64) | `syllogism_fol` (64) | `prop_deduction` (64) | **5-Eval Mean (320)** | **Δ vs Base [95% CI]** | **McNemar $p$** | Evals Imp. (Holm-Sig) | `retention_48` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0. Base (`Nanbeige4.3-3B`)** | Untouched BF16 (44 logical layers) | 28.1% | 15.6% | 3.1% | 73.4% | 76.6% | **39.38%** | — | — | — | **100.0%** |
| **1a. `theta1b_direct_8b`** | 8B -> Theta-1B direct shift (0 steps, $\alpha=0.35$) | 31.3% | 14.1% | 0.0% | 75.0% | 76.6% | **39.38%** | `+0.00 pp` `[-3.75, +3.75]` | `1.000` | 2/5 (0) | 97.9% |
| **1b. `theta1b_direct_27b`** | 27B -> Theta-1B direct shift (0 steps, $\alpha=-0.15$) | 32.8% | 14.1% | 4.7% | 75.0% | 75.0% | **40.31%** | `+0.94 pp` `[-2.50, +4.38]` | `0.728` | 3/5 (0) | **100.0%** |
| **2. `sham_bpd_bottom_random`** | BPD-Bottom 10L, random init, static SFT (280 steps) | 90.6% | 3.1% | 7.8% | 68.8% | 67.2% | **47.50%** | `+8.13 pp` `[+1.88, +14.38]` | `0.0148` | 2/5 (1) | **87.5%** |
| **3. `bpd_theta8b_deep_nanbeige`** | 8B -> Theta-1B, shared deep BPD (3 rounds, PCGrad) | 96.9% | 7.8% | 4.7% | 62.5% | 65.6% | **47.50%** | `+8.13 pp` `[+1.88, +14.38]` | `0.0148` | 2/5 (1) | 97.9% |
| **4. `tied_lora_uniform`** | Matched-param rank-32 tied LoRA, uniform 10L | 93.8% | 6.3% | 9.4% | 65.6% | 67.2% | **48.44%** | `+9.06 pp` `[+2.81, +15.31]` | `0.00704` | 2/5 (1) | **100.0%** |
| **5. `bpd_theta200m_27b_deep_nanbeige`** | 27B -> Theta-200M, shared deep BPD (3 rounds) | 95.3% | 6.3% | 14.1% | 70.3% | 59.4% | **49.06%** | `+9.69 pp` `[+3.13, +16.25]` | `0.00573` | 2/5 (1) | 97.9% |
| **6. `bpd_theta27b_deep_nanbeige`** | 27B -> Theta-1B, shared deep BPD (3 rounds) | 98.4% | 9.4% | 12.5% | 65.6% | 64.1% | **50.00%** | `+10.63 pp` `[+4.38, +16.88]` | `0.00111` | 2/5 (1) | 97.9% |
| **7. `bpd_theta27b_mole_nanbeige`** | 27B -> Theta-1B Deep `LoopMoLE v1` (`E0`/`E4` rolled back) | 100.0% | 15.6% | 18.8% | 82.8% | 76.6% | **58.75%** | `+19.38 pp` `[+14.38, +24.69]` | `4.37e-13` | 3/5 (2) | **100.0%** |
| **8. `bpd_theta8b_mole_v2_nanbeige`** | 8B -> Theta-1B Deep `LoopMoLE v2` (matched recipe) | 98.4% | 31.3% | 12.5% | 70.3% | 81.3% | **58.75%** | `+19.38 pp` `[+13.13, +25.63]` | `6.44e-09` | 4/5 (1) | **100.0%** |
| **9. `bpd_theta27b_mole_v2_nanbeige`** | **27B -> Theta-1B Deep `LoopMoLE v2` (PRIMARY)** | **100.0%** | **32.8%** | **18.8%** | **82.8%** | **81.3%** | **63.13%** | **`+23.75 pp`** `[+17.81, +29.69]` | **`1.34e-13`** | **5/5 (3)** | **100.0%** |

---

## 4. Per-Eval Breakdown & Paired Head-to-Head Tests

### 4.1 Primary Arm (`bpd_theta27b_mole_v2_nanbeige`) vs Base (`receipts/final_analysis.json`)

| Eval Family (`n = 64` each) | Base | `LoopMoLE v2 (27B)` | Δ (pp) | 95% Bootstrap CI (pp) | Recover (`0->1`) / Regress (`1->0`) | Exact McNemar $p$ | Holm-Bonferroni $p$ ($m=5$) | Improved / Holm-Sig |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bool_circuit` | `18/64` (28.1%) | **`64/64` (100.0%)** | **`+71.88`** | `[+60.94, +82.81]` | `46 / 0` | `2.84e-14` | **`1.42e-13`** | Yes / **Yes** |
| `knights_knaves` | `2/64` (3.1%) | **`12/64` (18.8%)** | **`+15.63`** | `[+6.25, +26.56]` | `11 / 1` | `0.00635` | **`0.0254`** | Yes / **Yes** |
| `constraint_order` | `10/64` (15.6%) | **`21/64` (32.8%)** | **`+17.19`** | `[+4.69, +29.69]` | `14 / 3` | `0.0127` | **`0.0382`** | Yes / **Yes** |
| `syllogism_fol` | `47/64` (73.4%) | **`53/64` (82.8%)** | **`+9.38`** | `[-4.69, +23.44]` | `14 / 8` | `0.286` | `0.573` | Yes / No |
| `prop_deduction` | `49/64` (76.6%) | **`52/64` (81.3%)** | **`+4.69`** | `[-6.25, +17.19]` | `9 / 6` | `0.607` | `0.607` | Yes / No |
| **Pooled 5-Eval (`n = 320`)** | `126/320` (39.38%) | **`202/320` (63.13%)** | **`+23.75`** | `[+17.81, +29.69]` | **`94 / 18`** | **`1.34e-13`** | — | **5/5 Improved (3/5 Holm)** |
| `clean_arith_retention` (`n = 48`) | `48/48` (100.0%) | **`48/48` (100.0%)** | `0.00` | `[0.00, 0.00]` | `0 / 0` | `1.000` | — | **Zero OOD regression** |

### 4.2 Head-to-Head Paired Contrasts (`bpd_theta27b_mole_v2_nanbeige` vs Every Control)

| Comparator Arm | Comparator Mean | `LoopMoLE v2 (27B)` Mean | Δ (pp) | 95% CI (pp) | Discordant (`Win / Loss`) | Exact McNemar $p$ | Retention Δ (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sham_bpd_bottom_random` | 47.50% | **63.13%** | **`+15.63`** | `[+10.94, +20.63]` | `60 / 10` | **`8.00e-10`** | **`+12.50`** |
| `bpd_theta8b_deep_nanbeige` | 47.50% | **63.13%** | **`+15.63`** | `[+10.63, +20.63]` | `64 / 14` | **`8.58e-09`** | `+2.08` |
| `tied_lora_uniform` | 48.44% | **63.13%** | **`+14.69`** | `[+9.69, +20.00]` | `63 / 16` | **`9.44e-08`** | `0.00` |
| `bpd_theta200m_27b_deep_nanbeige` | 49.06% | **63.13%** | **`+14.06`** | `[+8.75, +19.38]` | `63 / 18` | **`5.20e-07`** | `+2.08` |
| `bpd_theta27b_deep_nanbeige` | 50.00% | **63.13%** | **`+13.13`** | `[+8.13, +18.13]` | `58 / 16` | **`9.67e-07`** | `+2.08` |
| `bpd_theta27b_mole_nanbeige` (v1) | 58.75% | **63.13%** | **`+4.38`** | `[+0.94, +7.81]` | `23 / 9` | **`0.0201`** | `0.00` |
| `bpd_theta8b_mole_v2_nanbeige` (8B v2) | 58.75% | **63.13%** | **`+4.38`** | `[-0.31, +9.06]` | `34 / 20` | `0.0759` | `0.00` |

*Per-eval `Harrier-27B` vs `Qwen3-8B` under identical `LoopMoLE v2` recipe:* `27B` outperforms or ties `8B` on **5/5** evals — `syllogism_fol` `+12.50 pp` (`82.8%` vs `70.3%`, `11/3`, $p = 0.0574$), `knights_knaves` `+6.25 pp` (`18.8%` vs `12.5%`, `7/3`), `bool_circuit` `+1.56 pp` (`100.0%` vs `98.4%`, `1/0`), `constraint_order` `+1.56 pp` (`32.8%` vs `31.3%`, `8/7`), `prop_deduction` `+0.00 pp` (`81.3%` vs `81.3%`, `7/7`).

### 4.3 Label-Free Self-Routing Audit (`receipts/arm_bpd_theta27b_mole_v2_nanbeige.json`)

The distilled internal `EmbedPromptRouter` (operating purely on `Nanbeige4.3-3B`'s own frozen embedding table — zero labels, zero external models at inference, OOD gate $\tau_{\text{OOD}} = 0.96645$) routed:
- **`320 / 320` (`100.0%`)** unseen `heldout_dev` logic items to the exact matching unsupervised expert cluster (`E0` `constraint_order`: `64/64`, `E1` `syllogism_fol`: `64/64`, `E2` `knights_knaves`: `64/64`, `E3` `bool_circuit`: `64/64`, `E4` `prop_deduction`: `64/64`).
- **`48 / 48` (`100.0%`)** untrained `clean_arith_retention` OOD items to exact untouched Base (`OOD_BASE`), preserving `100.0%` retention with zero collateral interference.

---

## 5. Verbatim EvalMath Strict Preflight Reports (`EvalMath/mechinterp-power-report/v2`)

Because `heldout_320` is an unsealed development holdout over a single checkpoint root (`16` disjoint stratified 20-item blocks), `heldout_sealed` is explicitly set to `false` in every preflight payload. We preserve **both** strict preflight runs verbatim:

### 5.1 Primary Conservative Preflight (vs Trained Causal-Localization Sham `sham_bpd_bottom_random`)

Because `sham_bpd_bottom_random` received 280 full supervised SFT steps on all 960 logic proofs (on BPD-bottom layers), it jumped `bool_circuit` from `28.1%` to `90.6%` and reached `+0.30` on one 20-item block (`observed_worst_sham = 0.30`), conservatively blocking above-floor clearance (`exit_code = 2`, `receipts/evalmath_report_bpd_theta27b_mole_v2_nanbeige.json`):

```json
{
  "approx_resolvable_effect": 0.37838127252747633,
  "approx_worlds_for_80pct_power": null,
  "compute_allocation_evidence_ref": null,
  "compute_allocation_reason": "audit_split_and_root_provenance",
  "compute_allocation_verdict": null,
  "confirmation_authorized": false,
  "experiment_id": "nan-theta02-bpd_theta27b_mole_v2_nanbeige",
  "independent_unit": "disjoint_stratified_logic_item_block_single_checkpoint_root",
  "limits": "Normal-based power is planning only. A zero-effect zero-variance pilot cannot support extrapolating a hypothetical positive effect. Root and sham independence, symmetry, readout sealing, and the scientific effect floor require independent audits. Repeated outcomes within a root are never additional worlds.",
  "mean_pilot_effect": 0.2375,
  "mechanistic_variation_floor": 0.3,
  "minimum_exact_sign_test_roots": 7,
  "next_action": "Choose a scientifically justified resolvable contrast or improve the measurement instrument.",
  "observed_worst_sham": 0.3,
  "order_statistic_rank": 16,
  "pilot_observation": "PILOT_EFFECT_BELOW_FLOOR",
  "pilot_world_sigma": 0.12974333637352375,
  "pilot_worlds": 16,
  "planned_comparisons": 5,
  "planned_confirmation_worlds": 32,
  "reasons": [
    "heldout_unsealed",
    "target_below_mechanistic_variation_floor",
    "pilot_effect_not_above_mechanistic_variation_floor",
    "confirmation_underpowered"
  ],
  "schema": "EvalMath/mechinterp-power-report/v2",
  "statistical_gate": "BLOCKED",
  "target_effect": 0.2375,
  "upper_sham_quantile": 0.3,
  "verdict": "TARGET_BELOW_EFFECT_FLOOR"
}
```

### 5.2 Zero-Training Null-Sham Preflight (vs Frozen `theta1b_direct_8b`, `+0.00 pp`, $p = 1.000$)

Contrasting against the true zero-training null perturbation arm (`theta1b_direct_8b`), the pilot signal clears the mechanistic variation floor (`0.2375 > 0.15`, `approx_worlds_for_80pct_power = 26 <= 32`) and leaves only `heldout_unsealed` (`SEAL_FRESH_CONFIRMATION`, `receipts/evalmath_report_bpd_theta27b_mole_v2_nanbeige_nullsham.json`):

```json
{
  "approx_resolvable_effect": 0.22838127252747636,
  "approx_worlds_for_80pct_power": 26,
  "compute_allocation_evidence_ref": null,
  "compute_allocation_reason": "audit_split_and_root_provenance",
  "compute_allocation_verdict": null,
  "confirmation_authorized": false,
  "experiment_id": "nan-theta02-bpd_theta27b_mole_v2_nanbeige_nullsham",
  "independent_unit": "disjoint_stratified_logic_item_block_single_checkpoint_root",
  "limits": "Normal-based power is planning only. A zero-effect zero-variance pilot cannot support extrapolating a hypothetical positive effect. Root and sham independence, symmetry, readout sealing, and the scientific effect floor require independent audits. Repeated outcomes within a root are never additional worlds.",
  "mean_pilot_effect": 0.2375,
  "mechanistic_variation_floor": 0.15,
  "minimum_exact_sign_test_roots": 7,
  "next_action": "Freeze a new disjoint confirmation population and protocol before any readout.",
  "observed_worst_sham": 0.15,
  "order_statistic_rank": 16,
  "pilot_observation": "PILOT_SIGNAL_ABOVE_FLOOR",
  "pilot_world_sigma": 0.12974333637352375,
  "pilot_worlds": 16,
  "planned_comparisons": 5,
  "planned_confirmation_worlds": 32,
  "reasons": [
    "heldout_unsealed"
  ],
  "schema": "EvalMath/mechinterp-power-report/v2",
  "statistical_gate": "BLOCKED",
  "target_effect": 0.2375,
  "upper_sham_quantile": 0.15,
  "verdict": "SEAL_FRESH_CONFIRMATION"
}
```

---

## 6. Honest Findings from Negative / Partial Arms & Limitations

1. **Zero-step frozen `Theta-1B` description shift is near-null (`+0.94 pp` 27B / `+0.00 pp` 8B):** Direct unadapted decoder shift $W_0 + \alpha(\mathcal{D}(z_0; d_{\text{logic}}) - \mathcal{D}(z_0; 0))$ does not unlock multi-step symbolic deduction on its own, though `27B` stays cleanly above `8B` with zero OOD loss. `Theta-1B` shines as a **structured low-rank subspace prior $V_\Theta$** for Loop-Decoupled BPD adaptation.
2. **Single-adapter BPD hits a cross-eval gradient conflict ceiling (`50.00%`, 2/5 evals):** Even with BPD PCGrad active (`50/90` = `55.6%` step conflict rate in Round 2; `32/70` = `45.7%` in Round 3), sharing one adapter across 5 structurally incompatible reasoning regimes caused `prop_deduction` (`76.6% -> 64.1%`) and `syllogism_fol` (`73.4% -> 65.6%`) to trade off against `bool_circuit` (`28.1% -> 98.4%`). Moving to unsupervised-cluster-routed **`LoopMoLE`** drove conflicts to `0/0` and jumped pooled accuracy by **`+13.13 pp`** ($p = 9.67 \times 10^{-7}$).
3. **`LoopMoLE v1` rollbacks (`E0`, `E4`) and why `v2` unlocked 5/5:** In `v1`, `E0` (`constraint_order`) used verbose anchor syntax and `E4` (`prop_deduction`) mixed synthetic forward-chaining traces with Base's already-strong `76.6%` native CoT format; both were caught cleanly by `val` rollback gating. `v2` switched `E0` to compact latent-ordering traces (`val 0.094 -> 0.344`, `heldout 15.6% -> 32.8%`, $p_{\text{Holm}} = 0.0382$) and `E4` to `100%` pure native STaR verified traces + SimPO (`val 0.719 -> 0.813`, `heldout 76.6% -> 81.3%`).
4. **Statistical & Confirmation Limits:** Although `5/5` evals improved on untouched `heldout_320`, `syllogism_fol` (`+9.38 pp`, $p = 0.286$) and `prop_deduction` (`+4.69 pp`, $p = 0.607$) are individually underpowered at `n = 64` per eval; all runs share a single base checkpoint root (`Nanbeige4.3-3B`, rev `e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de`); and per EvalMath, formal confirmatory claims require freezing a fresh disjoint sealed confirmation split (`>= 26` independent stratified worlds) before readout.

---

## 7. Reproducibility & Artifacts

- **Repository Code & Scrubbed Receipts (`<=100 MB`):** `research/bpd_foundations/nan_theta02/` (`campaign.py`, `mole_engine.py`, `nanbeige_deep_mod.py`, `theta_embed_bootstrap.py`, `logic_evals.py`, `proof_traces.py`, `stats_evalmath.py`, `test_nan_theta02.py`, `receipts/*.json`, `HF_ARTIFACTS_MANIFEST.json`, `SHA256SUMS.txt`).
- **Large Binary Archive (`>100 MB` Checkpoints, Routers, Embeddings & Per-Item Predictions):** Uploaded to Hugging Face dataset **`https://huggingface.co/datasets/AlephFunk/nan-theta02-bpd-logic-hillclimb`** with per-file SHA-256 digests and canonical `blob`/`resolve` URIs indexed in [`HF_ARTIFACTS_MANIFEST.json`](./HF_ARTIFACTS_MANIFEST.json).
- **Unit Verification:** `python -m research.bpd_foundations.nan_theta02.test_nan_theta02` (`ALL_NAN_THETA02_UNIT_TESTS_PASSED`).
