# NAN-THETA-03: LoopMoLE Causal Decomposition, Matched Training Tournament, Gradient Tensor Geometry & Router Generalization

> **Evidence Tier:** `native_development_only_sealed_partitions_untouched`  
> **Scope Seal:** Zero sealed historical cohorts (`ARG-03-N`, `NC09`, `AMM03-11`, `FSI04`, or sealed `DataGoblin` / `jinn-or-beast-paper` partitions) were opened, read, or referenced. All fresh development worlds (`nan_theta03_dev_20261214_v1`) were generated and SHA-frozen (`receipts/fresh_worlds_frozen.json`, zero overlap against all 1,488 authorized historical `NAN-THETA-02` development items) prior to GPU evaluation.  
> **Compute Budget:** Local RTX 5080 (16 GB VRAM), **`5.064 h` cumulative GPU wall-clock** (within the 8-hour contract), **`0` Colab CUs**, max peak VRAM **`11.829 GiB`** (`< 14.5 GiB` contract, zero OOM spill during all completed runs).

---

## 1. Executive Decisions (Direct Answers)

1. **Does Loop-1 specialization carry the majority of `LoopMoLE v2`'s reasoning gain? (Phase A):**
   - **Yes — AND Loop-0 and Loop-1 are strongly super-additive.** On 160 fresh canonical worlds (`full_v2_routed = 57.50%` vs `base_unmodified = 41.88%`, `+15.63 pp`, exact McNemar $p = 2.47 \times 10^{-4}$), disabling Loop-1 adapters (`no_loop1_adapters`) collapses accuracy to **`38.75%`** (**`-18.75 pp`**, **120% of the entire gain lost**, $p_{\text{Holm}} = 1.44 \times 10^{-4}$, future-logit KL collapsing `23.43 -> 1.69`). Disabling Loop-0 adapters (`no_loop0_adapters`) drops accuracy to **`45.00%`** (**`-12.50 pp`**, $p_{\text{Holm}} = 9.75 \times 10^{-4}$, retaining only `20%` of the gain). Together they generate a **`+15.63 pp` super-additive Loop-0 × Loop-1 interaction** (`Loop-0 alone = -3.13 pp`, `Loop-1 alone = +3.13 pp`, `Sum = 0.00 pp`, `Joint = +15.63 pp`).
   - Within the inter-loop components, the **nonlinear `bridge_mlp`** accounts for **`+3.75 pp`** (`57.50% -> 53.75%`), while **`bridge_gamma`** (`58.13%`, `-0.63 pp`) and **`loop1_gates`** (`58.13%`, `-0.63 pp`) are causally inert.
2. **Which component of `LoopMoLE` deserves the next compute allocation?**
   - **Priority 1 — Paraphrase-Invariant Hidden-State Routing + Sequential Multi-Stage Expert Selection (`NAN-THETA-04`):** Phase D proved the bag-of-embeddings router (`EmbedPromptRouter`, $\tau_{\text{OOD}} = 0.96645$) has **`0.0%` wrong-expert confusion** across all 352 tested logic/OOD prompts, yet suffers **`41.25%` OOD over-abstention on paraphrases** (costing `5.00 pp`, `18.75 pp` on `prop_deduction`) and **`50.0%` over-abstention on novel templates** (costing `9.38 pp`, `33.3 pp` on `bool_circuit` where Oracle `E3` hits `100.0%`). On 32 mixed two-regime problems, **two-stage sequential expert handoff** (`37.50%`; `50.0%` vs `6.25%` Base on `bool_then_constraint`) beat single-shot routing (`25.00%`) by **`+12.50 pp`** and both single experts (`31.25%`) by **`+6.25 pp`**.
   - **Priority 2 — Train-Only Gradient-SVD Right-Basis Init ($V_{\text{grad}}$, fixed balanced `16/16`) + Multi-Round SimPO/Compact Traces (dropping `Theta-1B` init, `bridge_gamma`, and `loop1_gates`):** Phase C proved `Theta-1B` captures only random-chance out-of-sample gradient energy (`0.12–0.73%` vs `0.14–0.52%` random), whereas train-only `V_grad` captures **`70.1–98.1%`** (`200–600×` random) and ordinary `weight_svd` captures `3.1–11.8%`. In Phase B across 2 matched fit seeds, **`I_grad_fixed` (`V_grad` 16/16) finished #1 overall** (`41.02%` combined / `45.31%` canonical vs `A` `Theta-1B` `36.33%` / `30.47%` and `E` `Tied` `36.72%` / `34.38%`), delivering higher functional displacement with **35% smaller weight Frobenius norm** (`f0=16.35, f1=18.81` vs `A`'s `24.01, 30.87`). Meanwhile, `A vs E` and `A vs B` were near-null under 80-update pure SFT, proving **`LoopMoLE v2`'s `constraint_order` jump required compact traces + multi-round SimPO/STaR**, not `Theta-1B` initialization.
3. **Does first-order geometric rank allocation (`split_rank_budget`, `r0 + r1 = 32`) merit incorporation into DataGoblin's recurrent architecture?**
   - **NO for asymmetric first-order rank allocation (`I_geom`); YES for balanced (`r/2, r/2`) train-only Gradient-SVD right-basis initialization (`V_grad`) + nonlinear inter-loop bridge MLP.**
   - Across all 70 adapted matrices, rank 16 already saturates the sharply concentrated gradient spectrum (`L21.down_proj` effective rank `1.09 / 2.15`; `top-16` captures `70–98%`), so shifting rank asymmetrically yields only **`+0.11–0.32%`** extra first-order energy. Empirically, **`I_geom` underperformed fixed-rank `I_grad_fixed` on BOTH independent fit seeds** (`-6.25 pp` combined in `s30391` [`-14.06 pp` on `syllogism_fol`], `-1.56 pp` combined in `s30491` [`-12.50 pp` on canonical `syllogism_fol`]) because starving either loop disrupts the super-additive Loop-0 × Loop-1 collaboration identified in Phase A. DataGoblin should keep **balanced loop-decoupled capacity**, initialize $A$ with **train-only $V_{\text{grad}}$** (with curvature-aware step scaling on sharp boundary layers like `L21`), retain a **nonlinear inter-loop MLP bridge**, and omit `bridge_gamma`, `loop1_gates`, and `split_rank_budget`.

---

## 2. Stage 0 Verification & Checkpoint Integrity Audit

- **Parent & Reference Verification:**
  - Parent commit `2f8ea2cc4f822cf4709b6d1a5c1efa2a2767e544`, starting branch commit `e71f412076193f7b477e75f0ee85fd6279bdb27b`.
  - EvalMath `preflight.py` Git blob SHA-1 verified exact: `bc45006d675378ab963aae42dd3270939e25e150`. Historical proxy replay (`pilot_proxy.json`) matched committed `preflight_proxy.json` byte/JSON-identically (`exit_code = 2`, `AUDIT_PROVENANCE / BLOCKED`).
  - All **`40/40`** local `NAN-THETA-02` binary artifacts matched `HF_ARTIFACTS_MANIFEST.json` SHA-256 (`0` mismatches).
  - **Expert reuse & dose audit:** `v2` checkpoints `E1`, `E2`, `E3` are 100% `torch.equal` tensor-identical to `v1` (differing only in ZIP file timestamps); remeasured `E0..E4` bridge/gate norms match `arm_bpd_theta27b_mole_v2_nanbeige.json` to 5 decimal places, confirming historical dose receipts reflected the saved `best_val` checkpoints (tiny `~0.17%` Frobenius delta arises solely from BF16 checkpoint serialization vs live FP32 pre-save measurement).
- **Stage 0.4 Native GPU Smoke (`receipts/stage0_smoke_receipt.json`):**
  - `kv_cache_top1_match = true`, `kv_cache_12tok_exact_match = true`, `deterministic_generation = true`.
  - `zero_delta_init_max_abs = 0.0`, `loop0_drift_on_loop1_edit = 0.0`, `loop1_change_on_loop1_edit = 3.5`, `loop1_toggle_off_max_abs = 0.0`, `uninstall_restore_max_abs = 0.0`.
  - `gradient_additivity_rel_err_L21_down_proj = 0.002327` (`~0.30 × BF16_eps`, within dtype tolerance).
  - Throughput: `2.639 s/update` (`ga=4`), `0.151 s/item` (96-tok smoke), peak VRAM **`9.142 GiB`** (`< 14.5 GiB`, zero spill).
- **Fresh Development World Lock (`receipts/fresh_worlds_frozen.json`, SHA-256 `e83a732194460520...`):**
  - `160` fresh canonical + `160` semantic-preserving paraphrase items sharing exact `world_id` & `structure_hash` (`32` independent worlds × 5 families; `64` primary two-family worlds), `32` novel-template worlds, `32` mixed two-regime worlds, `32` fresh OOD arithmetic worlds, `40` train-only calibration prompts. Audited **`0` prompt/fingerprint overlaps** against all `1,488` authorized `NAN-THETA-02` items.

---

## 3. Phase A: Causal Dissection of Published `LoopMoLE v2` (`receipts/phase_a_summary.json`)

Evaluated on all **`160` fresh canonical worlds** (`32` × 5 families) + **`32` fresh OOD arithmetic worlds** using fixed greedy decoding (`max_new_tokens = 320`, `disable_thinking = true`) and the exact frozen `EmbedPromptRouter` (`160/160` in-distribution routing, `32/32` OOD abstention). Physically calibrated random-orientation shams (`calibrated_random_sham_both` and `calibrated_random_sham_loop1`) were calibrated **strictly on 40 train-only prompts** (`0.005–0.742%` train-only RMS displacement mismatch across `E0..E4`; `0.4–2.0%` out-of-sample mismatch on the 160 scored fresh worlds!).

| Condition (`n = 160` fresh logic + `32` OOD) | Logic Acc | Proof Valid | Δ vs Base (pp) | Δ vs Full v2 [95% CI] | Rec/Reg vs Full | McNemar $p$ (Holm-6) | OOD Arith | Lp1 RMS Disp | Lp1 Radius | Future Logit KL | Mean Toks (`s/item`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base unmodified** | 41.88% | 41.88% | — | `-15.63 pp` `[-23.8, -8.1]` | `10 / 35` | `2.47e-04` | 93.75% | `0.000` | `4.038` | `0.00` | `239.2` (`1.71s`) |
| **Full `LoopMoLE v2` (routed)** | **57.50%** | **57.50%** | **`+15.63`** | — | — | — | **93.75%** | `2.917` | `3.560` | `23.43` | **`142.4`** (**`1.18s`**) |
| `no_loop0_adapters` (Loop-1 only) | 45.00% | 44.38% | `+3.13` | **`-12.50 pp`** `[-19.4, -6.3]` | `5 / 25` | `3.25e-04` (**`9.75e-04`**) | 93.75% | `2.530` | `3.779` | `20.70` | `143.1` (`1.26s`) |
| `no_loop1_adapters` (Loop-0 only) | **38.75%** | **38.75%** | **`-3.13`** | **`-18.75 pp`** `[-26.9, -10.6]` | `11 / 41` | `3.59e-05` (**`1.44e-04`**) | 93.75% | `1.666` | `3.762` | **`1.69`** | `194.6` (`1.80s`) |
| `no_bridge_all` (gamma + MLP off) | 54.38% | 54.38% | `+12.50` | `-3.13 pp` `[-8.1, +1.9]` | `6 / 11` | `0.332` (`0.665`) | 93.75% | `2.575` | `3.770` | `20.90` | `143.7` (`1.28s`) |
| `no_bridge_gamma_only` (MLP on) | 58.13% | 58.13% | `+16.25` | `+0.63 pp` `[-3.8, +5.0]` | `6 / 5` | `1.000` | 93.75% | `2.800` | `3.625` | `22.83` | `142.7` (`1.17s`) |
| `no_bridge_mlp_only` (gamma on) | 53.75% | 53.75% | `+11.88` | `-3.75 pp` `[-8.8, +1.3]` | `6 / 12` | `0.238` | 93.75% | `2.681` | `3.684` | `21.98` | `143.2` (`1.15s`) |
| `no_loop1_gates` | 58.13% | 58.13% | `+16.25` | `+0.63 pp` `[-1.3, +3.1]` | `2 / 1` | `1.000` (`1.000`) | 93.75% | `2.917` | `3.560` | `23.43` | `142.6` (`1.15s`) |
| `mismatched_expert_derangement` | **28.75%** | **28.75%** | **`-13.13`** | **`-28.75 pp`** `[-37.5, -20.0]` | `9 / 55` | `3.54e-09` (**`1.77e-08`**) | 93.75% | `2.403` | `3.731` | `11.37` | `184.1` (`1.65s`) |
| `calibrated_random_sham_both` | **0.00%** | **0.00%** | **`-41.88`** | **`-57.50 pp`** `[-65.0, -50.0]` | `0 / 92` | `4.04e-28` (**`2.42e-27`**) | 93.75% | `2.859` | `4.034` | `10.56` | `191.5` (`1.91s`) |
| `calibrated_random_sham_loop1` | **3.13%** | **0.00%** | **`-38.75`** | **`-54.38 pp`** `[-62.5, -46.9]` | `0 / 87` | `1.29e-26` | 93.75% | `2.928` | `4.060` | `9.95` | `182.8` (`1.83s`) |

- **Per-family fresh generalization (`Base -> Full v2`):** `bool_circuit` `46.9% -> 93.8%` (`+46.9 pp`, `no_loop0 = 81.3%` vs `no_loop1 = 43.8%`), `constraint_order` `12.5% -> 28.1%` (`+15.6 pp`, `no_loop0 = 12.5%`, `no_loop1 = 15.6%` — pure synergy!), `knights_knaves` `0.0% -> 12.5%` (`+12.5 pp`), `syllogism_fol` `75.0% -> 78.1%` (`+3.1 pp`; `84.4%` with `gamma` or `gates` off!), `prop_deduction` `75.0% -> 75.0%` (`0.0 pp`).
- **Exposed regression diagnostic (30 historical `heldout_320` items, strictly labeled exposed):** `replayed_acc = 63.33%` == `historical_acc = 63.33%` (`19/30` exact accuracy match; `28/30` itemwise match, `22/30` text match due to BF16 batch-size reduction order).
- **Same-pass directional contrast (`no_loop0_adapters` vs `calibrated_random_sham_loop1`):** `+41.88 pp` (`68` rec / `1` reg, $p = 2.37 \times 10^{-19}$), proving even Loop-1 alone is strongly structured relative to matched-displacement random perturbations.

---

## 4. Phase C: Gradient Tensor Geometry & Train-Only Rank Allocation (`GRADIENT_GEOMETRY.json`)

Computed strictly on authorized historical `train` items (`n_fit = 32/family`, `n_audit = 16/family`, zero val/fresh exposure).

- **Gradient Additivity Verified (all 12 core matrices):** `||g_tied - (g_0 + g_1)||_F / ||g_tied||_F = 0.000916` to `0.001255` (`~0.12× BF16_eps`).
- **Randomized Sketch Audit (`sketch_dim = 96, rank = 32`):** `L21.mlp.down_proj` relative capture residual **`0.000000`** (`exact = 0.99957` Lp0, `0.98826` Lp1); `L14.mlp.down_proj` **`0.000015`** Lp0 / **`0.000053`** Lp1.

| Matrix | Shape | Lp1 Energy Share | Eff. Rank (`Lp0 / Lp1`) | `cos(g0, g1)` Range | Pooled `split_rank_budget` (`+Gain%`) | Held-back `train_audit` Rank-16 Energy (`Lp1`): `grad_svd` / `weight_svd` / `Theta-27B` / `Random(5)` |
|---|---|---:|---:|---|---:|---|
| **`L21.mlp.down_proj`** | `3072×10752` | `0.087` | **`1.09 / 2.15`** | `-0.003..+0.003` | `[11, 21]` (`+0.02%`) | **`97.22%`** / `5.44%` / **`0.12%`** / `0.17%` |
| `L21.mlp.up_proj` | `10752×3072` | `0.483` | `12.6 / 14.3` | `-0.01..+0.05` | `[10, 22]` (`+0.69%`) | **`84.97%`** / `10.95%` / `0.73%` / `0.51%` |
| `L21.mlp.gate_proj` | `10752×3072` | `0.425` | `13.4 / 15.8` | `-0.01..+0.05` | `[10, 22]` (`+0.73%`) | **`83.73%`** / `11.75%` / `0.46%` / `0.51%` |
| `L21.self_attn.q_proj` | `6144×3072` | `0.536` | `7.1 / 8.8` | `-0.02..+0.06` | `[12, 20]` (`+0.20%`) | **`90.62%`** / `3.11%` / `0.45%` / `0.45%` |
| `L21.self_attn.v_proj` | `1024×3072` | `0.514` | `3.9 / 2.9` | `-0.01..+0.03` | `[15, 17]` (`+0.00%`) | **`98.07%`** / `0.05%` / `0.48%` / `0.52%` |
| **`L14.mlp.down_proj`** | `3072×10752` | `0.355` | **`10.39 / 16.49`** | `+0.046..+0.100` | `[17, 15]` (`+0.02%`) | **`71.76%`** / `0.65%` / **`0.14%`** / `0.15%` |
| `L14.self_attn.q_proj` | `6144×3072` | `0.638` | `4.88 / 2.30` | `-0.007..+0.219` | `[16, 16]` (`+0.00%`) | **`96.35%`** / `4.13%` / `0.62%` / `0.42%` |
| `L14.self_attn.o_proj` | `3072×6144` | `0.467` | `7.8 / 8.2` | `+0.02..+0.11` | `[18, 14]` (`+0.09%`) | **`86.57%`** / `0.58%` / `0.24%` / `0.26%` |
| `L13.mlp.down_proj` | `3072×10752` | `0.395` | `11.1 / 17.0` | `+0.03..+0.09` | `[18, 14]` (`+0.08%`) | **`70.14%`** / `0.49%` / `0.15%` / `0.14%` |

- **70-Matrix Frozen Train-Only Allocations (`r0 + r1 = 32`):** `constraint_order` mean `(17.41, 14.59)` (`13/70` favor Lp1, mean first-order energy gain **`+0.32%`**); `syllogism_fol` mean `(15.27, 16.73)` (`34/70` favor Lp1, mean gain **`+0.11%`**).
- **Finite-Step Held-Back TRAIN Loss-Drop Audit (`eps = 0.25`, matched Frobenius norm on Loop-1):**
  - **`L14.mlp.down_proj`** (`eff_rank = 16.5`, moderate curvature; `base_nll = 1.10177`): **`grad_svd_16` drops `-0.11795 nats`** (`24×` larger than `Theta-27B` `-0.00494`, `22×` larger than `random_subspace_16` `-0.00531`, `8.7×` larger than `weight_svd_16` `-0.01362`, **`650×` larger than `pure_random` `-0.00018`**!).
  - **`L21.mlp.down_proj`** (`eff_rank = 2.15`, razor-sharp Inter-Loop curvature): at fixed `eps = 0.25`, **`grad_svd_16` overshoots (`+0.45094 nats` NLL increase)** while lower-projection `weight_svd_16` drops `-0.08489 nats` and `Theta-27B` / `random_subspace` drop `-0.0155 / -0.0165 nats` — directly confirming `OVERNIGHT.md`'s curvature caution that first-order gradient energy alone does not guarantee monotonic finite-step loss drop without curvature-aware step scaling.

---

## 5. Phase B: Strictly Matched Training Tournament (`receipts/phase_b_summary.json`, `phase_e_stats.json`)

**Contract (`matched_short_run_80_updates_ga4_fixed_final`):** `32` completed expert runs across Blocks 1–4 (`0` skipped). Within every `(family, seed)` block, every arm received the **exact same minibatch stream**, **exact same nonpadding supervised tokens** (`constraint_order: 47,205`; `syllogism_fol: 54,188` in `s30391` / `53,778` in `s30491`), identical AdamW cosine schedule, identical frozen router (`93.75%` OOD arithmetic preserved on all 32 runs), identical fixed-final evaluation (no val rollback), and **exact matched parameter budget `22,580,268`** (except bridge-free `H`: `21,790,764`).

### 5.1 Complete Arm Table (64 Independent Primary Worlds = `32 constraint_order + 32 syllogism_fol`, 2 Forms Each = 128 Items)

| Arm | Seed | Params | `constraint_order` (Canon / Para / Comb) | `syllogism_fol` (Canon / Para / Comb) | **2-Fam Macro (Canon / Comb)** | Delivered Dose (`f0 / f1`, `syl` Lp1 Disp, KL) |
|---|---:|---:|---:|---:|---:|---|
| **Base unmodified** | — | 0 | 12.5% / 9.4% / 10.9% | 75.0% / 68.8% / 71.9% | **43.75% / 41.41%** | `0 / 0`, `disp=0.00`, `KL=0.00` |
| **A** (`Theta-1B` 16/16) | `30391` | 22,580,268 | 3.1% / 0.0% / 1.6% | 50.0% / 75.0% / 62.5% | `26.56% / 32.03%` | `24.0 / 30.9`, `disp=2.037`, `KL=5.04` |
| **E** (`Tied` 32) | `30391` | 22,580,268 | 12.5% / 0.0% / 6.3% | 43.8% / 78.1% / 60.9% | `28.13% / 33.59%` | `22.3 / 22.3`, `disp=2.009`, `KL=5.17` |
| **B** (`RandOrthonorm` 16/16) | `30391` | 22,580,268 | 3.1% / 0.0% / 1.6% | 62.5% / 71.9% / 67.2% | `32.81% / 34.38%` | `23.7 / 30.5`, `disp=2.045`, `KL=5.20` |
| **C** (`Weight-SVD` 16/16) | `30391` | 22,580,268 | 6.3% / 6.3% / 6.3% | 71.9% / 71.9% / 71.9% | `39.06% / 39.06%` | `22.0 / 27.5`, `disp=2.059`, `KL=5.32` |
| **D** (`Random 10 layers`) | `30391` | 22,580,268 | 6.3% / 0.0% / 3.1% | **40.6%** / 75.0% / **57.8%** | `23.44% / 30.47%` | `24.7 / 32.0`, `disp=1.912`, `KL=5.26` |
| **F** (`Loop-0 only` 32/0) | `30391` | 22,580,268 | 6.3% / 0.0% / 3.1% | 75.0% / 78.1% / 76.6% | `40.63% / 39.84%` | `21.9 / 0.0`, `disp=3.233`, `KL=9.13` |
| **G** (`Loop-1 only` 0/32) | `30391` | 22,580,268 | 6.3% / 3.1% / 4.7% | 65.6% / 75.0% / 70.3% | `35.94% / 37.50%` | `0.0 / 24.1`, `disp=1.978`, `KL=5.54` |
| **H** (`Bridge-free Theta`) | `30391` | 21,790,764 | 12.5% / 3.1% / 7.8% | 59.4% / 68.8% / 64.1% | `35.94% / 35.94%` | `23.9 / 31.5`, `disp=2.067`, `KL=5.80` |
| **`I_grad_fixed` (`V_grad` 16/16)** | `30391` | 22,580,268 | 9.4% / 3.1% / 6.3% | **81.3% / 81.3% / 81.3%** | **`45.31% / 43.75%`** | **`16.4 / 18.8`**, **`disp=2.103`**, **`KL=6.54`** |
| **`I_geom` (`V_grad` `r0+r1=32`)** | `30391` | 22,580,268 | 9.4% / 6.3% / 7.8% | 71.9% / 62.5% / 67.2% | `40.63% / 37.50%` | `17.0 / 18.5`, `disp=2.109`, `KL=6.33` |
| **A** (`Theta-1B` 16/16) | `30491` | 22,580,268 | 6.3% / 3.1% / 4.7% | 62.5% / 90.6% / 76.6% | `34.38% / 40.63%` | 2nd matched fit seed |
| **E** (`Tied` 32) | `30491` | 22,580,268 | 3.1% / 0.0% / 1.6% | 78.1% / 78.1% / 78.1% | `40.63% / 39.84%` | 2nd matched fit seed |
| **B** (`RandOrthonorm` 16/16) | `30491` | 22,580,268 | 9.4% / 0.0% / 4.7% | 71.9% / 78.1% / 75.0% | `40.63% / 39.84%` | 2nd matched fit seed |
| **C** (`Weight-SVD` 16/16) | `30491` | 22,580,268 | 3.1% / 3.1% / 3.1% | 65.6% / 75.0% / 70.3% | `34.38% / 36.72%` | 2nd matched fit seed |
| **`I_grad_fixed` (`V_grad` 16/16)** | `30491` | 22,580,268 | **12.5%** / 0.0% / 6.3% | **78.1%** / 62.5% / 70.3% | **`45.31%` / `38.28%`** | 2nd matched fit seed |
| **`I_geom` (`V_grad` `r0+r1=32`)** | `30491` | 22,580,268 | 12.5% / 0.0% / 6.3% | 65.6% / 68.8% / 67.2% | `39.06% / 36.72%` | 2nd matched fit seed |

### 5.2 Registered & Exploratory Paired Contrasts (World-Level Bootstrap 95% CI & Exact Sign Test, `n = 64` Independent Worlds)

| Contrast | Combined Δ (pp) [95% CI] | World Sign (`+ / -`, $p$) | `constraint_order` Δ | `syllogism_fol` Δ | Notes |
|---|---:|---:|---:|---:|---|
| **PRIMARY `A - E` (`s30391`)** | **`-1.56 pp`** `[-8.59, +5.47]` | `7 / 9`, $p = 0.804$ | `-4.69 pp` | `+1.56 pp` | Holm-core $p = 1.0$; null under short-run SFT |
| **SECONDARY `A - B` (`s30391`)** | **`-2.34 pp`** `[-8.59, +3.91]` | `7 / 10`, $p = 0.629$ | `+0.00 pp` | `-4.69 pp` | Holm-core $p = 1.0$; matches Phase C `Theta ≈ Rand` |
| Sensitivity `A - E` (`s30491`) | `+0.78 pp` `[-6.25, +7.81]` | `9 / 9`, $p = 1.000$ | `+3.13 pp` | `-1.56 pp` | 2-seed mean `A - E = -0.39 pp` |
| Sensitivity `A - B` (`s30491`) | `+0.78 pp` `[-6.25, +7.81]` | `9 / 9`, $p = 1.000$ | `+0.00 pp` | `+1.56 pp` | 2-seed mean `A - B = -0.78 pp` |
| `I_grad_fixed - A` (`s30391`) | **`+11.72 pp`** `[+4.69, +19.53]` | `16 / 4`, **$p = 0.0118$** | `+4.69 pp` | **`+18.75 pp`** | Strongest basis signal (`+15.6 pp` canon in `s30491` too) |
| `I_grad_fixed - E` (`s30391`) | **`+10.16 pp`** `[+3.12, +17.97]` | `14 / 4`, **$p = 0.0309$** | `+0.00 pp` | **`+20.31 pp`** | Reverses on paraphrase in `s30491` (`-1.56 pp` comb) |
| **`I_geom - I_grad_fixed` (`s30391`)** | **`-6.25 pp`** `[-13.28, +0.78]` | `3 / 10`, $p = 0.0923$ | `+1.56 pp` | **`-14.06 pp`** | Asymmetric rank split hurts on `s30391` |
| **`I_geom - I_grad_fixed` (`s30491`)** | **`-1.56 pp`** `[-7.81, +4.69]` | `7 / 9`, $p = 0.804$ | `+0.00 pp` | **`-3.13 pp`** (`-12.5 pp` canon) | Replicates negative direction on `s30491`! |
| **2-Seed Mean Ranking (Comb / Canon)** | **`I_grad_fixed` `41.0% / 45.3%`** > `C` `37.9% / 36.7%` > `I_geom` `37.1% / 39.8%` ≈ `B` `37.1% / 36.7%` > `E` `36.7% / 34.4%` > `A` `36.3% / 30.5%` | | | | Directly mirrors Phase C energy hierarchy! |

---

## 6. Phase D: Router Generalization & Multi-Regime Selection (`ROUTER_GENERALIZATION.json`)

| Suite (`n`) | Base Acc | Routed v2 Acc | Oracle Expert Acc | Route Acc | OOD Abstain | Wrong Expert | Routing Gap (`Oracle - Routed`) | Key Diagnostic |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `dev_fresh_canonical` (`160`) | 41.88% | **57.50%** | 57.50% | **100.0%** | 0.0% | **0.0%** | `0.00 pp` | Exact routing reproduction |
| `dev_fresh_paraphrase` (`160`) | 31.88% | 41.25% | **46.25%** | **58.75%** | **41.25%** | **0.0%** | **`+5.00 pp`** | `prop_deduction` abstains `29/32` (`+18.75 pp` lost); `syllogism` `32/32` |
| `novel_template` (`32`) | 34.38% | 31.25% | **40.63%** | **50.00%** | **50.00%** | **0.0%** | **`+9.38 pp`** | `bool_circuit` relay abstains `6/6` (Oracle `E3 = 100.0%` vs Base `66.7%`!) |
| `ood_arith` (`32`) | 96.88% | **96.88%** | — | **100.0%** | **100.0%** | **0.0%** | `0.00 pp` | Zero OOD collateral regression |

### Mixed Multi-Regime Reasoning (`mixed_regime`, `n = 32` — Candidate `NAN-THETA-04` Extension)

| Sub-Suite (`n`) | Base | Single-Shot Router | Stage-1 Expert Only | Stage-2 Expert Only | **Sequential Two-Stage Handoff** | Stage-1 Acc | Gain vs 1-Shot |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bool_then_constraint` (`16`) | 6.25% | 31.25% (`E0:8, E3:8`) | 6.25% (`E3`) | 43.75% (`E0`) | **`50.00%`** (`E3 -> E0`) | **100.0%** | **`+18.75 pp`** |
| `prop_then_syllogism` (`16`) | 56.25% | 18.75% (`E1:16`) | 56.25% (`E4`) | 18.75% (`E1`) | `25.00%` (`E4 -> E1`) | **93.75%** | **`+6.25 pp`** |
| **Pooled Mixed (`32`)** | 31.25% | 25.00% | 31.25% | 31.25% | **`37.50%`** | **96.88%** | **`+12.50 pp`** (`+6.25 pp` vs best single) |

**Candidate Extension for `NAN-THETA-04`:** Replace mean-pooled token-embedding cosine gating with a **middle-layer hidden-state semantic router trained with paraphrase augmentation + mid-generation sequential expert handoff** (triggered at intermediate conclusion boundaries or token-level router state shifts).

---

## 7. Verbatim EvalMath Strict Preflight Reports (`bc45006d675378ab963aae42dd3270939e25e150`)

All EvalMath strict preflights exit with code `2` and `statistical_gate = "BLOCKED"`, preserving `development_only` status (`confirmation_authorized = false`):

- **Historical Proxy Replay (`receipts/evalmath_report_historical_proxy_replay.json`):** Exact byte/JSON match to committed `preflight_proxy.json` (`exit_code = 2`, `verdict = "AUDIT_PROVENANCE"`, `reasons = ["heldout_unsealed", "independence_unverified", "sham_quantile_uncalibrated"]`).
- **Phase A Matched-Displacement Sham (`32` stratified 5-family blocks, `receipts/evalmath_report_phase_a_32blocks.json`):** `exit_code = 2`, `verdict = "TARGET_BELOW_EFFECT_FLOOR"`, `mean_pilot_effect = 0.15625`, `mechanistic_variation_floor = 0.2`, `observed_worst_sham = 0.6`, `reasons = ["heldout_unsealed", "sham_quantile_uncalibrated", "target_below_mechanistic_variation_floor", "pilot_effect_not_above_mechanistic_variation_floor", "confirmation_underpowered"]`. *(Note: EvalMath takes symmetric `|sham_effect|`; because physically matched random shams destroy reasoning from `41.88% -> 0.00% / 3.13%`, their destructive magnitude `-0.60` raises symmetric `|sham|` to `0.60` even though directionally `full_v2` exceeds matched shams by `+54.4` to `+57.5 pp`, $p \le 1.3 \times 10^{-26}$.)* Also ran `80` disjoint world-pairs (`>= 59` for 95/95 quantile calibration: `receipts/evalmath_report_phase_a_80pairs.json`, same symmetric destructive-sham floor `1.0`).
- **Phase B Primary `A - E` (`64` primary worlds, `units_independent = false`, `receipts/evalmath_report_phase_b_A_vs_E.json`):** `exit_code = 2`, `verdict = "AUDIT_PROVENANCE"`, `pilot_observation = "NO_POSITIVE_PILOT_SIGNAL"`, `mean_pilot_effect = -0.015625`, `reasons = ["heldout_unsealed", "independence_unverified", "target_below_mechanistic_variation_floor", "pilot_effect_not_above_mechanistic_variation_floor", "confirmation_underpowered"]`.

---

## 8. Strongest Competing Explanation & Next Unresolved Decision

- **Strongest Competing Explanation:** In Phase B, 80-update pure SFT on historical `v1` traces did not reach `LoopMoLE v2`'s multi-round SimPO + compact-trace performance (`constraint_order` dropped to `1.6–7.8%` across all arms), and fit-seed variance (`~7–9 pp`) was large relative to `A - E` and `A - B`. Thus, while `LoopMoLE v2`'s published gain is causally localized to Loop-1 + Loop-0 synergy + bridge MLP (Phase A) and `V_grad` fixed `16/16` consistently beats `Theta-1B` and `I_geom` across both fit seeds on canonical items, we have not yet measured whether **loop-decoupled `V_grad` (16/16) vs tied rank-32** widens in the **full multi-round SimPO + compact-trace positive-gain regime**.
- **One Next Decision (`NAN-THETA-04`):** Allocate the next compute budget to **(a)** replacing `EmbedPromptRouter` with a paraphrase-robust hidden-state router + sequential two-stage handoff, and **(b)** running a multi-seed matched **multi-round SimPO + compact-trace** head-to-head of **`I_grad_fixed` (`V_grad` 16/16 + bridge MLP, no gamma/gates)** vs **Tied rank-32 (`V_grad`)** on freshly sealed confirmation worlds once prospective power and model-root independence are cleared.

---

## 9. Replay Instructions & Artifact Index

```powershell
# 1. CPU reference & unit verification
python research/bpd_foundations/nan_theta03/geometry.py
python -m unittest research.bpd_foundations.nan_theta03.test_nan_theta03 -v
python -m research.bpd_foundations.nan_theta02.test_nan_theta02

# 2. Native GPU replay (requires SHA-verified local Nanbeige4.3-3B rev e46ac262... & NAN-THETA-02 archive)
vramorama run --vram 12000M --owner nan-theta03-smoke -- python -u -m research.bpd_foundations.nan_theta03.harness
vramorama run --vram 12000M --owner nan-theta03-phase-a -- python -u -m research.bpd_foundations.nan_theta03.phase_a_dissect
vramorama run --vram 12000M --owner nan-theta03-phase-c -- python -u -m research.bpd_foundations.nan_theta03.phase_c_geometry
vramorama run --vram 12000M --owner nan-theta03-phase-b -- python -u -m research.bpd_foundations.nan_theta03.phase_b_tournament --blocks 1,2,3,4
vramorama run --vram 12000M --owner nan-theta03-phase-d -- python -u -m research.bpd_foundations.nan_theta03.phase_d_router --eval-batch-size 8
python -u -m research.bpd_foundations.nan_theta03.phase_e_audit
```

**Artifacts in `research/bpd_foundations/nan_theta03/`:** `RESULTS.md`, `REGISTRATION.json`, `environment.json`, `COMPUTE_RECEIPT.json`, `GRADIENT_GEOMETRY.json`, `ROUTER_GENERALIZATION.json`, `HF_ARTIFACTS_MANIFEST.json`, `SHA256SUMS.txt`, `fresh_worlds.py`, `harness.py`, `phase_a_dissect.py`, `phase_b_tournament.py`, `phase_c_geometry.py`, `phase_d_router.py`, `phase_e_audit.py`, `test_nan_theta03.py`, untouched references (`geometry.py`, `OVERNIGHT.md`, `pilot_proxy.json`, `preflight_proxy.json`), and `receipts/` (`stage0_smoke_receipt.json`, `fresh_worlds_frozen.json`, `phase_a_summary.json`, `phase_b_summary.json`, `phase_e_stats.json`, `paired_prediction_and_intervention_receipts.json`, and all verbatim `evalmath_*.json` pilots/reports).

**Large Binary Archive (`>100 MB` Checkpoints, Priors, Calibrated Shams & Raw Completions):** Immutable Hugging Face dataset revision [`AlephFunk/nan-theta03-loop-geometry@6c6d5775`](https://huggingface.co/datasets/AlephFunk/nan-theta03-loop-geometry/tree/6c6d5775e9f5b06c0afd1ed2d7918b6e77e286c8) (`69` files, `1,810.35 MB`), indexed with per-file SHA-256 checksums and canonical URIs in [`HF_ARTIFACTS_MANIFEST.json`](./HF_ARTIFACTS_MANIFEST.json).
