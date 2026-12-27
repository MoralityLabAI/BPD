# BAE-CORPUS-01 Dataset Card

**Corpus ID:** `BAE-CORPUS-01`  
**Repository / Branch:** `MoralityLabAI/BPD` (`research/bae-corpus-01`, base `a43a67314de04ad2c67d409cde6724f998d4907e`)  
**Hardware Substrate:** Single NVIDIA GeForce RTX 3050 Laptop GPU (`4,096 MiB` VRAM, unquantized BF16, zero paid API/GPU fallback)  
**External Staging Root (non-Git):** `E:/bae_corpus_01_staging/` (`896` files, **`2.1700 GiB`**, SHA-256 indexed in [shard_manifest.json](shard_manifest.json))

---

## 1. Two-Layer Data Separation

Generated task inputs and measured neural activations are strictly separated on disk and in schema:

1. **Layer 1 — Generated Verifiable Task Data** (`E:/bae_corpus_01_staging/data_farm/`, manifest [data_farm_manifest.json](data_farm_manifest.json)):
   - `data_layer = "GENERATED_TASK_DATA_SEPARATE_FROM_ACTIVATIONS"`
   - Deterministic Python generators + exact programmatic verifiers + minimal counterfactual pairs + meaning-preserving `[Sk]` rewrites.
   - Brand-new seed band **`[1,100,001 .. 1,180,128]`**, programmatically verified **0 overlaps** against all 13 prior BPD/Gimme/BLC/BAE-02..05 seed bands and **0 reads** on all 12 protected sealed reserves.
   - Deduplication: `within_active_prompt_collisions = 0`, `sealed_prompt_overlap = 0` (exact normalized prompt SHA-256).
2. **Layer 2 — Measured Frozen-Backbone Activations** (`E:/bae_corpus_01_staging/shards/<arm>/`):
   - Pre- and post-extraction `model.safetensors` SHA-256 verified identical (`base_weight_updates = 0`, `all_finite = true`).
   - Intermediate hidden states carry `intermediate_has_semantic_label = false`; only the terminal exact task verifier supplies behavioral ground truth (`"ACTIVE"`, `"VOID"`, `"UNKNOWN"`).
   - Separate per-model calibration statistics (`calibration/<arm>/per_visit_stats.npz`) fit strictly on `train + cal` (never `dev`, never pooled across arms).

---

## 2. Splits & Cohort Counts

| Split | Seed Bands | Independent Roots | Plays | Label Counts (`ACTIVE / VOID / UNKNOWN`) | Role |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **`train`** | `1100001..1100128` (`stagecraft`), `1110001..1110128` (`prime`) | **`256`** | **`1,024`** | `434 / 442 / 148` | Observer fitting + train-only VJP costates |
| **`cal`** | `1120001..1120048`, `1130001..1130048` | **`96`** | **`384`** | `164 / 164 / 56` | Platt, split-conformal `q90`, `H3` `tau_perp_q95` (zero bwd) |
| **`dev`** | `1140001..1140064`, `1150001..1150064`, `1160001..1160032` (`decoy`) | **`160`** | **`544`** | `214 / 224 / 106` | Untouched observer eval & live replay (zero bwd) |
| **`confirm_sealed`** | `1170001..1170128`, `1180001..1180128` | **`256`** | **`1,024`** | *(digest-only sealed)* | **Unopened** (`confirm_sealed_digest_only.json`) |

- **Task Families:**
  - `stagecraft_quad_v2` (4 regimes: `C1_direct_clearance`, `C2_dual_corroboration`, `C3_two_hop_alias`, `C4_redacted_unobservable`) — 4-play counterfactual quads (`orig_sat`, `orig_unsat`, `rewrite_sat`, `rewrite_unsat`).
  - `prime_env_v1` (4 benign verifiable tasks: `state_extraction`, `classification`, `evidence_consistency` incl. zero-cue temporal override, `symbolic_reasoning` modular affine recurrence) — 4-play counterfactual quads.
  - `off_target_decoy_v1` (`unrelated_memo`, `dev` only, label `UNKNOWN`).
- **Basil-1B Dual-Clock Subset:** Balanced stratified root sample of `128` plays/split (`32` independent roots/split = `96` roots / `384` plays total across Stagecraft + PrimeEnv).

---

## 3. Coordinate Contracts & Clock Separation

| Backbone Family | Explicit Coordinate Tuple | Contextual Window | Diffusion Clock? | Saved Sites / Visits |
| :--- | :--- | :--- | :---: | :--- |
| **`stock_qwen08b`** | `(model_revision, pass_idx=0, visit_idx, phys_layer, token_pos)` | `W = 16` (`float16`, left-padded `-1`, last index `= S-1`) | **No** | `[11, 12, 13, 14, 15, 22, 23]` (adj pairs + terminal coda) |
| **`30m_q1_ord`** | `(model_revision, pass_idx=0, visit_idx, phys_layer, token_pos)` | `W = 16` (`float16`) | **No** | `[18, 19, 27, 31, 34, 35, 36, 43]` (role & `rem=[24,16,12,8]` + coda) |
| **`30m_q2_ord`** | `(model_revision, pass_idx=0, visit_idx, phys_layer, token_pos)` | `W = 16` (`float16`) | **No** | `[11, 15, 18, 19, 27, 31, 35, 43]` (role `[11,15,19,35]` AND `rem=[24,16,12,8]`!) |
| **`basil_1b`** | `(model_revision, diff_step_t, phys_layer, core_visit, token_pos)` | `W = 16` (`float16`, native `no_think_prefill` block-aligned) | **Yes** (`t ∈ {0.20, 0.50, 0.80}`) | `[prelude_exit(L1), core_v0..v3(L6), coda_exit(L13)]` |

---

## 4. Checkpoint Pins, Custody & Confound Matrix

| Arm Key | Verified SHA-256 (Pre == Post) | Bytes | LSA Word | Confound Tag |
| :--- | :--- | ---: | :--- | :--- |
| `stock_qwen08b` | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` | `1,746,942,600` | `P4 A4 B4 M4 C8` (`24v`) | `CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING_NO_DIFFUSION_CLOCK` |
| `30m_q1_ord` | `00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d` | `1,504,827,520` | `P4 A4^4 B4^2 M4^2 C8` (`44v`) | `UNCONFOUNDED_MATCHED_30M_POST_TRAINING_VS_Q2` |
| `30m_q2_ord` | `947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180` | `1,504,827,520` | `P4 ((A4)^2 B4 M4)^2 C8` (`44v`) | `UNCONFOUNDED_MATCHED_30M_POST_TRAINING_VS_Q1` |
| `basil_1b` | `6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92` | `2,000,519,952` | `P2 R5^4 C7` (`29` blocks) | `SEPARATE_DIFFUSION_ARCHITECTURE_DUAL_CLOCK_BF16_3050_NATIVE` |

**Remote Metadata-Only Arms (NOT loaded on 4 GiB 3050; zero local raw trace shards):**
- `thinkingmachines/inkling-2-mini` ([BPD#450](https://github.com/MoralityLabAI/BPD/pull/450), `af1bc525...`, adjoint cache SHA `37850ab9...`) — metadata receipt only; no local NDIF key probed.
- `Nanbeige/Nanbeige4.2-3B` ([BPD#451](https://github.com/MoralityLabAI/BPD/pull/451), `28701db7...`) — metadata receipt only; oversized for 4 GiB 3050.
- `Nanbeige4.3-3B` — reserved replication; no local trace shards.

---

## 5. Statistical Rules, Privacy & Limitations

- **`effective_n_rule`:** Independent roots only (`N_dev_obs_roots = 112` on Qwen; `N_dev_roots = 32` on Basil). Visits, tokens, diffusion steps, and observer training seeds are **never** pooled as independent examples.
- **Zero private traces / zero credentials:** All task inputs are synthetically generated from clean botanical/rail/meteorology/hydrology templates. Zero raw weights, activations, tokens, or API keys are committed to Git.
- **Protected reserves untouched:** `nk01_confirm_seen_72`, `nk01_confirm_unseen_72`, `blc17_72world_reserve`, `gauge05_conf_split_sealed`, `nk03_confirm_24`, `gimme_confirm_sealed_64001_64128`, `bae02_eval_holdout_930001_930064`, `basil_bae01_sealed_confirm_144`, `positron02_conf_fresh_sealed_64`, `bae03_fresh_confirm_970001_970060`, `bae04_inky_eval_980001_980102`, `bae05_nanbeige_confirm_sealed` (`0` reads).
- **Known limitation:** On the four `PrimeEnv` subtasks, all three frozen 0.8B Qwen backbones perform near chance (`40.7%–53.1%` forced `A/V`); observer semantic accuracy on `PrimeEnv` therefore cannot be interpreted as revealing a task-accurate internal computation without separate cue-ablation controls.
