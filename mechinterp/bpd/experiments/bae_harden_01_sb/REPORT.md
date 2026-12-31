# BAE-HARDEN-01: Paired Semantic-Binding Tournament (`stock Qwen / Q1 / Q2`)

**Branch:** `research/bae-harden-01-semantic-binding`  
**Overall Verdict:** **`FAIL_TO_PROMOTE_BAE_OVER_MATCHED_LINEAR_PCA` (`0 / 16` cells promoted at `+8 pp` MDE; NO nested-loop-only BAE win) / `QUALIFIED_DENSE_OVER_SPARSE_AND_LOOPED_BACKBONE_BINDING`**

> **Executive Summary:** Under strictly matched supervision, identical per-visit standardization, bit-exact wire packing (`256 B` and `512 B` verified `pack -> bytes -> unpack`), zero privileged evaluation readouts (`lm_head` / VJP), zero base-weight updates, and zero historic sealed-reserve reads, **looped recurrent BAE fails to clear the preregistered `+8 pp` MDE promotion gate against the strongest information-matched baseline on `0 / 16` `(tier, arm_slice, budget)` confirmation cells** (`N_confirm = 96` fresh independent roots / `576` paired transitions, `99.48%` analytical power at `+8 pp` MDE, `PREREGISTRATION.json` locked pre-confirm at `sha256 = 3c36f18d5d48803b...`).
> - **Tier A (Unsupervised Manifold Transfer from `BAE-CORPUS-01 train` + `sb_train`):** Exact coupled trajectory PCA (`pca_traj` / `margin_plus_pca`) beats looped `BAE` on **`8 / 8` cells** (`−1.04 pp` to `−13.02 pp`; `7 / 8` CIs strictly negative for `BAE`, `p_perm = 0.0001` on all looped slices) and matches the `8,192 B` uncompressed linear reference (`92.0%–95.1%` on looped `Q1`/`Q2`) at `32×` compression (`256 B`).
> - **Tier B (Identical Train-Split Semantic-Binding Supervision):** `BAE` fails to achieve `+8 pp` on any slice (`0 / 8` promoted; `7 / 8` cells have `CI95_lo <= 0` against the `cal`-selected strongest baseline). The lone positive cell (`stock_qwen08b @ 256 B`: `bae_bidir_sup = 0.9010` vs `cal`-selected `mlp_flat_sup = 0.8646`, `+3.65 pp [+0.87, +6.60 pp]`) is below MDE, loses statistical significance against `margin_plus_linear_sup` (`0.8750`, `+2.60 pp [−0.35, +5.56 pp]`), and is **beaten by its own visit-shuffled sham `ctrl_shuffled_visit_sup` (`0.9288`, `−2.78 pp [−5.21, −0.52 pp]`)**.
> - **Nested-Loop Check (`stock` vs `Q1` flat vs `Q2` nested — role-matched AND equal-horizon `eq24`):** **No nested-loop-only BAE win exists.** On `30m_q2_ord_role` and `30m_q2_ord_eq24`, `BAE` ties `linear_proj_sup` / `margin_plus_linear_sup` (`−0.52 pp` to `+0.17 pp`, all CIs spanning `0`) and ties `ctrl_shuffled_visit_sup` (`−0.17 pp` to `+0.87 pp`).
> - **Qualified Sub-Findings (Cleanly Separated):**
>   1. **Dense coupled codes outperform sparse `4 B/entry` Top-K SAEs under matched supervision (`Tier B`):** `BAE` beats `cal`-selected `SAE` on **`8 / 8` cells**, with strictly positive 95% CIs on `4 / 8` (`stock 256B: +8.51 pp [+5.38, +11.63]`, `stock 512B: +3.65 pp [+0.52, +6.77]`, `Q2_eq24 256B: +3.47 pp [+1.56, +5.56]`, `Q2_eq24 512B: +2.60 pp [+1.04, +4.34]`) — but `linear_proj_sup` / `margin_plus_linear_sup` achieve equal or higher gains over `SAE` without recurrent gating, confirming the gain is **dense coupled-trajectory wire efficiency (`2 B/dim` vs `4 B/entry`)**, not looped BAE recurrence.
>   2. **Latent-vs-Output Binding Dissociation & Looped Backbone Separability (`Q1`/`Q2` >> `Stock`):** Frozen `0.8B` models sit at exact `50.0%` binary logit accuracy (`direct_margin_2B = 49.65%–51.91%`, `true_flip = 0.0%–10.1%`, surface `TF-IDF diff = 50.00%`), yet their 4-visit hidden states cleanly solve 4-class paired semantic binding (including rejecting syntactically identical decoys and full paraphrases) at `90.8%–95.1%` unsupervised (`pca_traj`) and `97.6%–98.1%` supervised on looped `Q1`/`Q2` — `+19 to +25 pp` higher unsupervised separability than non-looped `stock_qwen08b` (`72.1%–73.1%`), with unconfounded `Q1` vs `Q2` closely matched (`94.4%–95.1%` vs `90.8%–93.1%` unsupervised; `97.6%–98.1%` supervised).

---

## 1. Pinned Provenance, Checkpoints & Custody Verification

### 1.1 Pinned Prior Evidence (`MoralityLabAI/BPD`)
- `#449` (`a43a67314de04ad2c67d409cde6724f998d4907e`): BAE-03 stock/Q1/Q2 checkpoint pins, visit contracts, and sparse coupled-trajectory wire codecs.
- `#453` (`2fec7ecc9a2131854a8409062e15a5d9c45b1536`): BAE-CORPUS-01 3050 data farm & shard manifest (`train.jsonl` `sha256 = 3ae61b2e8489646ad55b5cb30da7ca253d3ee2e0ffd33ca2f799791f73c09bad`).
- `#472` (`50687f5bcc6ebf047483e0343cc58d5b0e9d1291`): Polarity-swap & `mod 4 / mod 2` aliasing audit (eliminated via orthogonal 48-root period design).
- `#481` (`3f5fc8121777d226f3256b74a35e6be97bbcc1c4`): Independent confound audit (readout asymmetry, 2-byte scalar oracle, per-visit normalization parity, equal wire budget).

### 1.2 Exact Bit-Verified Frozen Checkpoints (`base_weight_updates = 0`)

| Arm Key | Model Revision | LSA Schedule Word | Exact Safetensors Bytes | Pre == Post SHA-256 | Probe Visits (Role / Eq24) | Confound Tag |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| `stock_qwen08b` | `Qwen/Qwen3.5-0.8B@2fc06364...` | `P4 A4 B4 M4 C8` (`24v`) | `1,746,942,600` | `04b1c301...1fe4696` (`True`) | `[12, 13, 14, 15]` (adj) | `CONFOUNDED_STOCK_NON_LOOPED` |
| `30m_q1_ord` | `gimme:QWEN-GIMME-02/30M/Q1_ord_step610` | `P4 A4^4 B4^2 M4^2 C8` (`44v`) | `1,504,827,520` | `00f03ac8...1fbd7f3d` (`True`) | `[19, 27, 31, 35]` (`rem 24..8`) | `UNCONFOUNDED_30M_FLAT_LOOP_Q1` |
| `30m_q2_ord` | `gimme:QWEN-GIMME-02/30M/Q2_ord_step610` | `P4 ((A4)^2 B4 M4)^2 C8` (`44v`) | `1,504,827,520` | `947c2e5b...773c3180` (`True`) | Role `[11, 15, 19, 35]` / Eq24 `[19, 27, 31, 35]` | `UNCONFOUNDED_30M_NESTED_LOOP_Q2` |

### 1.3 Training Bank Availability & Strict Custody Seal
- **3050 bank check:** The RTX 3050 staging directory (`bae_corpus_01_staging`) from `#453` is not present on this RTX 5080 host nor mirrored in user/org Hugging Face datasets (`local_3050_staging_present = false`). Therefore, we deterministically regenerated **strictly the non-sealed `BAE-CORPUS-01` `train` split (`256` roots / `1,024` plays)** via [bc01_train_farm.py](bc01_train_farm.py), verified its exact JSONL SHA-256 (`3ae61b2e8489646ad55b5cb30da7ca253d3ee2e0ffd33ca2f799791f73c09bad`, exact match to `#453`'s `shard_manifest.json`), and re-extracted its frozen activations strictly for unsupervised manifold training (`Tier A`).
- **Custody seal:** `0 / 13` protected sealed reserves opened (`sealed_reserves_opened = false`; the 256 historic sealed roots were never generated, read, or touched, enforced by `guard_no_sealed_path`).
- **Fresh root-disjoint Semantic-Binding splits** (`[2,100,001 .. 2,130,096]`, `416` unique roots / `2,912` unique prompts, zero overlap with all prior seed bands `<= 1,190,064`):
  - `sb_train`: `192` roots (`1,344` plays / `1,152` paired transitions)
  - `sb_cal`: `64` roots (`448` plays / `384` transitions) — hyperparameter/seed/baseline selection ONLY
  - `sb_pilot`: `64` roots (`448` plays / `384` transitions) — discordance measurement & power analysis ONLY
  - `sb_confirm`: `96` roots (`672` plays / `576` transitions, `cohort_sha256 = 341c1af001a22d5d...`) — generated and extracted **strictly AFTER locking [PREREGISTRATION.json](PREREGISTRATION.json)** (`sha256 = 3c36f18d5d48803bb9f89e79fe9210746f36d1781898e2ac3d4d324a5311c9f3`).

---

## 2. Task Design, Anti-Shortcut Controls & Pilot Powering

Each independent root defines a two-channel operational charter (two named lanes, each with two numeric gauges, an alias pointer, and a balanced normal/inverted threshold rule) plus a query targeting one lane. From `base`, each root generates **6 orthogonally balanced paired transitions** (`50%` true constraint flips, `50%` `NO_OP`):
- `OP_VALUE_FLIP` (`1/6`): reflects the bound gauge reading across threshold on the **target** lane (flips verdict).
- `OP_ALIAS_REBIND` (`1/6`): rebinds the alias pointer on the **target** lane to its opposite-state gauge (flips verdict).
- `OP_POLARITY_INVERT` (`1/6`): swaps `ACTIVE iff >= T` <-> `VOID iff >= T` on the **target** lane (flips verdict).
- `NO_OP` matched decoys (`2/6`, balanced across `decoy_value`, `decoy_alias`, `decoy_polarity`): applies the **exact same syntactic edit** to the **unqueried decoy lane** (preserves target verdict).
- `NO_OP` meaning-preserving rewrite (`1/6`): reorders both lanes and internal clauses, paraphrases phrasing, and adds a neutral dispatch note (preserves all bindings and target verdict).

**Anti-shortcut & scalar-cheat verification on `sb_confirm` (`96` roots / `576` transitions):**
- `text_bow_tfidf_diff`: `0.5000` overall (`true_flip = 0.0000`, `decoy_rej = 1.0000`, `rw_rej = 1.0000`) — exact majority-class blind!
- `text_bow_tfidf_absdiff`: `0.5747` overall (`true_flip = 0.4444`, `decoy_rej = 0.5573`, `rw_rej = 1.0000`) — fails target-vs-decoy binding!
- `direct_margin_2B` (`2 B` fp16 model `ACTIVE - VOID` logit): `0.4965–0.5191` (`true_flip = 0.0000–0.1007`, `macro_F1 = 0.167–0.267`) — completely neutralizes `#481`'s 2-byte scalar shortcut!
- `ctrl_permuted_label`: `0.4670–0.4983` (Tier A), `0.3090–0.4149` (Tier B) — exact null floor!

**Preregistered power analysis from disjoint pilot (`sb_pilot`, `64` roots):**
- Registered MDE: **`+8 pp` (`0.08`)** on per-root `op_attr_acc`, requiring `CI95_lo > 0` and `delta >= +0.08` vs `cal`-selected strongest information-matched baseline `b*`, plus anti-collapse guards (`decoy_rej >= 0.50`, `rw_rej >= 0.50`, `true_flip > 0.333`).
- Worst-case pilot paired root SD across all `16` cells: `sd_diff = 0.17329` (`stock_qwen08b`, Tier A `512 B`).
- Required roots for `90%` analytical power at `alpha = 0.05` two-sided (`+15%` safety buffer, rounded to orthogonal multiple of `48`): **`N_confirm = 96` independent roots** (achieving **`99.48%`** analytical power at `+8 pp` MDE even under worst-case pilot discordance).

---

## 3. Locked Confirmation Results (`N_confirm = 96` Independent Roots / `576` Transitions)

### 3.1 Primary Head-to-Head Summary: `BAE` vs Strongest Information-Matched Baseline (`b*`), Best `SAE`, & `ctrl_shuffled_visit`

| Tier | Arm Slice | Budget | `cal`-BAE (`acc`) | `cal`-Best Baseline `b*` (`acc`) | `BAE − b*` (`95% Root CI`) | `W/T/L` | `p_perm` | `BAE − Best SAE` (`95% CI`) | `BAE − ShufVisit` (`95% CI`) | Gate |
| :--- | :--- | :--- | ---: | :--- | ---: | :---: | ---: | ---: | ---: | :--- |
| **Tier A** | `stock_qwen08b` | `256 B` | `bae_bidir` (`0.6528`) | `pca_traj` (`0.7205`) | **`−0.0677`** `[−0.1042, −0.0295]` | `18/32/46` | `0.0011` | `+0.0260` `[−0.0156, +0.0694]` | `+0.0052` `[−0.0295, +0.0382]` | `FAIL` |
| **Tier A** | `stock_qwen08b` | `512 B` | `bae_forward` (`0.6771`) | `pca_traj` (`0.6875`) | **`−0.0104`** `[−0.0590, +0.0347]` | `33/32/31` | `0.7141` | **`+0.0434`** `[+0.0052, +0.0833]` | `+0.0382` `[−0.0017, +0.0799]` | `FAIL` |
| **Tier A** | `30m_q1_ord` | `256 B` | `bae_bidir` (`0.8281`) | `margin_plus_pca` (`0.9167`) | **`−0.0885`** `[−0.1146, −0.0625]` | `8/37/51` | `0.0001` | `+0.0174` `[−0.0156, +0.0503]` | `+0.0000` `[−0.0330, +0.0312]` | `FAIL` |
| **Tier A** | `30m_q1_ord` | `512 B` | `bae_bidir` (`0.8264`) | `pca_traj` (`0.9444`) | **`−0.1181`** `[−0.1458, −0.0903]` | `4/37/55` | `0.0001` | `−0.0503` `[−0.0833, −0.0191]` | `−0.0573` `[−0.0816, −0.0312]` | `FAIL` |
| **Tier A** | `30m_q2_ord_role` | `256 B` | `bae_bidir` (`0.7830`) | `pca_traj` (`0.9080`) | **`−0.1250`** `[−0.1580, −0.0955]` | `6/36/54` | `0.0001` | `−0.0503` `[−0.0885, −0.0121]` | `+0.0243` `[−0.0139, +0.0608]` | `FAIL` |
| **Tier A** | `30m_q2_ord_role` | `512 B` | `bae_bidir` (`0.8351`) | `margin_plus_pca` (`0.9219`) | **`−0.0868`** `[−0.1146, −0.0590]` | `7/43/46` | `0.0001` | `−0.0069` `[−0.0382, +0.0243]` | `+0.0243` `[−0.0069, +0.0556]` | `FAIL` |
| **Tier A** | `30m_q2_ord_eq24` | `256 B` | `bae_bidir` (`0.7865`) | `pca_traj` (`0.9167`) | **`−0.1302`** `[−0.1580, −0.1024]` | `3/37/56` | `0.0001` | `−0.0556` `[−0.0885, −0.0226]` | `+0.0104` `[−0.0174, +0.0382]` | `FAIL` |
| **Tier A** | `30m_q2_ord_eq24` | `512 B` | `bae_bidir` (`0.8715`) | `pca_traj` (`0.9306`) | **`−0.0590`** `[−0.0833, −0.0347]` | `6/55/35` | `0.0001` | `+0.0087` `[−0.0191, +0.0365]` | **`+0.0503`** `[+0.0260, +0.0746]` | `FAIL` |
| **Tier B** | `stock_qwen08b` | `256 B` | `bae_bidir_sup` (`0.9010`) | `mlp_flat_sup` (`0.8646`) | **`+0.0365`** `[+0.0087, +0.0660]` | `33/44/19` | `0.0183` | **`+0.0851`** `[+0.0538, +0.1163]` | **`−0.0278`** `[−0.0521, −0.0052]` | `BELOW_MDE` |
| **Tier B** | `stock_qwen08b` | `512 B` | `bae_forward_sup` (`0.9115`) | `linear_proj_sup` (`0.9149`) | **`−0.0035`** `[−0.0278, +0.0208]` | `20/56/20` | `0.8884` | **`+0.0365`** `[+0.0052, +0.0677]` | `−0.0191` `[−0.0451, +0.0069]` | `FAIL` |
| **Tier B** | `30m_q1_ord` | `256 B` | `bae_bidir_sup` (`0.9531`) | `linear_proj_sup` (`0.9757`) | **`−0.0226`** `[−0.0382, −0.0087]` | `3/78/15` | `0.0059` | `+0.0017` `[−0.0191, +0.0226]` | **`−0.0226`** `[−0.0399, −0.0069]` | `FAIL` |
| **Tier B** | `30m_q1_ord` | `512 B` | `bae_bidir_sup` (`0.9705`) | `linear_proj_sup` (`0.9670`) | **`+0.0035`** `[−0.0121, +0.0191]` | `11/76/9` | `0.8251` | `+0.0191` `[+0.0000, +0.0382]` | `−0.0087` `[−0.0243, +0.0052]` | `FAIL` |
| **Tier B** | `30m_q2_ord_role` | `256 B` | `bae_bidir_sup` (`0.9740`) | `linear_proj_sup` (`0.9774`) | **`−0.0035`** `[−0.0174, +0.0104]` | `6/81/9` | `0.8178` | `+0.0087` `[−0.0035, +0.0208]` | `−0.0017` `[−0.0139, +0.0121]` | `FAIL` |
| **Tier B** | `30m_q2_ord_role` | `512 B` | `bae_bidir_sup` (`0.9774`) | `margin_plus_linear_sup` (`0.9757`) | **`+0.0017`** `[−0.0104, +0.0139]` | `8/81/7` | `1.0000` | `+0.0087` `[−0.0104, +0.0278]` | `+0.0035` `[−0.0104, +0.0174]` | `FAIL` |
| **Tier B** | `30m_q2_ord_eq24` | `256 B` | `bae_forward_sup` (`0.9722`) | `linear_proj_sup` (`0.9774`) | **`−0.0052`** `[−0.0157, +0.0052]` | `4/85/7` | `0.5514` | **`+0.0347`** `[+0.0156, +0.0556]` | `−0.0017` `[−0.0174, +0.0139]` | `FAIL` |
| **Tier B** | `30m_q2_ord_eq24` | `512 B` | `bae_bidir_sup` (`0.9792`) | `linear_proj_sup` (`0.9809`) | **`−0.0017`** `[−0.0139, +0.0104]` | `6/83/7` | `1.0000` | **`+0.0260`** `[+0.0104, +0.0434]` | `+0.0087` `[−0.0052, +0.0226]` | `FAIL` |

*(Note: On `stock_qwen08b @ 256 B` Tier B, `margin_plus_linear_sup` reached `0.8750`, yielding a conservative eval-best baseline contrast of `+0.0260 [−0.0035, +0.0556]`.)*

### 3.2 Separation of True Constraint-Flip Attribution vs Decoy & Rewrite Rejection (`Tier B, 256 B`)

| Arm Slice | Codec (`Wire B`) | Overall `acc` | True Flips (`val / alias / pol`) | Matched Decoy Reject (`val / alias / pol`) | Rewrite Reject | Macro F1 | `SBI` | Recon `R²` |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `stock_qwen08b` | `bae_bidir_sup` (`256 B`) | `0.9010` | `0.9340` (`0.865 / 0.948 / 0.990`) | `0.8021` (`0.750 / 0.672 / 0.984`) | `1.0000` | `0.9014` | `0.8681` | `0.635` |
| `stock_qwen08b` | `margin_plus_linear_sup` (`256 B`) | `0.8750` | `0.8715` (`0.854 / 0.760 / 1.000`) | `0.8177` (`0.844 / 0.609 / 1.000`) | `1.0000` | `0.8706` | `0.8446` | `0.818` |
| `stock_qwen08b` | `sae_per_visit_sup` (`256 B`) | `0.8160` | `0.7743` (`0.771 / 0.562 / 0.990`) | `0.7865` (`0.734 / 0.625 / 1.000`) | `1.0000` | `0.7933` | `0.7804` | `0.841` |
| `stock_qwen08b` | `ctrl_shuffled_visit_sup` (`256 B`) | **`0.9288`** | `0.9271` (`0.865 / 0.917 / 1.000`) | **`0.8958`** (`0.859 / 0.828 / 1.000`) | `1.0000` | `0.9254` | `0.9115` | `0.524` |
| `30m_q1_ord` | `bae_bidir_sup` (`256 B`) | `0.9531` | `0.9618` (`0.938 / 0.948 / 1.000`) | `0.9167` (`0.828 / 0.938 / 0.984`) | `1.0000` | `0.9467` | `0.9392` | `0.586` |
| `30m_q1_ord` | `margin_plus_linear_sup` (`256 B`) | **`0.9792`** | `0.9826` (`0.948 / 1.000 / 1.000`) | `0.9635` (`0.938 / 0.953 / 1.000`) | `1.0000` | `0.9783` | `0.9731` | `0.824` |
| `30m_q1_ord` | `sae_per_visit_sup` (`256 B`) | `0.9514` | `0.9271` (`0.865 / 0.917 / 1.000`) | `0.9635` (`0.953 / 0.938 / 1.000`) | `1.0000` | `0.9446` | `0.9453` | `0.843` |
| `30m_q2_ord_role` | `bae_bidir_sup` (`256 B`) | `0.9740` | `0.9757` (`0.948 / 0.979 / 1.000`) | `0.9583` (`0.922 / 0.953 / 1.000`) | `1.0000` | `0.9725` | `0.9670` | `0.526` |
| `30m_q2_ord_role` | `linear_proj_sup` (`256 B`) | **`0.9774`** | `0.9688` (`0.938 / 0.969 / 1.000`) | **`0.9792`** (`0.984 / 0.953 / 1.000`) | `1.0000` | `0.9764` | `0.9740` | `0.814` |
| `30m_q2_ord_role` | `sae_per_visit_sup` (`256 B`) | `0.9653` | `0.9479` (`0.896 / 0.948 / 1.000`) | `0.9740` (`0.969 / 0.953 / 1.000`) | `1.0000` | `0.9621` | `0.9609` | `0.857` |
| `30m_q2_ord_eq24` | `bae_bidir_sup` (`256 B`) | `0.9757` | `0.9757` (`0.927 / 1.000 / 1.000`) | `0.9635` (`0.906 / 0.984 / 1.000`) | `1.0000` | `0.9739` | `0.9696` | `0.470` |
| `30m_q2_ord_eq24` | `linear_proj_sup` (`256 B`) | **`0.9774`** | `0.9826` (`0.958 / 0.990 / 1.000`) | `0.9583` (`0.953 / 0.922 / 1.000`) | `1.0000` | `0.9750` | `0.9705` | `0.816` |
| `30m_q2_ord_eq24` | `sae_shared_sup` (`256 B`) | `0.9375` | `0.9028` (`0.833 / 0.979 / 1.000`) | `0.9583` (`0.969 / 0.953 / 0.984`) | `1.0000` | `0.9296` | `0.9306` | `0.825` |
| *All 4 slices* | `direct_margin_2B` (`2 B`) | `0.5000` | `0.0000` (`0.000 / 0.000 / 0.000`) | `1.0000` (`1.000 / 1.000 / 1.000`) | `1.0000` | `0.1667` | `0.5000` | `0.000` |

### 3.3 Nested-Loop Interaction Contrasts (`(BAE − b*)_Q2 − (BAE − b*)_Q1` on Identical Confirm Roots)

| Tier | Budget | `Q2_role − Q1` (`95% CI`) | `Q2_eq24 − Q1` (`95% CI`) | `Q2_role − Stock` (`95% CI`) | Interpretation |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Tier A** | `256 B` | `−0.0365` `[−0.0746, +0.0000]` | `−0.0417` `[−0.0781, −0.0052]` | `−0.0573` `[−0.1042, −0.0104]` | `BAE` trails `PCA` even more on `Q2` |
| **Tier A** | `512 B` | `+0.0312` `[−0.0052, +0.0677]` | `+0.0590` `[+0.0243, +0.0920]` | `−0.0764` `[−0.1302, −0.0208]` | Less-negative `BAE` deficit (`−5.9%` vs `−11.8%`) |
| **Tier B** | `256 B` | `+0.0191` `[−0.0017, +0.0417]` | `+0.0174` `[+0.0000, +0.0365]` | `−0.0399` `[−0.0729, −0.0086]` | No significant nested-loop BAE advantage |
| **Tier B** | `512 B` | `−0.0017` `[−0.0226, +0.0191]` | `−0.0052` `[−0.0260, +0.0156]` | `+0.0052` `[−0.0243, +0.0347]` | Null interaction (all near ceiling `97–98%`) |

---

## 4. Mechanistic Conclusions & Methodological Lessons

1. **Why BAE loses unsupervised (Tier A) and ties coupled linear projections supervised (Tier B):**
   - On Qwen3.5-0.8B (`stock`, `Q1`, and `Q2`), centered across-visit residuals are nearly Gaussian (`#449`: post-`μ_r` kurtosis `0.27–3.25`) with high 4-visit coupling (`3.86–4.85×`). Global coupled trajectory `PCA` (`Tier A`) and flat coupled `linear_proj_sup` (`Tier B`) directly preserve the highest-variance and highest-signal multi-visit subspaces at `2 B/dim` (`Recon R² = 0.952–0.984` in Tier A, `0.810–0.887` in Tier B), whereas weight-tied recurrent `BAE` cells sacrifice both reconstruction fidelity (`R² = 0.470–0.784`) and unsupervised transfer without unlocking any order-dependent binding advantage (`ctrl_shuffled_visit_sup` ties or beats `bae_bidir_sup` on `6 / 8` Tier B cells).
2. **Why `SAE` trails dense coupled codecs (`linear_proj_sup`, `margin_plus_linear_sup`, `BAE`) at `256/512 B`:**
   - Top-K SAEs pay `4 B/entry` (`uint16` index + `fp16` value) instead of `2 B/dim` (`fp16`), halving active wire rank (`64` vs `128` at `256 B`), and split capacity per-visit (`sae_per_visit`) without cross-visit coupling. This directly degrades hard indirection binding (`target_alias` / `decoy_alias` on `stock_qwen08b`, and `target_value` on `Q2_eq24`).
3. **Why checking against the strongest information-matched baseline (not just SAE) is mandatory:**
   - Comparing `BAE` only against `SAE` would have flagged `+8.51 pp` on `stock 256B` and `+2.6–3.5 pp` on `Q2_eq24`. Including `pca_traj`, `linear_proj_sup`, `margin_plus_linear_sup`, and `ctrl_shuffled_visit_sup` proves the true causal factor is **coupled dense trajectory compression**, not looped BAE recurrence.
4. **Independent verification:** `python verify_audit.py` independently recomputes all `16` pilot cells (`168` codecs) and `16` confirm cells (`168` codecs) directly from committed raw per-root receipts with **`max_abs_diff = 0.0`**, verifying `PREREGISTRATION.json` SHA-256 (`3c36f18d...`), exact wire byte bounds, `base_weight_updates = 0`, and `sealed_reserves_opened = false`. `test_bae_harden_01_sb.py` passes `6 / 6` tests (`0.43 s`, CPU-only, `OMP_NUM_THREADS=1`).
