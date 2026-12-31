# DELI-OVERLAY-01 — Cross-Visit Physical-Block Overlay & Qualification Report

**Experiment ID:** `DELI-OVERLAY-01`  
**Verdict:** **`PHASE0_QUALIFIED_HOLD — TASK_AT_CHANCE_ON_STOCK_08B / Q4_QUANTIZATION_NOT_INVISIBLE / NO_LIVE_LOCALIZATION_ABOVE_SHAM`**  
**Weights Pin (Same Weights for Q0 & Q2):** `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`  
**BF16 Source SHA-256:** `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` (`1,746,942,600` B; zero Gimme-trained checkpoint substitution)  
**Schedules Compared:** Stock **`Q0`** (`P4 A4 B4 M4 C8`, 24 visits) vs nested **`Q2`** (`P4 ((A4)^2 B4 M4)^2 C8`, 44 visits)

---

## 1. Executive Summary

1. **Same-Weights Bit-Exact Custody Verified:** Fresh conversion of exact BF16 `Qwen/Qwen3.5-0.8B@2fc06364` (`04b1c301...`) via pinned `Dexys-NPU-Runners@4b1f81ff` reproduced all 7 binary/config/tokenizer files in the pre-converted Q4 NPU directory bit-for-bit (`weights_q4_1.bin` SHA-256 `0164ba16d7b82792347b52a57ba0d9b845caab9b9c95dd6217c46f369bd5a41c`, `embed_q8_0.bin` `28620d343290629a...`, `scalars.pt` `3a0261894d0d1a1e...`). Read-only `DeliHookBus` instrumentation achieved exact `0.00e+00` `max_abs` logit drift against the unhooked runner on both `Q0` and `Q2`.
2. **Task Accuracy Gate Failed on Unmodified Stock 0.8B (BF16 Exact Reference, 16 roots / 40 plays):**
   - Stock **`Q0` (24v)** operates at chance on **Stagecraft** (`56.25%`, `15/16` predicted `False`, only `1/8` roots flipped prediction under matched constraint flips; root-paired aligned margin shift `+0.141`, 95% CI `[-0.234, +0.547]`, `p = 0.688`), chance on **Sudoku intermediate peer-elimination** (`50.00%`, `14/16` predicted `True`, `0/8` flipped, shift `-0.063`, `p = 0.625`), and **`0.00%`** on **9×9 Sudoku grids** (`6/8` predicted `'4'`, mean gold margin `-1.625`).
   - Running **`Q2` (44v)** on the **exact same unmodified weights** collapses both binary tasks into **100% constant-class output** (`16/16` `False` on Stagecraft, `16/16` `False` on Sudoku step, `0/8` constraint-flip responses on either family; 9×9 Sudoku `0.00%`, margin degrades `-1.625 -> -1.969`).
3. **BF16 vs Q4 Quantization Is NOT Invisible:** On the stratified parity panel, Q4_1 quantization (`mean_rel_l2 = 0.0803`) produced `margin_mae = 0.788` (`Q0`) and `0.402` (`Q2`), flipping **3/4 (`75%`) candidate & top-1 decisions on `Q0`** (`cand_match = 25.0%`, `logit_cos = 0.9472`) and **1/4 (`25%`) on `Q2`** (`cand_match = 75.0%`, `logit_cos = 0.9330`). Because stock 0.8B margins are narrow (`|m| < 1.0`), Q4 quantization noise directly alters behavioral labels.
4. **Identical-Scale Physical-Block Cross-Visit Overlay (BF16 Q0 vs Q2):** Overlaying identical physical blocks on shared per-block RMS scales (`Q0 U Q2`) exposes a sharp structural split inside unmodified Q2:
   - Repeated **GatedDeltaNet linear-attention blocks (`A4` `phys 4..6`)** suffer strong **Cycle-2 residual norm inflation** (`phys 4` scaled residual energy jumps `0.737 [Q0/occ0] -> 1.444 [occ2] -> 1.152 [occ3]`) and directional rotation (`occ0 vs occ2` `cos_mixer_out = 0.192`, `cos_mlp_out = 0.086`).
   - Repeated **full-attention stage exits (`phys 7, 11, 15`)** maintain much stronger cross-occurrence alignment (`phys 15` `M4` exit: `occ0 vs occ1` `cos_mixer_out = 0.789`, `cos_mlp_out = 0.701`, `cos_resid_post = 0.810`), and terminal `C8` (`phys 23`) re-converges toward Q0 (`cos_q0_vs_q2_resid_post = 0.891`).
5. **Anti-Goodhart #481 Plain Component Maps → SAE/BAE Progression:** Under matched active rank (`k = 8`), matched per-visit normalization, zero readout injection into unsupervised codecs, and 4-fold root-grouped CV, **none of `Plain_Component_Map`, `PCA_MatchedRank`, `SAE_Static_Recon`, or `BAE_Transition_Obs` outperforms chance or `CTRL_Shuffled_Visit_BAE`** (`Q0` semantic AUROC `0.402–0.543`; `Q2` `0.512–0.594` vs shuffled `0.578`, with `correct_AUC == semantic_AUC` solely due to Q2's constant-`False` collapse).
6. **Live Causal Ablation + Matched Shams Refute Apparent Localization:** Plain logit-lens flip magnitude selected `phys 15 mixer_out` (`M4` full-attention exit) in both Q0 and Q2. Genuine live in-model BF16 ablation (`sham_identity_zero_dose_max_abs = 0.0`, `max_dose_err <= 2.4e-7`) produced **less** downstream shift than dose-matched shams in Q0 (`live = 0.031` vs `ortho_sham = 0.313` vs `block_sham = 1.719`) and sham-indistinguishable shift in Q2 (`live = 0.125` vs `ortho_sham = 0.094` vs `block_sham = 0.094`, `p = 1.0`).
7. **Host Resource & Spare-NPU Yield Discipline:** External AMD XDNA2 NPU evaluation (`aleph_sft_scale_05`, `practice_dev_14` -> `tb2_harbor_5`) occupied the NPU continuously across the session; **`0` competing NPU dispatches were issued** (`0 MiB` discrete GPU VRAM, `>= 8.2 GB` host RAM free at all times, `sealed_reads = 0`). The complete 64-root cohort bundle (`32` Sudoku + `32` Stagecraft roots, `352` plays, 100% single-token boundary verified) and spare-NPU runner pipeline are banked and ready once a qualified checkpoint and spare NPU window are available.

---

## 2. Pinned Provenance & Weight Custody

| Artifact | Pinned Reference / SHA-256 | Verified |
| :--- | :--- | :---: |
| XDNA2 Runner & `DeliHookBus` | `patrickdugan/Dexys-NPU-Runners@4b1f81ff3fec003a4134c1062f938447d297428b` | PASS |
| VPD Baseline | `MoralityLabAI/VPD@4a09c536e3e05a136f7077f12acd5b5d82dc1c1a` | PASS |
| BPD Starter Kit (`apps/goose-gdk`) | `MoralityLabAI/BPD@3741152a8ac32cebd46d5adb65ea15a1fd00bd13` | PASS |
| BAE-02 & Sudoku Harness | `MoralityLabAI/BPD@13e2df2dcf7b33b08c1814d07de5fa915332f71e` | PASS |
| Stagecraft Provider & NPU Dispatcher | `MoralityLabAI/BPD@07045c59cc514fcc6b5d2885b5f13c685bbefb11` | PASS |
| Anti-Goodhart Audit #481 | `MoralityLabAI/BPD@3f5fc8121777d226f3256b74a35e6be97bbcc1c4` | PASS |
| EvalMath Preflight (`bc45006d...`) | Git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150` | PASS |
| BF16 `Qwen/Qwen3.5-0.8B@2fc06364` | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` | PASS |
| Derived `weights_q4_1.bin` (`469,565,440` B) | `0164ba16d7b82792347b52a57ba0d9b845caab9b9c95dd6217c46f369bd5a41c` | BIT-EXACT |
| Derived `embed_q8_0.bin` (`254,279,680` B) | `28620d343290629a872b2d70d85a049dfe454d8d6c971440cab8eb761323de6b` | BIT-EXACT |
| Derived `embed_q8_0_scales.bin` (`15,892,480` B) | `dd451c509afc62a4fff7ac528ad355605c27aced60410eac90ccdf3a95cfd272` | BIT-EXACT |
| Derived `scalars.pt` (`4,406,317` B) | `3a0261894d0d1a1ee89d377af941cdb7eb7ad1550cd9ef5d5985ac5a3ef269ff` | BIT-EXACT |

Full manifest: `receipts/q4_provenance_manifest.json`.

---

## 3. Phase 0 Qualification — Task Accuracy & BF16/Q4 Parity

### 3.1 Exact BF16 Task Accuracy & Constraint-Flip Sensitivity (16 Stratified Roots / 40 Plays)

| Arm | Task Family | Plays (Roots) | Accuracy | Mean Gold Margin | Pred Distribution | Both Polarities Correct | Flipped Pred on Constraint Flip | Root-Paired Aligned Flip Shift (95% CI, Sign `p`) |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| **Q0 (24v)** | Stagecraft (BLC-21) | 16 (8) | `56.25%` | `+0.0703` | `15 False / 1 True` | `1 / 8` | `1 / 8` | `+0.141` (`[-0.234, +0.547]`, `p=0.688`) |
| **Q0 (24v)** | Sudoku Step (`G_prop`) | 16 (8) | `50.00%` | `-0.0313` | `2 False / 14 True` | `0 / 8` | `0 / 8` | `-0.063` (`[-0.156, +0.016]`, `p=0.625`) |
| **Q0 (24v)** | Sudoku 9×9 Grid | 8 (8) | `0.00%` | `-1.6250` | `6×'4', 1×'2', 1×'3'` | — | — | — |
| **Q2 (44v)** | Stagecraft (BLC-21) | 16 (8) | `50.00%` | `+0.0234` | **`16 False / 0 True`** | `0 / 8` | `0 / 8` | `+0.047` (`[+0.016, +0.094]`, `p=0.250`) |
| **Q2 (44v)** | Sudoku Step (`G_prop`) | 16 (8) | `50.00%` | `0.0000` | **`16 False / 0 True`** | `0 / 8` | `0 / 8` | `0.000` (`[-0.063, +0.063]`, `p=1.000`) |
| **Q2 (44v)** | Sudoku 9×9 Grid | 8 (8) | `0.00%` | `-1.9688` | `7×'4', 1×'6'` | — | — | — |

### 3.2 BF16 CPU vs Q4 CPU Parity (`Q0` & `Q2`, Stratified Multi-Domain Panel)

| Arm | Hook Zero-Drift (`max_abs`) | Full-Vocab Logit Cos (Min) | Final Visit Resid Cos | Signed Margin MAE | Top-1 Vocab Match | Candidate Decision Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q0 (24v)** | `0.00e+00` | `0.9472` (`0.9186`) | `0.9589` | `0.7884` | **`25.0%` (`1/4`)** | **`25.0%` (`1/4`)** |
| **Q2 (44v)** | `0.00e+00` | `0.9330` (`0.9189`) | `0.9588` | `0.4017` | **`75.0%` (`3/4`)** | **`75.0%` (`3/4`)** |

**Per-play Q4 decision flips (confirming quantization is NOT invisible):**
- `Q0` `STAGECRAFT_N1_00__orig_unsat`: BF16 predicted `True` (`+0.500`), Q4 flipped to `False` (`-0.833`, error `1.333`).
- `Q0` `SUDOKU_S3_00__step_orig_sat`: BF16 predicted `True` (`+0.375`), Q4 flipped to `False` (`-0.429`, error `0.804`).
- `Q0` `SUDOKU_S3_00__grid_clean`: BF16 predicted `'4'`, Q4 flipped to `'6'`.
- `Q2` `SUDOKU_S3_00__step_orig_sat`: BF16 predicted `False` (`-0.250`), Q4 flipped to `True` (`+0.715`, error `0.965`).

Full per-visit cosine curves (`resid_post`, `mixer_out`, `mlp_out`): `receipts/phase0_bf16_q4_parity_and_accuracy.json`.

---

## 4. Phase 2 — Identical-Scale Physical-Block Overlay & Anti-Goodhart #481 Codecs

### 4.1 Same Physical Blocks Overlaid Across Q0 & Q2 Visits (Shared Per-Block RMS Scale)

| Phys Block | Stage & Type | Q0 Visit | Q2 Occ (`Visit`) | `cos(Q0, Q2)` `resid_post` | `cos(Q0, Q2)` `mixer_out` | `cos(Q0, Q2)` `mlp_out` | Scaled `resid` Energy (`Q0 -> Q2`) | Q2 Reuse (`occ0 vs occ_k` `mlp_out` cos) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3` | `P4` full | `v3` | `occ0 (v3)` | `1.0000` | `1.0000` | `1.0000` | `0.9996 -> 0.9996` | — |
| `4` | `A4` linear | `v4` | `occ0 (v4)` / `occ1 (v8)` / `occ2 (v20)` / `occ3 (v24)` | `1.000` / `0.618` / `0.421` / `0.511` | `1.000` / `0.194` / `0.192` / `0.146` | `1.000` / `0.206` / `0.086` / `0.147` | `0.737 -> 0.737 / 0.686 / 1.444 / 1.152` | `0.206 / 0.086 / 0.147` |
| `7` | `A4` full | `v7` | `occ0 (v7)` / `occ1 (v11)` / `occ2 (v23)` / `occ3 (v27)` | `1.000` / `0.719` / `0.584` / `0.606` | `1.000` / `0.610` / `0.524` / `0.594` | `1.000` / `0.394` / `0.254` / `0.354` | `0.771 -> 0.771 / 0.760 / 1.237 / 1.279` | `0.394 / 0.254 / 0.354` |
| `8` | `B4` linear | `v8` | `occ0 (v12)` / `occ1 (v28)` | `0.725` / `0.593` | `0.610` / `0.488` | `0.503` / `0.302` | `0.832 -> 0.789 / 1.280` | `0.374` |
| `11` | `B4` full | `v11` | `occ0 (v15)` / `occ1 (v31)` | `0.695` / `0.581` | `0.642` / `0.530` | `0.543` / `0.393` | `0.837 -> 0.835 / 1.254` | `0.492` |
| `15` | `M4` full | `v15` | `occ0 (v19)` / `occ1 (v35)` | `0.822` / `0.788` | `0.818` / `0.812` | `0.736` / `0.712` | `0.918 -> 0.863 / 1.186` | `0.701` |
| `23` | `C8` full | `v23` | `occ0 (v43)` | `0.8910` | `0.8716` | `0.9056` | `0.9225 -> 1.0681` | — |

### 4.2 Anti-Goodhart #481 Plain Component Map → SAE / BAE Progression (4-Fold Root-Grouped CV, `k = 8`)

| Method | Info Tag | Q0 Recon `R²` | Q0 Corr AUC | Q0 Sem AUC | Q2 Recon `R²` | Q2 Corr AUC | Q2 Sem AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Plain_Component_Map` | `EQUAL_INFO_READOUT_BLIND` | `0.9502` | `0.5608` | `0.4023` | `0.9480` | `0.5898` | `0.5898` |
| `PCA_MatchedRank` | `EQUAL_INFO_READOUT_BLIND` | `0.9497` | `0.4824` | `0.5234` | `0.9499` | `0.5742` | `0.5742` |
| `SAE_Static_Recon` | `EQUAL_INFO_READOUT_BLIND` | `0.8932` | `0.4628` | `0.5313` | `0.8892` | `0.5117` | `0.5117` |
| `BAE_Transition_Obs` | `EQUAL_INFO_READOUT_BLIND` | `0.9586` | `0.4745` | `0.5234` | `0.9453` | `0.5938` | `0.5938` |
| `CTRL_Shuffled_Visit_BAE` | `EQUAL_INFO_READOUT_BLIND` | `0.9423` | `0.4706` | `0.5430` | `0.9474` | `0.5781` | `0.5781` |
| `Ridge_Supervised_Ceiling` | `SUPERVISED_CEILING_NOT_READOUT_BLIND` | `1.0000` | `0.5059` | `0.5586` | `1.0000` | `0.6172` | `0.6172` |

*(Note: Under Q2, `Corr AUC == Sem AUC` identically across every arm because Q2 predicted `False` on 32/32 binary plays.)*

---

## 5. Phase 3 — Genuine Live In-Model BF16 Ablation + Matched Sham Controls

Top core candidate selected by plain logit-lens flip magnitude in both arms: **`phys 15` (`M4` full-attention exit) `mixer_out`** (`Q0 v15`, `Q2 v19`). Verified via genuine live in-model zero-ablation on held-out roots (`cv_fold == 3`) against exact dose-matched orthogonal sham and exact dose-matched non-localized full-attention block sham (`phys 3 v3` in Q0; `phys 7 occ 3 v27` in Q2):

| Arm | Target Site | Sham Block Site | Identity Zero-Dose Drift | Max Dose Err (L2) | Mean Dose L2 | Live Abs Margin Shift | Ortho Sham Shift | Block Sham Shift | Live − Ortho (95% CI) | Live − Block (95% CI) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q0** | `phys 15 occ 0 mixer_out` (`v15`) | `phys 3 occ 0 mixer_out` (`v3`) | `0.00e+00` | `2.38e-07` | `1.8605` | **`0.0313`** | `0.3125` | `1.7188` | `-0.2813` (`[-0.313, -0.250]`) | `-1.6875` (`[-2.313, -1.063]`) |
| **Q2** | `phys 15 occ 0 mixer_out` (`v19`) | `phys 7 occ 3 mixer_out` (`v27`) | `0.00e+00` | `2.38e-07` | `1.4791` | **`0.1250`** | `0.0938` | `0.0938` | `+0.0313` (`[0.000, +0.063]`, `p=1.0`) | `+0.0313` (`[-0.125, +0.188]`, `p=1.0`) |

**Takeaway:** Apparent logit-lens localization failed live causal validation against matched shams in both Q0 and Q2.

---

## 6. Reproducible Artifacts & Next Scaling Gate

- **Committed Code & Receipts (`<= 100 MB` in repo):**
  - `PREREGISTRATION.json`
  - `deli_overlay/{resources.py, cohorts.py, instrumented_runner.py, overlay_analysis.py, evalmath_preflight.py}`
  - `run_phase0_qualification.py`, `run_phase1_capture_64roots.py`, `run_phase2_overlay_and_codecs.py`, `run_phase3_live_ablation.py`, `run_npu_stages_when_spare.py`, `run_phase0_wrapup_analysis.py`
  - `receipts/{q4_provenance_manifest.json, pilot64_root_manifest.json, phase0_bf16_q4_parity_and_accuracy.json, phase2_plain_component_overlay.json, phase2_codec_progression_anti_goodhart.json, phase3_live_ablation_and_shams.json, reproducible_receipt.json}`
  - `tests/test_deli_overlay_01.py`
- **Condition to Lift `HOLD` Before Scaling Full 64-Root NPU Bank:**
  1. Either qualify a task-competent prompt/model pair (e.g., few-shot/chain-of-thought or matched post-trained Q0/Q2 checkpoints clearly separated from the unmodified-weight arm) achieving `>= 75%` verified root-flip accuracy in BF16, AND
  2. Run the banked spare-NPU 64-root orchestrator (`run_npu_stages_when_spare.py`) once the external XDNA2 NPU workload completes, keeping BF16 parity verification alongside every Q4 NPU claim.
