# BAE-05-NANBEIGE — WP1 Preparation Lock & Cross-Architecture Calibration Report

- **Branch:** `research/bae05-nanbeige`
- **Status:** **`WP1_HARNESS_LOCKED_AWAITING_ASTRA_CONFORMAL_PREDICTION_FREEZE`**
- **Prospective Nanbeige Opened:** `false` (`confirmation_cohort_opened = false`, `base_weight_updates = 0`, `gpu_vram_used_by_bae05_mib = 0`, `torch_cuda_initialized = false`)
- **Locked Preregistration SHA-256:** `72fd31f315de2360294106ff86ffca147fce24da77a205a3dcc5d097c03e064e`
- **Target Checkpoint (Canonical HF Lock):** `Nanbeige/Nanbeige4.3-3B @ 1839e48bbb22c1991b1b7ff53122a26d981fc82d` (`8,339,601,408 B` = `7.7669 GiB` BF16)

> **Hard WP1 Gate Honored:** Exhaustive search across local workspaces, `MoralityLabAI/*` & user GitHub repos/PRs/branches/issues/gists, and Google Drive confirmed that **Astra's conformal-distortion prediction and C-BAE derivation are not yet frozen/published**. Per protocol (*"Integrate Astra's conformal-distortion prediction before opening the prospective Nanbeige test. Until it is frozen, prepare the harness only"*), prospective Nanbeige GPU execution remains strictly fail-closed (`exit 2`) behind [`receipts/ASTRA_CONFORMAL_PREDICTION_SLOT.json`](receipts/ASTRA_CONFORMAL_PREDICTION_SLOT.json).

---

## 1. WP1 Locked Artifacts & Engineering Preflight Findings

### 1.1 Canonical Checkpoint SHA Lock & Critical Local Audit Finding

Pinned to HF `Nanbeige/Nanbeige4.3-3B @ 1839e48bbb22c1991b1b7ff53122a26d981fc82d` ([`receipts/wp1_checkpoint_lsa_lock.json`](receipts/wp1_checkpoint_lsa_lock.json), `lock_sha256 = 2cc90b0f...` locked in `PREREGISTRATION.json`):

| File | Exact Bytes | Canonical HF `1839e48bbb22` SHA-256 |
| --- | ---: | --- |
| `model-00001-of-00002.safetensors` | `4,998,795,368` | `77c7bb12fccd97c6a8df862029a2433519b4d183222450f8f0627dcd7420fe5f` |
| `model-00002-of-00002.safetensors` | `3,340,829,360` | `eb7d0fdba95d4491c6da9473099b5143964d398a0c68510def3ac0c3027b2405` |
| `modeling_nanbeige.py` | `90,129` | `81fb8a49e9ba1f3d4f667b064338b819c20dba62cde80852be892ee938d455bd` |
| `config.json` | `1,063` | `350d5eb349adc6b8c55d9cea729680357742bca0f272436e69d13fa6d7c5393d` |
| `tokenizer.json` | `18,450,979` | `1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f` |
| `tokenizer.model` | `2,782,298` | `fb41d04798b714520a9b075727b226538b7330254299062742c50ec8374bc36` |

- **Critical Preflight Audit Findings (Caught on CPU before any GPU lease):**
  1. **Shard-1 Integrity Mismatch on Pre-Existing Local Copy:** The pre-existing local download (`e46ac262...`) had `model-00001-of-00002.safetensors` hashing to `5c24741533b6...` instead of its own HF metadata LFS SHA `77c7bb12fccd...` (while shard-2 and `tokenizer.json` matched exactly). `verify_checkpoint_directory()` enforces fail-closed SHA-256 verification and refuses unverified/corrupted shards.
  2. **`5.50 GiB` BF16 VRAM Savings (`modeling_nanbeige.py`):** Pre-#7 `modeling_nanbeige.py` (`b680e549...`) still registered unused `_cos_cached`/`_sin_cached` buffers (`524288 x 128 x 2 x 22` layers ≈ `5.50 GiB` wasted VRAM). Canonical HF `1839e48bbb22` (`81fb8a49...`) incorporates HF #7 (removing those buffers) and HF #11 (`transformers 5.x` RoPE meta-init & multi-loop cache fixes), directly protecting 16 GiB RTX 5080 BF16 backward headroom.
  3. **Exact Single-Token Answer Verification:** On Nanbeige4.3's tokenizer, `"ACTIVE"`/`"VOID"` split into 2 tokens (`['▁ACT','IVE']`, `['▁VO','ID']`), whereas `"Answer:\n"` followed by `"True"` / `"False"` maps to exact single-token IDs **`5702` (`True`)** and **`8457` (`False`)** (matching `GAUGE-05` / `POSITRON-02`).

### 1.2 Exact LSA Schedule, True Visit Mapping & Intervention Sites

| Architecture | LSA Schedule | Physical → Executed | Loop Passes | `D` | Cross-Pass Residual Geometry |
| --- | --- | :---: | :---: | ---: | --- |
| **Basil-1B** (`BAE-01`) | $P_2 R_5^4 C_7$ | `14 → 29` | `4` | `2048` | Prelude-anchored `DiagonalWrite` + noise init (`L_F < 1`); diffusion + visit clocks |
| **Qwen3.5-0.8B** (`BAE-03`) | `stock P24` / looped `Q1`,`Q2` | `24 → 44` | `4` | `1024` | Standard residual carry across nested/ordinal visits; no diffusion clock |
| **Inkling-2-Mini** (`BAE-04-INKY`) | $P_6 R_{12}^3 C_6 + \text{AttnRes}_6$ | `24 → 48` | `3` | `2304` | 6-layer Attention-Residual cross-pass block routing (`[B1, B2]` history) |
| **Nanbeige4.3-3B** (`BAE-05`) | **$P_0 R_{22}^2 C_0 + \text{InterLoopRMSNorm}$** | `22 → 44` | `2` | `3072` | **Markovian full-stack loop with mandatory `self.norm` reset (`skip_loop_final_norm=False`)** |

- **Locked Primary 2-Pass Aligned Trajectory (`[N, P=2, 2*D=6144]` / `[N, 4, D=3072]`):**
  - Pass 0 (`loop 0`): `p0_H1_L10` (`v=10`, `model.layers[10]` call 0), `p0_H2_L21_norm` (`v=21`, `model.norm` call 0 — exact Markovian boundary entering Pass 1).
  - Pass 1 (`loop 1`): `p1_H1_L10` (`v=32`, `model.layers[10]` call 1), `p1_H2_L21_norm` (`v=43`, `model.norm` call 1 — exact `lm_head` input).
- **Inter-Loop RMSNorm Dissection Site:** `(model.layers[21] call 0 -> model.norm call 0)` separates `RMSNorm` rank-1 radial projection + weight anisotropy from the 22-layer block Jacobian.

### 1.3 Fresh 4-Way Stagecraft Cohort (`[990001..990160]`, Zero Reserve Overlap)

Receipt: [`receipts/splits/stagecraft_4way_manifest.json`](receipts/splits/stagecraft_4way_manifest.json). Every root contains a verified 4-play counterfactual + meaning-preserving rewrite quad (`orig_true`, `orig_false`, `rew_true`, `rew_false`) plus an independent invariant off-target `decoy_probe` for WP4 specificity scoring:

| Split | Roots | Seed Range | Quad Plays | Specificity Probes | Custody Status |
| --- | ---: | :---: | ---: | ---: | --- |
| `calibration` | `36` | `990001..990036` | `144` | `36` | Readout-blind (`gold_labels_stripped = true`) |
| `train` | `60` | `990037..990096` | `240` | `60` | Unopened on Nanbeige |
| `dev` | `32` | `990097..990128` | `128` | `32` | Unopened on Nanbeige |
| `confirmation` | `32` | `990129..990160` | `128` | `32` | **SEALED (`evaluated = false`)** |

All 13 prior sealed reserves (`Basil BAE-01`, `BAE-02 [910001..930064]`, `POSITRON-02/03/04`, `BAE-03 [960001..970060]`, `BAE-04-INKY [980001..980102]`, `BLC-17..24`, `GAUGE-05`, `NK-01/03`, `Gimme`) remain strictly untouched.

### 1.4 Exact Matched `256/512 B` Codecs & Separate Iso-Param / Iso-FLOP Cost Frontier

Receipt: [`receipts/wp1_codecs_and_flops.json`](receipts/wp1_codecs_and_flops.json) (`d_unit=3072`, `n_passes=2`, `4` macro-visits):

| Observer Arm | `256 B` Wire | `256 B` Params | `256 B` Total MFLOP | `512 B` Wire | `512 B` Params | `512 B` Total MFLOP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sae_per_visit` (`M=8192`) | `256 B` | `201,371,648` | `201.720` | `512 B` | `201,371,648` | `202.113` |
| `sae_shared_visit` (`M=8192`) | `256 B` | `50,342,912` | `201.720` | `512 B` | `50,342,912` | `202.113` |
| `sae_topk_vjp_head` (`M=8192, r=32`) | `256 B` | `50,703,360` | `202.510` | `512 B` | `50,703,360` | `202.908` |
| `positron_flat_lin` | `256 B` | `4,731,008` | `9.437` | `512 B` | `9,449,728` | `18.874` |
| `bae_dense` / `nogramian` / `shuf` | `256 B` | `3,158,144` | `6.292` | `512 B` | `6,304,000` | `12.583` |
| `pca_traj` / `ctrl_random_haar` | `256 B` | `1,585,152` | `6.292` | `512 B` | `3,158,016` | `12.583` |
| **`looped_bibae`** (weight-tied 2-pass) | `256 B` | **`1,218,880`** | **`4.784`** | `512 B` | **`2,497,152`** | **`9.699`** |
| `c_bae_experimental` *(gated on Astra)* | `256 B` | `1,218,880` | `4.784` | `512 B` | `2,497,152` | `9.699` |
| `bae_looped_fwd_only` | `256 B` | `809,152` | `3.179` | `512 B` | `1,644,928` | `6.423` |
| `pca_per_visit` | `256 B` | `405,504` | `1.573` | `512 B` | `798,720` | `3.146` |

- **Separate Tier-B Iso-Parameter / Iso-FLOP Cohort (`~1.22M` params matched to `LoopedBiBAE @ 256 B`):**
  `looped_bibae_256B` (`1.219M` params, `4.784 MFLOP`), `bae_looped_fwd_iso` (`1.223M`, `4.792 MFLOP`), `positron_flat_iso_param` (`1.229M`, `2.433 MFLOP`), `bae_dense_iso_param` (`1.241M`, `2.458 MFLOP`), `sae_shared_iso_param` (`1.220M`, `5.259 MFLOP`), `sae_vjp_iso_param` (`1.226M`, `5.657 MFLOP`).

---

## 2. WP2 Pre-Prospective Cross-Architecture Calibration (Basil, Qwen, Inky)

Receipt: [`receipts/wp2_cross_arch_calibration_baseline.json`](receipts/wp2_cross_arch_calibration_baseline.json) (`receipt_sha256 = d00bc23b...`).

| Architecture | RMS Range | `kurt_rawD` | `kurt_ctrD` (post-`μ`) | Single-Visit `eRank` | Trajectory Redundancy | Selector Back-Test |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Basil-1B** (`BAE-01` Core) | `1.09–1.29` | `740.9–782.1` | *(heavy-tailed)* | `31.0–32.9` | `3.56×` (4v) | **PASS** (`SPARSE_PER_VISIT_SAE`) |
| **Qwen3.5-0.8B** (`BAE-03` `Q1`/`Q2`) | `0.053–0.194` | `8.8–140.1` | `0.27–2.36` | `8.7–17.1` | `3.94–4.85×` (4v) | **PASS** (`DENSE_COUPLED` + `BiBAE/Positron`) |
| **Inkling-2-Mini** (`BAE-04` `[B1,B2]`) | `4.17–4.69` | `26.4–589.6` | `1.08–22.64` (med `2.80`) | `13.1–17.6` | `2.46×` (3p) | **PASS** (`DENSE_COUPLED` + `WEIGHT_TIED_LOOPED_BIBAE`) |
| **Nanbeige4.3-3B** (`BAE-05`) | *LOCKED* | *LOCKED* | *LOCKED* | *LOCKED* | *LOCKED* | *Awaiting Astra freeze* |

### Empirical Separation of Rotation vs. Anisotropy on 26B Inkling-2-Mini (`r=16` Shared Tangent Basis)

Computed directly from Inkling's saved 3-pass `[B1, B2]` states (`n=144` train plays) via polar decomposition $J = Q S$:

| Inkling Transition | Subspace `R²` | Raw `cos` | Pure Rotation `Q` (`deg` / Procrustes) | Isotropic Scale `s_iso` | Conformal `D_conf = std(log σ)` | `K_{90/10}` | `C_AG` | `eRank(J)/r` |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `B1` Pass 0 → 1 | `0.925` | `0.882` | `77.22°` / `1.284` | `0.568` | `1.338` | `34.57` | `7.06` | `0.351` |
| `B1` Pass 1 → 2 | `0.660` | `0.864` | `74.04°` / `1.267` | `1.096` | `1.584` | `61.44` | `13.84` | `0.258` |
| `B2` Pass 0 → 1 | `0.738` | `0.934` | `74.98°` / `1.256` | `1.048` | `1.460` | `46.20` | `8.12` | `0.368` |
| **`B2` Pass 1 → 2** | `0.847` | `0.111` | `60.72°` / `1.133` | `1.265` | `1.474` | `40.65` | **`33.20`** | **`0.112`** |
| `Full [B1,B2]` Pass 0 → 1 | `0.885` | `0.906` | `71.16°` / `1.219` | `0.522` | `2.330` | `82.34` | `14.99` | `0.358` |
| **`Full [B1,B2]` Pass 1 → 2** | `0.851` | `0.489` | `66.86°` / `1.182` | `1.096` | `1.808` | `63.75` | **`44.30`** | **`0.114`** |

**Mechanistic Insight:** Separating orthogonal rotation `Q` from singular-value conformal distortion `S` reveals that Inkling's Pass-2 `B2` jump (`raw cos = 0.111`) is **not** a pure orthogonal rotation — its centered rotation angle (`60.7°`) is smaller than Pass 0→1 (`75.0°`), while its **anisotropic conformal distortion `C_AG` surges `4.1×` (`8.12 → 33.20`, `eRank(J)/r` collapses `0.368 → 0.112`, `σ_max = 27.37`)**, compressing trajectories onto a low-rank readout cone.

---

## 3. CPU Dry-Run Qualification & Live Resource / Gate Telemetry

- **CPU Dry-Run Qualification (`receipts/wp1_cpu_dry_run_qualification.json`, `0 MiB` GPU, `torch.cuda.is_initialized() == False`):**
  - Identity splice max logit diff: **`0.0`**
  - Exact analytic vs. centered FD VJP max error: **`2.32e-09`** (`< 1e-6`: `PASS`)
  - Frozen base-weight updates: **`0`** (`weights_bit_identical = true`)
  - WP4 test-time backward used: **`false`**
  - Synthetic 2-pass `P_0 R_22^2 C_0 + InterLoopRMSNorm` verification: `LoopedBiBAE` `k=4` margin recovery `0.6847` (`79.2%` semantic flip) vs. `ctrl_shuffled_pass` `-0.3686` (`Holm p = 0.00041`), with separate GAUGE-05 output-confidence controls (`conf_margin_top12`, `conf_p_top1`, `conf_neg_entropy`) and explicit non-extrapolation attestation.
- **Live Host & VRAMorama Telemetry (`receipts/wp1_resource_and_gate_status.json`):**
  - Gate decision: **`BLOCKED_AWAITING_ASTRA_CONFORMAL_PREDICTION_FREEZE`** (fail-closed `exit 2` verified).
  - RTX 5080 Laptop GPU (`16,003 MiB`): `7,376 MiB` in use, `0 MiB` spilled, `0 MiB` available (`1` active admitted lease + `6` waiting leases); host commit `86.37% < 92%`.
- **Offline Integrity & Unit Tests:**
  - `python mechinterp/bpd/experiments/bae05_nanbeige/verify_wp1_lock.py` → `9/9` receipts SHA-verified, `prospective_opened=False`, `ZERO_LEAKS_FOUND`.
  - `python -m pytest mechinterp/bpd/experiments/bae05_nanbeige/test_bae05_nanbeige.py -v` → **`7/7 PASSED`**.

---

## 4. Exact Unblock Steps for Prospective Nanbeige Execution (WP2–WP4)

1. Freeze Astra's conformal-distortion prediction and (if qualifying) C-BAE derivation into [`receipts/ASTRA_CONFORMAL_PREDICTION_SLOT.json`](receipts/ASTRA_CONFORMAL_PREDICTION_SLOT.json) following [`ASTRA_INTEGRATION_SPEC.md`](ASTRA_INTEGRATION_SPEC.md), then re-run `build_preregistration.py` to lock the integrated SHA-256.
2. Stage a SHA-verified clean snapshot of `Nanbeige/Nanbeige4.3-3B @ 1839e48bbb22c1991b1b7ff53122a26d981fc82d` (`shard1 = 77c7bb12...`, `modeling_nanbeige.py = 81fb8a49...`).
3. Queue one exclusive measured VRAMorama lease after GPU queue drains and commit/spill gates clear:
   ```powershell
   vramorama.exe run --vram 14000M --owner bae05-nanbeige-exclusive --max-commit 92 --after-quiet 15 --guard-power 60 --restart 3 -- python mechinterp/bpd/experiments/bae05_nanbeige/nanbeige_bf16_harness.py --live-prospective --model-dir <VERIFIED_1839E48_DIR> --lease-id <ACTIVE_LEASE_ID>
   ```
   If BF16 backward exceeds 16 GiB headroom, the harness halts cleanly and writes `receipts/bf16_feasibility_blocker.json` rather than silently switching to quantized gradients.
