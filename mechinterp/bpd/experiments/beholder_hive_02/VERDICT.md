# BEHOLDER-HIVE-02 Verdict: Real Native-Model Activation Export, Causal Codec Audit & Small-Observer Head-to-Head

**Verdict:** **`REAL_CODEC_AND_CROSS_ARCH_TRANSFER_CONFIRMED / SINGLE_ARCH_ANTI_THETA_HOLD`** (`confirmation_authorized = false`, `gpu_vram_mib = 0`, `paid_compute_usd = 0.0`, `h100_hours_spent = 0.0`, `protected_sealed_reserves_reads = 0`)

**Pinned Integrity Anchors:**
- Base blueprint: `BEHOLDER-01 @ 4da8067dc8d968f9e0e4c0557ce6dbc5981d282c` (`PR #456`)
- Real activation sources: `CENTIPEDE-BLC-BAE-01` (`MoralityLabAI/BPD @ 222f55b7`, HF `AlephFunk/centipede-blc-bae-01-nanbeige43-inky` — `10/10` `.npz` & readout weight files SHA-256 verified) + `BAE-CORPUS-01` (`MoralityLabAI/BPD @ 2fec7ecc`, `shard_manifest.json` `896` files / `2.17 GiB`, `bae_corpus_01_e_drive_mounted = false` on this host transparently disclosed)
- Unmodified `evalmath_preflight.py`: exact git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150` (`27/27` exact CLI subprocess v2 JSON parity)
- All `13` protected sealed reserves strictly untouched (`0` reads, `0` seed-band collisions); `CENTIPEDE` `confirm` splits explicitly disclosed as **`EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT`** (`confirmation_authorized = false`)

---

## 1. Executive Native-Model Evidence Summary (Upgrading the Milestone-1 Grant Brief at `$0` H100 Spend)

`BEHOLDER-HIVE-02` replaces toy-scale synthetic assumptions with **real frozen native-model activations** from **`Nanbeige/Nanbeige4.3-3B`** (`800` roots / `3,200` plays × `6` visits × `3072d` + exact frozen `lm_head_tf` & `norm_weight`) and **`thinkingmachines/Inkling-2-Mini`** (NDIF `144` roots / `576` plays × `6` visits × `2304d`), yielding four decisive findings:

1. **Real Measured Patch Yield (`4,019,584` `256`-BF16 Observer Patches = `4.02%` of Milestone-1 `100M`):** Live-exported **`22,656` verified `BEHOLDER-HIVE-01` records (`261,504` live patches)** across `Nanbeige4.3-3B` (`96.0×` `64 B` wire compression) and `Inkling-2-Mini` (`72.0×`) with `100%` `unpack_and_verify_shard` pass (`5,486.9 patches/s` end-to-end incl. BLAKE3/SHA-256/Merkle packing, `6.72 MB` saved by header interning), paired with `3,758,080` manifest-verified `BAE-CORPUS-01` patches and a round-trip-verified plug-in `BAE-CORPUS-01` Qwen + dual-clock Basil exporter.
2. **Real-Activation Dark-Fiber Codec Dissociation Confirmed on Native Weights:** Frozen `Nanbeige4.3-3B` `v5` exhibits a **`1,229.41:1` dark-to-readout variance ratio** (`13.84×` rewrite-vs-truth-flip L2 energy ratio), and `Inkling-2-Mini` exhibits `115.87:1` (`13.08×`). At **`64 B/visit`** on real `Nanbeige4.3-3B` (`800` plays / `400` counterfactual pairs, exact frozen `lm_head` verified to `mae = 0.000156`, `sign_agree = 1.0000`), **`BiBAE_Positron`** achieves **`R^2_std = 0.9724`**, **`all6 F_causal = 0.999993`**, **`v5 TV = 0.000029` (`1,029.9×` lower than `SAE_topk`!)**, and **`0/800` (`0.00%`) verdict flips** at `844.2k patches/s` (`4.2×` faster than `SAE_topk`), whereas `SAE_topk` drops to `all6 F_causal = 0.6996` (`+0.2654` gap), `v5 TV = 0.02987`, and `1.88%` flips (`PCA`: `0.4141`, `2.62%` flips). On `Inkling-2-Mini`, a strict **non-circular disjoint-half cross-fit** against live NDIF margins confirms **`BiBAE_Positron = 0.7820` vs `BAE_fwd = 0.6184` (`+0.1636`)**.
3. **Real Activations Reverse the Toy Spectral Illusion — AND Reveal Cross-Architecture Transfer:**
   - **Vs. Hidden-Only Spectral Baseline (`CTRL_cheap_spectral_hidden`, exact apples-to-apples input):** On **`4/4` real splits**, small `348K` `Beholder_P2R6x2C2_looped` **decisively crushes** `CTRL_cheap_spectral_hidden` (`Nanbeige4.3-3B` `holdout` `Acc 0.7500 vs 0.5925`, `IntFid 0.8806 vs 0.6709`, `dmR2 0.9134 vs 0.4122`, `M_SNR +0.6925 vs +0.0834`; `Inkling` `holdout` `Acc 0.7569 vs 0.4896`, `IntFid 0.7585 vs 0.5290`; all Holm `p <= 4e-6`). The toy `BEHOLDER-01` spectral win was a toy-data artifact!
   - **Cross-Architecture Transfer (`Nanbeige4.3-3B` `3072d` 2-pass -> `Inkling-2-Mini` `2304d` 3-pass):** Zero-shot fails honestly (`holdout Acc 0.4010`), **yet freezing `98.12%` of the `Nanbeige4.3-3B` `P2(R6)^2 C2` core and adapting ONLY `PassClockCalibrator` (`1.88%` params) on `52` `Inkling` train roots reaches `holdout Acc = 0.7882`, `ok_AUC = 0.9158`, `RvW = 0.9671`, `IntFid = 0.8032`, `M_SNR = +0.5804` — significantly beating from-scratch native `Inkling` `Beholder` (`d_int = +0.0447, pH = 0.0042`; `d_mSNR = +0.2461, pH < 1e-6`)!**
4. **Honest Banked Negative (`FAIL_ANTI_THETA_GATE` Still Fires Against Linear Single-Model `PCA+Ridge` & Full-Margin Baselines):** Even after passing all 5 numerical floors (`NUMERICAL_FLOORS_PASS_FAIL_ANTI_THETA`), single-architecture `348K` `Beholder_P2R6x2C2_looped` is still matched or beaten on single-model real cohorts by **`CTRL_cheap_pca_ridge`** (`0.11 ms/root`, `234×` faster, `nb43_ho IntFid 0.9225 vs 0.8806`, `dmR2 0.9679 vs 0.9134` — because the `64 B` pass-specific SVD already linearizes single-model margins!) and **`CTRL_cheap_spectral_with_margins`** (which observes all 6 native logit margins directly: `nb43_ho Acc 0.7887`, `inky_ho Acc 0.8542`), while `CTRL_non_looped_param_matched` stays at parity on small single-model splits and `27/27` unmodified `evalmath_preflight.py` (`bc45006d...`) contrasts on `nb43_dev` (`N=100`) remain **`BLOCKED`**.

---

## 2. Measured Patch Yield & `BEHOLDER-HIVE-01` Export (`receipts/real_patch_yield_and_export.json`)

| Source / Backbone | Status on Host | Independent Roots | Plays | Verified Records / Vectors | `256`-BF16 Observer Patches | Raw Activation Bytes | `64 B` Wire Bytes (`×` Compression) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`CENTIPEDE` `Nanbeige4.3-3B`** (`P0 R22^2 C0`, 6 coda) | **Live Exported (`100%` Verified)** | `800` (`500/100/200`) | `3,200` | `19,200` records | **`230,400`** | `117,964,800 B` | `1,228,800 B` (`96.0×`) |
| **`CENTIPEDE` `Inkling-2-Mini`** (`NDIF` 3-pass, 6 sites) | **Live Exported (`100%` Verified)** | `144` (`64/32/48`) | `576` | `3,456` records | **`31,104`** | `15,925,248 B` | `221,184 B` (`72.0×`) |
| *Subtotal Live Exported (`6` full + `2` committed sample shards)* | *`unpack_and_verify_shard`: `100%`* | *`944`* | *`3,776`* | *`22,656` records* | ***`261,504`*** | *`133,890,048 B`* | *`1,449,984 B` (`92.34×`)* |
| `BAE-CORPUS-01` `stock_qwen08b` (`W=16, 7v`) | Manifest Audited (`E:` unmounted) | `512` shared | `1,952` | `218,624` vecs | `874,496` | `447,741,952 B` | `55,967,744 B` (`8.0×`) |
| `BAE-CORPUS-01` `30m_q1_ord` (`W=16, 8v`) | Manifest Audited (`E:` unmounted) | `512` shared | `1,952` | `249,856` vecs | `999,424` | `511,705,088 B` | `63,963,136 B` (`8.0×`) |
| `BAE-CORPUS-01` `30m_q2_ord` (`W=16, 8v`) | Manifest Audited (`E:` unmounted) | `512` shared | `1,952` | `249,856` vecs | `999,424` | `511,705,088 B` | `63,963,136 B` (`8.0×`) |
| `BAE-CORPUS-01` `basil_1b` (`d×r`, `3t × 6s × W=16`) | Manifest Audited (`E:` unmounted) | `96` subset | `384` | `110,592` vecs | `884,736` | `452,984,832 B` | `56,623,104 B` (`8.0×`) |
| **Combined Existing Native Yield** | **Live + Manifest Verified** | **`1,456` non-sealed** | **`10,016`** | — | **`4,019,584`** (`4.02%` of `100M`) | **`2.058 GB`** | **`241.97 MB`** |

- Committed verified real sample shards in Git (`receipts/exported_hive_shards/`, `1.355 MB` total): `nb43_dev_sample_shard` (`14` roots / `336` records / `4,032` patches, `bh01_bc8ded13107a03f0_a60ce4f2baf4bc9f`) & `inky_dev_sample_shard` (`12` roots / `288` records / `2,592` patches, `bh01_82a5a5dcaea36d10_18f656c25b95e9bd`).

---

## 3. Real Native-Model Codec Causal Fidelity (`64 B/visit`, `receipts/real_codec_causal_fidelity.json`)

| Model (`confirm` holdout, train-only fit) | Codec (`64 B/visit`) | `R^2_std` | **`all6 F_causal`** | Dissoc. Gap | `v5` Native `lm_head TV` | `v5` Verdict Flips | CPU Enc (`patches/s`, `MB/s`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Nanbeige4.3-3B`** (`800` plays, `96×`) | `PCA` | `0.8875` | `0.4141` | `+0.4734` | `0.03567` | `2.62%` | `1,337k` (`684.7 MB/s`) |
| **`Nanbeige4.3-3B`** (`800` plays, `96×`) | `SAE_topk` | `0.9650` | `0.6996` | `+0.2654` | `0.02987` | `1.88%` | `199.8k` (`102.3 MB/s`) |
| **`Nanbeige4.3-3B`** (`800` plays, `96×`) | `BAE_fwd` | `0.9543` | `0.6306` | `+0.3238` | `0.02886` | `2.50%` | `831.9k` (`425.9 MB/s`) |
| **`Nanbeige4.3-3B`** (`800` plays, `96×`) | **`BiBAE_Positron`** | **`0.9724`** | **`0.999993`** | `-0.0276` | **`0.000029`** (`1,030×` lower) | **`0.00%`** (`0/800`) | `844.2k` (`432.2 MB/s`) |
| **`Inkling-2-Mini`** (`192` plays, `72×`) | `PCA` | `0.8170` | `0.4497` | `+0.3673` | `0.09403` | `17.71%` | — |
| **`Inkling-2-Mini`** (`192` plays, `72×`) | `SAE_topk` | `0.8493` | `0.5356` | `+0.3137` | `0.06227` | `11.46%` | — |
| **`Inkling-2-Mini`** (`192` plays, `72×`) | `BAE_fwd` | `0.8947` | `0.6934` | `+0.2013` | `0.03538` | `7.29%` | — |
| **`Inkling-2-Mini`** (`192` plays, `72×`) | **`BiBAE_Positron`** | **`0.9229`** | **`1.0000`** *(non-circ: `0.7820` vs `BAE 0.6184`)* | `-0.0771` | **`0.00003`** | **`0.00%`** | `465.7k` (`238.5 MB/s`) |

---

## 4. Real-Activation Small Observer vs. Cheap Spectral & Matched Controls (`receipts/real_observer_head_to_head.json`)

### 4.1 `Nanbeige4.3-3B` Real Activations (`dev N=100` / `holdout N=200`, 3 Seeds, `64 B/visit` Compressed Inputs)

| Method | Params | `dev` Acc | `dev` ok_AUC | `dev` 1-Brier | `dev` IntFid (`dmR2`) | `dev` `M_SNR` | `ho` Acc | `ho` IntFid (`dmR2`) | `ho` `M_SNR` | CPU ms/root (`ho`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Beholder_P2R6x2C2_looped`** | `348,114` | `0.7433` | `0.9783` | `0.9465` | `0.8883` (`0.9171`) | `+0.6943` | `0.7500` | `0.8806` (`0.9134`) | `+0.6925` | `25.75` |
| `Beholder_P2R6x2C2_no_pass_cal` | `344,754` | `0.7658` | **`0.9843`** | **`0.9566`** | `0.9028` (`0.9373`) | `+0.8060` | `0.7817` | `0.9007` (`0.9370`) | `+0.8013` | `22.40` |
| `CTRL_non_looped_param_matched` | `347,874` | `0.7567` | `0.9805` | `0.9511` | `0.8895` (`0.9249`) | `+0.7288` | `0.7596` | `0.8885` (`0.9258`) | `+0.7298` | `14.10` |
| `CTRL_non_looped_flop_matched` | `542,010` | `0.7458` | `0.9802` | `0.9498` | `0.8918` (`0.9293`) | `+0.6881` | `0.7517` | `0.8839` (`0.9205`) | `+0.6793` | `22.07` |
| `CTRL_cheap_spectral_hidden` *(apples-to-apples)* | `~134` | `0.5925` | `0.8742` | `0.8806` | `0.6494` (`0.4031`) | `+0.0703` | `0.5925` | `0.6709` (`0.4122`) | `+0.0834` | `6.89` |
| `CTRL_cheap_spectral_with_margins` *(6-visit logits)* | `~158` | `0.7500` | `0.9825` | `0.9548` | `0.9110` (`0.9550`) | `+0.7869` | **`0.7887`** | `0.9086` (`0.9532`) | `+0.7966` | `7.00` |
| `CTRL_cheap_pca_ridge` *(linear on 64 B SVD)* | — | `0.7600` | `0.9724` | `0.9397` | **`0.9333`** (`0.9755`) | **`+0.8352`** | `0.7600` | **`0.9225`** (`0.9679`) | **`+0.8263`** | **`0.11`** |
| `CTRL_sae_static` | — | `0.7617` | `0.9747` | `0.9415` | `0.9076` (`0.9430`) | `+0.7407` | `0.7871` | `0.9035` (`0.9430`) | `+0.7498` | `0.74` |
| `CTRL_bae_fwd_only` | — | `0.7342` | `0.9768` | `0.9447` | `0.9041` (`0.9395`) | `+0.8188` | `0.7471` | `0.8984` (`0.9373`) | `+0.8112` | `2.09` |
| `CTRL_shuffled_visit` | `348,114` | `0.6300` | `0.9148` | `0.9039` | `0.7755` (`0.6512`) | `+0.4310` | `0.6308` | `0.7720` (`0.6453`) | `+0.4195` | `25.75` |
| `CTRL_output_confidence` | — | `0.6500` | `0.9565` | `0.9336` | `0.8574` (`0.8924`) | `+0.6580` | `0.6550` | `0.8499` (`0.8782`) | `+0.6349` | `0.08` |

### 4.2 `Inkling-2-Mini` Native vs. Cross-Architecture Transfer (`Nanbeige4.3-3B` -> `Inkling-2-Mini`, `holdout N=48`)

| Regime | Acc | `ok_AUC` | `RvW` | `1-Brier` | `IntFid` (`dmR2`) | `M_SNR` |
|---|---:|---:|---:|---:|---:|---:|
| `CTRL_cheap_spectral_hidden` (native `Inkling`) | `0.4896` | `0.7794` | — | — | `0.5290` (`0.1642`) | `-0.0018` |
| `Beholder_P2R6x2C2_looped` (native `Inkling`, `52` train roots) | `0.7569` | `0.8765` | — | `0.8809` | `0.7585` (`0.6712`) | `+0.3343` |
| `Transfer NB43 -> INKY` (zero-shot, `100%` frozen) | `0.4010` | `0.4538` | — | — | — (`-0.2336`) | — |
| **`Transfer NB43 -> INKY` (`98.12%` frozen core + `1.88%` `PassClockCalibrator`)** | **`0.7882`** | **`0.9158`** | **`0.9671`** | **`0.8935`** | **`0.8032`** (`0.7583`) | **`+0.5804`** |

---

## 5. Strategic Takeaway for Grant Proposal & Next Step (`$0` H100 Commitment Still Preserved)

- **What is now proved on REAL frozen weights (ready for Goodfire / NDIF / Thinky):**
  1. `64 B` `BiBAE_Positron` causal compression (`96×` on `Nanbeige4.3-3B`, `1,030×` lower native `lm_head` TV and `0/800` flips vs `SAE_topk`, `+0.1636` non-circular gain on `Inkling-2-Mini` NDIF).
  2. Real-activation hidden-state `Beholder` crushes `CTRL_cheap_spectral_hidden` on `4/4` splits (`+15.8` to `+26.7 pp` Acc, `+21.0` to `+23.0 pp` IntFid, `pH <= 4e-6`), disproving the toy-data spectral win.
  3. **`98.12%`-frozen `Nanbeige4.3-3B -> Inkling-2-Mini` cross-architecture transfer beats from-scratch native `Inkling` training** (`d_int = +0.0447, pH = 0.0042`; `d_mSNR = +0.2461, pH < 1e-6`), directly motivating a shared multi-architecture `Beholder-E` backbone!
- **What remains honestly `HOLD` (why no `28 H100-h` commitment yet):** On single-model `64 B` SVD trajectories, `CTRL_cheap_pca_ridge` (`234×` faster) and `CTRL_cheap_spectral_with_margins` still trigger `FAIL_ANTI_THETA_GATE`, `P2(R6)^2 C2` ties iso-param `P2 U6 C2` on small single-model cohorts, raw latents fail permutation canonicalization (`perm_cos = 0.066 / -0.105` vs `1.000` spectral fingerprint), and `27/27` unmodified `evalmath_preflight.py` checks on `nb43_dev` (`N=100`) return `BLOCKED`. The next cheap local step before any H100 spend is mounting the external `BAE-CORPUS-01` staging volume to run `export_bae_corpus_01_staging` on the remaining `3.76M` Qwen/Basil patches and testing whether **multi-architecture joint pretraining across `4+` backbones** pushes `Beholder` past `PCA+Ridge` on unseen architectures where single-model linear Ridge cannot transfer.
