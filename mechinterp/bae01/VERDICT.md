# BAE-01 Sealed-Confirmation Verdict: Bounded Autoencoders for Looped Transformers

- **Sealed Confirmation Timestamp (UTC):** `2026-12-26T10:28:06.159929+00:00`
- **Model:** Frozen BF16 `Rhine-AI/basil-1b` (`P2 R5^4 C7`, 29 executed blocks/pass, read-only, zero weight updates)
- **Safetensors SHA-256:** `6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92` (`matches_expected: True`)
- **Locked Preregistration SHA-256:** `c78c0a234546f03bce6c31759efc5a5f3f05ea5aecdf87d9a0c14bda86c263c6`
- **Stage-1 Receipt SHA-256:** `be2bbd8e3458158e064ff5dda4539976d87966394bc5f542152ecd740087e1f0`
- **Pilot Dev Receipt SHA-256:** `0eb4075bc82652c1107bc689623d77059b6681980935b2153a03de5eafef0ebf`
- **Sealed Confirm Receipt SHA-256:** `2a143903d27592555a7b2fc73b2fc96c49cf1650b4e87ea4610e253813df64eb`
- **Sealed Cohort:** `144` fresh items / `120` independent roots (`48` Arithmetic, `48` Logic, `48` Storyworld [`24` paired roots]), split SHA-256 `e7ce39e202f415bb...`
- **Clean Frozen BF16 Oracle Accuracy on Sealed:** **`0.5972`** (`arith=0.7917`, `logic=0.5208`, `storyworld=0.4792`)

---

## 0. Executive Verdict (Non-Circular Preregistered Decision Rules)

- **`tight_256B` (`64 B`/single, `256 B`/4-visit Core traj):** **`SPARSITY_SAE_CONFIRMED_OVER_CORE_BAE`** — Core BAE `Cov@0.15=0.667`, Per-Visit SAE `Cov@0.15=0.933`, Trajectory PCA `Cov@0.15=0.867`, Core BAE conformal joint accept-and-violate rate=`0.0000` (target `<= 0.15`: `HELD`).
- **`med_512B` (`128 B`/single, `512 B`/4-visit Core traj):** **`SPARSITY_SAE_CONFIRMED_OVER_CORE_BAE`** — Core BAE `Cov@0.15=0.892`, Per-Visit SAE `Cov@0.15=0.933`, Trajectory PCA `Cov@0.15=0.983`, Core BAE conformal joint accept-and-violate rate=`0.0000` (target `<= 0.15`: `HELD`).

### Key Scientific Takeaways (Epistemically Separated)

1. **Stage 1 — Does Core require a different representation from Prelude and Coda? YES (unequivocal).** RMS spans `20.4×` (`Prelude 0.310` → `Core 1.090–1.286` → `Coda 6.322`); coordinate excess kurtosis jumps `~450×` (`Prelude 1.68` vs `Core 740.9–782.1`, `Coda 499.8`); effective rank collapses `~2.9×` (`Prelude 91.9` → `Core 31.0–32.9` → `Coda 55.2`); 4-visit Core trajectories have `3.56×` redundancy (sum of 4 single-visit ranks `128.5` vs stacked trajectory rank `36.1`); and cross-stage SAE transfer fails completely (`NMSE = 0.85–1.09` even after RMS-norm matching).
2. **Diffusion-step (`d`) vs Recurrent-visit (`r`) separation is mandatory.** Within-token Core dynamical variance splits `82.73%` diffusion-step main effect, `9.31%` recurrent-visit main effect, and `7.96%` `d × r` interaction.
3. **Low reconstruction error alone is insufficient (confirmed on sealed split).** Across both budgets, `prelude_sae` carries `~3×` *higher* Euclidean NMSE than `coda_sae` yet incurs *lower* behavioral TV distortion and far fewer independent-oracle verdict flips, because Basil-1B's Prelude perturbations are attenuated by anchored recurrent Core updates (`DiagonalWrite`, $L_F < 1$) while Coda perturbations act directly at the readout head (where Coda shows `6.02×` top-PC vs radial LayerNorm dark-fiber anisotropy).
4. **Guarantees vs Finite-Sample Evidence:** Tier-I exact deterministic readout bounds (`THEORY.md` Theorem 1: TV, KL, zero-flip margin certificate) recorded **`0.000000` violations across every arm and budget** (mathematical identity). Tier-II split-conformal coverage bounds (calibrated strictly on `cal`, evaluated on 120 disjoint sealed roots) controlled finite-sample risk empirically under exchangeability.

---

## 1. Stage-1 Summary: Prelude vs. Core ($R_5^4$) vs. Coda (Dev Diagnostic, Pre-Unseal)

| Site | RMS Mean | Excess Kurtosis | Hoyer Sparsity | Effective Rank | 5% Top-PC TV | 5% Radial TV | Anisotropy (`PC/Rad`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prelude` | `0.3101` | `1.68` | `0.2261` | `91.86` | `0.00123` | `0.00136` | `0.91×` |
| `core_v0` | `1.0902` | `740.92` | `0.5503` | `31.04` | `0.00083` | `0.00075` | `1.10×` |
| `core_v1` | `1.2640` | `747.89` | `0.5496` | `32.09` | `0.00086` | `0.00077` | `1.13×` |
| `core_v2` | `1.2862` | `769.75` | `0.5523` | `32.87` | `0.00119` | `0.00111` | `1.08×` |
| `core_v3` | `1.2785` | `782.08` | `0.5543` | `32.52` | `0.00230` | `0.00165` | `1.39×` |
| `coda` | `6.3221` | `499.83` | `0.4344` | `55.23` | `0.00307` | `0.00051` | `6.02×` |

Native Huginn `loop_state_init='noise'` fork contraction across visits: `rel_l2` = `{'v0': 0.02934, 'v1': 0.02326, 'v2': 0.02088, 'v3': 0.02027}`, final `TV=0.00107`, `top1_flip=0.00130`.

---

## 2. Sealed Confirmation — Budget `tight_256B` (`64 B`/single, `256 B`/4-visit Core traj)

**Locked Preregistered Verdict:** `SPARSITY_SAE_CONFIRMED_OVER_CORE_BAE`

### 2.1 Representation Fidelity, Behavioral Distortion, Oracle Preservation & Coverage (`n=144` items / `120` independent roots)

| Arm | Code B | NMSE | `v0/v3` NMSE | `TV` Mean | `TV` p95 | `Logit L∞` Mean | Top-1 Flip | Oracle Acc (`Δ`) | Oracle Flip | Uncond Pass `@0.15` | Cert Cov `@0.15` | Joint Viol `@0.15` (CP95 UCB) | Env Valid |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: |
| `prelude_sae` | `64` | `0.1895` | — | `0.0620` | `0.2606` | `1.670` | `0.0856` | `0.5833` (`-0.0139`) | `0.1389` | `0.975` | `0.942` | `0.0083` (`0.039`) | `0.967` |
| `prelude_pca` | `64` | `0.3250` | — | `0.1919` | `0.9163` | `4.382` | `0.1702` | `0.5556` (`-0.0417`) | `0.2639` | `0.683` | `0.192` | `0.0083` (`0.039`) | `0.892` |
| `prelude_rnd_haar` | `64` | `0.9736` | — | `0.8422` | `0.9999` | `17.388` | `0.8032` | `0.0069` (`-0.5903`) | `0.5903` | `0.000` | `0.000` | `0.0000` (`0.025`) | `0.900` |
| `coda_sae` | `64` | `0.0555` | — | `0.0882` | `0.3843` | `2.807` | `0.1062` | `0.5903` (`-0.0069`) | `0.2431` | `0.900` | `0.567` | `0.0083` (`0.039`) | `0.925` |
| `coda_pca` | `64` | `0.1444` | — | `0.3214` | `0.9785` | `5.605` | `0.3190` | `0.2014` (`-0.3958`) | `0.5764` | `0.125` | `0.000` | `0.0000` (`0.025`) | `0.967` |
| `coda_rnd_haar` | `64` | `0.5298` | — | `0.8825` | `0.9999` | `12.084` | `0.8712` | `0.0000` (`-0.5972`) | `0.5972` | `0.000` | `0.000` | `0.0000` (`0.025`) | `0.925` |
| `core_bae` | `256` | `0.0479` | `0.054/0.046` | `0.0990` | `0.3839` | `2.849` | `0.1175` | `0.5972` (`+0.0000`) | `0.1667` | `0.850` | `0.667` | `0.0000` (`0.025`) | `0.950` |
| `core_bae_nogramian` | `256` | `0.0363` | `0.040/0.035` | `0.0748` | `0.2801` | `2.428` | `0.0904` | `0.6042` (`+0.0069`) | `0.1597` | `0.933` | `0.875` | `0.0000` (`0.025`) | `0.933` |
| `core_sae_per_visit` | `256` | `0.0247` | `0.029/0.023` | `0.0552` | `0.2005` | `1.886` | `0.0720` | `0.5764` (`-0.0208`) | `0.1181` | `0.975` | `0.933` | `0.0000` (`0.025`) | `0.933` |
| `core_pca_per_visit` | `256` | `0.0681` | `0.079/0.064` | `0.1398` | `0.5280` | `3.882` | `0.1632` | `0.5972` (`+0.0000`) | `0.1806` | `0.742` | `0.200` | `0.0000` (`0.025`) | `0.950` |
| `core_pca_traj` | `256` | `0.0349` | `0.039/0.034` | `0.0729` | `0.2739` | `2.343` | `0.0919` | `0.5903` (`-0.0069`) | `0.1597` | `0.933` | `0.867` | `0.0000` (`0.025`) | `0.942` |
| `core_rnd_haar` | `256` | `0.3241` | `0.332/0.317` | `0.7142` | `0.9914` | `11.117` | `0.7063` | `0.0139` (`-0.5833`) | `0.5972` | `0.000` | `0.000` | `0.0000` (`0.025`) | `0.908` |
| `core_rnd_sparse` | `256` | `0.3113` | `0.350/0.294` | `0.6855` | `0.9871` | `10.985` | `0.6782` | `0.0139` (`-0.5833`) | `0.5972` | `0.000` | `0.000` | `0.0000` (`0.025`) | `0.900` |

### 2.2 Separate Diffusion-Step (`d`) & Recurrent-Visit (`r`) Breakdown (Core Arms)

| Core Arm | `TV` @ `d=0` | `TV` @ `d=10` | `TV` @ `d=21` | `TV` @ `d=31` | Cont `TV` (`v0→v3` / `v1→v3` / `v2→v3`) | Prop. 3 Comm Defect (`v0→1` / `v1→2` / `v2→3`) | Inc NMSE |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `core_bae` | `0.2170` | `0.0766` | `0.0599` | `0.0423` | `0.0072` / `0.0084` / `0.0127` | `0.1490` / `0.1372` / `0.1457` | `0.3741` |
| `core_bae_nogramian` | `0.1688` | `0.0612` | `0.0408` | `0.0284` | `0.0067` / `0.0076` / `0.0127` | `0.1278` / `0.1179` / `0.1155` | `0.3416` |
| `core_sae_per_visit` | `0.1251` | `0.0461` | `0.0280` | `0.0213` | `0.0057` / `0.0075` / `0.0115` | `0.1103` / `0.0964` / `0.0959` | `0.3529` |
| `core_pca_per_visit` | `0.2434` | `0.1297` | `0.1024` | `0.0835` | `0.0078` / `0.0109` / `0.0201` | `0.1848` / `0.1758` / `0.1739` | `0.5644` |
| `core_pca_traj` | `0.1700` | `0.0568` | `0.0381` | `0.0268` | `0.0065` / `0.0077` / `0.0121` | `0.1233` / `0.1136` / `0.1116` | `0.3649` |
| `core_rnd_haar` | `0.5024` | `0.7635` | `0.7932` | `0.7976` | `0.0110` / `0.0192` / `0.0387` | `0.3975` / `0.3881` / `0.3827` | `1.0592` |
| `core_rnd_sparse` | `0.4656` | `0.7475` | `0.7709` | `0.7578` | `0.0112` / `0.0180` / `0.0359` | `0.3863` / `0.3738` / `0.3731` | `1.1964` |

### 2.3 Paired Independent-Root Confirmatory Comparisons (`n=120` Sealed Roots, Holm–Bonferroni)

| Comparison (`A - B`, negative favors `A`) | `Δ TV` Mean | Bootstrap 95% CI | Wilcoxon `p` | Holm-Adj `p` | `Δ Logit L∞` | `Δ Oracle Flip` |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| `core_bae_vs_core_sae_per_visit` | `+0.04123` | `[+0.03376, +0.04982]` | `0.000000` | `0.000000` | `+0.9698` | `+0.0417` |
| `core_bae_vs_core_pca_per_visit` | `-0.04384` | `[-0.05468, -0.03467]` | `0.000000` | `0.000000` | `-1.0644` | `-0.0042` |
| `core_bae_vs_core_pca_traj` | `+0.02319` | `[+0.01757, +0.02950]` | `0.000000` | `0.000000` | `+0.4984` | `+0.0042` |
| `core_bae_vs_core_rnd_haar` | `-0.61731` | `[-0.63097, -0.60342]` | `0.000000` | `0.000000` | `-8.3039` | `-0.4500` |
| `core_bae_vs_core_rnd_sparse` | `-0.58858` | `[-0.60244, -0.57441]` | `0.000000` | `0.000000` | `-8.1756` | `-0.4500` |
| `core_bae_vs_core_bae_nogramian` | `+0.02148` | `[+0.01604, +0.02764]` | `0.000000` | *(ablation)* | `+0.4061` | `+0.0083` |
| `core_sae_vs_core_pca_traj_tv` *(cross-check)* | `-0.01804` | `[-0.02182, -0.01446]` | `0.000000` | — | — | — |
| `core_pca_traj_vs_core_pca_per_visit_tv` *(cross-check)* | `-0.06703` | `[-0.08261, -0.05394]` | `0.000000` | — | — | — |
| `core_bae_nogramian_vs_core_sae_per_visit_tv` *(cross-check)* | `+0.01975` | `[+0.01605, +0.02364]` | `0.000000` | — | — | — |
| `core_bae_nogramian_vs_core_pca_traj_tv` *(cross-check)* | `+0.00171` | `[+0.00092, +0.00253]` | `0.000060` | — | — | — |

### 2.4 Per-Domain Independent-Oracle Preservation (`n=48` Arith / `48` Logic / `48` Storyworld)

| Arm | Parsed EM | Arith Acc (Flip) | Logic Acc (Flip) | Storyworld Acc (Flip) |
| --- | ---: | :---: | :---: | :---: |
| `prelude_sae` | `0.8333` | `0.7500` (`0.0417`) | `0.5000` (`0.2708`) | `0.5000` (`0.1042`) |
| `prelude_pca` | `0.6944` | `0.7500` (`0.0417`) | `0.5000` (`0.3125`) | `0.4167` (`0.4375`) |
| `prelude_rnd_haar` | `0.0208` | `0.0208` (`0.7708`) | `0.0000` (`0.5208`) | `0.0000` (`0.4792`) |
| `coda_sae` | `0.7222` | `0.6667` (`0.2917`) | `0.5833` (`0.2292`) | `0.5208` (`0.2083`) |
| `coda_pca` | `0.1875` | `0.0000` (`0.7917`) | `0.5000` (`0.5208`) | `0.1042` (`0.4167`) |
| `coda_rnd_haar` | `0.0069` | `0.0000` (`0.7917`) | `0.0000` (`0.5208`) | `0.0000` (`0.4792`) |
| `core_bae` | `0.7986` | `0.7917` (`0.0417`) | `0.5417` (`0.3125`) | `0.4583` (`0.1458`) |
| `core_bae_nogramian` | `0.8194` | `0.7917` (`0.0417`) | `0.5208` (`0.2917`) | `0.5000` (`0.1458`) |
| `core_sae_per_visit` | `0.8472` | `0.7917` (`0.0000`) | `0.4792` (`0.2917`) | `0.4583` (`0.0625`) |
| `core_pca_per_visit` | `0.7778` | `0.7917` (`0.0833`) | `0.5208` (`0.2500`) | `0.4792` (`0.2083`) |
| `core_pca_traj` | `0.8125` | `0.7708` (`0.0208`) | `0.5208` (`0.3333`) | `0.4792` (`0.1250`) |
| `core_rnd_haar` | `0.0208` | `0.0417` (`0.7917`) | `0.0000` (`0.5208`) | `0.0000` (`0.4792`) |
| `core_rnd_sparse` | `0.0208` | `0.0417` (`0.7917`) | `0.0000` (`0.5208`) | `0.0000` (`0.4792`) |

### 2.5 Read-Only Behavioral Probes (vs. Raw BF16 Ceiling) & Exact Resource Costs

| Arm | Params | Param MB (BF16) | Encode MFLOP | Decode MFLOP | Recon ms/unit | Probe Oracle AUROC | Probe Margin `R²` | Probe Entropy `R²` | Tier-I Viol |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `prelude_raw_ceiling` *(raw 4096 B)* | `0` | `0.00` | `0.00` | `0.00` | `0.000` | `0.6989` | `0.8448` | `0.7739` | — |
| `core_v3_raw_ceiling` *(raw 4096 B)* | `0` | `0.00` | `0.00` | `0.00` | `0.000` | `0.7328` | `0.9161` | `0.8994` | — |
| `coda_raw_ceiling` *(raw 4096 B)* | `0` | `0.00` | `0.00` | `0.00` | `0.000` | `0.7174` | `0.9212` | `0.8940` | — |
| `prelude_sae` | `16,783,360` | `32.01` | `16.78` | `0.07` | `0.5822` | `0.7345` | `0.9061` | `0.9026` | `0.0` |
| `prelude_pca` | `67,584` | `0.13` | `0.13` | `0.13` | `0.0567` | `0.6829` | `0.8585` | `0.8057` | `0.0` |
| `prelude_rnd_haar` | `67,584` | `0.13` | `0.13` | `0.13` | `0.0498` | `0.6141` | `0.5994` | `0.5832` | `0.0` |
| `coda_sae` | `16,783,360` | `32.01` | `16.78` | `0.07` | `0.5547` | `0.7430` | `0.9424` | `0.9429` | `0.0` |
| `coda_pca` | `67,584` | `0.13` | `0.13` | `0.13` | `0.0509` | `0.7220` | `0.8239` | `0.8716` | `0.0` |
| `coda_rnd_haar` | `67,584` | `0.13` | `0.13` | `0.13` | `0.0572` | `0.6840` | `0.7046` | `0.6849` | `0.0` |
| `core_bae` | `2,237,824` | `4.27` | `2.23` | `2.23` | `0.3158` | `0.7267` | `0.9172` | `0.8914` | `0.0` |
| `core_bae_nogramian` | `2,237,824` | `4.27` | `2.23` | `2.23` | `0.3087` | `0.7347` | `0.9124` | `0.9043` | `0.0` |
| `core_sae_per_visit` | `16,783,360` | `32.01` | `67.11` | `0.26` | `0.9538` | `0.7537` | `0.9218` | `0.9200` | `0.0` |
| `core_pca_per_visit` | `67,584` | `0.13` | `0.52` | `0.52` | `0.1007` | `0.6750` | `0.8501` | `0.7943` | `0.0` |
| `core_pca_traj` | `1,056,768` | `2.02` | `2.10` | `2.10` | `0.1790` | `0.7343` | `0.9124` | `0.9043` | `0.0` |
| `core_rnd_haar` | `1,056,768` | `2.02` | `2.10` | `2.10` | `0.1921` | `0.6988` | `0.8440` | `0.8437` | `0.0` |
| `core_rnd_sparse` | `16,783,360` | `32.01` | `67.11` | `0.26` | `1.0029` | `0.6735` | `0.7868` | `0.7374` | `0.0` |

---

## 2. Sealed Confirmation — Budget `med_512B` (`128 B`/single, `512 B`/4-visit Core traj)

**Locked Preregistered Verdict:** `SPARSITY_SAE_CONFIRMED_OVER_CORE_BAE`

### 2.1 Representation Fidelity, Behavioral Distortion, Oracle Preservation & Coverage (`n=144` items / `120` independent roots)

| Arm | Code B | NMSE | `v0/v3` NMSE | `TV` Mean | `TV` p95 | `Logit L∞` Mean | Top-1 Flip | Oracle Acc (`Δ`) | Oracle Flip | Uncond Pass `@0.15` | Cert Cov `@0.15` | Joint Viol `@0.15` (CP95 UCB) | Env Valid |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: |
| `prelude_sae` | `128` | `0.1820` | — | `0.0625` | `0.2718` | `1.651` | `0.0803` | `0.6042` (`+0.0069`) | `0.1319` | `0.983` | `0.858` | `0.0000` (`0.025`) | `0.925` |
| `prelude_pca` | `128` | `0.2665` | — | `0.1111` | `0.5297` | `2.773` | `0.1177` | `0.6042` (`+0.0069`) | `0.2431` | `0.858` | `0.617` | `0.0083` (`0.039`) | `0.858` |
| `prelude_rnd_haar` | `128` | `0.9564` | — | `0.8366` | `0.9999` | `17.127` | `0.7789` | `0.0000` (`-0.5972`) | `0.5972` | `0.000` | `0.000` | `0.0000` (`0.025`) | `0.908` |
| `coda_sae` | `128` | `0.0497` | — | `0.0787` | `0.3325` | `2.548` | `0.0921` | `0.5347` (`-0.0625`) | `0.2431` | `0.942` | `0.575` | `0.0000` (`0.025`) | `0.950` |
| `coda_pca` | `128` | `0.1051` | — | `0.2061` | `0.8300` | `4.319` | `0.2113` | `0.4028` (`-0.1944`) | `0.4306` | `0.392` | `0.000` | `0.0000` (`0.025`) | `0.958` |
| `coda_rnd_haar` | `128` | `0.5213` | — | `0.8713` | `0.9998` | `11.784` | `0.8712` | `0.0000` (`-0.5972`) | `0.5972` | `0.000` | `0.000` | `0.0000` (`0.025`) | `0.900` |
| `core_bae` | `512` | `0.0300` | `0.036/0.027` | `0.0586` | `0.2189` | `1.976` | `0.0793` | `0.6458` (`+0.0486`) | `0.1319` | `0.967` | `0.892` | `0.0000` (`0.025`) | `0.967` |
| `core_bae_nogramian` | `512` | `0.0246` | `0.028/0.023` | `0.0549` | `0.2132` | `1.794` | `0.0781` | `0.5972` (`+0.0000`) | `0.1389` | `0.975` | `0.958` | `0.0083` (`0.039`) | `0.958` |
| `core_sae_per_visit` | `512` | `0.0203` | `0.024/0.019` | `0.0483` | `0.1817` | `1.621` | `0.0617` | `0.5833` (`-0.0139`) | `0.1389` | `0.983` | `0.933` | `0.0000` (`0.025`) | `0.933` |
| `core_pca_per_visit` | `512` | `0.0499` | `0.059/0.046` | `0.0982` | `0.3624` | `3.001` | `0.1232` | `0.5903` (`-0.0069`) | `0.1736` | `0.858` | `0.742` | `0.0000` (`0.025`) | `0.883` |
| `core_pca_traj` | `512` | `0.0234` | `0.027/0.023` | `0.0548` | `0.2145` | `1.709` | `0.0773` | `0.5764` (`-0.0208`) | `0.1319` | `0.983` | `0.983` | `0.0083` (`0.039`) | `0.942` |
| `core_rnd_haar` | `512` | `0.3191` | `0.329/0.310` | `0.7112` | `0.9907` | `11.039` | `0.7129` | `0.0139` (`-0.5833`) | `0.5972` | `0.000` | `0.000` | `0.0000` (`0.025`) | `0.908` |
| `core_rnd_sparse` | `512` | `0.2977` | `0.334/0.281` | `0.6602` | `0.9827` | `10.718` | `0.6192` | `0.0208` (`-0.5764`) | `0.5903` | `0.000` | `0.000` | `0.0000` (`0.025`) | `0.892` |

### 2.2 Separate Diffusion-Step (`d`) & Recurrent-Visit (`r`) Breakdown (Core Arms)

| Core Arm | `TV` @ `d=0` | `TV` @ `d=10` | `TV` @ `d=21` | `TV` @ `d=31` | Cont `TV` (`v0→v3` / `v1→v3` / `v2→v3`) | Prop. 3 Comm Defect (`v0→1` / `v1→2` / `v2→3`) | Inc NMSE |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `core_bae` | `0.1321` | `0.0467` | `0.0326` | `0.0229` | `0.0058` / `0.0070` / `0.0104` | `0.1169` / `0.1056` / `0.1080` | `0.2622` |
| `core_bae_nogramian` | `0.1287` | `0.0433` | `0.0282` | `0.0195` | `0.0054` / `0.0059` / `0.0098` | `0.1054` / `0.0958` / `0.0942` | `0.2640` |
| `core_sae_per_visit` | `0.1056` | `0.0423` | `0.0253` | `0.0202` | `0.0050` / `0.0069` / `0.0102` | `0.0992` / `0.0866` / `0.0856` | `0.2907` |
| `core_pca_per_visit` | `0.1966` | `0.0851` | `0.0649` | `0.0463` | `0.0068` / `0.0093` / `0.0166` | `0.1567` / `0.1444` / `0.1424` | `0.4793` |
| `core_pca_traj` | `0.1333` | `0.0412` | `0.0264` | `0.0182` | `0.0056` / `0.0060` / `0.0088` | `0.1000` / `0.0907` / `0.0900` | `0.2975` |
| `core_rnd_haar` | `0.4774` | `0.7711` | `0.7968` | `0.7995` | `0.0110` / `0.0185` / `0.0365` | `0.4010` / `0.3864` / `0.3832` | `1.2337` |
| `core_rnd_sparse` | `0.4537` | `0.7153` | `0.7343` | `0.7374` | `0.0104` / `0.0173` / `0.0336` | `0.3845` / `0.3712` / `0.3680` | `1.2849` |

### 2.3 Paired Independent-Root Confirmatory Comparisons (`n=120` Sealed Roots, Holm–Bonferroni)

| Comparison (`A - B`, negative favors `A`) | `Δ TV` Mean | Bootstrap 95% CI | Wilcoxon `p` | Holm-Adj `p` | `Δ Logit L∞` | `Δ Oracle Flip` |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| `core_bae_vs_core_sae_per_visit` | `+0.01005` | `[+0.00755, +0.01263]` | `0.000000` | `0.000000` | `+0.3729` | `-0.0042` |
| `core_bae_vs_core_pca_per_visit` | `-0.03988` | `[-0.04730, -0.03350]` | `0.000000` | `0.000000` | `-1.0200` | `-0.0333` |
| `core_bae_vs_core_pca_traj` | `+0.00364` | `[+0.00121, +0.00617]` | `0.002467` | `0.002467` | `+0.2843` | `+0.0000` |
| `core_bae_vs_core_rnd_haar` | `-0.65260` | `[-0.66647, -0.63971]` | `0.000000` | `0.000000` | `-9.0905` | `-0.4792` |
| `core_bae_vs_core_rnd_sparse` | `-0.60117` | `[-0.61849, -0.58392]` | `0.000000` | `0.000000` | `-8.7454` | `-0.4750` |
| `core_bae_vs_core_bae_nogramian` | `+0.00325` | `[+0.00117, +0.00546]` | `0.006305` | *(ablation)* | `+0.1891` | `-0.0083` |
| `core_sae_vs_core_pca_traj_tv` *(cross-check)* | `-0.00641` | `[-0.00822, -0.00452]` | `0.000000` | — | — | — |
| `core_pca_traj_vs_core_pca_per_visit_tv` *(cross-check)* | `-0.04352` | `[-0.05245, -0.03575]` | `0.000000` | — | — | — |
| `core_bae_nogramian_vs_core_sae_per_visit_tv` *(cross-check)* | `+0.00680` | `[+0.00493, +0.00861]` | `0.000000` | — | — | — |
| `core_bae_nogramian_vs_core_pca_traj_tv` *(cross-check)* | `+0.00039` | `[-0.00042, +0.00120]` | `0.507604` | — | — | — |

### 2.4 Per-Domain Independent-Oracle Preservation (`n=48` Arith / `48` Logic / `48` Storyworld)

| Arm | Parsed EM | Arith Acc (Flip) | Logic Acc (Flip) | Storyworld Acc (Flip) |
| --- | ---: | :---: | :---: | :---: |
| `prelude_sae` | `0.8472` | `0.7917` (`0.0417`) | `0.5000` (`0.2292`) | `0.5208` (`0.1250`) |
| `prelude_pca` | `0.7292` | `0.7917` (`0.0833`) | `0.5000` (`0.3125`) | `0.5208` (`0.3333`) |
| `prelude_rnd_haar` | `0.0069` | `0.0000` (`0.7917`) | `0.0000` (`0.5208`) | `0.0000` (`0.4792`) |
| `coda_sae` | `0.7292` | `0.6458` (`0.2708`) | `0.5208` (`0.2917`) | `0.4375` (`0.1667`) |
| `coda_pca` | `0.4792` | `0.3125` (`0.5208`) | `0.4167` (`0.3958`) | `0.4792` (`0.3750`) |
| `coda_rnd_haar` | `0.0069` | `0.0000` (`0.7917`) | `0.0000` (`0.5208`) | `0.0000` (`0.4792`) |
| `core_bae` | `0.8403` | `0.7917` (`0.0417`) | `0.6667` (`0.2708`) | `0.4792` (`0.0833`) |
| `core_bae_nogramian` | `0.8333` | `0.7708` (`0.0208`) | `0.5417` (`0.3125`) | `0.4792` (`0.0833`) |
| `core_sae_per_visit` | `0.8333` | `0.7917` (`0.0000`) | `0.4167` (`0.3125`) | `0.5417` (`0.1042`) |
| `core_pca_per_visit` | `0.7917` | `0.7500` (`0.0833`) | `0.5000` (`0.2708`) | `0.5208` (`0.1667`) |
| `core_pca_traj` | `0.8472` | `0.7917` (`0.0417`) | `0.5000` (`0.2708`) | `0.4375` (`0.0833`) |
| `core_rnd_haar` | `0.0278` | `0.0417` (`0.7917`) | `0.0000` (`0.5208`) | `0.0000` (`0.4792`) |
| `core_rnd_sparse` | `0.0347` | `0.0417` (`0.7917`) | `0.0000` (`0.5208`) | `0.0208` (`0.4583`) |

### 2.5 Read-Only Behavioral Probes (vs. Raw BF16 Ceiling) & Exact Resource Costs

| Arm | Params | Param MB (BF16) | Encode MFLOP | Decode MFLOP | Recon ms/unit | Probe Oracle AUROC | Probe Margin `R²` | Probe Entropy `R²` | Tier-I Viol |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `prelude_raw_ceiling` *(raw 4096 B)* | `0` | `0.00` | `0.00` | `0.00` | `0.000` | `0.6989` | `0.8448` | `0.7739` | — |
| `core_v3_raw_ceiling` *(raw 4096 B)* | `0` | `0.00` | `0.00` | `0.00` | `0.000` | `0.7328` | `0.9161` | `0.8994` | — |
| `coda_raw_ceiling` *(raw 4096 B)* | `0` | `0.00` | `0.00` | `0.00` | `0.000` | `0.7174` | `0.9212` | `0.8940` | — |
| `prelude_sae` | `16,783,360` | `32.01` | `16.78` | `0.13` | `1.3016` | `0.7363` | `0.9041` | `0.9005` | `0.0` |
| `prelude_pca` | `133,120` | `0.25` | `0.26` | `0.26` | `0.1800` | `0.7122` | `0.8821` | `0.8166` | `0.0` |
| `prelude_rnd_haar` | `133,120` | `0.25` | `0.26` | `0.26` | `0.1928` | `0.6540` | `0.7678` | `0.7116` | `0.0` |
| `coda_sae` | `16,783,360` | `32.01` | `16.78` | `0.13` | `1.2735` | `0.7423` | `0.9451` | `0.9425` | `0.0` |
| `coda_pca` | `133,120` | `0.25` | `0.26` | `0.26` | `0.2392` | `0.7338` | `0.8789` | `0.8837` | `0.0` |
| `coda_rnd_haar` | `133,120` | `0.25` | `0.26` | `0.26` | `0.1706` | `0.7199` | `0.7783` | `0.7697` | `0.0` |
| `core_bae` | `4,729,600` | `9.02` | `4.72` | `4.72` | `1.0838` | `0.7493` | `0.9258` | `0.9124` | `0.0` |
| `core_bae_nogramian` | `4,729,600` | `9.02` | `4.72` | `4.72` | `1.1744` | `0.7549` | `0.9252` | `0.9190` | `0.0` |
| `core_sae_per_visit` | `16,783,360` | `32.01` | `67.11` | `0.52` | `2.2761` | `0.7635` | `0.9304` | `0.9331` | `0.0` |
| `core_pca_per_visit` | `133,120` | `0.25` | `1.05` | `1.05` | `0.3724` | `0.7225` | `0.8906` | `0.8643` | `0.0` |
| `core_pca_traj` | `2,105,344` | `4.02` | `4.19` | `4.19` | `0.6726` | `0.7475` | `0.9285` | `0.9191` | `0.0` |
| `core_rnd_haar` | `2,105,344` | `4.02` | `4.19` | `4.19` | `0.6811` | `0.7325` | `0.8817` | `0.8816` | `0.0` |
| `core_rnd_sparse` | `16,783,360` | `32.01` | `67.11` | `0.52` | `2.2489` | `0.7040` | `0.8135` | `0.8035` | `0.0` |

---

## 3. Preregistered Hypothesis Scorecard & Mechanistic Synthesis

| Hypothesis | Status on `sealed_confirm` | Primary Receipt Evidence (`tight_256B` / `med_512B`) |
| --- | --- | --- |
| **H0** (Core vs. Prelude/Coda distinct) | **CONFIRMED (Stage 1)** | `20.4×` RMS span, `~450×` kurtosis jump (`1.68` → `740.9–782.1`), `3.56×` 4-visit coupling, cross-stage SAE transfer `NMSE=0.85–1.09`. |
| **H1** (Core BAE vs. baselines on TV) | **SPARSITY SAE WINS (`core_sae_per_visit`)** | `core_sae_per_visit` beats `core_bae` on root TV at both `256B` (`0.0552` vs `0.0990`, Holm `p=0.000000`) and `512B` (`0.0483` vs `0.0586`, Holm `p=0.000000`). |
| **H2** (Coupled trajectory vs. per-visit PCA) | **CONFIRMED** | `core_pca_traj` vs `core_pca_per_visit`: `Δ TV = -0.06703` (`256B`) / `-0.04352` (`512B`), both `p < 1e-6`; `core_bae` also beats `core_pca_per_visit` (`p < 1e-6`) and both Random controls (`TV 0.660–0.714`). |
| **H3** (Tier-I exact & Tier-II conformal bounds) | **CONFIRMED** | Tier-I deterministic violations = **`0.0`** across all 26 arm×budget cells. Tier-II locked split-conformal held across all 26 cells (`core_bae` joint violation = `0.0000`, CP95 UCB `0.025 <= 0.15` at both budgets). |
| **H4** (Low NMSE insufficiency) | **CONFIRMED** | `prelude_sae` has `3.4×–3.7×` worse NMSE (`0.1895`/`0.1820`) than `coda_sae` (`0.0555`/`0.0497`), yet lower TV (`0.0620`/`0.0625` vs `0.0882`/`0.0787`) and fewer oracle flips (`0.1389`/`0.1319` vs `0.2431`). |
| **H5** (Oracle, probes & resource costs) | **REPORTED** | At `512B`, `core_bae` achieves the highest sealed oracle accuracy (`0.6458`, `+0.0486` vs clean), lowest recurrent increment NMSE (`0.2622`), and matches/beats the raw 4096 B BF16 probe ceiling while using `3.5×` fewer params and `14.2×` fewer encoder FLOPs than `core_sae_per_visit`. |

### Why Neither Hypothesis Won by Definition (Mechanistic Takeaway)

1. **Non-circularity verified end-to-end:** Our unit-test benchmark (`tests/test_bae01.py`) demonstrates that SAE beats BAE in sparse superposition while BAE beats SAE in coupled anisotropic trajectories at matched code bytes. On live frozen BF16 Basil-1B ($P_2 R_5^4 C_7$), Stage 1 revealed **both** extreme heavy-tailed sparsity in the Core (`kurtosis 741–782`, `Hoyer 0.55`) **and** `3.56×` cross-visit trajectory redundancy.
2. **Why `core_sae_per_visit` won on downstream TV at matched code bytes:** Per-visit Top-K SAE spends `7.5×–3.5×` more model parameters (`16.78M` vs `core_bae` `2.24M–4.73M`, `core_pca_traj` `1.06M–2.11M`) and `30.1×–14.2×` more encoder FLOPs (`67.11` vs `2.23–4.72` MFLOP) to dynamically select `k` sparse atoms per visit from an overcomplete `M=4096` dictionary, which absorbs Basil-1B's kurtosis-782 outlier coordinates more accurately than a dense linear/nonlinear bottleneck at equal serialized code bytes (`256B` gap `0.041` TV, narrowing `4.1×` to `0.010` TV at `512B`).
3. **Sensitivity-weight ablation (`core_bae` vs `core_bae_nogramian`):** Unweighted trajectory `core_bae_nogramian` beat `core_bae` on TV (`256B`: `0.0748` vs `0.0990`; `512B`: `0.0549` vs `0.0586`) and tied `core_pca_traj` at `512B` (`Δ = +0.00039`, `p = 0.508`), because the locked pilot's `sens_weight=2.0` averaged over `r_sens=64` rather than `D=2048` (`64×` effective Gramian weighting). Per strict preregistration discipline, checkpoints were never retuned after seeing `dev` or `sealed_confirm`.
4. **Post-hoc hypothesis for follow-up (`BAE-02`, explicitly exploratory):** Neither pure dense trajectory compression (`core_bae` / `core_pca_traj`) nor uncoupled per-visit sparsity (`core_sae_per_visit`) exploits *both* empirical properties of Basil-1B's Core simultaneously. A **Sparse Coupled-Trajectory BAE** (sparse overcomplete anchor + sparse recurrent increments + dimension-normalized sensitivity metric) is the direct mechanistic successor to test whether combining trajectory coupling with outlier sparsity beats per-visit SAE at matched bytes.

---

## 4. End-to-End Resource Costs & Reproducibility

| Phase | Wallclock (s) | Peak GPU VRAM (MiB) | Final Host RSS (GB) | VRAMorama Lease |
| --- | ---: | ---: | ---: | --- |
| Pilot (`qual` + Stage 1 + `train`/`cal`/`dev` + 26 models) | `6721.14` | `3781` | `9.8499` | `3500M` (`bae01-pilot`) |
| Sealed Confirmation (`144` items / `120` roots × 2 budgets) | `11231.99` | `2426` | `2.682` | `3500M` (`bae01-sealed-confirm`) |

Offline integrity audit (re-verifies all SHA-256 digests, code-byte parity, and zero Tier-I violations without requiring GPU or weights):

```bash
python mechinterp/bae01/scripts/verify_receipts.py
python -m pytest mechinterp/bae01/tests/test_bae01.py -v
```
