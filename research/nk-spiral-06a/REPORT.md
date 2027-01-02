# NK-SPIRAL-06A — Platonic Cross-Model BPD Manifold Continuity Across Basil-1B, Nanbeige 4.3-3B, and Dory 1.0-4B

**Companion Chapter to Nietzsche's Key / Holonomy & BPD Transfer Series**  
**Status:** Complete live XDNA2 NPU observational + sphere-preserving causal transfer study (`0.0 MiB` discrete GPU VRAM, `$0.00` paid compute)  
**Governance:** `confirmation_authorized = false` · `production_safety_claim = false` · `sealed_cohorts_touched = 0`

---

## 1. Scientific Motivation & Hypotheses

Prior BPD transfer work (`NC-12`, `PDG-01`, `BPD-IKEY-01`, `NK-GDL-01`) demonstrated two fundamental cautions for the Platonic Representation Hypothesis (PRH):
1. **Static representational alignment does not imply causal or dynamical transfer:** A map with high CKA or low orthogonal residual can fail to transport intervention displacements (`T delta`) or collapse under non-isometric coordinate anisotropy (`PDG-01`).
2. **Symmetry-breaking and recipient-relative physical dose control are mandatory:** Unmatched Euclidean perturbation radii, label-leakage from shared prompt roots, or uncalibrated nuisance variance can mimic causal transfer (`BPD-IKEY-01`, `NK-GDL-01`).

**NK-SPIRAL-06A** tests cross-model Platonic manifold continuity across **three genuinely heterogeneous pretrained looped architectures** running live on the AMD Ryzen AI XDNA2 NPU:

| Model | Architecture Family | Hidden `D` | Physical -> Executed Depth | Primary Site (Deli-Slice) | Downstream Nonlinear Layers | Natural Radius `R_train` |
|---|---|---:|---|---|---:|---:|
| **Basil-1B** (`Rhine-AI/basil-1b`) | DUO uniform-state block-diffusion DiT (`adaLN` + `DiagonalWrite` + `LoopholeNorm`) | `2048` | `P2 + R5x4 + C7` (`29` blocks) | `loop_exit_3` (pos `32`) | `7` DiT Coda layers (`L7..L13`) | `49.5655` |
| **Nanbeige 4.3-3B** (`Nanbeige/Nanbeige4.3-3B`) | 2-loop autoregressive GQA + SwiGLU transformer | `3072` | `R22x2` (`44` layers) | `loop1_L16_pre` (pos `-1`) | `6` GQA+SwiGLU layers (`L16..L21`) | `189.8520` |
| **Dory 1.0-4B** (`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`) | nGPT unit-hypersphere I-R-O looped transformer | `2560` | `I8 + R20x2 + O8` (`56` layers) | `output_L28_pre` (pos `-1`) | `8` nGPT Output layers (`L28..L35`) | `1.0000` |

---

## 2. Preregistered Shared Elicitation Suite & Stage 0 Qualification

Before running any model, `PREREGISTRATION.json` froze a deterministic, root-disjoint suite (`receipts/elicitation_suite.json`, SHA-256 `f8c2af524e21ccf8e3fe03712afff25ef453c8679427e8f155cc82da9aa035f2`) of **`216` independent counterfactual roots (`432` prompts)** split strictly by unique root-level context tag into **`108` train / `36` dev / `72` held-out test roots** (`24` test roots per domain):

- **`CAL` (Calendars):** Cyclic days of week (`Z_7`, `7` classes) and months of year (`Z_12`, `12` classes) under deterministic `+1` / `+2` shifts wrapped in unique venue contexts (`"{ctx}: 1 day after Monday is Tuesday. {k} after {start} is"`). Matched counterfactual pairs change only `{start}` so `y_src != y_tgt`.
- **`TEMP` (Temporal Ordering):** 3-event transitive ordering chains over `{A, B, C, D}` with unique root event tags and randomized premise order (`"{ctx} ({ev1}/{ev2}): {P1}. {P2}. Earlier, {q1} or {q2}? Answer:"`). Counterfactual pairs strictly reverse the transitive order (`X < mid < Y` <-> `Y < mid < X`) while keeping the query string identical. *(Note: the deterministic pair-cycling schedule covered `{A, B, D}` symmetrically across `train`/`dev`/`test` with `C` acting as the transitive middle bridge, and `11/12` months in `CAL_month` train; unseen month `February` (`2` test prompts) had its train-only centroid reconstructed strictly via a train-fit `Z_12` cyclic Fourier ring basis with zero test peeking.)*
- **`ARITH` (Arithmetic):** Exact single-digit integer addition & subtraction (`"{ctx}: 2 + 3 = 5; 6 - 2 = 4; {a} {op} {b} = "`, answers `"1".."9"`). Matched counterfactual pairs change only the operands.

### Stage 0 Tokenizer & Stage 1 Live NPU Behavioral Qualification (`432` Prompts, `0.0 MiB` GPU VRAM)

Contextual single-token continuation (`encode(prompt + ans) == encode(prompt) + [tok_id]`) passed **`3,240 / 3,240` (`100.0%`)** checks across `BasilChatTokenizer`, Nanbeige SentencePiece, and Dory Tekken BPE. All prompts fit in `<= 30` tokens (`<= 32` single clean block in Basil; `17–29` tokens in zero-padding exact-length batches on Nanbeige and Dory).

| Model | NPU Extract Time | Overall Cand Acc (`Test`) | `CAL` Acc (`Day` / `Month`) | `TEMP` Acc | `ARITH` Acc | Full-Vocab Top-1 In-Domain Rate | Mean Gold-vs-CF Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Basil-1B** (`t=1.0` single-step) | `396.4 s` | `66.9%` (`65.3%`) | `68.8%` (`63.9%` / `73.6%`) | `31.9%` | **`100.0%`** | `99.3%` | `+4.010` |
| **Nanbeige 4.3-3B** | `133.2 s` | `77.5%` (`78.5%`) | `72.9%` (`80.6%` / `65.3%`) | `61.8%` | **`97.9%`** | `97.0%` | `+4.790` |
| **Dory 1.0-4B** | `159.0 s` | **`93.5%`** (`92.4%`) | **`94.4%`** (`91.7%` / `97.2%`) | **`86.1%`** | **`100.0%`** | `99.8%` | `+4.983` |

*Honest behavioral note:* At `t = 1.0` single-step uniform noise denoising without chain-of-thought, Basil-1B achieves `100.0%` on `ARITH` and `68.8%` on `CAL`, while its `TEMP` behavioral accuracy (`31.9%`) is weak (near 3-way chance `33.3%`), despite strong internal linear encoding of `TEMP` (`89.6%` probe accuracy at `loop_exit_3`).

---

## 3. Stage 2: Observational Held-Out Concept Geometry & Cross-Model Alignment

All alignment maps `T_{A->B}` (Whitened-PCA Orthogonal Procrustes, Ridge Regression, Reduced-Rank Regression) and all target concept decoders `f_B` were fitted **strictly on the `108` train roots (`216` prompts)**; map family and regularization hyperparameters were selected **strictly on the `36` dev roots (`72` prompts)** and frozen before evaluating the **`72` held-out test roots (`144` prompts)**.

### 3.1 Native Concept Geometry & Subspace Controls (Held-Out Test)

| Model (Primary Site) | Native Test Acc | Unsup `PCA-32` Acc | `Random-32` Mean (`Max`) | `CAL` Ring `R^2` (`Cyc Gap`) | `TEMP` Antisym `cos` (`Sign Acc`) | `ARITH` Linear `R^2` (`Spearman`) |
|---|---:|---:|---:|---:|---:|---:|
| **Basil-1B** (`loop_exit_3`) | **`85.4%`** | `66.0%` | `18.8%` (`20.1%`) | **`0.530`** (`+0.779`) | `+0.215` (`95.8%`) | **`+0.975`** (`+0.985`) |
| **Nanbeige 4.3-3B** (`loop1_L16_pre`) | `54.2%` | `33.3%` | `19.4%` (`19.4%`) | `0.302` (`+0.067`) | `+0.165` (`87.5%`) | `+0.303` (`+0.548`) |
| **Dory 1.0-4B** (`output_L28_pre`) | `69.4%` | `56.9%` | `21.7%` (`27.1%`) | **`0.489`** (`+0.485`) | **`+0.459`** (**`100.0%`**) | `+0.063` (`+0.473`) |

Every model strongly outperforms matched-dimension random subspaces (`+34.8 pp` to `+66.6 pp`). Notice that at `output_L28_pre`, Dory exhibits razor-sharp `CAL` (`91.7%` linear acc, `ring R^2 = 0.489`) and `TEMP` (`100.0%` linear acc, `100.0%` antisymmetric sign consistency) geometry, whereas `ARITH` is far less linearly crystallized (`R^2 = +0.063`, `16.7%` linear acc) compared to Basil's `loop_exit_3` (`R^2 = +0.975`).

### 3.2 All 6 Directed Cross-Model Alignment Pairs vs 32-Permutation Shuffled Control

![Observational Geometry and Controls](plots/fig1_observational_geometry_and_controls.svg)

| Directed Pair | Dev-Selected Map | Raw Test `CKA` / `RSA` | Native / Whitened `NMSE` (`Shuf wNMSE`) | Zero-Refit Test Acc (`CAL` / `TEMP` / `ARITH`) | `Shuf-32` Mean (`p95`) | Family Acc (`Proc` / `Ridge` / `RRR`) | Transported `CAL` Ring `R^2` / `TEMP` Asym / `ARITH` `R^2` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`basil -> dory`** | Ridge (`alpha=100`) | `0.848` / `0.701` | `0.458` / `0.694` (`1.916`) | **`81.2%`** (`83.3%` / `87.5%` / `72.9%`) | `21.9%` (`26.4%`) | `72.2%` / `81.2%` / `73.6%` | `0.545` / `+0.366` / `+0.926` |
| **`basil -> nanbeige`** | Ridge (`alpha=100`) | `0.793` / `0.661` | `0.706` / `1.306` (`2.256`) | **`80.6%`** (`85.4%` / `85.4%` / `70.8%`) | `21.3%` (`25.3%`) | `75.0%` / `80.6%` / `58.3%` | `0.453` / `+0.220` / `+0.967` |
| **`dory -> basil`** | Whitened Procrustes | `0.848` / `0.701` | `0.209` / `0.690` (`1.229`) | **`65.3%`** (`89.6%` / `91.7%` / `14.6%`) | `18.8%` (`21.8%`) | `65.3%` / `37.5%` / `36.8%` | `0.578` / `+0.398` / `+0.049` |
| **`dory -> nanbeige`** | Whitened Procrustes | `0.826` / `0.806` | `0.522` / `0.831` (`1.294`) | **`62.5%`** (`83.3%` / `85.4%` / `18.8%`) | `19.7%` (`22.5%`) | `62.5%` / `34.0%` / `34.0%` | `0.501` / `+0.105` / `+0.077` |
| **`nanbeige -> dory`** | Ridge (`alpha=100`) | `0.826` / `0.806` | `0.541` / `0.855` (`1.760`) | **`55.6%`** (`60.4%` / `83.3%` / `22.9%`) | `21.7%` (`27.1%`) | `46.5%` / `55.6%` / `52.1%` | `0.526` / `+0.392` / `+0.266` |
| **`nanbeige -> basil`** | Ridge (`alpha=100`) | `0.793` / `0.661` | `0.245` / `0.804` (`1.688`) | **`53.5%`** (`64.6%` / `77.1%` / `18.8%`) | `19.7%` (`24.3%`) | `45.1%` / `53.5%` / `50.7%` | `0.497` / `+0.259` / `+0.285` |

*Recurrent depth continuity:* Cross-model CKA peaks along matched late-recurrent / post-loop readouts (`basil final_norm <-> dory final_norm = 0.919`, `basil final_norm <-> nanbeige loop_exit_1 = 0.904`, `nanbeige loop_exit_1 <-> dory final_norm = 0.940`, `nanbeige loop_exit_0 <-> dory output_L28_pre = 0.922`), while Dory's unnormalized raw `loop_exit_0/1` shows lower raw CKA (`0.43–0.53`) until hypersphere L2-normalization at `output_L28_pre` (`0.826–0.848`), directly illustrating `PDG-01`'s coordinate-metric sensitivity! Notice also that **Whitened Orthogonal Procrustes strictly won on dev for BOTH `dory -> *` pairs** (`65.3%` vs `37.5%` Ridge; `62.5%` vs `34.0%` Ridge), because Dory's unit-radius coordinates (`R = 1.0`) require variance-equalized transport into high-radius targets (`R = 49.6`, `189.9`).

---

## 4. Stage 3: Live XDNA2 NPU Sphere-Preserving Cross-Model Causal Intervention Transfer

### 4.1 Deli-Slice Parity & Exact Physical Dose Receipts

Every intervention injected unit-normalized steering directions via `DeliHookBus` + `make_sphere_preserving_patch` (exact geodesic rotation `h' = R (cos(theta) h_hat + sin(theta) u_perp)`) upstream of `6–8` nonlinear transformer layers.

| Target Model `B` | Parity Check (4 Dev Roots: Full vs Deli-Slice) | Dev-Frozen `rho*` (`L2*`) | Max Rel L2 Delivery Err (11 Arms) | Max State Radius Drift `dR/R` | Live NPU Time |
|---|---|---:|---:|---:|---:|
| **Basil-1B** (`loop_exit_3`, 7 Coda layers) | `cos = 0.9999987`, `max_cand_err = 0.000000` (`PASS`) | `0.35` (`17.3479`) | `0.204%` | `0.002325` | `216.4 s` |
| **Nanbeige 4.3-3B** (`loop1_L16_pre`, 6 layers) | `cos = 0.9999812`, `max_cand_err = 0.000000` (`PASS`) | `0.50` (`94.9260`) | `0.112%` | `0.001343` | `72.0 s` |
| **Dory 1.0-4B** (`output_L28_pre`, 8 Output layers) | `cos = 0.9999993`, `max_cand_err = 0.000000` (`PASS`) | `0.20` (`0.2000`) | `0.195%` | `0.001903` | `110.1 s` |

### 4.2 Held-Out Test Live Causal Transfer vs Matched-L2 Controls (`72` Test Roots)

![Live Causal Transfer vs Matched-L2 Controls](plots/fig2_live_causal_transfer_vs_controls.svg)

| Target `B` | Arm (All at Identical Delivered L2 Dose) | Mean `Delta_margin` | Retention vs `Within` | Flip Rate | Clean Flip Rate | Top-1 In-Domain Rate |
|---|---|---:|---:|---:|---:|---:|
| **Dory 1.0-4B** (`L2=0.2000`) | `Within_dory->dory` (ceiling) | `+8.594` | `100.0%` | `66.7%` | `63.9%` | `95.8%` |
| **Dory 1.0-4B** | **`Transfer_basil->dory`** | **`+8.618`** | **`100.3%`** | **`66.7%`** | **`63.9%`** | `94.4%` |
| **Dory 1.0-4B** | **`Transfer_nanbeige->dory`** | **`+8.544`** | **`99.4%`** | **`65.3%`** | **`62.5%`** | `94.4%` |
| **Dory 1.0-4B** | `Shuffled_basil->dory` / `Shuffled_nanbeige->dory` | `+2.146` / `+1.504` | — | `15.3%` / `9.7%` | `15.3%` / `1.4%` | `76.4%` / `45.8%` |
| **Dory 1.0-4B** | `PCA_nuisance` / `Random_sham_0..4` mean | `+3.029` / `+0.824` | — | `0.0%` / `4.7%` | `0.0%` / `4.7%` | `66.7%` / `99.2%` |
| **Nanbeige 4.3-3B** (`L2=94.93`) | `Within_nanbeige->nanbeige` (ceiling) | `+1.471` | `100.0%` | `19.4%` | `16.7%` | `93.1%` |
| **Nanbeige 4.3-3B** | **`Transfer_basil->nanbeige`** | **`+1.467`** | **`99.7%`** | **`19.4%`** | **`16.7%`** | `93.1%` |
| **Nanbeige 4.3-3B** | **`Transfer_dory->nanbeige`** | **`+1.541`** | **`104.7%`** | `11.1%` | `8.3%` | `94.4%` |
| **Nanbeige 4.3-3B** | `Shuffled_basil->nb` / `Shuffled_dory->nb` | `+0.926` / `+1.244` | — | `8.3%` / `6.9%` | `5.6%` / `6.9%` | `84.7%` / `79.2%` |
| **Nanbeige 4.3-3B** | `PCA_nuisance` / `Random_sham_0..4` mean | `+0.997` / `+0.173` | — | `4.2%` / `4.2%` | `4.2%` / `3.3%` | `94.4%` / `94.7%` |
| **Basil-1B** (`L2=17.35`) | `Within_basil->basil` (ceiling) | `+0.632` | `100.0%` | `11.1%` | `11.1%` | `98.6%` |
| **Basil-1B** | `Transfer_dory->basil` | `+0.659` | `104.3%` | `16.7%` | `16.7%` | `97.2%` |
| **Basil-1B** | `Transfer_nanbeige->basil` | `+0.620` | `98.1%` | `12.5%` | `12.5%` | `98.6%` |
| **Basil-1B** | `Shuffled_dory->b` / `Shuffled_nb->b` | `+0.422` / `+0.436` | — | `19.4%` / `15.3%` | `18.1%` / `15.3%` | `98.6%` / `98.6%` |
| **Basil-1B** | `PCA_nuisance` / `Random_sham_0..4` mean | `+0.708` / `+0.347` | — | `19.4%` / `16.9%` | `19.4%` / `15.0%` | `100.0%` / `96.9%` |

### 4.3 Per-Domain Breakdown (`24` Held-Out Test Roots per Domain)

![Domain Breakdown and EvalMath Audit](plots/fig3_domain_breakdown_and_evalmath.svg)

| Directed Pair | `CAL` Transfer `dM` / Flip (`Shuf` / `PCA` / `Rand`) | `TEMP` Transfer `dM` / Flip (`Shuf` / `PCA` / `Rand`) | `ARITH` Transfer `dM` / Flip (`Shuf` / `PCA` / `Rand`) |
|---|---|---|---|
| **`basil -> dory`** | **`+14.891` / `91.7%`** (`+3.29` / `+3.26` / `+2.27`) | **`+8.048` / `100.0%`** (`+1.07` / `-0.47` / `-0.31`) | `+2.916` / `8.3%` (`+2.08` / `+6.30` / `+0.51`) |
| **`nanbeige -> dory`** | **`+14.894` / `91.7%`** (`+2.52` / `+3.26` / `+2.27`) | **`+8.016` / `100.0%`** (`-0.01` / `-0.47` / `-0.31`) | `+2.723` / `4.2%` (`+2.00` / `+6.30` / `+0.51`) |
| **`basil -> nanbeige`** | **`+2.458` / `20.8%`** (`+0.79` / `+1.49` / `+0.27`) | **`+1.115` / `37.5%`** (`-0.58` / `-0.10` / `-0.02`) | `+0.828` / `0.0%` (`+2.57` / `+1.60` / `+0.27`) |
| **`dory -> nanbeige`** | **`+2.919` / `20.8%`** (`+0.58` / `+1.49` / `+0.27`) | `+0.844` / `12.5%` (`-0.76` / `-0.10` / `-0.02`) | `+0.859` / `0.0%` (`+3.90` / `+1.60` / `+0.27`) |
| **`dory -> basil`** | `+1.326` / `4.2%` (`+0.20` / `+0.43` / `+0.38`) | `-0.148` / `45.8%` (`+0.12` / `+0.03` / `+0.07`) | `+0.801` / `0.0%` (`+0.94` / `+1.67` / `+0.60`) |
| **`nanbeige -> basil`** | `+1.279` / `4.2%` (`+0.50` / `+0.43` / `+0.38`) | `-0.279` / `33.3%` (`+0.11` / `+0.03` / `+0.07`) | `+0.859` / `0.0%` (`+0.70` / `+1.67` / `+0.60`) |

**Why did `ARITH` fail causally across all three targets while `CAL` and `TEMP` hit `91.7%–100.0%` flips on Dory?**
1. In Stage 1, `ARITH` starts with a massive baseline margin (`+7.51` on Dory, `+9.10` on Nanbeige, `+8.19` on Basil) — `2×–12×` larger than `TEMP` (`+0.63` on Dory).
2. In Stage 2, at the pre-coda sites of Dory (`output_L28_pre`) and Nanbeige (`loop1_L16_pre`), `ARITH` digit classes have weak linear separability (`16.7%` / `22.9%` native test probe accuracy) compared to `CAL` (`91.7%`) and `TEMP` (`100.0%`), meaning `ARITH` answer commitment happens deeper inside the coda / output block rather than at the recurrent exit.
3. Consequently, `PCA_nuisance` passively erodes the huge `+7.51` baseline `ARITH` margin toward zero (`+6.30` apparent `Delta_margin` with `0.0%` flips!), proving why reporting **both `Delta_margin` AND exact counterfactual flip rates against matched-L2 `PCA_nuisance` controls** is indispensable.

---

## 5. Stage 4: Paired Statistical Inference & Unmodified EvalMath (`bc45006d`)

All `15` unmodified `EvalMath preflight.py --strict --report` runs (`blob SHA-1 = bc45006d675378ab963aae42dd3270939e25e150`, `n = 72` independent test roots, `95%/95%` order-statistic rank `= 72/72`, `8` live-NPU matched-L2 shams per root) are archived under `receipts/evalmath/`:

| Contrast (`72` Independent Roots) | EvalMath Gate | EvalMath Verdict | Mean Pilot Effect | 95/95 Variation Floor | `confirmation_authorized` |
|---|---|---|---:|---:|---|
| `transfer_basil_to_dory__bounded_margin` | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.5403` | `1.0000` | `false` |
| `transfer_basil_to_dory__flip_gain` | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.6059` | `1.0000` | `false` |
| `transfer_nanbeige_to_dory__bounded_margin` | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.5318` | `1.0000` | `false` |
| `transfer_nanbeige_to_dory__flip_gain` | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.5920` | `1.0000` | `false` |
| `transfer_basil_to_nanbeige__bounded_margin` | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.1900` | `0.9999` | `false` |
| `transfer_basil_to_nanbeige__flip_gain` | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.1441` | `1.0000` | `false` |
| `transfer_dory_to_nanbeige__bounded_margin` | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.1960` | `0.9999` | `false` |
| `transfer_dory_to_nanbeige__flip_gain` | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.0608` | `1.0000` | `false` |
| `transfer_dory_to_basil__bounded_margin` | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.0578` | `0.6074` | `false` |
| `transfer_dory_to_basil__flip_gain` | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | `-0.0069` | `1.0000` | `false` |
| `transfer_nanbeige_to_basil__bounded_margin` | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.0478` | `0.6074` | `false` |
| `transfer_nanbeige_to_basil__flip_gain` | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | `-0.0486` | `1.0000` | `false` |
| `within_{basil,nanbeige,dory}__bounded_margin` | `BLOCKED` (3/3) | `TARGET_BELOW_EFFECT_FLOOR` | `+0.0506` / `+0.1913` / `+0.5423` | `0.6074` / `0.9999` / `1.0000` | `false` |

Because a single counterfactual prompt root yields a single binary flip (`0/1`) and `PCA_nuisance`/`Shuffled` induce occasional single-root spikes on `ARITH`, the `72/72` worst-root-worst-of-8-shams upper tolerance bound saturates at `1.0000`, blocking even the `Within_dory->dory` positive control ceiling. Resolving EvalMath's strict worst-root sham gate in future confirmation work requires averaging multiple counterfactual plays per independent root (e.g., `>= 16` plays/root across a single crystallized domain such as `CAL` or `TEMP`) to suppress single-play sham granularity.

---

## 6. Reproducibility & Verification

All code, preregistration, receipts, deterministic SVG plots, and verification tests live in `research/nk-spiral-06a/`:
- `PREREGISTRATION.json` — frozen protocol & suite digest
- `src/dataset.py` — deterministic root-disjoint suite generator & 3-tokenizer single-token verifier
- `src/npu_extract.py` — Stage 1 live AMD XDNA2 NPU observational extraction (`0.0 MiB` GPU VRAM)
- `src/alignment_analysis.py` — Stage 2 train-only cross-model alignment, geometry & 3 controls
- `src/npu_intervene.py` — Stage 3 live AMD XDNA2 NPU sphere-preserving causal interventions & deli-slice parity audit
- `src/evalmath_and_stats.py` — Stage 4 paired root statistics & unmodified `EvalMath preflight.py --strict --report`
- `src/make_plots.py` — deterministic SVG plot generator
- `tests/test_nk_spiral_06a.py` — full verification suite (preregistration, hardware, parity, dose/radius audit, EvalMath, LF/path hygiene, SHA256SUMS)
- `SHA256SUMS` — cryptographic manifest of all committed artifacts
