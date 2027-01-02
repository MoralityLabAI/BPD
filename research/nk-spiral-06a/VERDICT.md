# NK-SPIRAL-06A Verdict — Platonic Cross-Model BPD Manifold Continuity Across Basil-1B, Nanbeige 4.3-3B, and Dory 1.0-4B

- **Verdict Code:** `ASYMMETRIC_PLATONIC_CAUSAL_CONTINUITY_STRONG_INTO_NGPT_MODERATE_INTO_NANBEIGE_NULL_INTO_BASIL`
- **Experiment ID:** `NK-SPIRAL-06A-PLATONIC-CROSS-MODEL-BPD-MANIFOLD-CONTINUITY`
- **Models & Hardware (100% NPU-First):** Frozen `Rhine-AI/basil-1b` (`DUO` block-diffusion DiT `P2 R5^4 C7`, `D=2048`), `Nanbeige/Nanbeige4.3-3B` (2-loop GQA transformer `R22x2`, `D=3072`), and `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` (nGPT hypersphere I-R-O looped transformer `I8 R20x2 O8`, `D=2560`), executed live on AMD Ryzen AI XDNA2 NPU (`aie2p`, `mm_rtm2_glu.xclbin`) with **`0.0 MiB` discrete GPU VRAM**, `cuda_initialized = false`, `$0.00` paid compute.
- **Preregistered Root-Disjoint Suite:** `216` independent counterfactual roots (`432` prompts: `108` train / `36` dev / `72` held-out test) across Calendars (`CAL`: cyclic `Z_7` days & `Z_12` months), Temporal Ordering (`TEMP`: 3-event transitive chains with exact order-flipped counterfactuals), and Arithmetic (`ARITH`: single-digit addition/subtraction `1..9`). Verified `3,240/3,240` (`100%`) single-token contextual continuation across all three tokenizers and zero context overlap across splits. **Sealed cohorts touched = `0`.**
- **Deli-Slice Parity & Physical Dose Audit:** `12/12` full-forward vs deli-sliced downstream replay checks passed (`min_full_vocab_logit_cos = 0.9999812–0.9999993`, `max_candidate_logit_abs_err = 0.000000`). Across all `2,376` live test interventions (`3` target models × `11` arms × `72` roots), exact sphere-preserving tangent rotation preserved state radius within `radius_rel_change_max <= 0.002325` and matched requested chordal L2 dose within `<= 0.19%` relative error.
- **Governance & EvalMath (`bc45006d`):** `confirmation_authorized = false` · `production_safety_claim = false` · `EvalMath --strict` = `0/15` `READY_FOR_REVIEW` (`15/15` `BLOCKED`; see Section 4).

---

## 1. Headline Scientific Finding: Symmetric Observational Alignment, Strongly Asymmetric Causal Transfer

Across three architecturally distinct looped model families (discrete block-diffusion DiT, standard RMSNorm 2-loop autoregressive GQA, and unit-hypersphere nGPT I-R-O), **observational cross-model alignment is strong and nearly symmetric across all 6 directed pairs (`CKA = 0.793–0.848`, `RSA = 0.661–0.806`, zero-refit transported concept decoding `53.5%–81.2%` vs `18.8%–21.9%` shuffled-32 control)**, whereas **live sphere-preserving causal intervention transfer is strongly governed by both target receiver geometry and concept domain crystallization**:

1. **Strong, near-ceiling causal transfer into `Dory 1.0-4B` (nGPT hypersphere `output_L28_pre`, `R = 1.000`, `L2 = 0.2000`, 8 nonlinear Output layers):**
   - **`basil -> dory` (1B DUO diffusion -> 4B nGPT):** `Delta_margin = +8.618` (**`100.3%`** of Dory's native `Within` ceiling `+8.594`), `flip = 66.7%`, `clean_flip = 63.9%` (`+6.472` over `Shuffled`, `63W/9L`, `p = 4.18e-11`; `+5.589` over `PCA_nuisance`, `p = 2.08e-4`; `+7.794` over `Random-5`, `p = 1.55e-9`). On **`TEMP` (`24` test roots): `100.0%` (`24/24`) clean counterfactual flips** (`dM = +8.048` vs `-0.466` PCA / `-0.308` random); on **`CAL` (`24` test roots): `91.7%` (`22/24`) flips (`83.3%` clean, `dM = +14.891`)**.
   - **`nanbeige -> dory` (3B 2-loop GQA -> 4B nGPT):** `Delta_margin = +8.544` (**`99.4%`** retention), `flip = 65.3%`, `clean_flip = 62.5%` (`+7.041` over `Shuffled`, `60W/12L`, `p = 8.06e-9`; `+5.515` over `PCA_nuisance`, `p = 1.29e-3`; `+7.720` over `Random-5`, `p = 1.55e-9`). On **`TEMP`: `100.0%` (`24/24`) clean flips**; on **`CAL`: `91.7%` (`22/24`) flips**.
2. **Moderate, statistically significant causal transfer into `Nanbeige 4.3-3B` (`loop1_L16_pre`, `R = 189.9`, `L2 = 94.93`, 6 nonlinear layers):**
   - **`basil -> nanbeige`:** `Delta_margin = +1.467` (**`99.7%`** of Nanbeige's native ceiling `+1.471`), `flip = 19.4%` (`clean = 16.7%`) vs `Shuffled` (`+0.926`, `8.3%`, `47W/22L`, `p = 3.54e-3`), `PCA_nuisance` (`+0.997`, `4.2%`), `Random-5` (`+0.173`, `4.2%`, `56W/15L`, `p = 1.04e-6`).
   - **`dory -> nanbeige`:** `Delta_margin = +1.541` (**`104.7%`** retention), `flip = 11.1%` vs `Random-5` (`p = 3.75e-6`), marginally above `Shuffled` (`+0.297`, `p = 0.0533`).
3. **Honest causal null into `Basil-1B` (`loop_exit_3`, `R = 49.6`, `L2 = 17.35`, 7 Coda layers at `t = 1.0`):**
   - Despite strong observational alignment (`dory -> basil` `CKA = 0.848`, zero-refit decoding `65.3%` vs `18.8%` shuffled), Basil's own `Within_basil->basil` ceiling at `loop_exit_3` is weak (`dM = +0.632`, `flip = 11.1%`). Neither `dory -> basil` (`+0.659`, `16.7%` flip, `p = 0.72` vs shuffled, `-0.049` vs PCA) nor `nanbeige -> basil` (`+0.620`, `12.5%` flip, `p = 1.00` vs shuffled, `-0.089` vs PCA) separates cleanly from matched-L2 controls (`PCA_nuisance` `dM = +0.708`, `flip = 19.4%`; `Random-5` `dM = +0.347`, `flip = 16.9%`). Only `CAL` shows modest positive margin separation (`+1.28–1.33` vs `+0.20–0.50` controls).
4. **Honest domain-level failure on `ARITH` causal steering across all three targets:**
   - Although all three models solve `ARITH` at `97.9%–100.0%` baseline accuracy (and Basil linearly encodes integer value at `R^2 = 0.975`), centroid-difference causal transfer fails to flip `ARITH` on all 6 directed pairs (`0.0%` flips on Basil & Nanbeige, `4.2%–8.3%` on Dory), and `PCA_nuisance` causes larger passive margin erosion (`+6.298` on Dory, `+1.671` on Basil) without causing target flips (`0.0%`). At the tested pre-coda sites, `CAL` and `TEMP` are linearly steerable whereas `ARITH` is not.
5. **Donor-receiver dissociation (`Basil-1B` as strong donor / poor receiver):**
   - Even on `TEMP`, where Basil-1B's own `t = 1.0` behavioral accuracy is only `31.9%`, its `loop_exit_3` representation achieves `89.6%` linear decodability and drives **`100.0%` (`24/24`) clean counterfactual flips** when transported into Dory 1.0-4B (`basil -> dory`).

---

## 2. Complete 6-Directed-Pair Summary Table (72 Held-Out Test Roots)

| Directed Pair | Obs CKA / RSA | Zero-Refit Acc (vs Shuf-32) | Live NPU `Delta_margin` (Within Ceiling) | Retention | Flip / Clean Flip | Controls Flip (`Shuf` / `PCA` / `Rand5`) | Paired vs `Shuf` (`p`) | Paired vs `Rand5` (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`basil -> dory`** | `0.848` / `0.701` | **`81.2%`** (`21.9%`) | **`+8.618`** (`+8.594`) | **`100.3%`** | **`66.7%` / `63.9%`** | `15.3%` / `0.0%` / `4.7%` | `+6.472` (`4.18e-11`) | `+7.794` (`1.55e-09`) |
| **`nanbeige -> dory`** | `0.826` / `0.806` | **`55.6%`** (`21.7%`) | **`+8.544`** (`+8.594`) | **`99.4%`** | **`65.3%` / `62.5%`** | `9.7%` / `0.0%` / `4.7%` | `+7.041` (`8.06e-09`) | `+7.720` (`1.55e-09`) |
| **`basil -> nanbeige`** | `0.793` / `0.661` | **`80.6%`** (`21.3%`) | **`+1.467`** (`+1.471`) | **`99.7%`** | **`19.4%` / `16.7%`** | `8.3%` / `4.2%` / `4.2%` | `+0.541` (`3.54e-03`) | `+1.294` (`1.04e-06`) |
| **`dory -> nanbeige`** | `0.826` / `0.806` | **`62.5%`** (`19.7%`) | **`+1.541`** (`+1.471`) | **`104.7%`** | `11.1%` / `8.3%` | `6.9%` / `4.2%` / `4.2%` | `+0.297` (`5.33e-02`) | `+1.368` (`3.75e-06`) |
| **`dory -> basil`** | `0.848` / `0.701` | **`65.3%`** (`18.8%`) | `+0.659` (`+0.632`) | `104.3%` | `16.7%` / `16.7%` | `19.4%` / `19.4%` / `16.9%` | `+0.237` (`7.24e-01`) | `+0.312` (`2.89e-01`) |
| **`nanbeige -> basil`** | `0.793` / `0.661` | **`53.5%`** (`19.7%`) | `+0.620` (`+0.632`) | `98.1%` | `12.5%` / `12.5%` | `15.3%` / `19.4%` / `16.9%` | `+0.184` (`1.00e+00`) | `+0.273` (`7.64e-02`) |

---

## 3. Architectural Takeaway for Nietzsche's Key & BPD

Observational Platonic geometry (`CKA > 0.79`, zero-refit linear concept decoding `2.5×–3.8×` above shuffled controls across all 6 pairs) is **necessary but not sufficient** for behavioral causal transfer. Confirming `PDG-01` and `NK-GDL-01`, live causal transfer requires BOTH (i) shared relational geometry and (ii) a dynamically receptive target manifold (`Dory 1.0-4B`'s unit-hypersphere nGPT Output block vs `Basil-1B`'s single-step `t=1.0` diffusion Coda).

---

## 4. Unmodified `EvalMath --strict` (`bc45006d`) Audit Status (`0/15` `READY_FOR_REVIEW`)

All `15/15` unmodified `EvalMath preflight.py --strict --report` runs over the `72` independent held-out roots (`order_statistic_rank = 72/72` for the 95%/95% upper sham quantile) return **`BLOCKED`** (`confirmation_authorized = false`, `production_safety_claim = false`):
- `basil -> dory` (`mean_pilot_effect = +0.5403` bounded margin / `+0.6059` flip gain) and `nanbeige -> dory` (`+0.5318` / `+0.5920`) produce large, highly significant paired gains, yet return `TARGET_BELOW_EFFECT_FLOOR` because the worst single-root sham across all 8 matched-L2 sham arms (including `Shuffled` single-root flips and `PCA_nuisance` margin erosion on `ARITH`) sets the 72/72 order-statistic floor to `1.0000` (`0.9999` on Nanbeige, `0.6074` on Basil).
- `nanbeige -> basil` (`flip_gain = -0.0486`) and `dory -> basil` (`flip_gain = -0.0069`) return `NO_POSITIVE_PILOT_SIGNAL`, independently corroborating the causal null on Basil-1B.
- All 15 input and preflight receipts are preserved verbatim under `receipts/evalmath/`.
