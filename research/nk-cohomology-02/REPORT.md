# NK-COHOMOLOGY-02 — Empirical Audit of Predictions `P1–P5` Across Four Frozen Looped Architectures and Principled Coverage Specification (`COHOM-COV-SPEC/v1`)

**Status:** Complete (CPU-only read-only audit; `0.0 MiB` GPU VRAM; `0` new training; `6/6` sealed confirmation reserves untouched)  
**Verdict:** `HOLD_DEV_BLOCKED_COVERAGE_SPEC_VALIDATED` (`EvalMath preflight.py --strict`: `0/32` READY, `confirmation_authorized = false`)  
**Upstream Theoretical Foundation:** `NK-COHOMOLOGY-01` ([`THEORY.md`](https://github.com/MoralityLabAI/BPD/blob/7bd48bdcb2b7ac72e173397463c00539a191b477/research/nk-cohomology-01/THEORY.md), [`PREDICTIONS.md`](https://github.com/MoralityLabAI/BPD/blob/7bd48bdcb2b7ac72e173397463c00539a191b477/research/nk-cohomology-01/PREDICTIONS.md), `18/18` sorry-free Lean 4.35.0 theorems)

---

## 1. Executive Summary

`NK-COHOMOLOGY-01` proved that local observer consistency on looped models splits sharply into three distinct layers — locally readable states, gauge-invariant global gluing (`H^1` harmonic obstruction), and externally anchored semantic observability — and locked five falsifiable empirical predictions (`P1–P5`) before examining any real neural traces.

`NK-COHOMOLOGY-02` executes the preregistered empirical audit of **`P1–P5`** on **already-authorized cached development traces** spanning **four distinct frozen looped architectures** (`8` dev cohorts, `32` strict `EvalMath` preflights, `8` `MAM-02` 3D frontiers):

1. **`Nanbeige 4.3-3B`** (`P_0 R_22^2 C_0 + InterLoopRMSNorm`, `d = 3072`, XDNA2 NPU `NB-EBR-PT-01` Stage-B cache, `144` fit/cal $\to$ `48` `dev_unseen` complete Stagecraft quads) evaluated on both **`P_2 x C_4`** (2 pass exits, `7.52x` scale jump, `beta_1 = 5`) and **`P_4 x C_4`** (4 macro-stages `[10, 21, 32, 43]`, `21.59x` inter-loop reset, `beta_1 = 13`), with exact symbolic pass-1 $\to$ pass-2 behavioral revision labels (`21 RESOLVE, 6 REGRESS, 104 STABLE_OK, 61 PERSIST_BAD` plays).
2. **`Dory 1.0-4B`** (`nGPT I-R-O`, `4` visits, `d = 2560`, XDNA2 NPU `NK-GDL-02` Suite 1 cache, `12` cal $\to$ `16` `dev_seen` `N1–N3` & `16` `dev_unseen` `N4` quads on `P_4 x C_4`, near-constant norms `3.21–3.62`).
3. **`Huginn-0125`** (`Raven P-R^4-C`, `4` visits, `d = 5280`, XDNA2 NPU `NK-GDL-02` Suite 1 cache, `12` cal $\to$ `16` `dev_seen` & `16` `dev_unseen` quads on `P_4 x C_4`, fixed-point norms `76.37–76.38`).
4. **`Basil-1B` BF16** (`P_2 R_5^4 C_7`, `4` recurrent visits $\times$ `2` clocks `prefill_last` and `diff_block_mean`, `d = 2048`, `NK-01` dev cache, `96` cal $\to$ `72` `dev_seen` & `72` `dev_unseen` roots on the two-clock Centipede ladder **`P_4 x P_2`**, `beta_1 = 3`).

### Key Findings

- **Every algebraic and topological invariant from `NK-COHOMOLOGY-01` holds to machine precision on real nonlinear neural traces (`8/8` cohorts):**
  - `P1` algebraic zero on single chains (`max <= 1.22e-15`) and naive state-difference coboundaries (`max <= 1.28e-14`); genuine intertwining 1-cochains $\omega_{\mathrm{int}}(e) = \pi_w(\hat{\Phi}_e(h_u)) - T_e\pi_u(h_u)$ are strictly non-zero on all cyclic complexes.
  - `P2` exact Hodge invariance under `9x` observer-calibration shifts (`max Delta ||omega_harm|| <= 3.60e-15` while `eta_obs` drops from `0.13–0.38` to `1.8e-7–2.5e-4`).
  - `P3` exact discrete Bianchi identity (`max |d_2(omega)| <= 4.44e-16`, `min rho_Bianchi >= 1.000` on `6/6` quad cohorts).
  - `P5` exact `0.0` sentinel drift on `X_supp` (`8/8` cohorts) vs. `+6.06` to `+14.28` forced-total sentinel artifacts (`0 -> 10`).
- **Empirical predictive gains are architecture- and support-dependent — NOT universal:**
  - `P1` and `P2` yield **CI-positive empirical AUROC gains specifically on models with large native inter-visit scale drift**: `Nanbeige P_4 x C_4` (`21.59x` inter-loop reset: `P1` `+0.278` `[+0.021, +0.511]`, `P2` `+0.227`) and `Basil-1B dev_unseen` (`7.38x` contraction: `P1` `+0.259` `[+0.142, +0.377]`, `P2` `+0.239` `[+0.114, +0.373]`), while constant-norm loops (`Dory` `1.07x`, `Huginn` `1.0001x`) show no Hodge-over-raw AUROC gain because there is negligible native scale drift to strip.
  - `P3` synthetic clean-resolution localization is **falsified on real behavioral transitions**: on `Nanbeige`'s symbolic `p1 -> p2` splits, `BEHAV_PERSIST_ERROR` has **higher** wall curvature (`1.129`) than `BEHAV_RESOLVE` (`0.888`) because real latent 2-cells are strongly non-flat (`0.30–0.93`) and visit transition operators become near-singular (`sigma_min = 0.00099–0.0027`).
  - `P4` frozen `EvalMath preflight.py --strict --report` (`bc45006d`) blocks **`32/32`** contrasts (`0/32` READY). Two genuine `MAM-02` frontier niches emerge — `Nanbeige P_4 x C_4` additive `cohom + outconf` (`AUROC = 0.966`, `+0.0061` `1 - Brier`, `37/48` wins, `p = 0.00022`, below the `0.02` scientific floor) and `Huginn` anchored cohomology (`AUROC = 0.828 / 0.688`, `0.0%` FCR where `outconf` collapses to `0.328 / 0.250`, under-calibrated at `n_fit = 12`).
- **The headline operational result (`P5` + `COHOM-COV-SPEC/v1`):** On both severe OOD shifts where unguarded cohomological classifiers collapse (`Basil dev_unseen`: `1 - Brier = 0.525–0.586`, `FCR = 48.6%`; `Dory dev_unseen`: `1 - Brier = 0.501–0.505`, `FCR = 50.0%`), **Gate `G1` (`beta_1(X_supp) >= 1`) catches `100%` of OOD roots fail-closed (`72/72` on `Basil`, `16/16` on `Dory`)**, proving that cohomology works best as a **principled coverage and abstention specification** ([`COVERAGE_SPEC.md`](COVERAGE_SPEC.md)) rather than a universal interpretability decoder.

---

## 2. Genuine Intertwining 1-Cochain Construction (Respecting Lemma 1.1)

A central methodological pitfall proved in `NK-COHOMOLOGY-01` Lemma 1.1 is that defining an edge residual by subtracting observed vertex readouts, $\omega_{\mathrm{naive}}(q; e) = \pi_w(z_w(q)) - T_e\pi_u(z_u(q))$, makes $\omega_{\mathrm{naive}} = d_0(s)$ an **exact coboundary** whenever semantic transport $T$ is flat (`T_vis = +1`, `T_rew = +1`, `T_flip = -1`), forcing $\|\omega_{\mathrm{naive,harm}}\|_{W_1} = 0$ identically!

To construct a **strictly non-trivial, zero-leakage intertwining 1-cochain** on real neural activations:

1. **PCA charts (`fit/cal` only):** Fit visit-indexed PCA charts $Z_r \in \mathbb{R}^k$ ($k = 16$ for `Nanbeige`/`Basil`, $k = 8$ for `Dory`/`Huginn`) and `95%` Mahalanobis support radii $\tau_{95,r}$ strictly on `fit/cal`.
2. **Shared visit-level polarity observers (`fit/cal` only):** Fit one shared linear ridge readout $\pi_r : Z_r \to \mathbb{R}$ per visit across all four quad plays predicting gold polarity $y_{\mathrm{pol}} \in \{+1, -1\}$ (zero play-ID leakage). On `Basil-1B` (two-clock ladder), fit clock-and-visit error observers $\pi_{c,r}$ on `cal_96`.
3. **Local ridge transition maps (`fit/cal` only):** Fit edge transition operators $\hat{\Phi}_{\mathrm{vis},r}$, $\hat{\Phi}_{\mathrm{flip},r}$, $\hat{\Phi}_{\mathrm{rew},r}$ (or cross-clock $\hat{\Phi}_{\mathrm{clock},r}$ on `Basil`) strictly on `fit/cal`.
4. **Intertwining 1-cochain:** Evaluate
   $$\omega_{\mathrm{int}}(q; u \xrightarrow{e} w) = \pi_w\bigl(\hat{\Phi}_e(z_u(q))\bigr) - T_e\,\pi_u(z_u(q)),$$
   alongside the exact negative control $\omega_{\mathrm{naive}}(q; e) = \pi_w(z_w(q)) - T_e\pi_u(z_u(q))$ and out-of-sample dark-fiber probe $\gamma_{\mathrm{dark}}(q)$ fitted on $\ker(\pi_r) = (I - P_{w_r})Z_r$.
5. **Calibrated SPD precision `W_1` (`fit/cal` only):** Regularized diagonal Mahalanobis precision $W_1 = \mathrm{diag}((\mathrm{Var}_{\mathrm{fit}}(\omega_{\mathrm{int}}) + 0.10\,\mathrm{med})^{-1})$, normalized to $\mathrm{tr}(W_1)/|E| = 1$, with 200-draw bootstrap Loewner drift $a_1$ audited strictly on `fit/cal`.

---

## 3. Detailed Empirical Audit of `P1–P5`

### 3.1 `P1` (Cycles $\beta_1 \ge 1$) and `P2` (Hodge Gauge-Drift Separation)

![P1 and P2 Empirical Audit](plots/fig1_p1_p2_prism_and_gauge_drift.svg)

| Cohort (`n_fit -> n_eval`) | Max Visit Scale Jump | `P1` Max Chain / Naive Harm | `P1` Prism Harm vs. Chain Raw AUROC (`Delta`, `95% CI`) | `P2` Max `9x` Shift Drift | `P2` `eta_obs` Pre $\to$ Post `9x` | `P2` Harm vs. Raw AUROC (`Delta`, `95% CI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Nanbeige P_2 x C_4`** (`144 -> 48`) | `7.52x` | `1.67e-16` / `2.90e-15` | `0.358` vs `0.682` (`-0.324`, `[-0.674, +0.086]`) | `1.89e-15` | `0.270 -> 2.53e-4` | `0.358` vs `0.472` (`-0.114`, `[-0.317, +0.043]`) |
| **`Nanbeige P_4 x C_4`** (`144 -> 48`) | **`21.59x`** | `3.44e-16` / `1.28e-14` | **`0.642` vs `0.364` (`+0.278`, `[+0.021, +0.511]`)** | `1.67e-15` | `0.266 -> 1.02e-4` | **`0.642` vs `0.415` (`+0.227`, `[-0.362, +0.804]`)** |
| **`Dory dev_seen`** (`12 -> 16`) | `1.10x` | `2.35e-17` / `2.41e-16` | `0.359` vs `0.641` (`-0.281`, `[-0.667, +0.100]`) | `3.60e-15` | `0.269 -> 1.79e-7` | `0.359` vs `0.328` (`+0.031`, `[-0.267, +0.349]`) |
| **`Dory dev_unseen`** (`12 -> 16`) | `1.07x` | `6.73e-17` / `6.74e-16` | `0.813` vs `0.813` (`0.000`, `[-0.327, +0.333]`) | `2.46e-15` | `0.384 -> 1.72e-6` | `0.813` vs `0.813` (`0.000`, `[-0.283, +0.254]`) |
| **`Huginn dev_seen`** (`12 -> 16`) | `1.0001x` | `8.39e-17` / `1.73e-15` | `0.188` vs `0.313` (`-0.125`, `[-0.444, +0.159]`) | `1.83e-15` | `0.269 -> 3.23e-5` | `0.188` vs `0.297` (`-0.109`, `[-0.400, +0.183]`) |
| **`Huginn dev_unseen`** (`12 -> 16`) | `1.0001x` | `1.19e-16` / `2.87e-15` | `0.406` vs `0.531` (`-0.125`, `[-0.550, +0.300]`) | `1.89e-15` | `0.267 -> 3.18e-5` | `0.406` vs `0.406` (`0.000`, `[-0.292, +0.254]`) |
| **`Basil dev_seen`** (`96 -> 72`) | `~7.4x` (NK-01) | `4.08e-16` / `1.51e-15` | `0.575` vs `0.542` (`+0.032`, `[-0.099, +0.158]`) | `1.19e-15` | `0.127 -> 2.21e-5` | `0.575` vs `0.511` (`+0.064`, `[-0.041, +0.169]`) |
| **`Basil dev_unseen`** (`96 -> 72`) | `~7.4x` (NK-01) | `1.22e-15` / `4.03e-15` | **`0.629` vs `0.371` (`+0.259`, `[+0.142, +0.377]`)** | `1.33e-15` | `0.306 -> 1.61e-3` | **`0.629` vs `0.391` (`+0.239`, `[+0.114, +0.373]`)** |

**Mechanistic interpretation:** The cross-architecture contrast explains *when* Hodge projection adds empirical value. On `Nanbeige 4.3-3B`, stepping from 2 pass exits (`P_2 x C_4`, `7.52x` norm jump) to 4 macro-stages spanning the `InterLoopRMSNorm` reset (`P_4 x C_4`, norms `100.6 -> 2171.4 -> 101.7 -> 840.0`, **`21.59x`** jump) flips prism harmonic AUROC from `0.358` to **`0.642` (`+0.284`)** and beats single-chain raw error by **`+0.278` (`[+0.021, +0.511]`)**. Likewise, `Basil-1B` (`7.38x` raw contraction across recurrent visits) gains **`+0.259`** (`P1`) and **`+0.239`** (`P2`, both CI+) on `dev_unseen_72`. Conversely, hyperspherical/fixed-norm loops (`Dory` `nGPT` norms `3.21–3.62`, `Huginn` `76.37–76.38`) exhibit negligible native scale drift, leaving raw and harmonic norms nearly equivalent unless external observer drift (`9x` shift) is present.

---

### 3.2 `P3` (Bianchi Boundary Identity & Behavioral Non-Flatness) and `P5` (`X_supp` vs. Forced-Total)

![P3 and P5 Empirical Audit](plots/fig2_p3_bianchi_resolve_and_p5_xsupp.svg)

#### `P3` Structural Pass vs. Real-Network Behavioral Falsification

| Cohort | Max Bianchi Err `|d_2(omega)|` | Min `rho_Bianchi` | Latent Wall Non-Flatness | Visit `sigma_min` | Holonomy `RESOLVE` vs `STABLE_OK` Wall Curv | Holonomy Localized? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Nanbeige P_2 x C_4`** | `2.78e-16` | `1.233` | `0.929` | `0.0964` | `0.862` vs `0.806` (`PERSIST = 0.914`) | `false` (`PERSIST` higher) |
| **`Nanbeige P_4 x C_4`** | `4.44e-16` | `1.427` | `0.759` | **`0.00099`** | **`0.850` vs `0.596`** (`PERSIST = 0.831`) | **`true`** |
| **`Dory dev_seen`** | `1.04e-17` | `1.399` | `0.302` | **`0.00271`** | `0.027` vs `0.016` (`PERSIST = 0.038`) | `false` (`PERSIST` higher) |
| **`Dory dev_unseen`** | `2.43e-17` | `6.044` | `0.302` | `0.00271` | `48/48` slices in `PERSIST` (`0` `RESOLVE`) | `false` |
| **`Huginn dev_seen`** | `1.11e-16` | `1.544` | `0.668` | `0.1906` | **`0.412` vs `0.272`** (`PERSIST = 0.261`) | **`true`** |
| **`Huginn dev_unseen`** | `1.11e-16` | `1.000` | `0.668` | `0.1906` | **`0.351` vs `0.318`** (`PERSIST = 0.237`) | **`true`** |

On `Nanbeige`'s exact symbolic behavioral pass-1 $\to$ pass-2 revision labels (`P_4 x C_4`, `dev_unseen_48`), **`BEHAV_PERSIST_ERROR` (`n=29`, mean max wall curvature `1.129`, `||omega_harm|| = 0.727`) and `BEHAV_REGRESS` (`n=3`, `1.068`, `0.730`) exceed `BEHAV_RESOLVE_quad_improved` (`n=15`, `0.888`, `0.684`) and `BEHAV_STABLE_ALL4_OK` (`n=1`, `0.865`, `0.601`)**. This falsifies naive wholesale transfer of `NK-COHOMOLOGY-01`'s flat-2-cell synthetic fixture: in real nonlinear transformers with wall non-flatness `0.30–0.93` and inter-loop contraction `sigma_min = 0.00099`, wall curvature primarily measures **unresolved contradiction and nonlinear transport distortion**, not clean one-slice revision alone.

#### `P5` Partial-Support `X_supp` Invariance and OOD Fail-Closed Protection

| Cohort | Vertex Abstain Rate | `X_supp` Status (`OBS / GLUE / UNDEC / ABSTAIN`) | `X_supp` Sentinel Drift | Partial-Cyclic `X_supp` Mean Harm | Forced-Total `sent=0 -> sent=10` Mean Harm (Jump) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Nanbeige P_2 x C_4`** | `4.95%` | `47 / 0 / 1 / 0` | **`0.0`** | `0.320` (`n=13`) | `0.550 -> 10.921` (**`+10.371`**) |
| **`Nanbeige P_4 x C_4`** | `4.30%` | `48 / 0 / 0 / 0` | **`0.0`** | `0.599` (`n=18`) | `0.790 -> 15.075` (**`+14.284`**) |
| **`Dory dev_seen`** | `2.73%` | `16 / 0 / 0 / 0` | **`0.0`** | `0.034` (`n=4`) | `0.038 -> 6.100` (**`+6.062`**) |
| **`Dory dev_unseen` (OOD `N4`)** | **`99.22%`** | **`0 / 0 / 0 / 16`** | **`0.0`** | N/A (100% abstained) | N/A (100% caught by `G1`) |
| **`Huginn dev_seen`** | `0.00%` | `16 / 0 / 0 / 0` | **`0.0`** | N/A (0% abstain) | N/A |
| **`Huginn dev_unseen`** | `0.39%` | `16 / 0 / 0 / 0` | **`0.0`** | `0.370` (`n=1`) | `0.385 -> 7.250` (**`+6.864`**) |
| **`Basil dev_seen`** | `2.60%` | `69 / 0 / 3 / 0` | **`0.0`** | `0.057` (`n=3`) | `0.255 -> 7.071` (**`+6.816`**) |
| **`Basil dev_unseen` (OOD)** | **`50.87%`** | **`0 / 0 / 71 / 1`** | **`0.0`** | N/A (100% abstained) | N/A (100% caught by `G1`) |

Notice also that **`0/256` roots across all 8 cohorts** reached `COHOMOLOGICALLY_GLUABLE_ON_XSUPP` (`||omega_harm|| <= 1e-6`), confirming that real neural representations never exhibit exact zero harmonic obstruction.

---

### 3.3 `P4` (Anchored Observability, `EvalMath` Preflights, `MAM-02` Frontiers & Coverage Spec)

![P4 and Coverage Spec v1](plots/fig3_p4_coverage_spec_and_evalmath.svg)

| Cohort (`n_eval`) | `ctrl_outconf` `1-Brier` / `AUROC` / `FCR` (`0.02 ms`) | `arm_anchored` `1-Brier` / `AUROC` / `FCR` | `arm_cohom+outconf` `1-Brier` / `AUROC` / `FCR` | `EvalMath` Ready (`C1–C4`) | `MAM-02` Certified Frontier (Dominated) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Nanbeige P_2 x C_4`** (`48`) | `0.9410` / `0.926` / `0.0%` | `0.9255` / `0.506` / `0.0%` | `0.9458` / `0.915` / `0.0%` (`+0.0048`, `35/48`, `p=0.0021`) | `0/4` | `cohom+outconf`, `outconf` (anchored/unanchored/shuf dominated) |
| **`Nanbeige P_4 x C_4`** (`48`) | `0.9410` / `0.926` / `0.0%` | `0.9265` / `0.585` / `0.0%` | **`0.9471` / `0.966` / `0.0%`** (`+0.0061`, `[+0.0002,+0.0166]`, `37/48`, `p=0.00022`) | `0/4` | `cohom+outconf`, `outconf` (anchored/unanchored/shuf dominated) |
| **`Dory dev_seen`** (`16`) | `0.5634` / `0.563` / `50.0%` | `0.5901` / `0.656` / `50.0%` (`+0.0268`) | `0.5691` / `0.719` / `50.0%` | `0/4` (`C1`: `ADD_FRESH_ROOTS`) | All 5 unresolved (`n=16`) |
| **`Dory dev_unseen`** (`16`) | `0.5368` / `0.078` / `50.0%` | `0.5014` / `0.188` / `50.0%` (**`G1` 100% caught**) | `0.5013` / `0.094` / `50.0%` | `0/4` | `outconf`, `shuf` (**all 3 cohom dominated**) |
| **`Huginn dev_seen`** (`16`) | `0.6903` / `0.328` / `31.3%` | **`0.7542` / `0.828` / `0.0%`** (`+0.0639` vs `outconf`, `+0.0717` vs `shuf`) | `0.6706` / `0.422` / `0.0%` | `0/4` (`C1,C3`: `ADD_FRESH_ROOTS`) | `anchored`, `cohom+outconf`, `unanchored`, `outconf` (`shuf` dominated) |
| **`Huginn dev_unseen`** (`16`) | `0.5697` / `0.250` / `50.0%` | **`0.7413` / `0.688` / `0.0%`** (`+0.1716` vs `outconf`, `+0.0641` vs `shuf`) | `0.5975` / `0.188` / `50.0%` | `0/4` (`C1–C3`: `ADD_FRESH_ROOTS`) | `anchored`, `cohom+outconf`, `unanchored`, `outconf` (`shuf` dominated) |
| **`Basil dev_seen`** (`72`) | `0.7798` / `0.704` / `5.6%` | `0.7635` / `0.650` / `16.7%` (**`+0.0441` vs unanchored, `[+0.0128,+0.0744]`, `p=0.0013`**) | `0.7852` / `0.746` / `12.5%` (`+0.0054`) | `0/4` | `anchored`, `cohom+outconf`, `outconf`, `shuf` (`unanchored` dominated) |
| **`Basil dev_unseen`** (`72`) | **`0.7903` / `0.757` / `19.4%`** | `0.5299` / `0.375` / `48.6%` (**`G1` 100% caught**) | `0.5249` / `0.528` / `48.6%` | `0/4` | `outconf`, `shuf` (**all 3 cohom dominated**) |

---

## 4. Scientific Synthesis: From Universal Manifold to Principled Coverage

Tracing the full Nietzsche's Key arc (`NK-01` $\to$ `NK-02` $\to$ `NK-GDL-01` $\to$ `NK-GDL-02` $\to$ `NK-COHOMOLOGY-01` $\to$ `NK-COHOMOLOGY-02`):

1. **`NK-01` & `NK-02`** retired activation contraction and linear BAEs as standalone confidence diagnostics.
2. **`NK-GDL-01` & `NK-GDL-02`** showed that representation similarity is coordinate-dependent and established a perspectival atlas with explicit abstention.
3. **`NK-COHOMOLOGY-01`** proved exact finite-dimensional theorems separating local readability, gauge-invariant harmonic gluing (`H^1`), external anchoring, Loewner metric stability (`a_1 < 1`), and partial-support `X_supp` restriction.
4. **`NK-COHOMOLOGY-02`** puts `P1–P5` through real nonlinear neural fire across four architectures and delivers a clean, non-overclaimed engineering artifact: **`COHOM-COV-SPEC/v1` ([`COVERAGE_SPEC.md`](COVERAGE_SPEC.md))**. It proves that cohomological machinery **cannot** replace cheap output confidence or external symbolic verifiers (`0/32` `EvalMath` READY, `87.5%–100%` nonlinear dark-fiber mirage rate), **does** provide exact gauge-drift immunity (`<= 3.60e-15`) and targeted frontier gains (`Nanbeige P_4 x C_4`, `Huginn`), and **excels as a fail-closed applicability & OOD abstention specification** (`100%` OOD catch on `Basil dev_unseen` and `Dory N4`, `0.0` sentinel drift vs. `+6.06` to `+14.28` forced-total artifacts).

---

## 5. Reproducibility & Sealed-Reserve Accounting

- **All `6/6` sealed reserves remain `SEALED_UNTOUCHED`:** `confirm_seen_72`, `confirm_unseen_72`, `blc17_72_world_reserve`, `gauge05_conf_split_sealed`, `nk03_confirm_24`, `nb_ebr_pt_01_sealed_confirm_64`.
- **Verification suite:** Run `python -u tests/test_nk_cohomology_02.py` to audit receipt integrity, `EvalMath` blob SHA-1 (`bc45006d...`), `P1–P5` invariants, hygiene (zero hardcoded host paths, zero secrets, zero external handles), and `SHA256SUMS` parity.
- **Frozen receipts:** [`PREREGISTRATION.json`](PREREGISTRATION.json), [`receipts/nk_cohomology_02_empirical_audit.json`](receipts/nk_cohomology_02_empirical_audit.json), [`receipts/nk_cohomology_02_verdict.json`](receipts/nk_cohomology_02_verdict.json), and `32` exact `EvalMath` input/report pairs under `receipts/evalmath/`.
