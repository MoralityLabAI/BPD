# NK-SPIRAL-02 Beholder Observable Export (`nk_wbs_observable.py`)

**Status:** Development-audited, CPU-only, pure-NumPy observable package (`0.0 MiB` GPU VRAM, `0` sealed reserve reads, `confirmation_authorized = false`, `production_safety_claim = false`).
**Contract:** [`OBSERVABLE_CONTRACT.json`](OBSERVABLE_CONTRACT.json) | **Full Audit Receipt:** [`../receipts/nk_spiral_02_cpu_audit.json`](../receipts/nk_spiral_02_cpu_audit.json)

---

## 1. What Is Exported (Pure NumPy Only)

`beholder_export/nk_wbs_observable.py` has **zero runtime dependencies beyond `numpy`** (no `torch`, no CUDA, no `sklearn`, no $\Omega/\zeta$ weighting) and is the exact module executed by `src/run_nk_spiral_02_cpu_audit.py`:

| Component | Dim | Symmetry / Invariance (Verified) | Labels Needed | Export Tier |
| :--- | :---: | :--- | :--- | :--- |
| **`MinimalTransportWitness` (`W_aff`)** | 1D / 2D / 5D | Exact $\mathrm{GL}(r_{\text{aff}}) \ltimes \mathbb{R}^{r_{\text{aff}}}$ affine invariant (`<= 3.63e-13` across 50 random `cond=10` non-orthogonal charts on all 4 banks + synthetic `r=64`) | `train_fit` / `train_cal` binary validity labels | **Supported** (in-family wrong-basin separation & low-rank adaptation, behind `tau_OOD`) |
| **`TauOODAbstentionGate` + `LeakySemiconjugacyChartAuditor`** | 1D OOD ratio + 4D `W_leaky` | Unsupervised Mahalanobis support ratio $d_M / \tau_{\text{OOD}}$ + exact telescoping leaky bound ($100\%$ holds across all 6 bank views & controlled chart drift $\gamma \in \{0, 0.05, 0.15\}$) | `0` labels for OOD/leaky; `train_cal` logits for Platt $(a, b)$ | **Mandatory Fail-Closed Gate** (use as support/abstention gate, NOT as linear classifier feature) |
| **`CanonSpiral36Extractor`** | 36D/visit (108D traj) | Exact $O(d)$ rotation & $S_d$ permutation invariant (`cos = 1.0000000` across all banks) | `0` labels | **Supported** (in-family / nonlinear Beholder backbone input only; MUST sit behind `tau_OOD` for linear heads) |
| **`W_pair` (`extract_w_pair`)** | 4D | Width-free unsupervised $M_v$ flip-vs-rewrite distance ratio $R_v^{\text{cf}}$ | `0` labels (requires paired flip/rewrite quads) | **Conditional Auxiliary** (paired-quad zero-shot cross-arch / OOD regime Brier only) |

---

## 2. Honest Empirical Summary (What Works, What Fails, What Is Blocked)

### A. Empirically Supported Gains
1. **In-Family Wrong-Basin Separation (`RESOLVE` vs `REINFORCE_WRONG` subset, conditioned on visit clock + baseline confidence):**
   - **`nb43` (`N=214`, `100` roots):** `CTRL_clock_conf` `0.9764` $\to$ `CTRL_canon36_clock_conf` `0.9893` $\to$ **`W_aff_1d` (1 scalar alone!) `0.9926`**, **`W_aff_5d` alone `0.9936`**, **`c36+cc+W_aff` `0.9944`** (`1-B = 0.9647`, `83/17` root wins vs `clock_conf` $p = 1.31 \times 10^{-11}$, `62/38` wins vs `c36+cc` $p = 0.021$). Recovers $>99\%$ of the frozen `lm_head` contragredient flip ceiling (`0.9984`) without reading `lm_head` weights.
   - **`nb43_44v` (`N=82`, `46` roots):** `CTRL_clock_conf` `0.9508` $\to$ `CTRL_canon36_clock_conf` `0.9781` $\to$ **`W_aff_1d` `0.9914`**, **`W_aff_5d` alone `0.9945`** (`1-B = 0.9706`, `FCR = 0.0366`, `38/8` wins vs `clock_conf` $p = 9.25 \times 10^{-6}$, `31/15` wins vs `c36+cc` $p = 0.026$), **`clock_conf+W_aff` `0.9953`**.
   - **`inky` (`N=63`, `32` roots):** `CTRL_clock_conf` `0.9468` $\to$ `c36+cc` `0.9523` $\to$ **`c36+cc+W_aff` `0.9723`** (`FCR = 0.0000`, `1-B = 0.8816`), **`c36+cc+W_full` `0.9734`** (positive trend; small-$N$ root CI crosses `0`).
2. **Out-of-Family Narrative Regime Generalization (`nb43_44v` `N1–N3` $\to$ `N4` OOD, `48` disjoint OOD roots):**
   - `CTRL_clock_conf` `0.6859` $\to$ `c36+cc` `0.7768` $\to$ **`W_aff_1d` `0.8070`** $\to$ **`c36+cc+W_aff` `0.8448`** (`+0.1589` AUROC over `clock_conf`, `+0.0680` over `c36+cc`; `tau_OOD` catches `45.8%` with `OOD_sep_AUROC = 0.902`, lifting kept `1-Brier` to `0.8283`).
   - Adding zero-label `W_pair` improves `N4` OOD calibration (`1-Brier = 0.8041`, `+0.0229` over `c36+cc`, $p = 6.17 \times 10^{-5}$).
3. **Minimal 1-Axis Contragredient Adaptation on Frozen Cross-Architecture `CanonSpiral36`:**
   - `inky -> nb43_dev` (`100` roots): `TGT_CTRL_clock_conf` `0.9434` $\to$ `frozen_c36 + cc` `0.9463` $\to$ **`+ W_aff_1d` `0.9784`** (`1-B = 0.9493`, `FCR` drops `0.0925 -> 0.0400`, $p = 4.34 \times 10^{-9}$).
   - `nb43+inky -> basil_dev_unseen_72` (`72` OOD roots): `TGT_CTRL_clock_conf` `0.7004` (`1-B = 0.5398`, `FCR = 0.4861`) $\to$ **`+ W_aff_1d` `0.7228`** (`1-B = 0.6197`), **`+ W_aff_5d` `1-B = 0.6809`**, `FCR = 0.2083`.
4. **Basil Unseen Task Families (`L1/A1/S1` $\to$ `L2/A2/S2`, `N = 72`):**
   - Minimal 1-scalar **`W_aff_1d` alone** reaches **`0.8039` AUROC**, **`0.7653` (`1-Brier`)**, **`0.0278` FCR** (vs `CTRL_clock_conf` `0.6371` AUROC, `0.3889` FCR, and `CTRL_conf` `0.7583` AUROC, `0.2917` FCR).
   - **`W_aff_only` (5D)** sits on the 3D `MAM-02` Pareto frontier alongside `CTRL_conf` and **strictly dominates** `CTRL_clock_conf`, `CTRL_canon36`, and `CTRL_canon36_clock_conf` at $\alpha = 0.05$ Bonferroni.
5. **Fail-Closed Out-of-Support Detection (`tau_OOD` + `LeakySemiconjugacyChartAuditor`):**
   - `tau_OOD` abstains on **`100.0%`** (`OOD_sep_AUROC = 1.0000`) of `basil_dev_unseen_72` and ALL 3 cross-architecture zero-shot transfers (`nb43->inky`, `inky->nb43`, `nb43+inky->basil_unseen_72`), vs only `3.1%–9.7%` on in-family dev splits.
   - `LeakySemiconjugacyChartAuditor` independently flags the `Basil` unseen-family chart break (`delta_par` jumps `8.3x`, `0.778 -> 6.443`; `eta_ker` jumps `11.0x`, `0.044 -> 0.483`).
6. **`NK-RIVER-01` Clock Purity:** On `nb43` Type-B outcome-equivalent pairs (`n=22`), `NK_WBS_aff` achieves `|AUROC - 0.5| = 0.0248` (near-zero clock leakage vs `CanonSpiral36` `0.3058`).

### B. Honest Negatives & Blocked Regimes (Do NOT Deploy Unguarded)
1. **Linear `CanonSpiral36` (`108D`) Sign-Inverts Under Severe OOD Chart Shift:**
   - On `basil_dev_unseen_72`, unguarded linear `CanonSpiral36` (`0.3529`), `c36+cc` (`0.2849`), `c36+cc+W_aff` (`0.3266`), and `c36+cc+W_full` (`0.1869`), as well as linear LOFO `nb43+inky -> basil_unseen_72` (`0.0819–0.1683`), **catastrophically sign-invert**. Keep `CanonSpiral36` either inside a domain-aligned nonlinear Beholder backbone or strictly behind `TauOODAbstentionGate`.
2. **Small-$N$ Full 4-Class `inky_dev` (`32` roots):**
   - `CTRL_clock_conf` (`0.9370`, `1-B = 0.9009`) and `CTRL_conf` (`0.9310`, `1-B = 0.9034`) outperform all high-dimensional linear feature stacks (`c36+cc+W_full = 0.9070`); `CTRL_conf` is the sole `MAM-02` point frontier winner on `inky_dev_32`.
3. **`W_leaky` Is a Support Gate, Not a Linear Classifier Add-On:**
   - Appending `W_leaky` to linear probes is flat or hurts Brier calibration (`nb43_44v N4`: `1-B` drops `0.7812 -> 0.7236`). Use `W_leaky` and `tau_OOD` for **fail-closed abstention and chart-health telemetry**, not linear decision weights.
4. **Unmodified `EvalMath preflight.py --strict --report` (`bc45006d...`): `0/11` READY (`11/11` `BLOCKED`):**
   - With 16 root-permuted shuffled-feature refit shams per root, high-dimensional linear feature additions (`108D–121D`) create large per-root sham Brier floors (`0.086–1.000 > target_effect=0.05`) on `N >= 59` splits (`nb43`, `basil_unseen_72`), while `nb43_44v` (`N=48`) and `inky` (`N=32`) trigger raw `sham_quantile_uncalibrated`. **No confirmation readout is authorized.**

---

## 3. Drop-In Beholder Usage Snippet

```python
import numpy as np
from beholder_export.nk_wbs_observable import (
    CanonSpiral36Extractor,
    LeakySemiconjugacyChartAuditor,
    MinimalTransportWitness,
    TauOODAbstentionGate,
    verify_invariances,
)

# 1. Fit strictly unsupervised geometry + leaky chart auditor on train_fit/train_cal (0 labels)
c36 = CanonSpiral36Extractor().fit(H_fit, H_cal)
u_fit, ood_fit = c36.transform(H_fit)   # (N, V, 36), (N, V)
u_cal, ood_cal = c36.transform(H_cal)
u_eval, ood_eval = c36.transform(H_eval)

auditor = LeakySemiconjugacyChartAuditor(r_c=64, k_obs=16).fit(H_fit)
w_leaky_eval = auditor.extract_w_leaky(H_eval, ood_eval)  # (N, 4) support/chart health telemetry

# 2. Fit exact GL(r)-affine-invariant minimal semantic witness W_aff on train_fit/train_cal
wbs = MinimalTransportWitness(r_aff_max=24, lambda_tr=0.15).fit_w_aff(H_fit, y_fit, X_cal=H_cal)
wa_eval = wbs.transform_w_aff(H_eval)
# Use wa_eval["w_aff_1d"] (minimal 1-scalar Lambda_{V-1}) or wa_eval["w_aff_5d"]

# 3. Mandatory fail-closed tau_OOD + Platt calibration gate fit strictly on train_cal
gate = TauOODAbstentionGate(ood_quantile=0.95, margin_quantile=0.15).fit(
    cal_logits=head_logits_cal,
    cal_y=y_cal,
    cal_ood=np.max(ood_cal, axis=-1),
)
out = gate.predict(head_logits_eval, np.max(ood_eval, axis=-1))
# Fail closed whenever out["abstain_ood"] is True (do NOT trust linear heads out-of-support!)
```
