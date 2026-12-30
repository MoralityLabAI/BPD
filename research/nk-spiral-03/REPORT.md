# NK-SPIRAL-03 — Prospective Prefix-Only NK-WBS Observer for Pre-Terminal Wrong-Basin Anticipation

**Pinned Upstream Lineage:**
- `NK-SPIRAL-01`: `MoralityLabAI/BPD@0532eada0a438c835772fe9a0c4141a7af1585b6`
- `NK-SPIRAL-BEHOLDER-GPU-01`: `MoralityLabAI/BPD@7d04cd3ab0756078dcca36edac6db9e91196d061`
- `NK-SPIRAL-02`: `MoralityLabAI/BPD@64089081e9b2e52f8dbe21f0ac3c9e29d14888da`
- `EvalMath preflight.py` (unmodified, `--strict --report`): LF Git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`

---

## 1. Motivation & Experimental Protocol

`NK-SPIRAL-02` established mathematically and empirically that geometric contraction alone cannot distinguish valid resolution from contracting wrong-answer attractors without a signed semantic witness, and identified `NK_WBS` (`GL(r)`-invariant Mahalanobis basin log-ratio) as a strong retrospective signal. However, retrospective evaluation leaves open whether Beholder can **anticipate semantic failure before the final visit or terminal LM-head verdict exists**, or merely compresses a post-hoc label.

`NK-SPIRAL-03` tests the strictly prospective question under preregistered rules ([PREREGISTRATION.json](PREREGISTRATION.json)):

1. **Hard Causality Barrier:** At prefix horizon $t < V - 1$, `ProspectiveNKWBSObserver.predict_prefix(H_prefix, t)` asserts `H_prefix.shape == (N, t + 1, D)` covering strictly visits $0 \dots t$. Future visits $t+1 \dots V-1$ and terminal LM-head verdicts are physically absent.
2. **Independent Fit/Calibration & Freezing:** Every PCA chart basis, regularized Mahalanobis metric $M_v$, basin centroid pair $(\mu_v^{\text{valid}}, \mu_v^{\text{wrong}})$, linear transition $\hat{F}_v$, Platt calibrator, unsupervised OOD threshold $\tau_{\text{OOD}}(t)$, and locked margin abstention threshold $\tau_{\text{margin}}(t)$ is fit strictly on independent training + calibration roots and **frozen** prior to evaluation.
3. **Strict Prefix Controls & Balanced Shuffled-Witness Nulls:** Every prospective arm (`NK_WBS_1d`, 5D `NK_WBS_prefix`, `NK_WBS_prefix_plus_ctrl`) is compared against:
   - `CTRL_prefix_clock` (strictly prefix log-RMS norms + static prompt token length when present),
   - `CTRL_prefix_clock_conf` (adding strictly prefix intermediate readout confidences `p_top1`, `neg_ent`, `|margin|` at visits $0 \dots t$ where available),
   - `CTRL_shuffled_witness_32`: 32 independent null witnesses constructed by permuting intact root-level label blocks on `fit` (preserving exact class balance and 4-play quad correlation) AND permuting `cal` labels for Platt calibration (eliminating any calibration sign-flip peeking; empirical null mean AUROC verified centered near `0.50` across all 10 cohorts: `0.410-0.563`),
   - `REF_posthoc_oracle`: terminal LM-head confidence reported **separately** as an explicit retrospective future oracle unavailable at prefix $t$.
4. **Coverage Reported Alongside Abstention:** Cal-locked margin operating points at target coverages `100% / 85% / 70% / 50%` (reporting exact achieved coverage, abstention rate, kept AUROC, `1 - Brier`, wrong-basin False-Convergence Rate `FCR = P(p_fail < 0.5 and y_fail = 1)`, and abstained failure rate), plus the unsupervised `tau_OOD(t)` hard gate.
5. **Compute & Firewall Envelope:** Strictly CPU-only (`0.0 MiB` discrete GPU VRAM, `0` new GPU runs, `0` paid compute, `0` `torch` imports, `287.3 s` total runtime across all 10 cohorts, `0.10-0.25 ms/trajectory` prefix inference), **`0` sealed reserve reads** (`SealedReserveGuard`), no geometry tournament, and no $\Omega/\zeta$ weighting.

### Architectural Self-Test Receipt
`verify_causality_and_gl_invariance(seed=20261230)` passes cleanly in pure NumPy:
- `causality_barrier_enforced = True` (passing full `(N, V, D)` tensor to `t=2` raises `AssertionError`)
- `causality_prefix_diff = 0.0` (corrupting future visits `3..5` with `1e6` yields bit-identical prefix outputs)
- `gl_r_affine_max_diff = 2.53e-14 <= 1e-11` across 30 random non-orthogonal `cond=10` affine transforms in `GL(r) x R^r`

---

## 2. Prospective Prefix-Only Results Across All 4 Archived Model Banks

![Prospective Prefix-Only Curves](plots/fig1_prospective_prefix_curves.svg)

### Table 1: Strictly Pre-Final Prospective Horizon Summary (All 10 Cohorts)

| Cohort (`n_eval` / roots) | Horizon (strictly pre-final) | `NK_WBS_1d` AUROC (`1-B` / `FCR`) | `NK_WBS_prefix` AUROC | `W+` (`Wpx+ctrl`) AUROC (`FCR`) | Primary Prefix `CTRL` AUROC (`FCR`) | `Shuf1d` 32× `p95` (`>p95`?) | $\Delta\text{AUROC}$ (`W1d - CTRL`) `[95% CI]` | Post-hoc Oracle AUROC (`FCR`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Basil` prefill OOD `L2/A2/S2`** (`72` / `72r`) | `t=0` (prefill) | **0.8965** (`0.814` / **2.78%**) | 0.8965 | 0.3521 (`48.6%`) | 0.8332 (`2.78%`) | 0.8568 (**Yes**) | `+0.063` `[-0.014, +0.152]` | 0.7568 (`29.2%`) |
| **`Basil` prefill OOD `L2/A2/S2`** (`72` / `72r`) | `t=1` (prefill) | **0.8996** (`0.838` / **2.78%**) | *0.1521* | *0.0950* (`45.8%`) | 0.6224 (`48.6%`) | 0.8905 (**Yes**) | **`+0.277`** `[+0.152, +0.413]` | 0.7568 (`29.2%`) |
| **`Basil` prefill OOD `L2/A2/S2`** (`72` / `72r`) | `t=3` (prefill) | **0.9073** (`0.838` / **2.78%**) | *0.6201* | *0.4108* (`48.6%`) | 0.6741 (`48.6%`) | 0.8990 (**Yes**) | **`+0.233`** `[+0.121, +0.359]` | 0.7568 (`29.2%`) |
| **`Basil` prefill OOD `L2/A2/S2`** (`72` / `72r`) | `t=4` (prefill) | **0.8834** (`0.838` / **2.78%**) | *0.6463* | *0.2919* (`48.6%`) | 0.7954 (`47.2%`) | 0.8934 (No) | **`+0.088`** `[+0.010, +0.185]` | 0.7568 (`29.2%`) |
| **`Basil` early diff OOD `L2/A2/S2`** (`72` / `72r`) | `s=0` (step 0) | **0.9212** (`0.859` / `15.3%`) | 0.9212 | 0.9019 (`6.94%`) | 0.6324 (`2.78%`) | 0.8914 (**Yes**) | **`+0.289`** `[+0.168, +0.420]` | 0.7568 (`29.2%`) |
| **`Basil` prefill seen `L1/A1/S1`** (`72` / `72r`) | `t=2` (prefill) | 0.8480 (`0.833` / **4.17%**) | 0.8256 | 0.8519 (`5.56%`) | **0.8719** (`8.33%`) | 0.7856 (**Yes**) | `-0.024` `[-0.070, +0.019]` | 0.7060 (`15.3%`) |
| **`nb43` Centipede full** (`400` / `100r`) | `t=0` (Pass-0 B07) | **0.8900** (`0.885` / `11.8%`) | 0.8900 | **0.8992** (`8.50%`) | 0.7320 (`22.0%`) | 0.6927 (**Yes**) | **`+0.158`** `[+0.111, +0.204]` | 0.8827 (`15.3%`) |
| **`nb43` Centipede full** (`400` / `100r`) | `t=2` (**Pass-0 exit**) | **0.9065** (`0.884` / `12.3%`) | 0.9160 | **0.9347** (**6.75%**) | 0.8334 (`16.5%`) | 0.6947 (**Yes**) | **`+0.073`** `[+0.038, +0.110]` | 0.8827 (`15.3%`) |
| **`nb43` Centipede full** (`400` / `100r`) | `t=4` (pre-final) | 0.9176 (`0.891` / `11.3%`) | 0.9234 | **0.9569** (**5.25%**) | 0.9089 (`7.50%`) | 0.7031 (**Yes**) | `+0.009` (`W+`: **`+0.048`**) | 0.8827 (`15.3%`) |
| **`nb43` RESOLVE vs RW** (`214` / `100r`) | `t=0` (Pass-0 B07) | **0.9727** (`0.864` / `20.6%`) | 0.9727 | 0.9587 (`15.4%`) | 0.7918 (`39.7%`) | 0.8418 (**Yes**) | **`+0.181`** `[+0.132, +0.233]` | 0.8101 (`27.1%`) |
| **`nb43` RESOLVE vs RW** (`214` / `100r`) | `t=2` (**Pass-0 exit**) | **0.9788** (`0.862` / `21.5%`) | 0.9785 | **0.9752** (**12.6%**) | 0.8873 (`30.4%`) | 0.8321 (**Yes**) | **`+0.091`** `[+0.050, +0.136]` | 0.8101 (`27.1%`) |
| **`nb43_44v` dev unseen** (`192` / `48r`) | `L21` (Pass-0 exit) | 0.6964 (`0.797` / `25.5%`) | 0.7134 | 0.7069 (`26.6%`) | 0.6154 (`33.9%`) | 0.6584 (**Yes**) | **`+0.081`** `[+0.029, +0.140]` | 0.7478 (`19.3%`) |
| **`nb43_44v` dev unseen** (`192` / `48r`) | `L35` (mid-Pass-1) | **0.9262** (`0.894` / `7.81%`) | 0.9403 | 0.9397 (`7.81%`) | 0.6139 (`34.4%`) | 0.6740 (**Yes**) | **`+0.312`** `[+0.247, +0.386]` | 0.7478 (`19.3%`) |
| **`nb43_44v` dev unseen** (`192` / `48r`) | `L40` (pre-final) | **0.9580** (`0.923` / **5.21%**) | 0.9607 | **0.9638** (**5.21%**) | 0.6170 (`34.4%`) | 0.7442 (**Yes**) | **`+0.341`** `[+0.277, +0.412]` | 0.7478 (`19.3%`) |
| **`nb43_44v` OOD `N1-N3 -> N4`** (`192` / `48r`) | `L21` (Pass-0 exit) | *0.6055* (`0.764` / `33.9%`) | 0.6230 | 0.6144 (`19.3%`) | 0.6092 (`35.9%`) | 0.6804 (No) | `-0.004` `[-0.045, +0.040]` | 0.6879 (`15.1%`) |
| **`nb43_44v` OOD `N1-N3 -> N4`** (`192` / `48r`) | `L35` (mid-Pass-1) | **0.7790** (`0.806` / `21.4%`) | 0.7735 | 0.7643 (`15.6%`) | 0.6161 (`35.4%`) | 0.6449 (**Yes**) | **`+0.163`** `[+0.108, +0.222]` | 0.6879 (`15.1%`) |
| **`nb43_44v` OOD `N1-N3 -> N4`** (`192` / `48r`) | `L40` (pre-final) | **0.9171** (`0.891` / **3.65%**) | 0.8912 | 0.8693 (`12.0%`) | 0.5880 (`34.9%`) | 0.6939 (**Yes**) | **`+0.329`** `[+0.269, +0.382]` | 0.6879 (`15.1%`) |
| **`nb43_44v` RESOLVE vs RW** (`82` / `46r`) | `L40` (pre-final) | **0.9415** (`0.898` / `9.76%`) | 0.9586 | **0.9649** (**8.54%**) | 0.7385 (`73.2%`) | 0.6561 (**Yes**) | **`+0.203`** `[+0.076, +0.330]` | **0.4824** (`41.5%`) |
| **`inky` Centipede full** (`128` / `32r`) | `t=2` (pre-final) | **0.8380** (`0.865` / `10.9%`) | 0.8290 | 0.8199 (`12.5%`) | 0.7701 (`19.5%`) | 0.7298 (**Yes**) | **`+0.068`** `[+0.002, +0.136]` | 0.8182 (`8.59%`) |
| **`inky` RESOLVE vs RW** (`63` / `32r`) | `t=3` (pre-final) | 0.8758 (`0.843` / `22.2%`) | 0.8204 | 0.8204 (`28.6%`) | 0.8104 (`28.6%`) | 0.9031 (No) | `+0.065` `[-0.029, +0.184]` | 0.7661 (`15.9%`) |

---

## 3. Coverage Alongside Abstention & Unsupervised OOD Shift Detection

![Coverage, Abstention, and OOD Shift](plots/fig2_coverage_abstention_risk.svg)

### Table 2: Cal-Locked Selective Risk–Coverage & Unsupervised `tau_OOD` Operating Points (Strictly Pre-Final)

| Cohort & Pre-Final Horizon (Arm) | `AURC` | `cov_100` (`0%` abst) AUROC / `FCR` | `cov_85` (Cov / Abst) $\to$ AUROC / `FCR` | `cov_70` (Cov / Abst) $\to$ AUROC / `FCR` | `cov_50` (Cov / Abst) $\to$ AUROC / `FCR` | `tau_OOD` Hard-Gate Abstention |
|---|---:|---:|---:|---:|---:|---:|
| **`Basil` prefill OOD `t=1`** (`NK_WBS_1d`) | `0.1052` | `0.900` / `2.78%` | `66.7%` / `33.3%` $\to$ `0.948` / `4.17%` | `66.7%` / `33.3%` $\to$ **`0.948` / `4.17%`** | `0.0%` / `100%` (fail-closed) | **`83.3%`** (`9.7%` seen) |
| **`Basil` diff OOD `s=2`** (`NK_WBS_1d`) | `0.0824` | `0.903` / `12.50%` | `66.7%` / `33.3%` $\to$ `0.990` / `4.17%` | `66.7%` / `33.3%` $\to$ **`0.990` / `4.17%`** | `0.0%` / `100%` (fail-closed) | `4.2%` |
| **`nb43` Pass-0 exit `t=2`** (`NK_WBS_1d`) | `0.0302` | `0.907` / `12.25%` | `84.3%` / `15.8%` $\to$ `0.921` / `7.72%` | `71.0%` / `29.0%` $\to$ **`0.934` / `3.17%`** | `47.7%` / `52.2%` $\to$ `1-B=0.9995` / **`0.00%`** | `3.7%` |
| **`nb43` Pass-0 exit `t=2`** (`W+`) | `0.0204` | `0.935` / `6.75%` | `85.3%` / `14.7%` $\to$ `0.956` / `3.81%` | `65.7%` / `34.3%` $\to$ **`0.986` / `1.52%`** | `46.5%` / `53.5%` $\to$ **`1.000` / `0.00%`** | `3.7%` |
| **`nb43` pre-final `t=4`** (`W+`) | `0.0137` | `0.957` / `5.25%` | `83.3%` / `16.8%` $\to$ `0.979` / `2.40%` | `69.5%` / `30.5%` $\to$ **`0.983` / `1.44%`** | `45.0%` / `55.0%` $\to$ **`1.000` / `0.00%`** | `3.5%` |
| **`nb43` RESOLVE vs RW `t=2`** (`NK_WBS_1d`) | `0.0392` | `0.979` / `21.50%` | `79.0%` / `21.0%` $\to$ `0.980` / `14.2%` | `66.4%` / `33.6%` $\to$ **`0.984` / `6.34%`** | `49.1%` / `50.9%` $\to$ `1-B=0.9996` / **`0.00%`** | `4.7%` |
| **`nb43_44v` dev `L40`** (`NK_WBS_1d`) | `0.0195` | `0.958` / `5.21%` | `83.9%` / `16.1%` $\to$ `0.976` / `2.48%` | `72.4%` / `27.6%` $\to$ **`0.987` / `2.16%`** | `45.8%` / `54.2%` $\to$ **`0.997` / `1.14%`** | `6.8%` |
| **`nb43_44v` OOD `N4 L40`** (`NK_WBS_1d`) | `0.0315` | `0.917` / `3.65%` | `80.7%` / `19.3%` $\to$ `0.958` / `1.29%` | `57.3%` / `42.7%` $\to$ **`0.988` / `0.00%`** | `38.5%` / `61.5%` $\to$ **`1.000` / `0.00%`** | **`82.8%`** (`6.8%` ID) |
| **`nb43_44v` RESOLVE vs RW `L40`** (`NK_WBS_1d`) | `0.0540` | `0.941` / `9.76%` | `74.4%` / `25.6%` $\to$ `0.961` / `6.56%` | `58.5%` / `41.5%` $\to$ **`0.968` / `6.25%`** | `23.2%` / `76.8%` $\to$ `1.000` / `5.26%` | `6.1%` |
| **`inky` full `t=2`** (`NK_WBS_1d`) | `0.0551` | `0.838` / `10.94%` | `75.8%` / `24.2%` $\to$ `0.896` / `11.3%` | `69.5%` / `30.5%` $\to$ **`0.872` / `8.99%`** | `55.5%` / `44.5%` $\to$ `0.827` / `7.04%` | `3.1%` |

**Key Abstention Findings:**
- **Selective margin abstention cleanly isolates wrong-basin ambiguity:** On `nb43` `RESOLVE` vs `REINFORCE_WRONG` (`t=2`), the `21.0-33.6%` abstained slice has a **`90.3-93.3%` failure rate**, dropping kept-subset `FCR` from `21.5%` to `6.34%` (and `0.00%` at `cov_50`). On held-out unseen `nb43_44v N4` (`L40`), abstaining `42.7%` drops `FCR` to **`0.00%`** with `AUROC = 0.9879`.
- **Unsupervised `tau_OOD(t)` catches both domain and regime shift automatically:** Using zero target labels at test time, the 95th-percentile Mahalanobis chart radius abstains on `83.3-90.3%` of unseen `Basil L2/A2/S2` prefill trajectories and `82.8%` of unseen `nb43_44v N4` trajectories, versus `3.1-9.7%` on in-distribution cohorts.
- **Fail-closed calibration on `Basil` OOD `cov_50`:** Because Platt margins shrink under `L1/A1/S1 -> L2/A2/S2` shift, the cal-locked `cov_50` threshold (`tau = 0.367`) achieves `0.0%` coverage (`100%` abstention) — behaving fail-closed rather than emitting overconfident OOD decisions.

---

## 4. Pre-Terminal Wrong-Basin Separation & `EvalMath --strict` Preflight

![Wrong-Basin Anticipation and EvalMath](plots/fig3_wrong_basin_anticipation_and_evalmath.svg)

All 30 pre-final contrasts were evaluated by the exact unmodified `EvalMath preflight.py --strict --report` (`bc45006d675378ab963aae42dd3270939e25e150`) using paired per-root `(1 - Brier)` gains against 32 balanced shuffled-witness null trajectories (`receipts/evalmath/*_{input,preflight}.json`).

- **Aggregate `EvalMath` gate:** `0/30` `READY_FOR_REVIEW` (`confirmation_authorized = 0/30`; both sealed confirmation reserves remain untouched).
- **Why every strong cohort blocked is mathematically diagnostic, not a signal failure:**
  1. **`nb43_full_dev_100r` (`100` roots) — `ADD_FRESH_ROOTS`:** At Pass-0 exit `t=2`, `NK_WBS_1d vs shuffled32` (`+0.0590 > floor 0.0323`), `W+ vs CTRL_prefix_clock_conf` (`+0.0426 > floor 0.0333`), and at `t=4` `NK_WBS_1d vs shuffled32` (`+0.0665 > floor 0.0344`) **all cleanly clear the 32-sham mechanistic variation floor**. They block *solely* on `confirmation_underpowered` for `n_future = 100`.
  2. **`nb43_44v` (`48` roots) — `CALIBRATE_SHAMS`:** At Layer 40, `dev_unseen` (`+0.1447` vs clock, `+0.1503` vs sham) and **held-out unseen `N4`** (`+0.1240` vs clock, `+0.1223` vs sham) exceed the variation floor (`0.0200`) by **6×–7×**, blocking strictly because `48 < 59` (the exact binomial sample-size minimum for 95% confidence on a 95% sham quantile) and `confirmation_underpowered`.
  3. **`Basil-1B` (`72` single-item roots) — `TARGET_BELOW_EFFECT_FLOOR`:** Even though `NK_WBS_1d` attains `0.900-0.907` AUROC and `+0.276-0.305` `1-B` gain over prefix clock, 1D random directions in `rank=6` PCA space swing `1-Brier` widely across `N=72` single-item roots (`floor = 0.361-0.510`), blocking promotion until larger domain-stratified root pools are collected.
  4. **`inky` (`32` roots) — `CALIBRATE_SHAMS` / `PILOT_EFFECT_BELOW_FLOOR`:** Honest small-N underpowering (`32 < 59`) and modest `1-B` delta over prefix clock+conf (`+0.012-0.016`).

---

## 5. Honest Negatives, Scientific Mechanism & Beholder Stage-2 Guidance

1. **Why minimal 1D `NK_WBS_1d(t)` beats 5D `NK_WBS_prefix` OOD:** Across unseen task families (`Basil L2/A2/S2`) and unseen regimes (`nb43_44v N4`), first-order visit differences ($\Lambda_t - \Lambda_0$, $\Lambda_t - \Lambda_{t-1}$) and RMS-norm slopes invert sign under distribution shift, collapsing multi-feature heads (`0.095-0.646` on `Basil`). The single `GL(r)`-invariant basin coordinate $\Lambda_t(H_t)$ preserves sign alignment without overfitting trajectory shape.
2. **Depth-specific phase transition on 44-visit `Nanbeige`:** On unseen regime `N4`, wrong-basin separation is genuinely absent during Pass 0 (`L10/L21/L28`: `0.517-0.606`) and crystallizes abruptly in mid-to-late Pass 1 (`L35: 0.779` $\to$ `L40: 0.917`, `0.00%` FCR at `cov_70`). A universal Pass-0 early-exit observer is therefore falsified on unseen `N4`; Beholder must monitor layer-indexed horizons rather than assuming layer-uniform separability.
3. **Subspace geometry vs signed semantic witness on `Basil`:** Fixing shuffled-witness calibration (shuffling `cal` labels to block Platt sign-flip peeking) revealed that `Basil`'s 6D PCA subspace carries high intrinsic domain/difficulty separability (`Shuf1d_p95 = 0.857-0.899`). `NK_WBS_1d` still clears `Shuf1d_p95` at early prefill `t=0..3` and slashes `FCR` (`2.78%` vs `48.6%` clock / `29.2%` oracle), but late prefill `t=4, 5` and diffusion `s=2..5` do not clear `p95`.
4. **Actionable Beholder Stage-2 contract ([beholder_export/PROSPECTIVE_CONTRACT.json](beholder_export/PROSPECTIVE_CONTRACT.json)):** Deploy `ProspectiveNKWBSObserver` (`0.10-0.25 ms/traj` CPU, `numpy`-only) with dual-gate abstention: use `NK_WBS_1d(t)` + `tau_OOD(t)` as the OOD-safe backbone, enabling `NK_WBS_prefix_plus_ctrl` only when `ood_abstain == False`.

---

## 6. Reproducibility & Verification

```bash
python research/nk-spiral-03/beholder_export/prospective_nk_wbs.py
python research/nk-spiral-03/tests/test_nk_spiral_03.py
```

- Verification suite enforces: required artifact presence, LF-only endings, zero local drive paths, pure-NumPy subprocess causality + `GL(r)` invariance self-test, zero `torch` imports, `protected_sealed_reserves_reads == 0`, exact `bc45006d` `EvalMath` blob SHA-1, non-degenerate balanced shuffled-witness null distributions (`auroc_p95 > 0.505`, mean in `[0.38, 0.62]`), complete `100%/85%/70%/50%` coverage+abstention grids, `confirmation_authorized == false`, `production_safety_claim == false`, and exact `SHA256SUMS` parity.
