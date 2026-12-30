# NK-SPIRAL-03 Verdict — Prospective Prefix-Only NK-WBS Observer

- **Verdict Code:** `PROSPECTIVE_PRE_TERMINAL_ANTICIPATION_SUPPORTED_WITH_EXPLICIT_OOD_AND_DEPTH_BOUNDARIES`
- **Confirmation Authorized:** `false` (both sealed confirmation reserves untouched: **`0` reads**)
- **Production Safety Claim:** `false`
- **Compute Envelope:** Strictly CPU-only (`0.0 MiB` GPU VRAM, `0` new GPU runs, `0` `torch` imports, `287.3 s` full 10-cohort audit, `0.10-0.25 ms/trajectory` prospective prefix inference)
- **Architectural Receipts:** Causality barrier enforced (`AssertionError` on full trajectory input; bit-identical `0.0` diff under `1e6` future-visit corruption); exact `GL(r) x R^r` invariance verified (`max_diff = 2.53e-14 <= 1e-11`); no geometry tournament; no $\Omega/\zeta$ weighting.
- **EvalMath Strict Gate (`bc45006d`):** `0/30` contrasts `READY_FOR_REVIEW`, `0/30` `confirmation_authorized` — every block reason is explicit, diagnostic, and non-degenerate (detailed below).

## Core Answer: Can Beholder Anticipate Semantic Failure Before the Terminal Verdict Exists?
**Yes — with sharp, well-characterized OOD, architectural-depth, and sample-size boundaries.**

A frozen prefix-only signed semantic witness (`NK_WBS_1d(t)`, fitted strictly on disjoint training + calibration roots) anticipates wrong-basin convergence **strictly before the final visit or LM-head verdict exists** across three distinct recurrent/looped settings, beating both prefix clock/confidence controls and 32 balanced shuffled-witness shams — and even beating retrospective post-hoc terminal confidence oracles — while cutting wrong-basin False-Convergence Rate (`FCR`) sharply under cal-locked selective abstention:

1. **`Nanbeige 4.3-3B` Centipede (`100` dev roots, `400` plays — pre-Pass-1 anticipation):**
   - Already at **Pass-0 exit `t=2`** (strictly before Pass 1 executes!), `NK_WBS_1d` reaches `AUROC = 0.9065` (`> Shuf1d_p95 = 0.6947`), and `NK_WBS_prefix_plus_ctrl` reaches **`AUROC = 0.9347`**, `1-B = 0.9123`, `FCR = 6.75%` — beating `CTRL_prefix_clock_conf` (`0.8334`, `FCR 16.50%`) by **`+0.1013` (`p < 1e-10`)** and beating the retrospective post-hoc terminal confidence oracle (`0.8827`, `FCR 15.25%`)!
   - Under cal-locked `cov_70` (`65.7%` achieved coverage, `34.3%` abstention), Pass-0 exit `NK_WBS_prefix_plus_ctrl` hits **`AUROC = 0.9858`, `1-B = 0.9828`, `FCR = 1.52%`** (`cov_50 -> 1.0000` AUROC, `0.00%` FCR at `46.5%` cov).
   - On the hard **`RESOLVE` vs `REINFORCE_WRONG` trap** (`n=214` plays with identical Pass-0 wrong verdicts!), `NK_WBS_1d` anticipates which wrong trajectory will self-correct vs lock in already at **`t=0` (`0.9727`, `+0.181` `[+0.132, +0.233]` vs `CTRL=0.7918`)** and **`t=2` Pass-0 exit (`0.9788 > Shuf1d_p95=0.8321`, `+0.091` `[+0.050, +0.136]` vs `CTRL=0.8873`, vs post-hoc terminal oracle `0.8101`)**; `cov_70` (`66.4%` cov) reaches **`0.9844` AUROC, `6.34%` FCR** (`abstained_fail_rate = 90.3%`!).
2. **`Nanbeige 4.3-3B` Stage-B 44-Visit (`48` dev roots & held-out unseen `N1-N3 -> N4` OOD `48` roots — Mid-Pass-1 Phase Transition):**
   - On **`dev_unseen_48`**, `NK_WBS_1d` jumps sharply at pre-terminal **Layer 35 (`0.9262`, `FCR 7.81%`, `+0.312` vs clock)** and **Layer 40 (`0.9580 > Shuf1d_p95=0.7442`, `1-B = 0.9231`, `FCR = 5.21%`, `+0.341` `[+0.277, +0.412]` vs clock `0.6170`, vs post-hoc oracle `0.7478`)**; `cov_70` (`72.4%` cov) achieves **`0.9869` AUROC, `2.16%` FCR**.
   - On **held-out unseen regime `N1-N3 -> N4` (`48` disjoint roots)**, Pass-0 layers (`L10/L21/L28`) are **strictly null** (`0.517-0.606`, indistinguishable from clock `0.524-0.610`), followed by a **clean OOD emergence at Layer 35 (`0.7790 > Shuf1d_p95=0.6449`, `+0.163` CI+) and Layer 40 (`0.9171 > Shuf1d_p95=0.6939`, `1-B = 0.8910`, `FCR = 3.65%`, `+0.329` `[+0.269, +0.382]` vs clock `0.5880`, `+0.229` vs post-hoc oracle `0.6879`)**! At `cov_70` (`57.3%` cov, `42.7%` abstention), unseen-`N4` Layer 40 achieves **`AUROC = 0.9879`, `1-B = 0.9753`, `FCR = 0.00%`** (`tau_OOD` independently flags `82.8%` as regime-shifted vs `6.8%` ID!).
   - On **`RESOLVE` vs `REINFORCE_WRONG` (`n=82`, `46` roots)** where the post-hoc terminal confidence oracle is at **chance (`0.4824`, `FCR 41.46%`)**, pre-terminal Layer 40 `NK_WBS_1d` hits **`0.9415`** (`W+=0.9649`, `FCR 8.54%`, `cov_70 -> 0.9676` AUROC / `6.25%` FCR).
3. **`Basil-1B` Unseen Task Families (`L1/A1/S1 -> L2/A2/S2`, `N=72` — Strictly Prefill, Before Denoising or Any Output Token Exists!):**
   - Strictly during prefill (`t=0..3`), minimal 1D `NK_WBS_1d` hits **`AUROC = 0.8965-0.9073` (`FCR = 2.78%` vs `48.61%` clock and `29.17%` post-hoc terminal oracle `0.7568`)**, beating `CTRL_prefix_clock` by **`+0.229` to `+0.277`** (95% CI strictly positive!) AND clearing even the very high 6D-subspace `Shuf1d_p95` (`0.857-0.899`) at `t=0, 1, 2, 3` (`cov_70` at `t=1`: `66.7%` cov $\to$ `0.9476` AUROC, `4.17%` FCR). Unsupervised `tau_OOD(t)` automatically flags `83.3-90.3%` as OOD (vs `9.7-15.3%` on seen families).

## Honest Negatives & Boundaries (Preserved Verbatim)
1. **Multi-step prefix & clock fusion collapse OOD on `Basil-1B` (`L2/A2/S2`):** `NK_WBS_prefix` (5D) drops to `0.152-0.646` and `NK_WBS_prefix_plus_ctrl` drops to `0.095-0.411` because RMS and velocity signs invert under task-family shift. **Only minimal 1D `NK_WBS_1d(t)` transfers OOD.**
2. **Low-dimensional subspace confound on `Basil-1B`:** In `rank=6` PCA space on `N=72` single-item roots, random signed directions have `Shuf1d_p95 = 0.857-0.918` (mean `~0.47`), so `NK_WBS_1d` fails to clear `Shuf1d_p95` at late prefill `t=4, 5` and diffusion `s=2..5`, and `EvalMath` blocks all `Basil` contrasts (`floor = 0.36-0.51`).
3. **`Basil-1B` in-family (`dev_seen_72`):** Prefix clock (`0.841-0.872`) matches or exceeds `NK_WBS_1d` (`0.805-0.848`) in AUROC, though `NK_WBS_1d` halves `FCR` (`4.17%` vs `8.33-9.72%`).
4. **`Nanbeige 4.3-3B` 44-visit unseen `N4` Pass-0 null:** Layers `L10/L21/L28` carry zero OOD signal (`0.517-0.606`); anticipation requires waiting for the mid-Pass-1 transition (`L35-L40`).
5. **`Inkling-2-Mini` (`32` dev roots, small-N):** Pre-final `NK_WBS_1d` (`0.808-0.838`) clears `Shuf1d_p95` (`0.726-0.739`) at all horizons with CI+ gains at `t=0` (`+0.061`) and `t=2` (`+0.068`), but `t=3, 4` CIs cross zero, `inky_resolve_vs_rw` (`n=63`) does not clear `Shuf1d_p95` (`0.882-0.926`), and terminal `CTRL` (`0.932` at `t=5`) overtakes `NK_WBS_1d` (`0.835`).
6. **`EvalMath --strict` (`0/30` `READY_FOR_REVIEW`):**
   - On `nb43_full_dev_100r`, Pass-0 exit `t=2` clears the 32-sham variation floor cleanly (`+0.0590 > 0.0323` vs sham, `+0.0426 > 0.0333` vs prefix clock+conf) and receives **`ADD_FRESH_ROOTS`** (only blocked by `confirmation_underpowered` for `n_future = 100`).
   - On `nb43_44v` (`48` roots), Layer 40 clears the floor by **6×–7×** (`+0.1447` dev / `+0.1240` unseen `N4` vs `floor = 0.0200`) and receives **`CALIBRATE_SHAMS`** strictly because `48 < 59` (the binomial minimum for 95% confidence on a 95% sham quantile).
   - **Next gating action:** Do NOT unseal confirmation reserves yet; expand root-disjoint unsealed development / prospective pools to `>= 60-200` roots for `nb43_44v` and `nb43` (or request explicit human sign-off on a freshly powered preregistered confirmation cohort).

## Receipts
- Full audit receipt: [receipts/nk_spiral_03_prospective_audit.json](receipts/nk_spiral_03_prospective_audit.json)
- Top-level verdict JSON: [receipts/nk_spiral_03_verdict.json](receipts/nk_spiral_03_verdict.json)
- Beholder Stage-2 export & contract: [beholder_export/prospective_nk_wbs.py](beholder_export/prospective_nk_wbs.py) · [beholder_export/PROSPECTIVE_CONTRACT.json](beholder_export/PROSPECTIVE_CONTRACT.json)
