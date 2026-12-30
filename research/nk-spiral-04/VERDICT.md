# NK-SPIRAL-04 Verdict — Live Prospective Prefix-Only Forecasting on 120 Fresh Nanbeige 4.3-3B Roots

- **Verdict Code:** `LIVE_PROSPECTIVE_FORECASTING_REPLICATED_ON_FRESH_NANBEIGE_NPU_ROOTS`
- **Confirmation Authorized:** `false` (all sealed confirmation reserves untouched: **`0` reads**; `nb_ebr_pt_01_sealed_confirm_64` hash-excluded only, never evaluated)
- **Production Safety Claim:** `false`
- **Hardware & Compute Envelope:** Existing frozen `Nanbeige/Nanbeige4.3-3B` (`1839e48bbb22c1991b1b7ff53122a26d981fc82d`, `weights_frozen = True`) executed strictly on **AMD Ryzen AI XDNA2 NPU** (`0.0 MiB` discrete GPU VRAM, `cuda_initialized = False`, `paid_compute_usd = 0.0`, zero feature search, zero refitting, zero threshold re-tuning).
- **Physical & Cryptographic Pre-Terminal Causality Receipt:**
  - `split_vs_unsplit_hidden_max_abs_diff = 0.0`, `split_vs_unsplit_L40_prob_max_diff = 0.0`, `min_cosine_vs_archived = 0.999443`, `terminal_verdict_match_rate = 1.0`.
  - **`480/480` fresh plays (`2,400/2,400` pre-terminal forecast lines)** verified against an unbroken SHA-256 hash chain anchored to `frozen_observers_manifest.json` (`333ddcf56486... -> 9b184e564546...`) with **`100%` strict monotonic causality** (`ts_frozen < ts_stage1(L10/L21) < ts_stage2(L28/L35/L40) < ts_terminal`).
  - Minimum physical lead times before terminal LM-head answer existed: **`12.47 s`** from Stage 1 (`L21` Pass-0 exit) and **`1.75 s`** from Stage 2 (`L40` pre-terminal).
- **EvalMath Strict Gate (`bc45006d`):** `0/18` `READY_FOR_REVIEW` (`confirmation_authorized = 0/18`) — having `N=80` and `N=60 >= 59` eliminated `sham_quantile_uncalibrated`, and both `fresh_N1N4_80r L35` (`+0.106` to `+0.126 > floor 0.086`) and `fresh_N4_ood_60r L40` (`+0.096` to `+0.100 > floor 0.077`) cleanly clear the 32-sham mechanistic variation floor, blocking only on `target_below_mechanistic_variation_floor` (`target_effect=0.05 < floor`) and `confirmation_underpowered`.

## Core Answer: Does the Frozen 1D Scalar Witness Forecast Resolution Live on Genuinely Fresh Roots?
**Yes — the archived `NK-SPIRAL-03` results replicate almost to the third decimal place on 120 genuinely fresh Nanbeige 4.3-3B roots, with every forecast committed and `os.fsync()`'d to disk before the remaining layers and terminal answer execute:**

1. **`fresh_N1N4_80r` (`80` fresh roots, `320` plays — Frozen `obs_all_N1N4`):**
   - Stage-3 post-hoc terminal confidence oracle: `AUROC = 0.7252`, `FCR = 24.06%`.
   - Frozen `NK_WBS_1d` committed in **Stage 2 (`L40`, `>= 1.75 s` before terminal answer)**: **`AUROC = 0.9614`, `1-B = 0.9254`, `FCR = 5.63%`** (archived `NK-SPIRAL-03`: `0.9580` / `5.21%`), beating prefix clock (`0.6183`) by **`+0.343` `[+0.291, +0.398]`**, beating prefix clock + Pass-0 confidence (`0.6879`, `FCR 30.3%`) by **`+0.274` `[+0.224, +0.323]`**, beating `Shuf_p95` (`0.7087`), and holding across all four regimes (`N1=0.985`, `N2=0.919`, `N3=0.939`, `N4=0.995`).
   - Pre-frozen `cov_70` selective abstention (`71%` achieved coverage, `29%` abstention, zero re-tuning) achieves **`AUROC = 0.9860`, `FCR = 0.44%`** (`cov_50` at `47%` cov: **`0.9927` AUROC, `0.00%` FCR**).
2. **True Live Resolution Forecasting (`fresh_N1N4_resolve_vs_rw`: `133` fresh Pass-0-wrong plays / `71` roots — `35` `CORRECT_REVISION` vs `98` `STABLE_WRONG`):**
   - Stage-3 post-hoc terminal confidence oracle is at **chance (`AUROC = 0.5073`, `FCR = 51.1%`)**.
   - Frozen `NK_WBS_1d` at **`L40`** forecasts which wrong Pass-0 trajectories will self-correct vs lock in at **`AUROC = 0.9411`, `1-B = 0.8927`, `FCR = 12.8%`** (archived `NK-SPIRAL-03`: `0.9415`), beating `CLK+P0` (`0.7370`) by **`+0.204` `[+0.100, +0.311]`**; pre-frozen `cov_70` (`56%` cov) reaches **`AUROC = 0.9940`, `FCR = 1.35%`** (`cov_50 -> 1.0000` AUROC, `0.00%` FCR).
3. **Unseen-Regime Live OOD Transfer (`fresh_N4_ood_60r`: `60` fresh `N4` roots / `240` plays — Frozen `obs_N1N3_only` NEVER trained on `N4`):**
   - Replicates BOTH the **honest Pass-0 null** (`L10=0.521`, `L21=0.615`, `L28=0.572 < Shuf_p95 0.629–0.641`, unsupervised `tau_OOD` abstaining `90.8–92.5%`) AND the **sharp `L40` OOD phase transition**: **`AUROC = 0.9037`, `1-B = 0.8736`, `FCR = 4.58%`** (archived `NK-SPIRAL-03`: `0.9171` / `3.65%`; 1D `0.9037` again outperforms 5D `Wpx = 0.8776` OOD!), beating `CLK` (`0.5910`) by **`+0.313` `[+0.251, +0.367]`**, beating `CLK+P0` (`0.6518`) by **`+0.252` `[+0.193, +0.308]`**, and beating Stage-3 oracle (`0.6779`) by `+0.226`.
   - Pre-frozen `cov_70` (`52%` cov / `48%` abst) hits **`AUROC = 0.9856`, `FCR = 0.00%`** (`cov_85` at `78%` cov: `0.9451` AUROC, `1.06%` FCR), while unsupervised `tau_OOD` independently flags **`86.7%`** as regime-shifted (vs `6.9%` on `fresh_N1N4_80r`).
   - On fresh unseen-`N4` `RESOLVE` vs `REINFORCE_WRONG` (`115` plays, Stage-3 oracle `0.5502`), `L40` `NK_WBS_1d` emerges at **`AUROC = 0.8217`, `FCR = 8.70%`** (`+0.214` CI+ vs `CLK+P0`; `cov_70` `40%` cov → **`0.9729` AUROC, `0.00%` FCR**).

## Honest Negatives & Boundaries
1. **Pass-0 (`L10/L21`) is NOT yet strong enough on `N2`/`N3` or unseen `N4`:** On `fresh_N1N4_80r` at `L21` (Pass-0 exit), `NK_WBS_1d` (`0.7180`) beats prefix clock (`0.6178`, `+0.100` CI+) and excels on `N1` (`0.920`), but is near chance on `N2` (`0.487`), modest on `N3` (`0.631`), and only marginally above `CLK+P0` (`0.6882`, `dAU = +0.030`, CI `[-0.005, +0.066]`). On unseen `N4`, `L10/L21/L28` are strictly null (`0.521–0.615`), and on unseen-`N4` `RESOLVE vs RW` even `L35` is still null (`0.461`), emerging sharply only at `L40` (`0.822`).
2. **Strict `EvalMath` remains open (`0/18` `READY_FOR_REVIEW`):** Although `L35` (`fresh_N1N4_80r`) and `L40` (`fresh_N4_ood_60r`) clear their 32-sham variation floors (`+0.116 > 0.086` and `+0.098 > 0.077`), `fresh_N1N4_80r L40` (`+0.144–0.154`) falls just below its worst-sham floor (`0.1585`), and all contrasts require `target_effect > variation_floor` and larger fresh root pools (`n_future`) for formal `EvalMath` qualification.
3. **Single architecture (`Nanbeige 4.3-3B` NPU Q4_1):** Consistent with per-architecture calibration guidance, these frozen witnesses apply specifically to `Nanbeige 4.3-3B` (`nanbeige-4.3-3b-npu`); cross-architecture calibration remains separate.

## Receipts
- Frozen observer manifest (committed prior to NPU run): [receipts/frozen_observers_manifest.json](receipts/frozen_observers_manifest.json)
- Live hash-chained pre-terminal forecasts (`2,400` lines): [receipts/live_pre_terminal_forecasts.jsonl](receipts/live_pre_terminal_forecasts.jsonl)
- Separate terminal outcomes (`480` lines): [receipts/live_terminal_outcomes.jsonl](receipts/live_terminal_outcomes.jsonl)
- Live NPU run & parity receipt: [receipts/live_npu_run_receipt.json](receipts/live_npu_run_receipt.json)
- Pure-CPU evaluation & verdict receipts: [receipts/nk_spiral_04_prospective_evaluation.json](receipts/nk_spiral_04_prospective_evaluation.json) · [receipts/nk_spiral_04_verdict.json](receipts/nk_spiral_04_verdict.json)
