# NK-SPIRAL-05 Verdict — Selective Extra EBR/Loop Control via Frozen `NK_WBS_1d` Witness on 108 Brand-New Fresh Nanbeige 4.3-3B Roots

- **Verdict Code:** `SELECTIVE_EBR_CONTROL_BEATS_FIXED_BUDGET_AND_CONFIDENCE_ID_AND_OOD`
- **Experiment ID:** `NK-SPIRAL-05-SELECTIVE-EBR-LOOP-CONTROL-FRESH-NANBEIGE`
- **Model & Hardware:** Frozen `Nanbeige/Nanbeige4.3-3B` (`1839e48bbb22c1991b1b7ff53122a26d981fc82d`) on AMD Ryzen AI XDNA2 NPU (`0.0 MiB` discrete GPU VRAM, `cuda_initialized = false`, `$0.00` paid compute)
- **Zero New Training / Zero Feature Search:** Reused unmodified `NK-SPIRAL-03` 1D scalar `NK_WBS_1d` observers (`obs_all_N1N4` `a59ea93fd9a0`, `obs_N1N3_only` `27aecda0a2c2`) and frozen Riemannian `PosGateInterPassEBRModule` checkpoints (`ebr_all` `7a648010c0c7`, `ebr_ood` `ed59033ec69d`, 2.51M params, CPU-only `< 2 ms`).
- **Fresh Data & Firewall:** `108` brand-new Stagecraft roots (`432` plays: `64` `N1–N4` + `44` extra `N4` → `64` fresh `N1–N4` roots & `60` fresh unseen-`N4` roots), cryptographically disjoint from all archived `NB-EBR-PT-01` splits, all `NK-SPIRAL-04` fresh roots, `nb_ebr_pt_01_sealed_confirm_64`, and `blc17_sealed_72` (`1,936` unique digests, `0` overlaps). **Sealed reserve reads = `0`.**
- **4-Stage Physical Causality:** `1,296/1,296` SHA-256 hash-chained pre-terminal control decisions verified (`anchor = 2accc1d774ee`, `head = 8eed47c58ef1`), `432/432` strict monotonic order `ts_frozen < Stage1(L21) < Stage2(L35/L40) < Stage3(base2) < Stage4(extra_ebr)` (`min lead L40 → terminal = 2,139.6 ms`, `L40 → EBR = 19,058.7 ms`).
- **Governance & Boundaries:** `confirmation_authorized = false` · `production_safety_claim = false` · `EvalMath --strict` (`bc45006d`) = `0/12` `READY_FOR_REVIEW` (see Section 5).

---

## 1. Headline Control Outcome (Exact Pre-Frozen `L40 cal50` Trigger — Zero Test Tuning)

Each extra EBR Pass-1 replay executes `22` loop layers from cached `(h_after_loop0, h_L10)` = **`+1.0` loop pass = `+0.50` standard 2-pass forwards** (or `+19/44 = +0.4318` forwards if aborting `L41..L43` directly at `L40`). Theoretical ceiling is **`2.000`** verified solves per extra full forward.

### A. Fresh In-Distribution Control (`fresh_ctrl_N1N4_64r` — 64 Fresh Roots, 256 Plays; `base2 = 64.45%`, Always-On EBR = `98.83%`)

Matched budget set strictly by frozen `obs_all_N1N4` `L40 cal50` trigger: **`k = 91/256` (`35.55%` routed = `+0.1777` extra full forwards/play)**.

| Router Policy (Matched `k = 91`) | Final Solve Rate | Gain (pp) | Fixed / Reg | Solves / Extra Full Fwd | Solves / L40-Abort Fwd | Already-Valid Untouched (0 KL Drift) | Paired Root Contrast (`L40` minus Baseline) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Router_NK_WBS_1d_L40` (primary)** | **94.14%** | **+29.69** | **77 / 1** | **1.670** | **1.934** | **92.12%** | Reference (85.4% of oracle efficiency) |
| `Router_NK_WBS_1d_L35` | 91.80% | +27.34 | 71 / 1 | 1.538 | 1.781 | 88.48% | — |
| `Router_P0_Conf` (Pass-0 logit-lens) | 81.64% | +17.19 | 44 / 0 | 0.967 | 1.120 | 72.12% | `+12.50 pp [+8.59, +16.80]`, `30W/2L`, `p = 2.5e-7` |
| `Router_NK_WBS_1d_L21` (Pass-0 ref) | 81.25% | +16.80 | 44 / 1 | 0.945 | 1.094 | 71.52% | `+12.89 pp [+8.98, +16.80]`, `31W/2L`, `p = 1.3e-7` |
| `Router_Terminal_Conf` (`L43` LM-head) | 80.47% | +16.02 | 42 / 1 | 0.901 | 1.043 | 70.91% | `+13.67 pp [+8.98, +18.36]`, `31W/3L`, `p = 7.7e-7` |
| `Router_Shuffled32_L40` (mean / p95) | 78.39% / 83.59% | +13.94 | — | 0.784 / 1.077 | — | — | `L40` exceeds `p95` by `+10.55 pp` |
| `Router_FixedBudget_Random` (exact) | 76.67% | +12.22 | 31.6 / 0.4 | 0.688 | 0.796 | 64.45% | `+17.47 pp [+14.09, +20.79]`, `53W/7L`, `p < 1e-8` |
| `Router_Oracle` (ceiling) | 99.22% | +34.77 | 89 / 0 | 1.956 | 2.265 | 98.79% | — |

At the frozen **`L40 cov70`** operating point (`k = 125/256` = `48.83%` routed, `+0.244` extra full forwards/play), `Router_NK_WBS_1d_L40` achieves **`98.83%` solve rate — 100.0% of Always-On EBR (`89/89` fixable errors captured)** at under half the extra compute (`1.408` vs `0.688` solves/fwd, `2.05×` efficiency), beating `Router_Terminal_Conf` (`89.45%`, `24W/0L`, `p = 1.2e-7`) and Fixed-Budget Random (`81.24%`, `60W/0L`, `p < 1e-12`). At tight budget (`b_010`, `k = 26`), `L40` reaches **`1.923` solves/extra full forward** (96.2% precision vs `1.000` for `Terminal_Conf`).

### B. Fresh Zero-Shot Unseen-Regime OOD Control (`fresh_ctrl_N4_ood_60r` — 60 Fresh `N4` Roots, 240 Plays; ZERO `N4` Training in Observer OR EBR; `base2 = 66.25%`, Always-On `ebr_ood` = `91.25%`)

Matched budget set strictly by frozen `obs_N1N3_only` `L40 cal50` trigger: **`k = 105/240` (`43.75%` routed = `+0.2188` extra full forwards/play)**.

| Router Policy (Matched `k = 105`) | Final Solve Rate | Gain (pp) | Fixed / Reg | Solves / Extra Full Fwd | Solves / L40-Abort Fwd | Already-Valid Untouched | Paired Root Contrast (`L40` minus Baseline) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Router_NK_WBS_1d_L40` (primary)** | **88.75%** | **+22.50** | **58 / 4** | **1.029** | **1.191** | **77.99%** | Reference (84.4% of oracle efficiency) |
| `Router_NK_WBS_1d_L35` | 81.25% | +15.00 | 40 / 4 | 0.686 | 0.794 | 65.41% | — |
| `Router_NK_WBS_1d_L21` (Pass-0 ref) | 80.42% | +14.17 | 38 / 4 | 0.648 | 0.750 | 62.89% | `+8.33 pp [+5.42, +11.25]`, `20W/0L`, `p = 1.9e-6` |
| `Router_P0_Conf` (Pass-0 logit-lens) | 79.17% | +12.92 | 35 / 4 | 0.590 | 0.684 | 62.26% | `+9.58 pp [+5.83, +13.75]`, `25W/3L`, `p = 2.7e-5` |
| `Router_Terminal_Conf` (`L43` LM-head) | 78.33% | +12.08 | 33 / 4 | 0.552 | 0.640 | 59.12% | `+10.42 pp [+7.08, +13.75]`, `25W/0L`, `p = 6.0e-8` |
| `Router_Shuffled32_L40` (mean / p95) | 77.11% / 81.85% | +10.86 | — | 0.496 / 0.713 | — | — | `L40` exceeds `p95` by `+6.90 pp` |
| `Router_FixedBudget_Random` (exact) | 77.19% | +10.94 | 28.0 / 1.8 | 0.500 | 0.579 | 56.25% | `+11.56 pp [+9.17, +13.91]`, `47W/2L`, `p < 1e-8` |
| `Router_Oracle` (ceiling) | 92.92% | +26.67 | 64 / 0 | 1.219 | 1.412 | 77.36% | — |

At tight OOD budget (`b_010`, `k = 24`), `Router_Terminal_Conf` yields **`0.000` solves/extra full forward** (`0` fixes — miscalibrated on overconfident wrong-basin prose attractors), whereas `Router_NK_WBS_1d_L40` achieves **`1.083` solves/extra full forward**. At frozen `L40 cov70` (`k = 141/240` = `58.75%`), `L40` reaches **`91.25%` (100.0% of Always-On `ebr_ood`, `64/64` fixable errors)**, beating `Terminal_Conf` (`87.92%`, `8W/0L`, `p = 0.0078`).

---

## 2. Control Action Ablation: Unguided Native `loop3` Negative Control

On the first `16` brand-new roots (`64` plays across `N1–N4`), running Nanbeige 4.3-3B natively with `num_loops = 3` (`+0.50` full forward, unguided):
- `base2` solve rate: **`62.50%`** (`40/64`) → `loop3` solve rate: **`0.00%`** (`0/64`), `format_ok = 0.00%`, **`0` fixed / `40` regressed**, net **`-40`**, **`-1.250` solves per extra full forward**.
- **Takeaway:** Extra loop compute on a 2-loop pretrained model is **destructive without manifold-stabilized EBR dynamics**; selective control requires pairing the frozen `NK_WBS_1d` witness with the frozen unit-RMS-sphere `PosGateInterPassEBRModule`.

---

## 3. Measured Live Wall-Clock Speedup on XDNA2 NPU (`0.0 MiB` GPU VRAM)

On Batch 0 (`16` fresh plays, `5/16` = `31.25%` routed by frozen `NK_WBS_1d(L40) cal50`), slicing `h_after_loop0` and `h_L10` to only the routed subset saved real wall-clock NPU compute:
- Full-batch EBR replay (`16/16`): **`15.812 s`**
- Selective routed EBR replay (`5/16`): **`5.562 s`**
- **Measured EBR wall-clock speedup: `2.843×` (`64.83%` EBR wall-clock time saved)**, zero discrete GPU VRAM used.

---

## 4. Honest Limitations: `L21` Pass-0 Weakness & No Early-Exit Overclaim

- **No large early-exit savings claimed:** Confirming `NK-SPIRAL-04`'s caveat, `NK_WBS_1d(L21)` (Pass-0 exit) remains substantially weaker than `L40` in both ID (`+12.89 pp` behind `L40`, `31W/2L`) and unseen-`N4` OOD (`+8.33 pp` behind `L40`, `20W/0L`; frozen `L21 cal50` routes only `10/240` plays = `4.17%` for `+1.25 pp`).
- **Intervention depth:** Reliable witness-driven control currently emerges **late in Pass 1 (`L35–L40`)**, saving the redundant extra EBR replay on already-valid trajectories (`78%–92%` untouched, `2.0×–2.8×` EBR speedup) rather than truncating Pass 1 early.
- **OOD abstention honesty:** On unseen `N4`, `obs_N1N3_only`'s Mahalanobis OOD detector flags **`92.50%`** of plays as out-of-distribution (`ood_l40_abst = 0.925`), appropriately signaling distribution shift even where the 1D witness rank ordering retains strong control utility.

---

## 5. `EvalMath --strict` (`bc45006d`) Audit Status (`0/12` `READY_FOR_REVIEW`)

All `12/12` unmodified `EvalMath preflight.py --strict --report` contrasts return `BLOCKED / TARGET_BELOW_EFFECT_FLOOR` (`confirmation_authorized = false`):
- Mean paired per-root control effects are large and positive (`+0.1367` to `+0.1747` on `N1–N4` 64r; `+0.1042` to `+0.1164` on `N4` OOD 60r), with paired root sign tests `p < 10^-6`.
- However, because each root contains only **`4` plays** (granularity `0.25` per play), `EvalMath`'s per-world worst-of-32-shams statistic (`max_d |sham_{d,i}|` per single 4-play root) sets a `95%/95%` variation floor of **`0.3906`** (`64r`) and **`0.3672`** (`60r`) — exceeding the entire theoretical always-on EBR ceiling (`0.3438` ID / `0.2500` OOD), so even an omniscient Oracle router cannot clear it at 4 plays/root.
- Receipts are preserved verbatim with zero threshold or sham tampering; sealed confirmation sets remain untouched (`0` reads).
