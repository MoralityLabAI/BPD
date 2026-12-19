# Dory RLT-GPU-04 results

Learned recipient-conditioned allocation across recurrent visits achieved **9.24%** (142/1,536) simultaneous reversible correctness on the four length-two words (`II`, `IX`, `XI`, `XX`), compared to **8.66%** (133/1,536) for the training-selected static baseline — a **+0.59 percentage point** development effect (`+0.005859375`, 95% root bootstrap **[−1.30, +2.47] pp**, 4 positive / 3 negative / 5 tied roots, 39 paired gains vs 30 losses). This misses the registered **+10-point** minimum meaningful improvement by 9.41 percentage points. Crucially, `adaptive` tied its same-target shuffled allocation control (`shuffle`: **9.24%**, 142/1,536; contrast **+0.00 pp**, 95% CI **[−0.20, +0.20] pp**, 1 positive / 1 negative / 10 exact ties, 4 gains vs 4 losses), failing the shuffle veto, and slightly trailed a single pooled static schedule `grid3` (75:25, **9.38%**, 144/1,536). Pinned EvalMath (`814bc8f4bdac895f13c2811a204ba711503b8516`, `--report --strict`) returned **`PILOT_EFFECT_BELOW_FLOOR`**, statistical gate **`BLOCKED`**, exit code **2**. Retire this frozen-lens allocation recipe and preserve all twelve registered roots.

## Protocol, provenance, and scope

- **Source commit:** `55dd5c24105d7bac3114025f3688521693b54efe` (`source_sha256`: `6e64358a0acc5d57344175646c6f7937872e332d648a9d1fdbc6fd6009968559`). All execution source files remained unmodified throughout training, audit, and replay checks.
- **Independent unit:** 12 fresh model/symbol roots `1262401..1262412` (excluded smoke `1262499`), 40 training prefixes and 128 held length-three prefixes per root, 20 continuation words (**430,080** held endpoints across 14 arms). Within-root prefixes and words are repeated observations.
- **Frozen shared direction lens:** Each root trained a native synthetic TRM teacher (128 AdamW updates), then fit one shared rank-four direction lens (96 AdamW updates, `lr=0.004`, `wd=0.01`, cyclic `alpha` schedule `0 / 0.25 / 0.5 / 0.75 / 1`) and froze both teacher and lens. Every root verified exact `teacher_sha256` and `frozen_lens_sha256` invariance across all 14 arms.
- **Scope:** Development only. Zero confirmation access, zero cloud spend, zero model downloads, zero protected cohort access.

## Registered 14-arm held evaluation (430,080 endpoints)

Each length-two path spends cumulative chord `r` (initial per-token `L` radius): `alpha * r` before the first operation and `(1 - alpha) * r` before the second. Short words receive only `alpha * r` and are descriptive. Exact H-state equality (`h_equal = true`) and full-head equality (`head = 0.0`) held at both writes for every root and arm.

| Arm | Four reversible (`rev2`, %) | Complete length-two (`full2`, %) | All six reversible (`rev_all`, %) | Complete 20 (`full`, %) | Reset correct (%) | Reset recovered | Gross reset corruption (%) | Mean `alpha` | Mean within-root `std(alpha)` | Max path/radius error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `grid0` (0:100) | 76 (4.95) | 4.95 | 0.20 | 0.20 | 99.30 | 31 | 19 (0.09) | 0.000 | 0.0000 | 9.54e-7 |
| `grid1` (25:75) | 70 (4.56) | 4.23 | 0.59 | 0.46 | 99.32 | 41 | 25 (0.12) | 0.250 | 0.0000 | 1.43e-6 |
| `grid2` (50:50) | 100 (6.51) | 5.47 | 1.04 | 0.52 | 99.34 | 46 | 27 (0.13) | 0.500 | 0.0000 | 9.54e-7 |
| `grid3` (75:25) | 144 (9.38) | 7.49 | 2.02 | 1.17 | 99.31 | 54 | 40 (0.19) | 0.750 | 0.0000 | 1.43e-6 |
| `grid4` (100:0) | 123 (8.01) | 5.99 | 3.71 | 2.41 | 99.36 | 66 | 41 (0.19) | 1.000 | 0.0000 | 1.43e-6 |
| `constant` (learned) | 99 (6.45) | 5.66 | 0.98 | 0.52 | 99.34 | 46 | 27 (0.13) | 0.477 | 0.0000 | 1.43e-6 |
| **Train-selected static** | **133 (8.66)** | **6.64** | **3.32** | **2.02** | — | — | **37 (0.17)** | — | — | — |
| **`adaptive` (6-param)** | **142 (9.24)** | **7.62** | **1.50** | **0.85** | **99.34** | **47** | **28 (0.13)** | **0.475** | **0.1225** | **9.54e-7** |
| `shuffle` (same-target) | 142 (9.24) | 7.68 | 1.50 | 0.85 | 99.34 | 48 | 29 (0.13) | 0.475 | 0.1225 | 9.54e-7 |
| `wrong_target` | 0 (0.00) | 0.00 | 0.00 | 0.00 | 99.27 | 46 | 40 (0.19) | 0.474 | 0.0302 | 9.54e-7 |
| `clean` | 3 (0.20) | 0.20 | 0.00 | 0.00 | 99.25 | 0 | 0 (0.00) | 0.000 | 0.0000 | 0.00e+0 |
| `sham0` | 3 (0.20) | 0.20 | 0.07 | 0.07 | 99.27 | 42 | 38 (0.18) | 0.475 | 0.1225 | 9.54e-7 |
| `sham1` | 2 (0.13) | 0.13 | 0.07 | 0.07 | 99.30 | 40 | 29 (0.13) | 0.475 | 0.1225 | 9.54e-7 |
| `sham2` | 2 (0.13) | 0.13 | 0.07 | 0.07 | 99.28 | 45 | 37 (0.17) | 0.475 | 0.1225 | 1.43e-6 |
| `sham3` | 3 (0.20) | 0.20 | 0.13 | 0.13 | 99.37 | 60 | 33 (0.15) | 0.475 | 0.1225 | 1.43e-6 |

*Note:* `audit.py` checks per-token radius, per-write chord, and cumulative path errors directly from archived `L`, `L0`, `L1`, `L1_edit` across all 14 arms and 12 roots; the worst error across all 430,080 held endpoints was **1.907349e-6** against the `1e-4` limit.

## Root-level paired effects, static selection, and allocation variation

Training-only static baseline selection across the 12 roots chose **`grid0` (6 roots)**, **`grid4` (5 roots)**, **`grid3` (1 root)**, and **`constant` (0 roots)**. All 12 registered roots are retained in the ITT analysis, including four zero-recovery roots (`1262401`, `1262405`, `1262407`, `1262412`).

| Root | Selected static | Held `selected` | Held `adaptive` | Held `shuffle` | Held `grid3` (75:25) | Held `grid4` (100:0) | Held 5-grid union (oracle) | Primary (`adapt - sel`, pp) | Gain / Loss | `const_alpha` | `adapt` mean (`std`) | Within-target `std(alpha)` | `alpha(t=0)` vs `alpha(t=1)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1262401` | `grid0` | 0 | 0 | 0 | 0 | 0 | 0 | +0.00 | 0 / 0 | 0.499 | 0.411 (0.1118) | 0.0196 | 0.521 / 0.301 |
| `1262402` | `grid4` | 42 | 34 | 35 | 39 | 42 | 44 | −6.25 | 2 / 10 | 0.454 | 0.476 (0.1749) | 0.0286 | 0.304 / 0.649 |
| `1262403` | `grid0` | 15 | 11 | 11 | 6 | 2 | 25 | −3.12 | 4 / 8 | 0.496 | 0.402 (0.1332) | 0.0124 | 0.535 / 0.270 |
| `1262404` | `grid4` | 43 | 51 | 51 | 50 | 43 | 59 | +6.25 | 14 / 6 | 0.575 | 0.584 (0.1552) | 0.0514 | 0.731 / 0.438 |
| `1262405` | `grid3` | 0 | 0 | 0 | 0 | 0 | 0 | +0.00 | 0 / 0 | 0.557 | 0.518 (0.0429) | 0.0105 | 0.560 / 0.476 |
| `1262406` | `grid4` | 8 | 6 | 5 | 7 | 8 | 8 | −1.56 | 0 / 2 | 0.431 | 0.470 (0.1791) | 0.0335 | 0.646 / 0.294 |
| `1262407` | `grid0` | 0 | 0 | 0 | 0 | 0 | 0 | +0.00 | 0 / 0 | 0.466 | 0.482 (0.1408) | 0.0189 | 0.342 / 0.621 |
| `1262408` | `grid0` | 0 | 3 | 3 | 3 | 3 | 3 | +2.34 | 3 / 0 | 0.417 | 0.398 (0.0210) | 0.0056 | 0.418 / 0.378 |
| `1262409` | `grid0` | 1 | 1 | 1 | 1 | 1 | 1 | +0.00 | 0 / 0 | 0.413 | 0.407 (0.1687) | 0.0259 | 0.241 / 0.574 |
| `1262410` | `grid4` | 22 | 28 | 28 | 30 | 22 | 31 | +4.69 | 10 / 4 | 0.485 | 0.574 (0.1575) | 0.0198 | 0.418 / 0.731 |
| `1262411` | `grid4` | 2 | 8 | 8 | 8 | 2 | 9 | +4.69 | 6 / 0 | 0.511 | 0.572 (0.1647) | 0.0146 | 0.737 / 0.408 |
| `1262412` | `grid0` | 0 | 0 | 0 | 0 | 0 | 0 | +0.00 | 0 / 0 | 0.423 | 0.403 (0.0207) | 0.0045 | 0.424 / 0.383 |
| **Total / Mean** | — | **133** | **142** | **142** | **144** | **123** | **180** | **+0.59** | **39 / 30** | **0.477** | **0.475 (0.1225)** | **0.0204** | — |

### Registered and descriptive contrasts (50,000-draw root bootstrap)

| Contrast | Mean (pp) | 95% root bootstrap CI (pp) | Roots (+ / − / 0) | Paired gain / loss | Role |
|---|---:|---:|---:|---:|---|
| **`adaptive` − train-selected static** | **+0.59** | **[−1.30, +2.47]** | **4 / 3 / 5** | **39 / 30** | **Primary (1 planned comparison)** |
| `adaptive` − `shuffle` (same-target) | +0.00 | [−0.20, +0.20] | 1 / 1 / 10 | 4 / 4 | Registered veto (`> 0` required; **failed**) |
| `adaptive` − `wrong_target` | +9.24 | [+2.86, +16.99] | 8 / 0 / 4 | 142 / 0 | Registered veto (`> 0`; passed) |
| `adaptive` − mean matched sham | +9.08 | [+2.80, +16.67] | 7 / 0 / 5 | — | Registered veto (`> 0`; passed) |
| `adaptive` − `constant` | +2.80 | [+0.46, +5.99] | 5 / 0 / 7 | 46 / 3 | Descriptive |
| `adaptive` − `grid3` (75:25) | −0.13 | [−1.11, +0.85] | 2 / 3 / 7 | 8 / 10 | Descriptive |
| `adaptive` − `grid4` (100:0) | +1.24 | [−0.78, +3.26] | 4 / 2 / 6 | 38 / 19 | Descriptive |
| `grid3` (75:25) − `grid2` (50:50) | +2.86 | [+0.07, +6.38] | 5 / 1 / 6 | 54 / 10 | Descriptive |
| Held oracle best-fixed-per-root − selected static | +1.56 | [+0.39, +2.99] | 4 / 0 / 8 | 29 / 5 | Diagnostic |
| Held oracle 5-grid union − best-fixed-per-root | +1.50 | [+0.20, +3.26] | 5 / 0 / 7 | 23 / 0 | Diagnostic (state-conditioning ceiling) |
| Held oracle 5-grid union − selected static | +3.06 | [+0.98, +5.47] | 6 / 0 / 6 | 47 / 0 | Diagnostic (total oracle ceiling) |

### Fit-to-held behavior (40 train vs 128 held prefixes per root)

| Candidate | Train `rev2` (%) | Train mean CE | Held `rev2` (%) | Held − Train (pp) |
|---|---:|---:|---:|---:|
| `grid0` (0:100) | 14/480 (2.92) | 2.8978 | 76/1,536 (4.95) | +2.03 |
| `grid1` (25:75) | 16/480 (3.33) | 2.9660 | 70/1,536 (4.56) | +1.22 |
| `grid2` (50:50) | 18/480 (3.75) | 2.9976 | 100/1,536 (6.51) | +2.76 |
| `grid3` (75:25) | 32/480 (6.67) | 2.9383 | 144/1,536 (9.38) | +2.71 |
| `grid4` (100:0) | 41/480 (8.54) | 2.9073 | 123/1,536 (8.01) | −0.53 |
| `constant` | 19/480 (3.96) | 2.9838 | 99/1,536 (6.45) | +2.49 |
| `adaptive` | 29/480 (6.04) | 2.8303 | 142/1,536 (9.24) | +3.20 |

`adaptive` achieved the lowest mean training CE (`2.8303`), yet trailed `grid4` (8.54%) and `grid3` (6.67%) on training joint exact correctness (`6.04%`), and gained `+3.20 pp` from fit to held — showing the miss is **not** a generalization/overfitting collapse.

## Mechanistic interpretation: measured findings vs proposed explanations

**Measured findings:**
1. **Weak state-dependent scheduling headroom under the frozen lens:** Even an omniscient held-out per-recipient oracle selecting the best of `{0, 0.25, 0.5, 0.75, 1.0}` for every recipient reaches only **180/1,536 (11.72%)** — just **+3.06 pp** above `selected_static` (8.66%) and **+1.50 pp** above per-root held-best static (10.22%), far below the registered +10 pp floor.
2. **Severe direction-lens quality ceiling and one-sided recovery:** Four of twelve roots (`1262401`, `1262405`, `1262407`, `1262412`) scored `0/128` across every arm (including the 5-grid oracle union), and `1262409` matched `clean` at `1/128`. Across the four high-recovery roots (`1262402`, `1262403`, `1262404`, `1262410`), 155/159 oracle-union hits occurred on only one of the two target bits per root (`tgt=1` on `1262402` and `1262410`; `tgt=0` on `1262403` and `1262404`).
3. **Target-bit allocation collapse (not recipient-state conditioning):** Although within-root `std(adaptive_alpha)` averaged `0.1225`, **within-target-bit** `std(adaptive_alpha | target)` averaged only **`0.0204`** (`0.0045`–`0.0514`, ~3% of total variance). The first frozen latent coordinate `z[:,0]` is directly supervised to `2*state - 1 = -(2*target - 1)` during lens training (`r = +0.8674` to `+0.9854` across all 12 roots). On active roots, `w_z[0]` and `w_tgt` learned opposite signs of `~0.34–0.43`, creating a `~0.30–0.35` split between `alpha(target=0)` and `alpha(target=1)` while leaving recipients within a target class nearly constant. Because `shuffle` permutes within target bit, it preserved this entire target-bit shift and matched `adaptive` identically (`142/1,536` vs `142/1,536`, `0.00 pp`).
4. **Allocator optimization ceiling (`constant` trapped near 0.50):** With 96 AdamW updates at `lr=0.004` (`wd=0.01`) from zero, the 1-parameter `constant` allocator remained bounded inside `alpha in [0.413, 0.575]` (mean `0.477`), was selected on `0/12` roots, and scored `99/1,536 (6.45%)` (vs `grid2 = 0.50` at `100/1,536 = 6.51%`). By having two collinear target features (`z[:,0]` and `2*target-1`), `adaptive` achieved roughly double the effective logit excursion in 96 steps (`alpha ~ 0.73` on the recoverable target bit), explaining why `adaptive` beat `constant` by `+2.80 pp` (`95% CI [+0.46, +5.99]`) while tying `shuffle` (`0.00 pp`) and `grid3` (`−0.13 pp`).

**Proposed explanations (not directly intervened on here):**
- Cyclic `alpha` lens training (`0..1`) appears to trade off single-write capacity (GPU-02 `CE once` reached `11.78%` vs GPU-04 `grid4` `8.01%`, though on disjoint roots) in favor of intermediate `grid3` (`75:25`, `9.38%`) without creating distinct trajectories where different recipients need opposite splits.
- Without first improving the direction lens itself (so both visits carry substantial, complementary causal leverage across both target bits), neither a larger allocator nor longer allocator optimization can clear +10 pp over a strong static schedule in this unary-algebra TRM regime.

## Independent audit, replay, and EvalMath

- **Independent NumPy audit (`audit.audit()`):** Verified all 12 raw NPZ SHA-256 hashes, all 430,080 held endpoints, train/held prefix disjointness, train selection rules, shuffle permutations, exact `alpha` reconstruction from archived `train_z`/`held_z` and fitted parameters (max absolute error **`9.615e-8`** <= `2e-6`), and physical delivery geometry (max error **`1.907349e-6`** <= `1e-4`).
- **Upstream `audit.py` CLI bug preserved:** On full non-smoke runs (`not smoke and not partial`), `audit.py` line 127 evaluates `x.mean() >= .10` on a NumPy array, returning `numpy.bool_` (`np.False_`). `json.dumps()` then raises `TypeError: Object of type bool is not JSON serializable` (`leased-attempt4.log`, exit `1`). This did not affect any assertion in `audit()`, but aborted `supervise.py` before its automatic development replay stage. The execution source file was left unmodified to preserve exact `source_sha256` parity with `55dd5c24105d7bac3114025f3688521693b54efe`.
- **EvalMath (`814bc8f4bdac895f13c2811a204ba711503b8516`, `--report --strict`):** Returned exit code **`2`**, verdict **`PILOT_EFFECT_BELOW_FLOOR`**, statistical gate **`BLOCKED`**, `confirmation_authorized = false`, `mean_pilot_effect = 0.005859375`, `pilot_world_sigma = 0.03511677`, `observed_worst_sham = 0.0078125` (0.78125 pp), `reasons = ["heldout_unsealed", "sham_quantile_uncalibrated", "pilot_effect_not_above_mechanistic_variation_floor"]`. Twelve roots cannot calibrate a nonparametric 95/95 sample-max sham bound (59 independent roots minimum).

## Engineering tests, CUDA parity, replay, and resource log

- **Tests:** 9/9 unit tests passed (`rlt_gpu01.test_gym`, `rlt_gpu02.test_experiment`, `rlt_gpu04.test_experiment`). Broader checkout `pytest -q` returned **117 passed, 5 errors** (`full-checkout-pytest.exit = 1`), all five from the absent ARG-03 `dev96_compact.json` fixture (matching GPU-02).
- **CPU smoke & replay:** Seed `1262499`, `1.78 s`, all 14 arms scored `0/128`, independent audit passed (`35,840` endpoints, max error `1.430511e-6`), `replay.py` confirmed exact `raw_hashes_equal = true` and `non_timing_receipts_equal = true`.
- **CUDA parity & cross-lease smoke replay:** RTX 5080 Laptop GPU (driver `577.05`, Torch `2.11.0+cu128`, CUDA `12.8`, Python `3.12.10`, NumPy `2.5.3`). Forward/backward parity passed at `atol=rtol=2e-4` with exact argmax equality:
  - `direction`: max logit error `9.54e-7`, max grad error `3.73e-9` (`0.048 s` CPU vs `1.502 s` first-call CUDA).
  - `allocation`: max logit error `9.54e-7`, max grad error `1.86e-9` (`0.034 s` CPU vs `0.100 s` CUDA).
  - Cross-lease CUDA smoke replay (`leased-attempt2/cuda-smoke` vs `leased-attempt4/cuda-smoke`, leases `c4d881f7` and `362c8688`) passed `replay.py` with `raw_hashes_equal = true` and `non_timing_receipts_equal = true`.
- **VRAMorama leases, thermal stops, and resource telemetry (registered 45-min deadline `1796862170`, unrelated WSL `llama-server` workload preserved throughout):**
  1. `leased` (`lease 6713f1f9`): Stopped at pre-smoke (`82 °C` hard stop during an active WSL burst; zero roots started).
  2. `leased-attempt2` (`lease c4d881f7`): Passed CUDA smoke + audit (`8.47 s`) and completed roots `1262401..1262404` (`69.74 s`, max temp `80 °C`, peak working set `1.78 GiB`), then hit `82 °C` boundary before `1262405`. Independent `--partial` audit passed (`143,360` endpoints, max error `1.43e-6`).
  3. `leased-attempt3` (`lease db677363`): Admission declined by VRAMorama (`exit 2`, RTX 5080 entered temporary `15 W` power cap).
  4. `leased-attempt4` (`lease 362c8688`): Passed CUDA smoke + audit (`12.06 s`), verified 4 archived roots, and completed `1262405..1262412` (`99.34 s` wall / `94.41 s` gym, peak allocator `77.47 MiB` allocated / `94.00 MiB` reserved, sampled temp `63–68 °C`, peak working set `1.77 GiB`, min host free RAM `9.28 GiB`, max output `76.30 MiB`), then exited `1` in `audit.py` CLI on the `np.bool_` JSON bug.
  5. **Full 12-root CUDA development replay (attempted within remaining 22.5 min of original deadline):** `leased-replay` (`lease 947ac86a`) failed immediately with `ModuleNotFoundError: research` (missing `PYTHONPATH`); `leased-replay2` (`lease b8a3dad9`, exit `2`) and `leased-replay3` (`lease 8f75ef8b`, exit `2`) were declined by VRAMorama admission because the unrelated WSL workload held `14.1–14.2 GiB` VRAM and cycled into the `15 W` power cap until the 45-minute deadline expired. Per protocol, no deadline extension was taken; full 12-root CUDA development replay remains skipped/open.

## Recommended next experiment

Retire adaptive allocation over a frozen cyclic rank-four lens in this unary-algebra TRM setting. Before testing dynamic scheduling again, address the **direction-lens quality bottleneck** (e.g., evaluate GPU-03 direction distillation or higher-capacity/visit-specialized direction lenses on fresh roots so that both target bits and both recurrent visits have non-trivial, complementary causal leverage, and verify >10 pp per-recipient oracle headroom exists before fitting an allocation controller). Separately, fix the 1-line `advancement=bool(...)` JSON serialization bug in `rlt_gpu04/audit.py`.
