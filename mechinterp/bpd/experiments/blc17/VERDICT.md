# BLC-17 Verdict — Stagecraft: Does BLC Earn Its Keep Beyond Sudoku?

**Study:** `BLC-17 — Stagecraft: Constraint Reasoning Beyond Sudoku`  
**Foundation Pins:**
- `BLC-16` Verdict & Theory @ `1b1b92b0dd49b9bfb941a6f0fbf4ea2cd75029ed`
- `GPTStoryworld` PR `#29` @ `93a6ec9c62dd99178bca2baa3a300102ee9eac93`
- `EvalMath` `MAM-02` PR `#149` @ `dc5a0d28b731c2d25cfff02d5b08ec0062767577` & frozen `preflight.py` (`git blob bc45006d675378ab963aae42dd3270939e25e150`)

**Compute & Governance Envelope:** CPU-only generator/oracle/lattice (`0 MiB` GPU VRAM) + bounded read-only frozen `Nanbeige 4.2-3B` pilot on local AMD Ryzen AI XDNA2 NPU (`69,960` NPU dispatches, `0 MiB` GPU VRAM, `0` training, `0` paid compute). Sealed reserve cohort (`72` worlds) strictly untouched. Zero training-data exports from provisional annotations.

---

## Executive Claim-Local Verdict

**Core Scientific Question:** *Does BLC earn its keep once the constraint landscape becomes temporally structured and semantically rendered — and where does it improve on equal-cost refinement versus merely add overhead?*

> **VERDICT: CONDITIONAL POSITIVE WITH EXPLICIT PHASE BOUNDARIES (`CONDITIONAL GO` FOR MULTI-HOP BLC + EXACT VERIFICATION IN HIGH-$K$/HIGH-$W$/`UNIQUE` REGIMES; `NO-GO` FOR SHALLOW 1-HOP BLC AND EASY/LOW-$W$/`MULTIPLE` REGIMES; `HOLD` ON STATISTICALLY QUALIFIED CONFIRMATION PENDING CONTINUOUS-CLUSTER EVALMATH SEALED RUN).**
>
> A single aggregate pass rate completely masks the real phenomenon: across all `324` unseen worlds in the 4D $G \times T \times K \times W$ lattice, multi-hop `blc_bidirectional` (`U = 0.7531`, `1.284 ms` amort) and dev-calibrated `23`-restart `repeated_refinement_eq_cost` (`U = 0.7500`, `1.253 ms` amort) **tie in aggregate** (`diff = +0.0031`, `95% CI [-0.0525, +0.0586]`, `W/L = 42/41`, `sign_p = 1.0`). Yet decomposing by the 4D lattice and regime reveals a sharp, reproducible phase boundary:
> 1. **Where multi-hop BLC genuinely beats equal-cost refinement:**
>    - **Needle-in-haystack `UNIQUE` worlds (`N = 108`):** `blc_bidirectional` achieves `U = 0.5741` vs. `repeated_refinement_eq_cost` `0.4537` (**`+12.04 pp`**), `blc_bwd_1pass` `0.2407`, `forward_standard` `0.0926`, `shuffled_blc_control` `0.0278`.
>    - **High branching width & coupling (`G = 10, K = 4`, $4^{10} = 1{,}048{,}576$, `N = 54`):** `blc_bidirectional` reaches **`U = 0.7037` vs. `0.5185` (`+18.52 pp`, peaking at `+25.9 pp` on `C12_G10_T5_K4_W3`)** at **`1.821 ms` — `3.08x` faster than `exact_symbolic_reference` (`5.608 ms`)** (`5.03x` faster on `C11`: `1.91 ms` vs. `9.61 ms`), establishing a **genuine polynomial Pareto point on the global `MAM-02` 3D frontier**.
>    - **Dense cross-scene coupling (`W = 3`, `N = 54`):** `blc_bidirectional` reaches **`U = 0.7407` vs. `0.5926` (`+14.81 pp`)**.
>    - **Uncertainty calibration (`N = 324`):** `blc_bidirectional` yields the lowest Brier score of all non-oracle policies (`0.1252` raw / `0.1257` Platt vs. `0.2134` / `0.2048` for equal-cost refinement and `0.2411` / `0.2147` for forward).
>    - **Read-only frozen 3B looped LLM on rendered theatrical prose (`Nanbeige 4.2-3B`, XDNA2 NPU, `16` plays):** `npu_forward_l2` and `npu_beam2_refinement_l2` stall at `U = 0.500` (`0/8` on `UNIQUE`, `136.4 s/play`), and extra recurrent looping (`loops = 3`, `233.8 s/play`) collapses to `0.000` (`0/8`), whereas **`npu_blc_verified_l2` reaches `U = 0.875` (`14/16`, `FC = 0.000`, `ECE = 0.099`, `Brier = 0.093`, `100%` cross-style agreement) at `82.5 s/play` (`1.65x` faster via pre-prefill UNSAT refutation!)** — though exact symbolic solving (`0.29 ms`) still dominates once constraints are compiled.
> 2. **Where BLC merely adds overhead (or hurts without an exact verifier):**
>    - **Shallow 1-hop BLC (`blc_bwd_1pass`) fails on temporal depth:** Loses to equal-cost refinement by **`-17.59 pp`** overall (`95% CI [-0.2284, -0.1265]`, `holm_p = 5.33e-10`) and loses to multi-hop BLC by **`-17.90 pp`** (`holm_p = 2.80e-08`).
>    - **Small/easy (`G <= 6, K <= 2`), narrow-width (`W = 1`), and abundant-solution (`MULTIPLE`) worlds:** BLC adds pure fixed-point overhead (`2.9x–4.5x` slower than forward/exact), loses to equal-cost refinement on `MULTIPLE` (`0.815` vs. `0.861`) and `W = 1` (`0.815` vs. `0.870`), and is **certified-dominated by `exact_symbolic_reference` (`0.23–0.52 ms`)**.
>    - **Unchecked cyclic `UNSAT` false-consistency paradox (`CE-17D`):** Without an exact terminal check, partial BLC pruning removes mid-play local dead ends and *raises* false consistency on cyclic `UNSAT` worlds (`FC = 0.1296` lattice; `FC = 0.1875` NPU pilot), proving BLC must be paired with exact verification (`0.04 ms`).

---

## Claim-Local Verdict Ledger (`CLV-17`)

| Claim ID | Claim Statement | Scope & Root Count | Verdict | Exact Quantitative Anchor |
| :--- | :--- | :--- | :--- | :--- |
| **`CLV-17.1`** | Stagecraft generator, independent exact solver, and replay verifier are bug-free, shortcut-free, leak-free, and sensitive to 4D $(G, T, K, W)$ beyond text length. | Qualification (`120` brute-force + `96` 4-style iso + `180` shortcut + `195` sensitivity worlds) | **QUALIFIED (100% PASS)** | Brute-force match `120/120`; replay `120/120`; 4-style iso `96/96`; `0` leaks; `len_AUROC = 0.472`, `BoW_AUROC = 0.427`, `chi2 = 0.60`; `100%` non-trivial UNSAT; `R^2(G,T,K,W) = 0.889` vs `R^2(len) = 0.728` |
| **`CLV-17.2`** | Multi-hop BLC beats equal-cost repeated refinement in aggregate across all 12 cells and 3 regimes. | Frozen 4D lattice (`N = 324` unseen worlds, `eqRR = 23` restarts locked on DEV) | **NOT SUPPORTED (AGGREGATE TIE)** | `U = 0.7531` vs `0.7500`; `diff = +0.0031`, `CI [-0.0525, +0.0586]`, `W/L = 42/41`, `sign_p = 1.0` |
| **`CLV-17.3`** | Multi-hop BLC genuinely beats equal-cost refinement in high-branching, dense-coupling, and `UNIQUE` regimes, and carves a global `MAM-02` frontier point faster than exact search at $K=4, G=10$. | `UNIQUE` (`N=108`), `W=3` (`N=54`), `hard_large_K4` (`N=54`, $4^{10}$) | **SUPPORTED (PHASE-LOCAL)** | `UNIQUE`: `+12.04 pp` (`0.574` vs `0.454`); `W=3`: `+14.81 pp` (`0.741` vs `0.593`); `G=10,K=4`: `+18.52 pp` (`0.704` vs `0.519`), `1.82 ms` vs exact `5.61 ms` (`3.08x` faster, `cert_global = True`) |
| **`CLV-17.4`** | Shallow 1-hop BLC (`blc_bwd_1pass`) suffices on temporally structured multi-act storyworlds. | Frozen 4D lattice (`N = 324`) | **REFUTED** | `blc_bwd_1pass` (`0.5741`) loses `-17.59 pp` to `eqRR` (`holm_p = 5.3e-10`) and `-17.90 pp` to multi-hop BLC (`holm_p = 2.8e-8`) |
| **`CLV-17.5`** | Multi-hop BLC gains come from genuine backward constraint semantics rather than mere domain-pruning sparsity. | `blc_bidirectional` vs `shuffled_blc_control` (`N = 324` lattice + `16` NPU plays) | **SUPPORTED** | Lattice: `+35.80 pp` (`0.753` vs `0.395`, `holm_p = 3.5e-23`); NPU: `+37.5 pp` (`0.750` vs `0.375`) |
| **`CLV-17.6`** | Multi-hop BLC merely adds overhead on easy/small, narrow-width ($W=1$), and `MULTIPLE` worlds. | `easy_small_cold_Q1` (`N=54`), `width_W1` (`N=54`), `MULTIPLE` (`N=108`) | **CONFIRMED** | Certified-dominated by `exact_symbolic_reference` on all three slices; loses to `eqRR` on `MULTIPLE` (`-4.6 pp`) and `W=1` (`-5.6 pp`) |
| **`CLV-17.7`** | Partial BLC without exact terminal verification eliminates false consistency on cyclic `UNSAT` worlds. | `regime_UNSAT` (`N = 108`) + NPU `npu_w5` (`CE-17D`, `CE-17E`) | **REFUTED** | Unchecked BLC raises `FC` to `0.1296` (lattice `UNSAT`) and `0.1875` (NPU); adding `0.04 ms` exact check drives `FC -> 0.0000` |
| **`CLV-17.8`** | BLC rescues a frozen 3B looped LLM on rendered theatrical narratives where extra recurrent looping fails, though compiled exact search still dominates globally. | Live AMD XDNA2 NPU `Nanbeige 4.2-3B` (`8` unseen worlds × `2` styles = `16` plays, `0 MiB` GPU VRAM) | **SUPPORTED (BOUNDED PILOT)** | `npu_forward_l2 = 0.500`, `npu_extra_loop_l3 = 0.000` (`233.8 s`), `npu_blc_verified_l2 = 0.875` (`82.5 s`, `FC = 0.0`, `ECE = 0.099`), exact ref `1.000` (`0.29 ms`) |

---

## 4D ($G \times T \times K \times W$) Difficulty Surface (`N = 324` Unseen Worlds, `27`/Cell)

| Cell (`G, T, K, W`) | Chars | Oracle Nodes | TW UB | Mean Span | `fwd` $U$ (`FC`) | `eqRR` (`R=23`) $U$ (ms) | `1-hop BLC` $U$ | `Multi-Hop BLC` $U$ (ms) | `Shuf BLC` $U$ | `Exact` ms | `BLC - eqRR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C01` `(4,2,2,1)` | `3874` | `16.0` | `3.0` | `0.95` | `0.48` (`0.07`) | `0.96` (`0.62`) | `1.00` | `0.96` (`0.57`) | `0.37` | `0.09` | `+0.000` |
| `C02` `(4,4,3,2)` | `5464` | `32.6` | `2.0` | `1.42` | `0.26` (`0.48`) | `0.81` (`0.87`) | `0.70` | `0.67` (`0.57`) | `0.59` | `0.21` | `-0.148` |
| `C03` `(6,4,2,2)` | `5488` | `27.3` | `3.4` | `1.32` | `0.56` (`0.00`) | `0.96` (`0.52`) | `0.74` | `0.89` (`0.54`) | `0.37` | `0.10` | `-0.074` |
| `C04` `(6,4,3,2)` | `7041` | `94.8` | `3.2` | `1.24` | `0.30` (`0.22`) | `0.74` (`1.39`) | `0.48` | `0.70` (`1.13`) | `0.37` | `0.40` | `-0.037` |
| `C05` `(6,4,4,2)` | `8244` | `151.2` | `3.2` | `1.21` | `0.37` (`0.15`) | `0.74` (`1.03`) | `0.63` | **`0.81`** (`0.78`) | `0.37` | `0.52` | **`+0.074`** |
| `C06` `(8,2,3,2)` | `7889` | `195.5` | `7.0` | `0.91` | `0.33` (`0.04`) | `0.81` (`1.96`) | `0.63` | **`0.93`** (`1.80`) | `0.33` | `1.25` | **`+0.111`** |
| `C07` `(8,4,3,1)` | `8258` | `110.5` | `3.0` | `0.81` | `0.37` (`0.00`) | `0.78` (`1.72`) | `0.48` | `0.67` (`1.68`) | `0.48` | `0.48` | `-0.111` |
| `C08` `(8,4,3,2)` | `8788` | `192.4` | `3.9` | `1.31` | `0.33` (`0.00`) | `0.81` (`0.88`) | `0.48` | `0.70` (`0.89`) | `0.37` | `0.36` | `-0.111` |
| `C09` `(8,4,3,3)` | `9119` | `187.8` | `5.3` | `1.83` | `0.37` (`0.04`) | `0.67` (`1.38`) | `0.48` | **`0.70`** (`2.34`) | `0.37` | `0.67` | **`+0.037`** |
| `C10` `(8,8,3,2)` | `9350` | `111.7` | `2.0` | `1.50` | `0.26` (`0.11`) | `0.67` (`1.96`) | `0.48` | `0.59` (`1.46`) | `0.44` | `1.15` | `-0.074` |
| `C11` `(10,5,4,2)` | `12696` | `877.9` | `4.0` | `1.35` | `0.41` (`0.00`) | `0.52` (`1.41`) | `0.37` | **`0.63`** (`1.91`) | `0.33` | **`9.61`** | **`+0.111`** |
| `C12` `(10,5,4,3)` | `13163` | `851.6` | `6.0` | `2.18` | `0.33` (`0.00`) | `0.52` (`1.28`) | `0.41` | **`0.78`** (`1.73`) | `0.33` | `1.61` | **`+0.259`** |

---

## `MAM-02` 3D Frontiers, Cold/Amortized Cost & Calibration Summary

### 1. Overall Lattice (`N = 324`) — Cold ($Q=1$) vs. Amortized ($Q=16, 64, 1024$) & Platt Calibration

| Policy | $U$ | $1 - \text{FC}$ | Cold $Q=1$ / Amort $Q=16$ / $Q=64$ / $Q=1024$ (ms) | Raw ECE / Brier | Dev-Platt ECE / Brier | Certified Global Frontier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `forward_standard` | `0.3642` | `0.9074` | `0.468` / `0.256` / `0.245` / `0.242` | `0.1649` / `0.2411` | `0.0748` / `0.2147` | YES (lowest cost) |
| `repeated_refinement` (`R=8`) | `0.5864` | `0.9722` | `0.778` / `0.567` / `0.556` / `0.553` | `0.2831` / `0.3019` | `0.2281` / `0.2609` | YES |
| `blc_bwd_1pass` | `0.5741` | `0.9846` | `0.808` / `0.596` / `0.585` / `0.582` | `0.2209` / `0.2179` | `0.1410` / `0.1896` | YES (high $1-\text{FC}$) |
| `repeated_refinement_eq_cost` (`R=23`) | `0.7500` | `0.9753` | `1.476` / `1.264` / `1.253` / `1.250` | `0.2359` / `0.2134` | `0.1757` / `0.2048` | YES |
| **`blc_bidirectional`** (`R=4`) | **`0.7531`** | `0.9321` | `1.506` / `1.294` / `1.284` / `1.280` | `0.1488` / **`0.1252`** | `0.1486` / **`0.1257`** | YES (best non-oracle Brier) |
| `shuffled_blc_control` | `0.3951` | `0.9660` | `1.491` / `1.279` / `1.268` / `1.265` | `0.1367` / `0.2371` | `0.0379` / `0.2244` | Unresolved overall; dominated on `hard_large_K4` & `easy_small` |
| **`exact_symbolic_reference`** | **`1.0000`** | **`1.0000`** | `1.571` / `1.381` / `1.371` / `1.368` | `0.0100` / `0.0001` | `0.0034` / `0.0000` | **YES** |

### 2. Key `MAM-02` Phase-Sliced Frontiers (Local vs. Global Pareto Separation)

- **`easy_small_cold_Q1` (`G <= 6, K <= 2`, `N = 54`):** Certified global frontier = `['exact_symbolic_reference', 'forward_standard']`. `exact_symbolic_reference` (`U = 1.0`, `0.230 ms`) **certified-dominates** `blc_bidirectional` (`U = 0.926`, `0.667 ms`) and `eqRR` (`U = 0.963`, `0.683 ms`). (`blc_bwd_1pass` and `repeated_refinement` are locally nondominated inside their restricted neighborhoods without exact search, illustrating `MAM-02` §7.2 local-vs-global separation!)
- **`hard_large_K4_amort64` (`G = 10, K = 4`, `N = 54`):** `blc_bidirectional` (`U = 0.7037`, `1-FC = 0.9630`, `1.821 ms`) sits on the **certified global frontier** strictly between `repeated_refinement_eq_cost` (`U = 0.5185`, `1.346 ms`) and `exact_symbolic_reference` (`U = 1.0000`, `5.608 ms` — **`3.08x` slower**), while `shuffled_blc_control` (`U = 0.3333`) is certified-dominated by `4` policies!
- **Bounded Read-Only NPU Narrative Pilot (`Nanbeige 4.2-3B`, AMD XDNA2 NPU, `N = 8` unseen worlds × `2` styles = `16` plays):**
  - `npu_forward_l2`: `U = 0.5000`, `1-FC = 1.0000`, `136,407 ms`, `ECE = 0.302`, `Brier = 0.355`
  - `npu_extra_loop_l3` (`promptbook N=8`): `U = 0.0000`, `233,840 ms` (extra loop degrades frozen model)
  - `npu_blc_projected_l2`: `U = 0.7500`, `1-FC = 0.8125`, `82,495 ms`, `ECE = 0.354`, `Brier = 0.255`
  - **`npu_blc_verified_l2`:** `U = 0.8750`, **`1-FC = 1.0000`**, `82,496 ms` (`1.65x` faster than forward!), `ECE = 0.099`, `Brier = 0.093`, `100%` cross-style agreement
  - `npu_shuffled_blc_l2`: `U = 0.3750`, `1-FC = 0.6875`, `82,495 ms`
  - **`exact_symbolic_reference`:** `U = 1.0000`, `1-FC = 1.0000`, `0.29 ms` — **sole certified global frontier member** on the NPU pilot!

---

## Frozen `EvalMath` Preflight Status & Next-Step Gate

- **All `4/4` frozen `EvalMath` preflight runs (`bc45006d...`) return `statistical_gate = BLOCKED` and `confirmation_authorized = false`** (`receipts/lattice_benchmark/evalmath/*.json`).
- **Diagnostic reason:** On per-world binary `{0, 1}` outcomes, `|shuf1_i - shuf2_i| ∈ {0, 1}` yields a discrete 95/95 upper sham tolerance quantile of `1.0` whenever `>= 5%` of individual worlds flip between random shuffles — automatically preventing premature confirmation authorization on binary per-world indicators.
- **Prerequisites before opening the reserved `72`-world sealed cohort (`sealed_cohort_manifest.json`, currently untouched):** Pre-register a targeted high-coupling confirmation slice (`K = 4, W >= 2, UNIQUE` or continuous root-cluster averaged completion / Brier score) with calibrated continuous sham pairs clearing `evalmath_preflight.py` (`confirmation_authorized = true`), without refitting any parameter on the sealed cohort.
