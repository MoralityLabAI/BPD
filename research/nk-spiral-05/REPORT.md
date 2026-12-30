# NK-SPIRAL-05 Technical Report — Selective Extra EBR/Loop Control via Frozen `NK_WBS_1d` Witness on 108 Fresh Nanbeige 4.3-3B Roots

**Date:** 2026-12-30  
**Study ID:** `NK-SPIRAL-05-SELECTIVE-EBR-LOOP-CONTROL-FRESH-NANBEIGE`  
**Upstream Pins:**
- `NK-SPIRAL-03` frozen 1D observer export: `MoralityLabAI/BPD@2e1f31d3b6603d76cf4d8b6fad792a8b83894e6c`
- `NK-SPIRAL-04` prospective fresh-root validation: `MoralityLabAI/BPD@e0caf24073a9925b6f8a40fa5a584e4b1f07ba9d`
- Frozen model: `Nanbeige/Nanbeige4.3-3B` (`1839e48bbb22c1991b1b7ff53122a26d981fc82d`)
- Unmodified `EvalMath preflight.py` blob SHA-1: `bc45006d675378ab963aae42dd3270939e25e150`

---

## 1. Scientific Motivation & Experimental Design

`NK-SPIRAL-04` established that a frozen 1D scalar Nietzsche's Key witness (`NK_WBS_1d`) logged physically before terminal execution forecasts verified failure on fresh Nanbeige 4.3-3B roots (`L40` AUROC `0.9614` ID, `0.9037` unseen-`N4` OOD), while exposing Pass-0 exit (`L21`) weakness on OOD prose (`0.6150`).

`NK-SPIRAL-05` advances from **prediction to active inference control**:
1. Run standard 2-pass Nanbeige 4.3-3B on **108 brand-new disjoint fresh Stagecraft roots (`432` plays)**, caching the Loop-0 exit state `h_after_loop0` (`L21`) and mid-pass anchor `h_L10`.
2. At pre-terminal late Pass 1 (`L40`, plus reference snapshots at `L21` and `L35`), query the **unmodified frozen `NK_WBS_1d` witness** — logging its scalar risk score and pre-frozen binary control triggers (`cal50`, `cov70`) into an `fsync()`-committed SHA-256 hash-chained ledger **before** terminal readout (`L41..L43` + `lm_head`) or extra-pass execution exist.
3. Compare **verified solve gain per extra forward** across:
   - **Primary witness controller:** `Router_NK_WBS_1d_L40` (and `L35`, `L21` depth references)
   - **Matched fixed-budget policy:** `Router_FixedBudget_Random` (exact analytical expectation + 2,000-draw paired root cluster bootstrap)
   - **Confidence-based routers:** `Router_Terminal_Conf` (given full Stage-3 `L43` LM-head confidence — a strictly stronger retrospective baseline!) and `Router_P0_Conf` (Pass-0 `L21` logit-lens confidence)
   - **32 frozen shuffled-witness routers:** `Router_Shuffled32_L40`
   - **Oracle ceiling:** `Router_Oracle`
   - **Action ablation negative control:** Unguided native 3rd loop (`num_loops = 3`) on the first `16` fresh roots (`64` plays).

### Frozen Components (Zero Training, Zero Feature Search)

| Component | Identifier / Pin | SHA-256 (prefix) | Training Provenance |
|---|---|---|---|
| Base Model | `Nanbeige/Nanbeige4.3-3B` (XDNA2 NPU Q4_1) | `1839e48bbb22` | Frozen pretrained checkpoint |
| Witness A (ID) | `obs_all_N1N4` (`NK-SPIRAL-03` unmodified) | `a59ea93fd9a0` | Archived `nb43_44v` `train(120r)+cal(24r)` only |
| Witness B (OOD) | `obs_N1N3_only` (`NK-SPIRAL-03` unmodified) | `27aecda0a2c2` | Archived `nb43_44v` `N1–N3` only (ZERO `N4`) |
| EBR Module A (ID) | `arm2b_ebr_lm_only__pos_scalar_all_regimes_seed42.pt` | `7a648010c0c7` | Archived `train/cal` only (`2,508,038` params, gate `0.1217`) |
| EBR Module B (OOD) | `arm2b_ebr_lm_only__pos_scalar_ood_n1n3_to_n4_seed42.pt` | `ed59033ec69d` | Archived `N1–N3` only (ZERO `N4`; gate `0.0997`) |

---

## 2. Disjointness, Firewall & 4-Stage Physical Causality Verification

- **Disjointness Audit:** Fresh cohorts (`fresh_ctrl_N1N4_64r`, seed `2026123101`, `64` roots = `256` plays; `fresh_ctrl_N4_extra_44r`, seed `2026123102`, `44` `N4` roots = `176` plays; combining into `fresh_ctrl_N4_ood_60r` = `60` disjoint fresh `N4` roots = `240` plays) were cryptographically checked against all archived `NB-EBR-PT-01` splits, all `120` `NK-SPIRAL-04` fresh roots, `nb_ebr_pt_01_sealed_confirm_64`, and `blc17_sealed_72`: **`1,936` unique canonical digests, `0` overlaps (`ACCEPT_DISJOINT_AND_SEALED`)**.
- **Sealed Reserve Firewall:** `protected_sealed_reserves_reads = 0`, `blocked_attempts = 0`.
- **Hardware Telemetry:** Executed end-to-end on AMD Ryzen AI XDNA2 NPU (`1,898.55 s` total live inference, `mean_base2 = 2.512 s/play`, `mean_ebr_replay = 1.461 s/play`), **`0.0 MiB` discrete GPU VRAM**, **`cuda_initialized = false`**, pure-CPU evaluator (`torch_imported_in_evaluator = false`, `4.45 s`).
- **Cryptographic 4-Stage Causality:**
  - `frozen_control_manifest.json` SHA-256 anchor: `2accc1d774ee77090b6ae06c77fc5f9ceb154bc23489f9c18b4065241c0dfc8f`
  - Final chain head (`1,296/1,296` decision rows verified): `8eed47c58ef186a49d52732d0e719937b305acb2fdff8aa88bc711d57c62282f`
  - Strict monotonic barrier `ts_frozen < Stage1(L21) < Stage2(L35/L40) < Stage3(base2) < Stage4(extra_ebr)` verified on **`432/432` plays (`100.0%`)**, with minimum physical lead times **`2,139.58 ms`** (`L40 → base2 terminal`) and **`19,058.70 ms`** (`L40 → extra EBR replay`).

---

## 3. Control Action Ablation: Native `loop3` Collapse vs Riemannian EBR Replay

| Action (`+0.50` Extra Full Fwd) | Fresh Subset | Base-2 Acc | Post-Action Acc | Format OK | Fixed / Regressed | Net Gain | Solves / Extra Full Fwd |
|---|---|---:|---:|---:|---:|---:|---:|
| **Unguided Native `loop3`** (`n_loops=3`) | First `64` fresh plays (`16` roots, N1–N4) | 62.50% | **0.00%** | **0.00%** | 0 / 40 | **-40** | **-1.250** |
| **Always-On `ebr_all`** (PosGate EBR) | `fresh_ctrl_N1N4_64r` (`256` plays) | 64.45% | **98.83%** | 100.0% | 89 / 1 | **+88** | 0.688 (165 wasted) |
| **Always-On `ebr_ood`** (ZERO `N4` train) | `fresh_ctrl_N4_ood_60r` (`240` plays) | 66.25% | **91.25%** | 100.0% | 64 / 4 | **+60** | 0.500 (159 wasted) |

Per-regime Always-On `ebr_all` breakdown on `fresh_ctrl_N1N4_64r`:
- `N1_repealed_protocol`: `78.12% → 100.00%` (`+14` fixed, `0` regressed)
- `N2_perjured_supersession`: `53.12% → 98.44%` (`+29` fixed, `0` regressed)
- `N3_corroborated_indirect`: `62.50% → 96.88%` (`+23` fixed, `1` regressed)
- `N4_independent_prose`: `64.06% → 100.00%` (`+23` fixed, `0` regressed)

Because Nanbeige 4.3-3B was pretrained strictly for `num_loops = 2`, adding a raw 3rd loop causes complete logit/manifold collapse (`0/64`). By contrast, the frozen unit-RMS-sphere `PosGateInterPassEBRModule` transfers zero-shot from BF16 training to Q4_1 XDNA2 NPU and repairs `89/91` ID failures and `64/81` zero-shot unseen-`N4` failures — making **selective routing** the decisive efficiency question (avoiding wasting extra passes on the `64%–66%` of trajectories that are already correct).

---

## 4. Matched-Budget Control Evaluation Across Budgets & Routers

![Verified Solve Rate vs Extra Full Forwards Spent](plots/fig1_solve_rate_vs_extra_forwards.svg)

### 4.1 Fresh In-Distribution Control (`fresh_ctrl_N1N4_64r`, 64 Fresh Roots = 256 Plays)

| Budget (`k / 256`, Extra Full Fwds/Play) | `NK_WBS_1d(L40)` Solve (`g/fwd`) | `NK_WBS_1d(L35)` Solve (`g/fwd`) | `NK_WBS_1d(L21)` Solve (`g/fwd`) | `Terminal_Conf` Solve (`g/fwd`) | `P0_Conf` Solve (`g/fwd`) | `Fixed_Random` Solve (`g/fwd`) | `Oracle` Solve (`g/fwd`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `10%` (`k=26`, `+0.051`) | **74.22%** (**1.923**) | 73.05% (1.692) | 70.31% (1.154) | 69.53% (1.000) | 69.53% (1.000) | 67.94% (0.688) | 74.61% (2.000) |
| `20%` (`k=51`, `+0.100`) | **83.20%** (**1.882**) | 81.64% (1.725) | 73.83% (0.941) | 73.83% (0.941) | 74.22% (0.980) | 71.30% (0.688) | 84.38% (2.000) |
| `30%` (`k=77`, `+0.150`) | **91.02%** (**1.766**) | 87.89% (1.558) | 78.52% (0.935) | 78.91% (0.961) | 78.91% (0.961) | 74.79% (0.688) | 94.53% (2.000) |
| **`cal50` (`k=91`, `+0.178`)** | **94.14%** (**1.670**) | 91.80% (1.538) | 81.25% (0.945) | 80.47% (0.901) | 81.64% (0.967) | 76.67% (0.688) | 99.22% (1.956) |
| `40%` (`k=102`, `+0.199`) | **97.27%** (**1.647**) | 93.75% (1.471) | 82.81% (0.922) | 83.98% (0.980) | 83.59% (0.961) | 78.15% (0.688) | 99.22% (1.745) |
| **`cov70` (`k=125`, `+0.244`)** | **98.83%** (**1.408**) | 96.88% (1.328) | 86.72% (0.912) | 89.45% (1.024) | 86.33% (0.896) | 81.24% (0.688) | 99.22% (1.424) |
| `100%` (`k=256`, `+0.500`) | 98.83% (0.688) | 98.83% (0.688) | 98.83% (0.688) | 98.83% (0.688) | 98.83% (0.688) | 98.83% (0.688) | 98.83% (0.688) |

### 4.2 Fresh Unseen-Regime OOD Control (`fresh_ctrl_N4_ood_60r`, 60 Fresh `N4` Roots = 240 Plays, ZERO `N4` Training)

| Budget (`k / 240`, Extra Full Fwds/Play) | `NK_WBS_1d(L40)` Solve (`g/fwd`) | `NK_WBS_1d(L35)` Solve (`g/fwd`) | `NK_WBS_1d(L21)` Solve (`g/fwd`) | `Terminal_Conf` Solve (`g/fwd`) | `P0_Conf` Solve (`g/fwd`) | `Fixed_Random` Solve (`g/fwd`) | `Oracle` Solve (`g/fwd`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `10%` (`k=24`, `+0.050`) | **71.67%** (**1.083**) | 69.58% (0.667) | 68.33% (0.417) | **66.25% (0.000)** | 70.00% (0.750) | 68.75% (0.500) | 76.25% (2.000) |
| `20%` (`k=48`, `+0.100`) | **76.67%** (**1.042**) | 72.92% (0.667) | 70.83% (0.458) | 70.42% (0.417) | 72.08% (0.583) | 71.25% (0.500) | 86.25% (2.000) |
| `30%` (`k=72`, `+0.150`) | **81.25%** (**1.000**) | 77.50% (0.750) | 75.00% (0.583) | 73.75% (0.500) | 75.00% (0.583) | 73.75% (0.500) | 92.92% (1.778) |
| `35%` (`k=84`, `+0.175`) | **84.17%** (**1.024**) | 80.00% (0.786) | 77.08% (0.619) | 75.00% (0.500) | 75.83% (0.548) | 75.00% (0.500) | 92.92% (1.524) |
| **`cal50` (`k=105`, `+0.219`)** | **88.75%** (**1.029**) | 81.25% (0.686) | 80.42% (0.648) | 78.33% (0.552) | 79.17% (0.590) | 77.19% (0.500) | 92.92% (1.219) |
| `50%` (`k=120`, `+0.250`) | **91.25%** (**1.000**) | 82.50% (0.650) | 81.25% (0.600) | 81.67% (0.617) | 81.25% (0.600) | 78.75% (0.500) | 92.92% (1.067) |
| **`cov70` (`k=141`, `+0.294`)** | **91.25%** (**0.851**) | 85.00% (0.638) | 82.08% (0.539) | 87.92% (0.738) | 84.58% (0.624) | 80.94% (0.500) | 92.92% (0.908) |
| `100%` (`k=240`, `+0.500`) | 91.25% (0.500) | 91.25% (0.500) | 91.25% (0.500) | 91.25% (0.500) | 91.25% (0.500) | 91.25% (0.500) | 91.25% (0.500) |

![Verified Solve Gain per Extra Full Forward and Control Action Comparison](plots/fig2_solve_gain_per_extra_forward.svg)

### 4.3 Why Confidence Routers Fail Where `NK_WBS_1d(L40)` Succeeds

The sharpest mechanistic signature appears on unseen `N4` prose at low budget (`b_010`, `k = 24`): `Router_Terminal_Conf` achieves **`0.000` solves gained per extra forward** (`0` of `24` lowest-confidence plays were fixable errors!), while `Router_NK_WBS_1d_L40` achieves **`1.083` solves/extra forward** (and `25W/0L`, `p = 6.0e-8` at `cal50`). This directly reflects `NK-SPIRAL-02`'s wrong-basin attractor mechanism: contracting wrong-basin trajectories often present **high output confidence** while valid unseen-prose trajectories show lower surface confidence, whereas the 1D signed semantic witness separates the wrong basin directly in late Pass-1 latent space (`L40`).

### 4.4 Zero-Drift Valid-Trajectory Preservation & Measured Wall-Clock Speedup

![Zero-Drift Valid-Trajectory Preservation Pareto and EvalMath Strict Control Audit](plots/fig3_ood_control_and_evalmath.svg)

- **Zero-drift preservation:** Because non-routed plays emit the unmodified `base2` logits, `NK_WBS_1d(L40)` at frozen `cal50` leaves **`92.12%`** (ID) and **`77.99%`** (OOD `N4`) of already-correct trajectories strictly untouched (`0.0000` KL drift), versus `70.91%` / `59.12%` for `Terminal_Conf` and `64.45%` / `56.25%` for Fixed-Budget Random.
- **Live selective-batch NPU timing (Batch 0, `16` plays):** Routing only the `5/16` (`31.25%`) plays flagged by frozen `NK_WBS_1d(L40) cal50` reduced EBR replay wall time from **`15.812 s`** (full batch) to **`5.562 s`** — a real measured **`2.843×` wall-clock EBR speedup (`64.83%` EBR time saved)** on AMD Ryzen AI XDNA2 NPU (`0.0 MiB` discrete GPU VRAM).

---

## 5. Honest Reporting of Limitations & `EvalMath --strict` Status

1. **Late Pass-1 signal only (no large early-exit savings claimed):** Frozen `L21 cal50` routes only `18.36%` (`47/256`, `+9.77 pp`, `1.064` solves/fwd) in ID and collapses to `4.17%` (`10/240`, `+1.25 pp`, `0.600` solves/fwd) on unseen `N4`. Even at matched budget `k`, `L40` dominates `L21` by `+12.89 pp` (`31W/2L`) in ID and `+8.33 pp` (`20W/0L`) in OOD `N4`. Reliable control intervention therefore occurs at **`L35–L40` (late Pass 1)**, saving redundant extra EBR passes rather than truncating Pass 1 early.
2. **OOD Mahalanobis abstention flag:** On unseen `N4`, `obs_N1N3_only` triggers its prefix OOD flag on `92.50%` of plays (`ood_l40_abst = 0.925`), accurately warning of covariate shift rather than silently claiming calibrated certainty.
3. **`EvalMath --strict` (`bc45006d`) remains `BLOCKED` (`0/12` `READY_FOR_REVIEW`, `confirmation_authorized = false`):** All 12 contrasts (`cal50` and `b_035` × `{vs_fixed_random, vs_terminal_conf, vs_shuffled32}` × 2 cohorts) report `TARGET_BELOW_EFFECT_FLOOR` (`floor = 0.3906` ID / `0.3672` OOD). Mathematically, with only `4` plays per root (`0.25` quantization), the per-world worst-of-32-shams maximum `max_d |sham_{d,i}|` reaches `0.367–0.391`, exceeding the entire theoretical always-on EBR solve-rate ceiling (`0.3438` ID / `0.2500` OOD) and thus blocking even an omniscient Oracle router. Resolving strict `EvalMath` certification for routing requires larger play counts per independent root (reducing discrete single-root sham quantization) before any confirmation protocol review.
4. **No safety or universal generalization claim:** Results are scoped strictly to Stagecraft constraint reasoning on frozen Nanbeige 4.3-3B (`production_safety_claim = false`).

---

## 6. Reproducibility & Verification Artifacts

- `PREREGISTRATION.json` — frozen protocol, cohorts, router baselines, and safety constraints
- `beholder_export/prospective_nk_wbs.py` — unmodified pure-NumPy observer (`NK-SPIRAL-03`)
- `src/ebr_module_cpu.py` — standalone CPU-only frozen `PosGateInterPassEBRModule` loader
- `src/fresh_control_generator.py` — deterministic disjoint fresh Stagecraft root generator
- `src/run_live_control_npu.py` — 4-stage causally barriered live XDNA2 NPU control runner
- `src/evaluate_control_policies.py` — pure-CPU (`zero torch`) cryptographic verifier & router evaluator
- `src/make_plots_and_verdict.py` — deterministic SVG plot & data-driven verdict generator
- `receipts/` — frozen manifest, 1,296-line hash-chained decisions, 432-line outcomes, NPU receipt, full control evaluation JSON, verdict JSON, and 12 unmodified `EvalMath --strict` receipts
- `tests/test_nk_spiral_05.py` — 5-test integrity, causality, zero-leak, and `SHA256SUMS` verification suite.
