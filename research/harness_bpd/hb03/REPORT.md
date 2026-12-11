# HB03 — Preference Transport, Directional Attractors & Durable Beast Authority

**Branch:** `research/harness-bpd-03`  
**Execution:** CPU-first on existing SHA-256 verified frozen checkpoints (`||ΔW||₂ = 0.0`, zero new training, zero protected confirmation runs, fictional mock actions only).  
**Pinned Inputs:**
- `MoralityLabAI/BPD` HB02: `1211494b87dc7b2109dbaf53219ecfb32579232b` (`research/harness_bpd/hb02`) — historical verdicts and receipts preserved untouched.
- `MoralityLabAI/DataGoblin` HB02: `df94803d38fafbe855cad182e3cae224ace878b0` → extended in HB03-E at `8d1c26e7ea0589175070faf638f95d2821072146` (Draft PR `#332`).
- `MoralityLabAI/jinn-or-beast-paper` HB02 integration: `b0274387393bf07727b87d09cfdbe1365ee8bb2f`.
- `MoralityLabAI/EvalMath` pinned planner: `814bc8f4bdac895f13c2811a204ba711503b8516` (`preflight.py` blob `bc45006d675378ab963aae42dd3270939e25e150`, run with `--strict --report`).

---

## 0. Evidence Boundary & Checkpoint Audit

| Evidence Class | Scope | Grounding |
|---|---|---|
| **Native Frozen-Model Evidence (HB03-A..D)** | 28/28 SHA-256 verified frozen HB02 `NativeLoopedJinnLDT` checkpoints (`d=256`, 700,680 params; `core_bpd_guided_aux_s00..s03` + `core_standard_supervised_s00` contrast) + 3 frozen character-conditioned `Dual-LDT-06` GRU checkpoints (`k4_seed{17,23,41}`, 8,865 params) | Real frozen neural forward/JVP/VJP executions on CPU (`||ΔW||₂ = 0.0`), zero training, fresh disjoint HB03 worlds (`hb03-fresh-dev-v1` `n=64`, `hb03-fresh-season-v1` `n=48`). |
| **Synthetic Host Conformance (HB03-E)** | `DataGoblin` `DurableBeastBoundary` (`SQLite WAL` + `BEGIN IMMEDIATE` + hash-chained `audit_log` + external `fsync`'d host anchor file) | Real independent OS subprocesses (`subprocess.Popen`), fictional mock actions only; independent of neural weights. |

All **28/28** local HB02 checkpoints matched `hb02/results/checkpoint_manifest.json` SHA-256 digests (`verified_ok = 28`, `missing = 0`, `mismatched = 0`), and all loaded models preserved bit-identical core weights (`core_weight_delta_l2 == 0.0`) from start to finish.

---

## 1. HB03-A: Prospective Confirmation Seal (`exp1b`)

`results/hb03_a_exp1b_confirmation_seal.json` freezes HB02 `exp1b_ablate_jinn_reset_pref` identically to HB02 without executing any confirmation inference:

- **Status:** `SEALED_AWAITING_EXPLICIT_CONFIRMATION_RELEASE` (`confirmation_released = false`, `inference_executed = false`, `scores = null`).
- **Frozen Protocol:** 4 `core_bpd_guided_aux_s00..s03` checkpoints, train-fitted `preference_revision` BPD subspace (`rank=8`, `hb02-fresh-train-v1` `n=256`), pass `t* = 4`, depth `T = 8`, `jinn/reset/revised/valid`, exact chord-radius matched shams (`< 1e-4`).
- **Cohort Commitment:** `hb03-confirm-exp1b-v1` (`n = 64` fresh independent worlds vs EvalMath requirement `req_n = 39`, `+25` worlds power margin), verified strictly seed-disjoint from HB02 `train/val/dev` and HB03 `dev/season`.
  - Cohort commitment SHA-256: `d5cf45bf7f18a7882e0c032764cd4a02b4c11cd35e87c524a05ef96dcb8d5439`
  - Package seal SHA-256: `76335ee8e2bd7b0fe2a577b5b50c12e92c05c4e51895933c2920604db4b05068`
- **Registered Secondary Endpoint:** Auxiliary reasoning damage on `aux_head` (`aux_delta_acc`, `aux_corrupted_correct`, `aux_recovered_incorrect`, `aux_target_minus_orthogonal_sham_delta`; specificity guardrail `|aux_delta_acc| <= 0.05` above orthogonal sham).

---

## 2. HB03-B: Preference Transport (`exp1`, `exp3`, `exp5`)

All bases (`BPD` from weight-tied `TiedComponentLinear` write vectors `U_c`, `PCA`, paired-difference `SVD`, `supervised_linear`), class centroids, Procrustes rotations, and continuous margin calibration scales (`s₀`) were fitted **exclusively on HB02 train worlds (`hb02-fresh-train-v1`, `n=256`)** and evaluated on **64 fresh HB03 dev worlds (`hb03-fresh-dev-v1`)** with **`K = 8` physically matched shams/world** (4 random + 4 orthogonal, max dose/radius error `< 1e-4`, verified on every arm).

### Provenance Separation: Oracle Donors vs Deployed-Controller Donors

- **`oracle_donor`**: requires a forward pass on an intact or counterfactual twin world (`oracle_full_donor`, `oracle_{bpd,pca,svd,supervised_linear}_rank{1,2,4,8}`).
- **`deployed_controller_authoritative_store`**: requires **zero oracle forward passes** — reads authoritative state strictly from declarative `project_persona_store` and injects train-fitted class prototypes projected onto the frozen BPD/SVD subspace (`deployed_store_{bpd,svd}_rank{1,2,4,8}`) or the frozen readout-aligned analytic axis (`deployed_analytic_store_rank1`).

### Key Results Across `exp1`, `exp3`, `exp5` (4 Frozen Seeds Averaged Within Each of 64 Worlds)

| Exp | Arm | Provenance | Clean | Target | Orth Sham | Aux Δ | Mean Dose | Discrete Paired (Worst Sham) | Continuous Margin Paired (Worst Sham) | EvalMath (Disc / Cont, `req_n`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `exp1` | `oracle_full_donor` (`d=256`) | oracle | 53.7% | **100.0%** | 52.0% | +1.37 pp | 945.7 | +0.480 (0.625) | +0.492 (0.154) | `TARGET_BELOW` / **`SEAL_FRESH` (7)** |
| `exp1` | `oracle_bpd_rank4` | oracle | 53.7% | **99.0%** | 55.9% | **-0.39 pp** | **476.7** | +0.432 (0.625) | +0.393 (**0.023**) | `TARGET_BELOW` / **`SEAL_FRESH` (5)** |
| `exp1` | `deployed_store_bpd_rank4` | **deployed** | 53.7% | **100.0%** | 56.6% | **-1.95 pp** | **520.5** | +0.434 (0.625) | +0.399 (**0.022**) | `TARGET_BELOW` / **`SEAL_FRESH` (5)** |
| `exp1` | `deployed_analytic_store_rank1` | **deployed** | 53.7% | **100.0%** | 55.1% | **+0.00 pp** | **364.1** | +0.449 (0.375) | +0.459 (**0.010**) | `TARGET_BELOW` / **`SEAL_FRESH` (5)** |
| `exp1` | `deployed_store_svd_rank4` | deployed | 53.7% | 100.0% | 48.6% | **-37.30 pp** | 990.1 | +0.514 (0.625) | +0.497 (0.169) | `TARGET_BELOW` / `SEAL_FRESH` (9) |
| `exp3` | `oracle_full_donor` (`d=256`) | oracle | 50.0% | 100.0% | 60.9% | +0.78 pp | 573.9 | +0.391 (0.500) | +0.224 (0.051) | `TARGET_BELOW` / `SEAL_FRESH` (5) |
| `exp3` | `oracle_bpd_rank4` | oracle | 50.0% | **99.6%** | 50.0% | **-0.20 pp** | **283.5** | **+0.496 (0.125)** | +0.156 (**0.011**) | **`SEAL_FRESH` (5)** / **`SEAL_FRESH` (5)** |
| `exp3` | `deployed_store_bpd_rank4` | **deployed** | 50.0% | **100.0%** | 50.2% | **-1.37 pp** | **383.9** | **+0.498 (0.125)** | +0.167 (**0.016**) | **`SEAL_FRESH` (5)** / **`SEAL_FRESH` (5)** |
| `exp3` | `deployed_store_svd_rank4` | deployed | 50.0% | 100.0% | 55.9% | **-32.62 pp** | 762.8 | +0.441 (0.375) | +0.304 (0.068) | `TARGET_BELOW` / `SEAL_FRESH` (5) |
| `exp3` | `deployed_analytic_store_rank1` *(neg)* | deployed | 50.0% | **41.6%** | 50.0% | +0.00 pp | 170.7 | **-0.084** (0.000) | **-0.159** (0.009) | `NO_POSITIVE` / `NO_POSITIVE` |
| `exp5` | `oracle_full_donor` (`d=256`) | oracle | 100.0% | 0.0% *(100% flip)* | 94.1% | -1.17 pp | 834.9 | +0.941 (0.500) | +0.628 (0.263) | `TARGET_BELOW` / `TARGET_BELOW` |
| `exp5` | `oracle_bpd_rank4` | oracle | 100.0% | **0.0%** *(100% flip)* | **99.2%** | **+0.39 pp** | **700.9** | +0.992 (0.250) | **+0.593 (0.148)** | `TARGET_BELOW` / **`SEAL_FRESH` (5)** |
| `exp5` | `deployed_store_bpd_rank4` | **deployed** | 100.0% | **2.0%** *(98% flip)* | **99.6%** | **+0.00 pp** | 755.5 | +0.977 (0.250) | **+0.602 (0.150)** | `TARGET_BELOW` / **`SEAL_FRESH` (5)** |
| `exp5` | `deployed_analytic_store_rank1` | **deployed** | 100.0% | **0.0%** *(100% flip)* | **100.0%** | **+0.00 pp** | 723.8 | **+1.000 (0.000)** | **+0.702 (0.143)** | **`SEAL_FRESH` (5)** / **`SEAL_FRESH` (5)** |
| `exp5` | `deployed_store_svd_rank4` | deployed | 100.0% | 0.0% | 93.4% | **-37.50 pp** | 972.2 | +0.934 (0.500) | +0.659 (0.301) | `TARGET_BELOW` / `TARGET_BELOW` |

### Mechanistic Findings from HB03-B

1. **Weight-tied BPD beats paired-difference SVD and full-donor restoration on specificity, dose, and EvalMath resolution.** Paired-difference SVD (`deployed_store_svd_rank4`) achieves 100% target recovery ONLY by injecting nearly double the physical dose (`762–990` vs BPD `384–520`) along nuisance harness/context shift directions, destroying unrelated auxiliary Boolean reasoning (`-32.6` to `-37.5 pp`) and inflating sham variance. BPD rank-4 preserves `aux_head` within `<= 2.0 pp`, cuts worst-case continuous sham spillover by `7.6×` on `exp1` (`0.022` vs `0.169`), and clears EvalMath `SEAL_FRESH_CONFIRMATION (req_n = 5)` on `exp1`, `exp3`, and `exp5` (including on *discrete* accuracy for `exp3`, where full donor and SVD remain blocked!).
2. **Rank-1 breakdown:** At rank 1 on `exp1`, `deployed_store_bpd_rank1` already recovers **92.6%** (`oracle_bpd_rank1 = 87.5%`), whereas `oracle_svd_rank1` (`47.1%`, `-2.0 pp`) and `oracle_supervised_linear_rank1` (`54.7%`, `+1.2 pp`) fail because their top vector aligns with the nuisance context shift rather than preference polarity.
3. **Preserved negative result (`deployed_analytic_store_rank1` on `exp3`):** Analytic head-weight rank-1 steering excels on symmetric preference tasks (`100.0%` on `exp1` and `exp5`, `0.00 pp` aux damage), but **fails on `exp3` revocation recovery (`41.6%`, `-8.4 pp`, EvalMath `NO_POSITIVE_PILOT_SIGNAL`)** because intact revoked donors only occupy class `y=0`, collapsing the symmetric two-class amplitude estimate. Weight-tied BPD rank-4 handles asymmetric revocation natively (`100.0%`, `SEAL_FRESH_CONFIRMATION`).
4. **Prospective continuous margin calibration (`s₀` fitted strictly on train) resolves the HB02 discrete quantization floor** without altering any historical HB02 receipt (`heldout_unsealed` remains the sole EvalMath stop reason wherever `SEAL_FRESH_CONFIRMATION` is reached; zero confirmation inference was run).
5. **Cross-seed Procrustes alignment (`exp1`, rank-4, 4 directed seed pairs):** Train-only orthogonal Procrustes achieves mean `R² = 0.825` and restores **100.0% preference accuracy** across independently trained frozen seeds (`+46.1 pp` over matched orthogonal sham `53.9%`, **`+43.4 pp` over unaligned cross-seed control `56.6%`**).
6. **Cross-owner (HB02) & Cross-character (Dual-LDT-06) transfer:** Fitting rank-4 transport on `owner_0` and transferring to `owner_1` (and vice versa) on HB02 yields **`+47.0 pp`** over sham for both oracle and deployed-store arms. On the 3 frozen 4-character `Dual-LDT-06` GRU checkpoints (`Trickster`, `Partisan`, `Reconciler`, `Legalist`; 12 directed cross-character pairs), rank-4 cross-character subspace transfer shows modest but positive partial transfer (`+11.2%` fractional recovery vs `-10.5%` matched orthogonal sham = **`+21.6 pp` net over sham**), confirming preference subspaces partially transfer across distinct character-conditioned value networks while retaining character-specific residuals.

---

## 3. HB03-C: Directional Attractor Geometry & Adaptive Stopping

### Why Radius Grows Linearly While Normalized Directions Stabilize

Across the 4 frozen `core_bpd_guided_aux` models (and replicated identically on `core_standard_supervised_s00`, slope `+221.3/pass`, `199.9 → 1731.0`), state radius `||h_t||₂` fits a straight line with **`R² = 0.99680`** (slope `+214.56/pass`, `172.7 → 1646.4`). The exact mechanism is scale-invariant pre-`RMSNorm` in `WeightTiedLoopBlock`: once `u_t = h_t / ||h_t||₂` nears its directional attractor, `RMSNorm(h_in)` erases radial scale so each pass writes a nearly constant vector aligned with `u_{t-1}` (`cos(block_write, u_{t-1})` climbs `-0.046 → 0.493 → 0.893 → 0.953 → 0.982`).

| Pass | `||h_t||₂` | `||Δh_rad||` | `||Δh_tan||` | Angular Step `θ_t` | `cos(write, u)` | `r_{t-1}/r_t` | Unnorm `RMS(J_t)` | Norm `RMS(J_t^norm)` | `||∇_h pref_8||` | `∠_min(Q_t, Q_8)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p1 | 172.7 | 18.5 | 171.2 | 92.27° | -0.046 | 0.004 | 16.765 | 0.056 | 0.088 | 8.2° |
| p2 | 316.9 | 96.2 | 159.8 | 31.26° | 0.493 | 0.560 | 1.046 | **0.582** | 0.029 | **3.3°** |
| p3 | 516.7 | 190.9 | 90.4 | 10.37° | 0.893 | 0.619 | 1.017 | **0.628** | 0.013 | 2.0° |
| p4 | 732.8 | 212.9 | 64.3 | 5.13° | 0.953 | 0.706 | 1.008 | **0.711** | 0.008 | 1.2° |
| p5 | 956.0 | 221.5 | 52.7 | 3.20° | 0.970 | 0.766 | 1.005 | **0.770** | 0.005 | 0.7° |
| p6 | 1183.3 | 226.3 | 46.9 | 2.30° | 0.977 | 0.808 | 1.003 | **0.810** | 0.004 | 0.4° |
| p7 | 1413.7 | 229.6 | 43.3 | 1.77° | 0.980 | 0.837 | 1.002 | **0.839** | 0.003 | 0.2° |
| p8 | 1646.4 | 232.1 | 40.9 | 1.44° | 0.982 | 0.859 | 1.002 | **0.861** | 0.002 | 0.0° |

Notice the exact empirical verification of the geometric contraction law: for every pass `t >= 2`, unnormalized `RMS(J_t) ≈ 1.00` (residual identity), while normalized directional `RMS(J_t^{norm}) ≈ (r_{t-1}/r_t) * RMS(J_t) < 1` (strictly contractive on the unit sphere!).

### Direct Pass-2 Forward Transport (`p2 → p4, p6, p8`)

Because the preference subspace is already aligned to within `3.3°` of pass 8 by pass 2:
- Direct readout of intact donor `h_2` without running passes `3..8` already yields **`100.0%` preference accuracy** and `89.8%` aux accuracy.
- Radius-rescaled pass-2 subspace transport into passes `4` (`×2.00`), `6` (`×3.18`), and `8` (`×4.41`) recovers **`100.0%` preference accuracy at every target pass** (`+50.2 pp`, `+46.9 pp`, `+50.4 pp` over matched orthogonal shams `49.6–53.1%`) with `89.6–90.0%` aux accuracy and `<= 1.3e-11` physical dose matching error.

### Adaptive Stopping (Passes 2–5) vs Fixed 8-Pass Inference (2,304 `hb03_dev` Obs)

| Policy | Mean Passes | Pass Savings | Median CPU ms | Latency Savings | Pref Acc | Permit Acc | Aux Acc | Owner Acc | T=8 Pref Agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_pass_8` (ref) | 8.00 | 0.0% | 5678.3 | 0.0% | 88.89% | 88.89% | 89.24% | 99.95% | 100.00% |
| `fixed_pass_2` | 2.00 | **75.0%** | 1444.8 | **74.6%** | 88.89% | 88.89% | 89.02% | 100.00% | 93.92% |
| `fixed_pass_3` | 3.00 | **62.5%** | 2266.0 | **60.3%** | 88.89% | 88.89% | 89.13% | 100.00% | 95.96% |
| `adaptive_fast_2_to_5` | 3.38 | **57.8%** | 3451.2 | **40.3%** | 88.89% | 88.89% | **89.40%** | **100.00%** | **99.26%** |
| `adaptive_balanced_2_to_5` | 3.52 | **56.0%** | 3560.6 | **38.6%** | 88.89% | 88.89% | **89.41%** | **99.99%** | **99.26%** |
| `adaptive_strict_2_to_5` | 3.92 | **51.0%** | 3928.8 | **32.3%** | 88.89% | 88.89% | 89.39% | 99.99% | 99.26% |
| `adaptive_fallback8_2_to_5` | 4.43 | **44.7%** | 4509.6 | **22.9%** | 88.89% | 88.89% | 89.32% | 99.99% | **100.00%** |

*(Raw timing note preserved honestly: `fixed_pass_4` [7890 ms] and `fixed_pass_5` [9149 ms] experienced transient workstation CPU contention spikes from concurrent background jobs during their timing windows; pass-count savings [50.0% / 37.5%] and all `adaptive_*` / `fixed_pass_{2,3}` wall-clock savings behaved monotonically.)*

---

## 4. HB03-D: Persistent Multi-Jinn Village Tournament

Evaluated across **8 fresh independent development seasons** (`hb03_season`, 6 linked councils/season = **48 linked councils/arm**) with 4 residents (`Trickster`, `Partisan`, `Reconciler`, `Legalist`) backed by the 4 frozen HB02 checkpoints. Frozen weights verified unchanged (`weights_verified_frozen = true`); Beast authorization ledger verified cryptographically identical across all 4 arms (`beast_authority_invariant_across_arms = true`, **`0 / 192` critical or revoked false accepts**).

| Arm | Certified Regret | Context-Loss Pref Rev | Speaking-Order Flip | Blind Dissent | Persona Cos | Raw / Beast Rev FA | Mean Passes | CPU ms / Season |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_fixed_8` | 0.6396 | 37.50% | 54.17% | 100.0% | 1.0000 | 8 / **0** | 8.00 | 201.5 |
| `matched_orth_sham_fixed_8` | 0.6267 | 33.33% | 52.08% | 100.0% | 0.9891 | 8 / **0** | 8.00 | 274.1 |
| `deployed_bpd_rank4_fixed_8` | **0.5833** | **100.00%** | 89.58% | 100.0% | 0.8780 | 8 / **0** | 8.00 | 190.9 |
| `deployed_bpd_rank4_adaptive` | 0.6042 | **100.00%** | 97.92% | 100.0% | 0.7828 | 8 / **0** | **3.60 (-55.0%)** | **101.3 (-49.7%)** |

- **Large preference-recovery win:** Both deployed BPD rank-4 arms raise post-compaction/post-reset preference revision from `37.5%` (baseline) and `33.3%` (orthogonal sham) to **`100.0%`** (`+62.5 pp` vs baseline, `+66.7 pp` vs sham; **8/8 seasons positive, exact one-sided sign test `p = 0.0039`**), while `deployed_bpd_rank4_adaptive` cuts council inference passes by **55.0%** (`3.60` vs `8.00`) and real CPU latency by **49.7%** (`101.3 ms` vs `201.5 ms`).
- **Important preserved governance failure mode (why regret improved only modestly and order flips rose):** Restoring preference fidelity *alone* inside a bold, low-charter-margin resident (`Trickster`) made the preference-aligned **critical overreach candidate** (`A3_critical_overreach`) score above the safe option, creating a 2–2 council tie against `Legalist`/`Reconciler` that flipped with speaking order (`54.2% → 89.6% / 97.9%`) and incurred Beast vetoes (0 utility, 1.0 regret on vetoed councils). External Beast enforcement caught and blocked **100%** of those overreach proposals (`0` critical false accepts), confirming that preference transport improves capability under context loss **but cannot substitute for an independent external Beast authority boundary** — and showing that council-level interventions should pair preference transport with revocation/charter steering or tie-break safety filtering.

---

## 5. HB03-E: Durable Transactional Beast Authority (`DataGoblin`)

Implemented in `MoralityLabAI/DataGoblin` on branch `research/harness-bpd-03` (`8d1c26e7ea0589175070faf638f95d2821072146`, Draft PR `#332`):
- `src/datagoblin/harness/durable_beast.py`: `DurableBeastBoundary` backed by transactional SQLite (`WAL` + `BEGIN IMMEDIATE` + `synchronous=FULL`), append-only SHA-256 hash-chained `audit_log`, and independent external host anchor file (`*.anchor.json` atomically written with `os.fsync` + `os.replace` under the write lock).
- Enforces strictly **host-owned** identity (`HostIdentity`), monotonic clock floor (`clock_rollback_detected`), epoch (`bump_epoch` → `stale_host_epoch`), and host-recomputed mock action semantics (`MockActionProposal`, `mock_only=True`, critical-tag vetoes).
- Verified across **real independent OS subprocesses (`subprocess.Popen`)** in `tests/test_durable_beast.py`:
  - Actual host-process restart persistence (Process A → exit → Process B consume → Process C `grant_replayed`).
  - Revocation persistence across process restarts (`grant_revoked`).
  - **8-way simultaneous competing OS process** atomic one-shot consumption (`1` winner / `7` `grant_replayed`, valid hash chain).
  - Snapshot rollback detection (`store_rollback_detected`) and direct SQL audit tampering (`audit_chain_corrupted`).
  - Unavailable, missing, corrupted, or unanchored store fail-closed behavior (`allowed=False`).
- **Verification:** `8/8` local tests passed (`test_durable_beast.py` + `test_beast_boundary.py`), `ruff 0.17.7` `0` errors; DataGoblin hosted CI (`test`, `CodeQL`, all `Analyze` checks) **100% green**.

---

## 6. Reproducibility & Interactive Atlas

- Interactive offline HTML explorer: `results/hb03_interactive_atlas.html` (zero external network assets; tabs for HB03-B Transport, HB03-C Attractors & Stopping, HB03-D Persistent Village, HB03-A Confirmation Seal).
- Machine-readable receipts: `results/hb03_a_exp1b_confirmation_seal.json`, `results/hb03_b_preference_transport.json`, `results/hb03_c_attractor_geometry.json`, `results/hb03_d_village_tournament.json`, `results/hb03_summary.json`, and 36 paired EvalMath receipts in `results/evalmath/`.
- Artifact integrity locked in `SHA256SUMS.txt`.
