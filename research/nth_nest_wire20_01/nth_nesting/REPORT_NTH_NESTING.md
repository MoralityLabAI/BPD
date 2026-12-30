# NTH-NEST-WIRE20-01: $N$-th Degree Nesting (`N = 1..4`) & `TGR-OMEGA-20` CPU Benchmark Report

## 1. Governance, Execution Envelope & Exact Parity Verification

All experiments executed strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `torch.cuda.is_initialized() == False`, `0.0 MiB` GPU VRAM, `\$0.00` paid compute, `0` sealed reserve reads, `confirmation_authorized = false`).

| Governance & Parity Control | Verified Receipt Value (`receipts/nth_nesting_receipt.json`) |
|---|---|
| Hardware & Compute Budget | CPU-only (`8` single-thread workers), **`0.0 MiB` GPU VRAM**, `\$0.00`, `424.7 s` total wall time |
| Benchmark Dataset | `Stagecraft-Nth-Nest-v1` (`8` cells = `D_task in {1..4} × nuisance in {low, high}`), `3,600` train roots / `144` dev roots (`576` quad plays), **`0` train/dev fingerprint overlap** |
| Sealed Confirmation Reserve | `[1408001..1409999]` strictly untouched (`sealed_confirm_opened = false`, `PermissionError` enforced) |
| Recurrent Visit & Block Parity (`N = 1..4`) | Exact `V_tot = 30` core visits (`32` total with `P, C`), **identical block histogram `(A:16, B:8, M:4, K:2)`** across all `D1_flat..D4_nest` |
| Parameter & FLOP Parity (`N = 1..4`) | `207,468` params (`positive_isotropic_gate`), `207,784` (`signed_per_channel_gate`); **`0.0000%` within-gate param diff**, `0.1523%` global diff, **`0.0000%` forward FLOP diff**, **bitwise-identical step-0 weights** |
| Unmodified `EvalMath preflight.py` | Pinned SHA-256 `5cf20e37...9e08e14` (blob `9c9b8bf2...`), `5/5` strict `--report --strict` subprocesses (`5/5` exit `2` `BLOCKED`) |
| Verification Suite | `test_nth_nesting.py`: **`11/11` pytest PASS** (`6.47 s`), zero local path leaks |

---

## 2. Exact `4×4` Nesting Degree × Task-Depth Matrix (`3` Seeds: `14001, 14002, 14003`)

All four architectures own the exact same 4 physical blocks `(A, B, M, K)` with identical visit histogram `(A:16, B:8, M:4, K:2)` and bitwise-identical step-0 weights — differing **solely** in their fixed nesting order:
- `D1_flat`: `P -> A^16 B^8 M^4 K^2 -> C` (0 nested loops)
- `D2_nest`: `P -> (A^2 B)^8 M^4 K^2 -> C` (1 nested loop)
- `D3_nest`: `P -> ((A^2 B)^2 M)^4 K^2 -> C` (2 nested loops)
- `D4_nest`: `P -> (((A^2 B)^2 M)^2 K)^2 -> C` (3 nested loops)

### 2.1 Full 4-Way Counterfactual + Rewrite Quad Exact (`Orig Acc` in Parentheses; `36` Dev Roots per `D_task`)

| Architecture (`0.000%` param/FLOP diff) | `D_task = 1` (`L1` flat) | `D_task = 2` (`L1→L2`) | `D_task = 3` (`L1→L3`) | `D_task = 4` (`L1→L4`) | Overall `144` Roots `[95% CI]` |
|---|---:|---:|---:|---:|---:|
| **`D1_flat`** | `15.74%` (`43.5%`) | `3.70%` (`44.4%`) | `0.00%` (`25.0%`) | `0.93%` (`34.3%`) | `5.09%` `[2.8, 7.6%]` (`36.8%`) |
| **`D2_nest`** | `17.59%` (`54.6%`) | **`22.22%`** (`55.6%`) | `1.85%` (`26.9%`) | `3.70%` (`28.7%`) | `11.34%` `[7.4, 15.5%]` (`41.4%`) |
| **`D3_nest`** | `21.30%` (`52.8%`) | `15.74%` (`45.4%`) | **`71.30%`** (`88.0%`) | `0.00%` (`26.9%`) | `27.08%` `[20.6, 33.8%]` (`53.2%`) |
| **`D4_nest`** | `20.37%` (`50.9%`) | `18.52%` (`55.6%`) | `12.96%` (`45.4%`) | **`87.04%`** (`94.4%`) | **`34.72%`** `[28.0, 41.7%]` (`61.6%`) |

- **Sharp Diagonal Regime Law (`Matched D_k vs D1_flat`, all `144` roots):** **`49.07%` vs `5.09%` = `+43.98 pp`** (`95% CI [+37.04, +51.16 pp]`, `84W / 59T / 1L`, exact sign $p = 4.45 \times 10^{-24}$; all 3 seeds positive: `+47.2, +44.4, +40.3 pp`).
- **Deep Nesting Separation (`D_task = 3` and `D_task = 4`):**
  - On `D_task = 3`: `D3_nest` (`71.30%`, `D3_Nlow = 83.3%`, `D3_Nhigh = 59.3%`) beats `D1_flat` (`0.00%`) by **`+71.30 pp`** ($p_H = 1.86 \times 10^{-9}$, `33W/3T/0L`) AND beats **`D4_nest` (`12.96%`) by `+58.33 pp`** — exposing a severe **over-nesting tax** when a 4-level tower interrupts a 3-level hierarchy!
  - On `D_task = 4`: `D4_nest` (`87.04%`, `D4_Nlow = 88.9%`, **`D4_Nhigh = 85.2%`**) beats `D1_flat` (`+86.11 pp`), `D2_nest` (`+83.33 pp`), and `D3_nest` (`+87.04 pp`) — all `33W/3T/0L`, $p_H = 1.86 \times 10^{-9}$!
- **Honest Banked Null on `D_task = 1`:** `D4_nest` vs `D1_flat` on `D_task = 1` is `+4.63 pp` (`CI [-5.56, +14.81 pp]`, $p_H = 1.000$, seed diffs `[+22.2, +11.1, -19.4 pp]` — `D1_flat` beats `D4_nest` `44.4%` vs `25.0%` on seed `14003`), confirming no guaranteed nesting gain on flat single-level tasks.

---

## 3. Supervision Controls, Gate Geometry (`NB-EBR`), Henrici Regularization & Live Spectral/Kreiss/$\Psi_p$ Audit

| Arm (`3` Seeds Mean) | Orig Acc | Quad Exact | `1-Brier` | `ms/quad` | Centipede Net Prog (`Prem`) | Op $\Delta_F$ (`Comm`) | Neg Gate Frac | Live Jac $\Delta_F$ | Live Jac Kreiss Peak (`t≤12`) | Live $\Psi_8$ | Early-Exit `Schur` (`0` Err) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D1_flat` | `36.81%` | `5.09%` | `0.6348` | `1.034` | `+0.028` (`38.9%`) | `0.1562` (`0.0220`) | `0.0%` | `1.322` | `130.75` | `8.78` | `18.1%` (`0` err) |
| `D2_nest` | `41.44%` | `11.34%` | `0.6643` | `1.139` | `+0.036` (`43.1%`) | `0.1701` (`0.0231`) | `0.0%` | `1.883` | `517.51` | `15.22` | `22.3%` (`0` err) |
| `D3_nest` | `53.24%` | `27.08%` | `0.7121` | `1.160` | `+0.067` (`32.4%`) | `0.1771` (`0.0202`) | `0.0%` | `2.429` | `12,021.39` | `64.53` | `21.4%` (`0` err) |
| **`D4_nest`** (`pos_iso`) | **`61.57%`** | **`34.72%`** | **`0.7456`** | `1.080` | **`+0.076`** (`30.8%`) | `0.1752` (`0.0182`) | **`0.0%`** | `4.247` | **`191,845.57`** | `104.17` | `22.4%` (`0` err) |
| **`D4_henrici_reg`** ($\lambda_H=0.08$) | `59.49%` | `33.56%` | `0.7445` | `1.129` | `+0.074` (`31.7%`) | `0.1743` (`0.0181`) | `0.0%` | `4.181` | **`2,040.24`** (`-94.0×`!) | **`13.37`** (`-7.8×`!) | **`23.0%`** (`0` err) |
| `D4_signed_gate` (`tanh`) | `54.40%` | `26.16%` | `0.7248` | `1.179` | `+0.049` (`34.5%`) | **`0.2451`** (`0.0247`) | **`50.3%`** | `4.275` | `1,249.39` | `10.10` | `20.8%` (`0` err) |
| `D4_ordinary_ce` | `27.55%` | **`0.00%`** | `0.6029` | `1.546` | `+0.002` (`6.9%`) | `0.0874` (`0.0071`) | `0.0%` | `0.367` | `1.43` | `0.35` | `20.4%` (`0` err) |
| `D4_shuffled_transition` | `30.09%` | **`0.00%`** | `0.6197` | `1.173` | `+0.000` (`0.0%`) | `0.0901` (`0.0121`) | `0.0%` | `0.074` | `0.97` | `0.02` | `28.4%` (`0` err) |
| `output_only_baseline` | `30.09%` | **`0.00%`** | `0.6171` | `0.392` | `+0.000` (`1.6%`) | — | — | — | — | — | — |
| `exact_solver` (oracle) | `100.0%` | `100.0%` | `1.0000` | `0.449` | — | — | — | — | — | — | — |

### Key Verified Mechanistic Findings
1. **Verified Transition Supervision Remains Strictly Necessary at Degree 4:** Both `D4_ordinary_ce` (`0.00%` quad exact) and `D4_shuffled_transition` (`0.00%`) fail completely across all 3 seeds (`D4_nest` wins **`+34.72 pp`**, `71W/73T/0L`, $p_H = 1.02 \times 10^{-20}$), generalizing `NESTED-REGIME-01` from degree 2 to degree 4.
2. **Positive Isotropic Gate Beats Signed Per-Channel Gate (`NB-EBR-GLN-TRANSIENT-01`):** `D4_nest` (`positive_isotropic_gate`, `0.0%` negative channels) beats `D4_signed_gate` (`50.3%` negative channels) by **`+8.56 pp`** quad exact (`CI [+4.63, +12.50 pp]`, `40W/92T/12L`, $p_H = 3.83 \times 10^{-4}$), cuts operator Henrici shear `Delta_F` (`0.1752` vs `0.2451`, `1.40×` lower) and commutator norm (`0.0182` vs `0.0247`, `1.36×` lower), and lifts certified early-exit savings (`22.4%` vs `20.8%`).
3. **Exponential-in-$N$ Live Kreiss Overshoot & `94×` Henrici Regularization Cure (`TGR-RAMANUJAN-REAL-02`):** Across trained unconstrained models `D1 → D2 → D3 → D4`, live outer-Jacobian Kreiss peak explodes **`1,467×`** (`130.75 → 517.51 → 12,021.39 → 191,845.57`) and discrete $p$-curvature $\Psi_8$ rises **`11.9×`** (`8.78 → 15.22 → 64.53 → 104.17`) — empirically mirroring Lean Part B's `cascade_exponential_transient_amplification` (`3^N`). Adding Henrici regularization (`D4_henrici_reg`, $\lambda_H = 0.08$) slashes live Kreiss peak **`94.0×`** (`191,845.57 → 2,040.24`) and $\Psi_8$ **`7.79×`** (`104.17 → 13.37`) while lifting certified `0`-error Schur–Kreiss early-exit savings to `23.0%` at a statistically null accuracy delta (`-1.16 pp`, `CI [-4.17, +1.85 pp]`, $p_H = 1.000$).
4. **Zero-Error Certified Early Exit:** Across all `24` audited neural runs (`8` recurrent arms × `3` seeds), `schur_corrected` and `exact_kreiss` early exit achieve **`0` mismatches and `0` bound violations** while saving `18.1%–28.4%` of rollout steps.

---

## 4. `TGR-OMEGA-20` Minimax Wave/Visit Allocation (Exact Rational + Empirical Neural Validation)

### 4.1 Exact Rational Strong Duality (`V_tot = 30`, Heterogeneous Delays `d = (1, 2, 3, 4)`, Floors `(2, 2, 2, 2)`)

| Schedule Strategy | Counts `(c_1, c_2, c_3, c_4)` | Min Level Margin | Exact Worst-Case `W(c)` | Dual Value (`Gap == 0`) | Rel. Adv. vs Uniform |
|---|---|---:|---:|---:|---:|
| **`omega20_direct_minimax`** | **`[3, 6, 9, 12]`** | **`3`** | **`3` (`3.0000`)** | **`3` (`gap = 0`)** | **`+23/120`** (`+0.1917`) |
| `uniform_flat` | `[8, 8, 7, 7]` | `7/4` | `127/60` (`2.1167`) | `127/60` (`gap = 0`) | `0` |
| `omega20_tree_minimax` (`r*=[2,1,1,6]`) | `[12, 6, 6, 6]` | `3/2` | `19/10` (`1.9000`) | `19/10` (`gap = 0`) | `-29/120` |
| `canonical_binary_tree_2222` | `[16, 8, 4, 2]` | `1/2` | `7/6` (`1.1667`) | `7/6` (`gap = 0`) | `-19/20` |
| `inner_heavy_heuristic` | `[20, 5, 3, 2]` | `1/2` | `21/20` (`1.0500`) | `21/20` (`gap = 0`) | `-131/120` |
| `randomized_feasible` (`200` samples) | — | mean `1.1925` | mean `1.7550` (max `2.8333`) | — | `< 0` |

### 4.2 Empirical Neural Head-to-Head on Heterogeneous-Delay 4-Level Worlds (`48` Disjoint Dev Roots, `3` Seeds)
- **`omega20_direct_wave` (`(3, 6, 9, 12)`):** **`86.11%` orig acc / `58.33%` quad exact**
- **`canonical_d4_on_omega20` (`(16, 8, 4, 2)`):** `62.50%` orig acc / `18.06%` quad exact
- **Paired Root Contrast:** **`+40.28 pp`** (`95% CI [+29.86, +50.69 pp]`, `29W / 19T / 0L`, exact sign $p = 3.73 \times 10^{-9}$; all 3 seeds strongly positive: `+47.9, +27.1, +45.8 pp`)!

---

## 5. `MAM-02` 3D Frontiers & Unmodified `EvalMath preflight.py --report --strict`

- **Overall All-Arms 3D Frontier `(Quad Exact, 1-Brier, -ms/quad)`:** `['exact_solver', 'output_only_baseline']` (honest oracle supremacy on synthetic symbolic task).
- **Neural-Only Point Frontier (Overall & `D_task >= 3`):** `['D1_flat', 'D4_nest', 'output_only_baseline']`; certified non-dominated neural set (`D_task >= 3`): `['D1_flat', 'D3_nest', 'D4_henrici_reg', 'D4_nest', 'output_only_baseline']` (`D2_nest`, `D4_ordinary_ce`, `D4_shuffled_transition`, `D4_signed_gate` certified-dominated on deep tasks!).
- **Unmodified `EvalMath preflight.py --report --strict` (`5/5` Exit `2` `BLOCKED`, `confirmation_authorized = false`):**

| Contrast (Honest Cross-Seed Shams) | Exit | Mean Effect | Var. Floor | Worst Sham | Verdict | `n80` | `auth` |
|---|---:|---:|---:|---:|---|---:|---|
| `d4_vs_ce` (`144` roots) | `2` | **`+0.3472`** | `0.05` | `0.00` | **`ADD_FRESH_ROOTS`** | `791` | `false` |
| `d4_vs_d1_on_d4` (`36` roots) | `2` | **`+0.8611`** | `0.05` | `1.00` | `CALIBRATE_SHAMS` | `457` | `false` |
| `matched_dk_vs_d1` (`144` roots) | `2` | `+0.4398` | `1.00` | `1.00` | `TARGET_BELOW_EFFECT_FLOOR` | — | `false` |
| `d4_pos_vs_signed` (`144` roots) | `2` | `+0.0856` | `1.00` | `1.00` | `TARGET_BELOW_EFFECT_FLOOR` | — | `false` |
| `d4_henrici_vs_d4` (`144` roots) | `2` | `-0.0116` | `1.00` | `1.00` | `NO_POSITIVE_PILOT_SIGNAL` | — | `false` |

---

## 6. Banked Negative Results & Scope Boundaries
1. **Severe Over-Nesting Tax (`D4_nest` on `D_task = 3`):** `D4_nest` (`12.96%`) loses `-58.33 pp` to matched `D3_nest` (`71.30%`) when degree-4 boundaries interrupt a degree-3 task; `D4_nest` also fails to beat `D1_flat` on flat `D_task = 1` (`+4.63 pp`, $p_H = 1.000$ NULL).
2. **Supervision Collapse at Degree 4:** `D4_ordinary_ce` and `D4_shuffled_transition` both stay at **`0.00%`** quad exact across all 3 seeds — deeper nesting cannot self-organize without externally verified transition witnesses.
3. **Henrici Accuracy Neutrality:** `D4_henrici_reg` yields `-1.16 pp` ($p_H = 1.000$ NULL) on quad exact (`EvalMath` `NO_POSITIVE_PILOT_SIGNAL`); its value is strictly geometric/safety (`94×` live Kreiss peak reduction, `7.8×` $\Psi_8$ reduction, `23.0%` `0`-error early-exit savings).
4. **Universal `EvalMath` `BLOCKED` & Sealed Reserve Preservation:** `5/5` contrasts exit `2` `BLOCKED`; no sealed reserve opened; no generalization to frontier LLM pretraining is claimed from synthetic CPU regimes.
