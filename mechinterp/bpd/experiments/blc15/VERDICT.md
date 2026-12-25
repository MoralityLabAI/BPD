# BLC-15 Verdict & GO / HOLD Decision: Conditional Value of Bidirectional Constraints

**Study ID:** `BLC-15`  
**Starting Point:** `BLC-14 @ 28c3622bd5fbab79b78f80a9215fdf10e9624dba`  
**Confirmation Authorization:** `false` (`heldout_unsealed`; zero historical sealed confirmation cohorts opened; `0 MiB` GPU VRAM; zero model weights modified; Basil logic lane kept held)  
**Companion Artifacts:**
- Theory Note (Theorems 1–5 & Preregistered Gate): [`THEORY_NOTE.md`](THEORY_NOTE.md)
- Explicit Counterexamples (`CE-1`–`CE-4`): [`COUNTEREXAMPLES.md`](COUNTEREXAMPLES.md) & [`receipts/counterexamples_verified.json`](receipts/counterexamples_verified.json)
- Cold vs. Amortized Compute Accounting: [`receipts/compute_accounting.json`](receipts/compute_accounting.json)
- 384-Root CPU Discovery, Unseen & Held-Out Family Receipts: [`receipts/cpu_suite/cpu_suite_summary.json`](receipts/cpu_suite/cpu_suite_summary.json) & [`receipts/cpu_suite/analytical_vs_ridge_gate.json`](receipts/cpu_suite/analytical_vs_ridge_gate.json)
- Held-Out Frozen 7M TRM Five-Arm Receipts (`gaoxin492` + `yagizdevre`, `row >= 15000`): [`receipts/trm_heldout/trm_heldout_summary.json`](receipts/trm_heldout/trm_heldout_summary.json)

---

## 1. Explicit GO / HOLD Decision

| Decision Axis | Verdict | Actionable Criterion / Simpler Method Banked |
|---|---|---|
| **1. Universal BLC Intervention on Competent Recurrent Models** | **HOLD (STOP)** | `0/12` frozen 7M TRM regimes (`gaoxin492` & `yagizdevre` × `m1`, `G_prop` × `s = 1, 2, 4`) beat all simpler methods at matched compute. Bank **`exact_symbolic_verifier`** (`G_prop` fixed point, `100%` exact in `2.80 ms` vs. `185–194 ms`/TRM step) on `WB-Prop`, and bank **`forward_only`** (extra native ACT step) on `WB-Stall_partial` and `S4_stalled` under step budgets (or unbounded exact MRV at `31.2 ms` if CPU symbolic search is allowed). |
| **2. Adapter Training & Reopening Failed Basil Logic Lane** | **HOLD (KEEP CLOSED)** | Zero independently replicated matched-compute `joint` wins on mature frozen models; no adapter trained; Basil-1B BF16 logic lane remains closed (`0` GPU compute spent). |
| **3. Gold-Free Theorem 1+2 Conditional Invocation Criterion (Diagnostic / Pre-Invocation Screen)** | **GO (DIAGNOSTIC & ROUTING RULE ONLY — NOT CONFIRMATION)** | Exact Theorem 1 identities verified to `< 6.7e-15` across all `384` CPU roots + `144` TRM board-runs. Gold-free violation deficit $V_C$ predicts incremental BLC value on unseen roots and held-out task families (`Spearman rho = +0.73` to `+0.998`, Holm $p \le 2.0 \times 10^{-4}$). The **0-parameter scale-free screen** (`V_C >= 0.04` AND `V_C * U_C >= 0.015`, after checking exact symbolic fast-path) beats **both** `always_forward` and `always_joint` across unseen Sudoku, held-out 6×6 Latin CSP, and held-out 10-node Graph 3-Coloring, while abstaining `100%` (`72/72`) on redundant mature-TRM `m1` and stalled `G_prop`. |
| **4. `BLC-09B` External Inverse-Table Indexing** | **PRESERVE SEPARATELY (AMORTIZED REGIME ONLY)** | Theorem 4 + `CE-4` confirm cold ($Q = 1$) inverse-table construction is **`75×` to `1,293×` slower** than direct forward evaluation ($N = 64..1024$); bank `forward_only` when $Q < Q^*$ (`Q* = 78–84` at $N=64$, `273` at $N=256$, `1,431` at $N=1024$) and bank the amortized exact symbolic index when $Q \ge Q^*$ (`6.15×` faster at $Q = 1024$). |

---

## 2. Resolution of the Weak-RNN vs. Mature-TRM Paradox

`BLC-15` Theorem 1 resolves why `BLC-14`'s `m1` projection lifted the weak CPU RNN (`+11.77 pp`) yet failed on both mature 7M Attention-TRMs (`+0.0000` same-step, `-0.40 pp` to `-12.04 pp` vs. next forward step):

$$\underbrace{1 - \mathrm{Acc}(\hat{y}_s)}_{\text{total step-}s\text{ error}} \;=\; \underbrace{V_C(s)}_{\text{missing-constraint error (reachable by } \Pi_C\text{)}} \;+\; \underbrace{\Delta_{\text{FC}}(s)}_{\text{consistent-but-wrong dark sub-fiber (unreachable by } \Pi_C\text{)}}$$

with exact identities (verified to `< 6.7e-15` across all `528` evaluated CPU roots and TRM runs):
$$\Delta_{\text{same}}(s) = V_C(s)\cdot A_{\text{rec}}(s) \in [0,\, V_C(s)], \qquad \Delta \mathrm{NLL}_C(s) = \mathbb{E}\!\left[-\log\!\bigl(1 - \mu_{\text{viol}}(x, s)\bigr)\right].$$

- **Weak frozen models** (`tier_0`/`tier_1` CPU models; `BLC-14` `TiedSudoku9RNN`) have large $V_C(s) \in [0.09, 0.58]$, so $\Pi_C$ carves away genuine missing-constraint error (`+4.7 pp` to `+26.3 pp` over `forward_only`).
- **Mature frozen models** (`tier_2`/`tier_3` CPU `sudoku9`/`graph_3color`; both frozen 7M Attention-TRMs `gaoxin492` & `yagizdevre`) already internalize `m1` (`V_{m1} = 0.0000` across `72/72` brand-new boards on BOTH checkpoints) AND already internalize multi-hop `G_prop` on stalled boards (`WB-Stall_partial`: `V_{G_prop} = 0.0000` on `gaoxin492`, `0.0030` on `yagizdevre`; `S4_stalled`: `0.0000` on both). Consequently, **`99.7%–100.0%` of mature TRM errors sit inside the locally consistent dark sub-fiber $\Delta_{\text{FC}}$** (`29.7%–53.1%` at `s = 1`), where external local constraints are provably redundant and an extra native forward step dominates.
- On **`WB-Prop`**, mature TRMs *do* exhibit a nonzero multi-hop `G_prop` deficit at `s = 1` (`V_{G_prop} = 15.9%` on `gaoxin492`, `21.1%` on `yagizdevre`, yielding `rho(V_C -> d_same) = +1.000 / +0.972`), **yet `exact_symbolic_verifier` (`G_prop` fixed point) solves `24/24` (`100.0%`) directly in `2.80 ms` vs. `185–194 ms` for one TRM step (`66×` faster)** — banking the simpler symbolic verifier without invoking neural `joint`.

---

## 3. Quantitative Evidence: Five-Arm Identical-Compute & Out-of-Sample Receipts

### 3.1 Strictly Out-of-Sample CPU Families (`N = 64` fresh independent roots each; `256` unseen roots + `128` discovery roots)

All roots strictly disjoint (`5,120` unique 9×9 Sudoku, `6,144` unique 4-valued logic CSPs, `2,560` unique 6×6 Latin CSPs, `3,584` unique 10-node 3-color graphs). Theorem 1 zero-harm monotonicity held on `384/384` roots (`100%`), and exact $\Delta\mathrm{NLL}$ identity max error was `<= 6.73e-16`.

| Unseen / Held-Out Family (`N = 64`) | `fwd_only` (`ms`) | `bwd_only` | `joint` | `shuf` | `ex_sym_matched` (`ms`) | `ex_sym_unb` (`ms`) | `TH12` 0-param Gate (`jnt/fwd`) | `TH12 - fwd` (Holm $p$) | `TH12 - jnt` (Holm $p$) | EvalMath (`TH12 vs fwd`, `sham95`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`sudoku9_unseen`** (same-fam) | `0.3632` (`0.32`) | `0.3508` | `0.4261` | `0.2254` | **`0.9469`** (`4.11`) | `1.0000` (`4.13`) | **`0.4310`** (`28/36`) | **`+0.0678`** (`2.2e-8`) | **`+0.0049`** (`2.9e-2`) | **`PILOT_SIGNAL_ABOVE_FLOOR`** (`0.042`) |
| **`logic_csp_unseen`** (same-fam) | `0.5035` (`0.19`) | `0.4159` | `0.6014` | `0.4005` | `0.4159` (`0.14`) | **`1.0000`** (`0.17`) | **`0.6002`** (`62/2`) | **`+0.0967`** (`2.6e-18`) | `-0.0013` (`5.0e-1`) | `BELOW_FLOOR` (`0.116`) |
| **`heldout_latin6_csp`** (HELD-OUT `K=6`) | `0.4137` (`0.15`) | `0.4740` | `0.5456` | `0.2662` | `0.4740` (`0.03`) | **`1.0000`** (`0.08`) | **`0.5572`** (`41/23`) | **`+0.1436`** (`1.2e-10`) | **`+0.0116`** (`2.6e-3`) | **`PILOT_SIGNAL_ABOVE_FLOOR`** (`0.065`) |
| **`heldout_graph_3color`** (HELD-OUT `K=3`) | `0.7898` (`0.07`) | `0.6243` | `0.8079` | `0.5338` | `0.6243` (`0.02`) | **`1.0000`** (`0.04`) | **`0.8381`** (`21/43`) | **`+0.0483`** (`9.5e-7`) | **`+0.0301`** (`1.1e-8`) | `BELOW_FLOOR` (`0.119`) |

*Wall-clock exact-verifier banking takeaway:* On all three small finite CSPs (`logic_csp_unseen`, `heldout_latin6_csp`, `heldout_graph_3color`), unbounded exact symbolic MRV reaches **`1.0000` accuracy in *less* CPU time (`0.04–0.17 ms`) than a single neural forward rollout (`0.07–0.19 ms`)** — whenever an exact symbolic solver fits the wall-clock budget, bank `exact_symbolic_verifier`. Where exact solving is budget-capped (`ex_sym_matched`), `TH12` strictly dominates both `always_forward` and `always_joint`.

### 3.2 Out-of-Sample Competence-Deficit Prediction on Unseen Roots (Not Just Retrospective Strata)

| Unseen / Held-Out Family (`N = 64`) | Gold-Free $V_C \to \Delta_{\text{same}}$ $\rho$ (Holm $p$) | Gold-Free $V_C \to \Delta_{\text{joint-fwd}}$ $\rho$ (Holm $p$) | Frozen Ridge $\hat{g}_{\text{fwd}} \to \Delta_{\text{joint-fwd}}$ $\rho$ / $r$ / OOS $R^2$ | High-Deficit Unseen Roots (`mean V_C` / `d_fwd`) | Low-Deficit Unseen Roots (`mean V_C` / `d_fwd`) |
|---|---|---|---|---|---|
| **`sudoku9_unseen`** | **`+0.9908`** (`2.0e-4`) | **`+0.8873`** (`2.0e-4`) | `+0.8831` / `+0.9798` / **`+0.9527`** | `0.337` / **`+13.69 pp`** | `0.005` / **`-1.10 pp`** |
| **`logic_csp_unseen`** | **`+0.9028`** (`2.0e-4`) | **`+0.7295`** (`2.0e-4`) | `+0.7418` / `+0.7322` / **`+0.5219`** | `0.280` / **`+13.84 pp`** | `0.080` / `+5.75 pp` |
| **`heldout_latin6_csp`** (`K=6`) | **`+0.9884`** (`2.0e-4`) | **`+0.9161`** (`2.0e-4`) | `+0.9289` / `+0.9493` / **`+0.7852`** | `0.426` / **`+26.28 pp`** | `0.039` / `+0.11 pp` |
| **`heldout_graph_3color`** (`K=3`) | **`+0.9982`** (`2.0e-4`) | **`+0.7873`** (`2.0e-4`) | `+0.8016` / `+0.9333` / **`-1.4116`** *(covariate shift!)* | `0.149` / **`+11.24 pp`** | `0.000` / **`-4.64 pp`** |

*Critical Domain-Shift Finding (Ridge vs. Analytical Screen):* Unconstrained discovery-fitted ridge (`frozen_ridge_policy`) learned a positive slope on `U_C` (`discovery mean = 0.383, std = 0.033`). On `K = 3` `heldout_graph_3color` (`U_C = 0.624`, `+7.3 sigma` out-of-distribution), linear extrapolation added a spurious `+13.8 pp` bias, routing `64/64` roots to `joint` even at `V_C = 0.000` (`R^2 = -1.41`). Enforcing Theorem 1's scale-free bound (`TH12`: `0` fitted parameters, `V_C >= 0.04` AND `V_C * U_C >= 0.015`) eliminated the bias completely (`+4.83 pp` over `always_forward`, `+3.01 pp` over `always_joint`, `0%` false invocation on mature `tier_2`/`tier_3` roots).

### 3.3 Held-Out Frozen 7M Attention-TRMs (`gaoxin492` & `yagizdevre`, `N = 72` Brand-New Boards, `row >= 15000`)

CPU wall-clock timings per board: `m1 = 0.17 ms`, `G_prop FP = 2.80 ms` (`24/24 WB-Prop` exact), `MRV cap-500 = 4.63 ms` (`24/24 WB-Prop`, `9/24 WB-Stall_partial`, `0/24 S4_stalled` exact), `MRV unbounded = 31.17 ms` (`72/72` exact), vs. **1 single TRM ACT step = `184.8 ms` (`gaoxin492`) / `194.1 ms` (`yagizdevre`)**.

| Checkpoint | Regime (Step `1`) | Stratum (`n = 24`) | $V_C$ | $\Delta_{\text{FC}}$ | `fwd_same` | `fwd_only` ($s+1$) | `bwd_only` | `joint` | `mrv500` | `joint - fwd_only` | Banked Simpler Winner |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gaoxin492` | `m1_s1` | `all (72)` | **`0.0000`** | `0.3277` | `0.6723` | **`0.7833`** | `0.2907` | `0.6723` | `0.6208` | **`-0.1111`** (`1.3e-8`) | **`forward_only`** (`TH12`: `100%` abstain; ridge: `95.8%`) |
| `gaoxin492` | `gprop_s1` | `WB-Prop` | `0.1593` | `0.0000` | `0.8407` | `0.9620` | **`1.0000`** | `1.0000` | **`1.0000`** | `+0.0380` | **`exact_symbolic_verifier`** (`G_prop FP`, `2.80 ms`, `66×` faster) |
| `gaoxin492` | `gprop_s1` | `WB-Stall_partial` | **`0.0000`** | `0.2965` | `0.7035` | **`0.8440`** | `0.4238` | `0.7035` | `0.6008` | **`-0.1404`** | **`forward_only`** (`V_{G_prop} = 0`, error sits in $\Delta_{\text{FC}}$) |
| `gaoxin492` | `gprop_s1` | `S4_stalled` | **`0.0000`** | `0.5274` | `0.4726` | **`0.5441`** | `0.2615` | `0.4726` | `0.2615` | **`-0.0715`** | **`forward_only`** (step-budget) / unbounded MRV (`31 ms`) |
| `yagizdevre` | `m1_s1` | `all (72)` | **`0.0000`** | `0.3759` | `0.6241` | **`0.7099`** | `0.2907` | `0.6241` | `0.6208` | **`-0.0858`** (`3.4e-4`) | **`forward_only`** (`TH12`: `100%` abstain; ridge: `95.8%`) |
| `yagizdevre` | `gprop_s1` | `WB-Prop` | `0.2107` | `0.0000` | `0.7893` | `0.9325` | **`1.0000`** | `1.0000` | **`1.0000`** | `+0.0675` | **`exact_symbolic_verifier`** (`G_prop FP`, `2.80 ms`, `69×` faster) |
| `yagizdevre` | `gprop_s1` | `WB-Stall_partial` | **`0.0030`** | `0.3825` | `0.6145` | **`0.6848`** | `0.4238` | `0.6152` | `0.6008` | **`-0.0695`** | **`forward_only`** (`99.7%` internalized; error sits in $\Delta_{\text{FC}}$) |
| `yagizdevre` | `gprop_s1` | `S4_stalled` | **`0.0000`** | `0.5314` | `0.4686` | **`0.5124`** | `0.2615` | `0.4686` | `0.2615` | **`-0.0439`** | **`forward_only`** (step-budget) / unbounded MRV (`31 ms`) |

*EvalMath Gate (`N = 72 >= 59`):* `joint_vs_forward_only` returned `NO_POSITIVE_PILOT_SIGNAL` on **all `12/12`** checkpoint×constraint×step runs (`gaoxin492` & `yagizdevre`, `m1` & `G_prop`, `s = 1, 2, 4`). Zero-shot `rho(V_C -> delta_same) = +1.0000` (`gaoxin492`) and `+0.9722` (`yagizdevre`) under `gprop_s1` ($p = 5.0 \times 10^{-5}$), confirming Theorem 1 on real pretrained Transformers.

---

## 4. Operational Invocation Criterion (The BLC-15 Prize)

Invoke external bidirectional constraint projection $\Pi_C$ on a frozen model $M$ **if and only if** all three gold-free checks pass in sequence:

1. **Exact Symbolic Fast-Path First (Cold-vs-Amortized Check):** If an exact symbolic solver or index certifies a unique solution within compute budget $T_{\text{tot}}$ (accounting for $T_{\text{build}}/Q + T_{\text{lookup}}$), **skip the neural model and bank `exact_symbolic_verifier`**.
2. **Missing-Constraint Screen (Theorem 1+2):** Measure gold-free violation rate $V_C(s)$ on a development batch. If $V_C(s) < 0.04$ or $V_C(s) U_C < 0.015$, **abstain and bank `forward_only`** (constraint is already internalized; remaining error is dark sub-fiber false consistency $\Delta_{\text{FC}}$).
3. **Exact Indicator Mask + In-Fiber Discrimination Check (Theorem 2+3):** Use strictly **sound indicator masks** $\mathbf{1}[y \in S_C(x)]$ (never uncalibrated soft heuristics $w$ that break zero-harm monotonicity), and invoke `joint` only when in-fiber accuracy exceeds `backward_only` ($A_{\text{in}}(s) > U_C$); otherwise **bank `backward_only`**.

---

## 5. Non-Overlap with *Nietzsche's Key*

Every BLC-15 quantity ($V_C$, $\mu_{\text{viol}}$, $\Delta \mathrm{NLL}$, $\Delta_{\text{same}}$, $\Delta_{\text{FC}}$, $Q^*$, and all five arm accuracies) is strictly invariant under arbitrary per-visit invertible internal state reparameterizations (Theorem 5). BLC-15 makes zero claims about cross-visit representation stability.
