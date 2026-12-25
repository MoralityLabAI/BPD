# BLC-15 Explicit Counterexamples: When Local Consistency Is Insufficient or Constraints Are Redundant

**Verification Script:** [`verify_counterexamples.py`](verify_counterexamples.py)  
**Verified Receipt:** [`receipts/counterexamples_verified.json`](receipts/counterexamples_verified.json) (`all_assertions_passed = true`)  
**Compute & Amortization Receipt:** [`receipts/compute_accounting.json`](receipts/compute_accounting.json)

Every counterexample below is constructively specified and programmatically asserted (`0` skipped assertions). Together they establish all four boundary failure modes of `BLC-15` Theorems 1–4.

---

## CE-1: Local Symbolic Consistency Is Strictly Insufficient for Global Correctness ($\Phi_C = 1$, $\hat{y} \neq y^*$, $\Delta_{\text{FC}} = 1$)

### CE-1a — Minimal Unique-Solution 4×4 Sudoku
- **Puzzle (row-major, `0` = empty):** `[4,0,0,0, 0,3,0,4, 0,0,0,3, 0,1,0,2]` (from certified `BLC-14` root 0)
- **Unique true solution:** `[4,2,3,1, 1,3,2,4, 2,4,1,3, 3,1,4,2]`
- **Cell `2` (row 0, col 2):**
  - Given-peer-legal set $S_{m_1}(2) = \{1, 2, 3\}$; unique true digit $y^* = 3$.
  - Predicting $\hat{y} = 1$ satisfies **100% 1-hop given peer legality** ($\Phi_{m_1} = 1$) yet is **globally incorrect** ($\hat{y} \neq 3$, false consistency $\Delta_{\text{FC}} = 1.0$).

### CE-1b — Finite Non-Bijective Horn / Boolean Logic DAG
- **Inputs:** $x_0 = 1,\; x_1 = 0,\; x_2 = 1,\; x_3 = 0$.
- **True intermediate & output state:** $u_0 = x_0 \wedge x_1 = 0$, $u_1 = x_2 \vee x_3 = 1$, $u_2 = x_0 \oplus x_2 = 0$, output $q^* = u_0 \vee (u_1 \wedge u_2) = 0$.
- **Hallucinated locally consistent state:** $\hat{u} = (0, 1, 1)$, $\hat{q} = 0 \vee (1 \wedge 1) = 1 \neq q^* = 0$.
  - **Local output-gate consistency:** $\Phi_{\text{out}}(\hat{u}, \hat{q}) = 1$ (`100%` satisfied).
  - **Backward non-invertibility:** Querying $q = 1$ backwards admits **`5` distinct valid preimages** in $\{0, 1\}^3$, so local backward clause checking cannot identify the upstream error in $u_2$.

### CE-1c — 9×9 `S4_stalled` Sudoku Passing *Both* 1-Hop `m1` AND 1-Round `G_prop` Yet Globally Unsolvable
- **Unique-solution `S4_stalled` puzzle (`0` rounds of `G_prop` deductions from givens):**  
  `8..........36......7..9.2...5...7.......457.....1...3...1....68..85...1..9....4..`
- **Cell `1` (row 0, col 1):**
  - Given-peer-legal set $S_{m_1}(1) = \{1, 2, 4, 6\}$; unique true digit $y^* = 1$.
  - Committing the wrong digit $\hat{y} = 2$ passes **1-hop peer legality (`m1 = True`)** AND passes **1 full synchronous round of `G_prop` naked+hidden single propagation with zero conflicts (`conflict = False`)**, yet leaves **`0` global solutions (`count_solutions == 0`)**.
  - **Implication:** Even multi-hop local propagation consistency does not certify global correctness on stalled search boards.

---

## CE-2: Internalized-Constraint Redundancy ($V_C = 0 \implies \Delta \mathrm{NLL}_C = 0,\; \Delta_{\text{same}} = 0$)

Constructed over `1,000` instances ($|\mathcal{Y}| = 9$, $|S_C| = 4$, $y^* \in S_C$) verifying **Theorem 1** to machine precision (`< 1e-15`):

| Case | $V_C$ | $\mu_{\text{viol}}$ | Raw Acc | Projected Acc (`joint`) | False-Consistency $\Delta_{\text{FC}}$ | $\Delta_{\text{same}}$ (Emp / Theory $V_C A_{\text{rec}}$) | $\Delta \mathrm{NLL}$ (Emp / Gold-Free Theory) | Abs Error | Next Fwd Step (`fwd_next`) | Winner |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Redundant (Internalized)** | `0.000` | `~0.0` | `0.500` | `0.500` | **`0.500`** | `0.000 / 0.000` | `0.000 / 0.000` | `8.1e-17` | **`0.620`** (`-12.0 pp`) | **`forward_only`** |
| **Missing Constraint** | `0.405` | `0.493` | `0.342` | **`0.538`** | `0.253` | `+0.196 / +0.196` | `0.7438 / 0.7438` | `2.2e-16` | — | **`joint`** (same-step) |

**Implication:** Even when a frozen model has `50%` global error, if all errors reside inside $\Delta_{\text{FC}}$ ($V_C = 0$), exact projection onto $C$ yields **identically zero** accuracy and log-loss gain; spending matched compute on an extra forward step strictly dominates (matching both mature 7M Attention-TRMs in `BLC-14` and `BLC-15`).

---

## CE-3: Soft-Prior Harm (Theorem 3) and Weak-Model External Symbolic Substitution

### CE-3a — Pointwise Harm Under Sound-Supported Heuristic Weights ($w$)
- Legal set $S_C = \{0, 1, 2\}$, true answer $y^* = 0$, frozen model already **100% legal and 100% correct**: $p_s = (0.55, 0.45, 0.00)$.
- Applying a sound-supported soft heuristic prior (e.g., 1-hop unit scarcity) $w = (1/3, 1/2, 1/6)$ satisfies $w_1 / w_0 = 1.50 > p_0 / p_1 = 1.222$, producing $p_s \odot w = (0.1833, 0.2250, 0.0000)$ and **flipping the correct prediction `0` to the wrong answer `1`** (`pointwise_harm = -1.0`).

### CE-3b — Weak-Model Substitution (`backward_only` Strictly Beats `joint`)
- Across `2,000` instances where a symbolic heuristic ranks $y^*$ first `75.0%` of the time while a weak neural model has `33.6%` accuracy (`std = 1.2` logit noise):
  - `forward_only = 0.336`, `joint = 0.543` (`+20.7 pp` over `forward_only`), **`backward_only = 0.750`** (`joint - backward_only = -20.7 pp`).
  - **Implication:** Beating `forward_only` and `shuffled` is insufficient; when the neural distribution adds more noise than signal relative to $w$, **`backward_only` strictly dominates `joint`** (reproducing `BLC-14`'s `s9_proj_sc`: `57.75%` vs. `50.41%`).

---

## CE-4: Cold-Start Inverse-Table Penalty vs. Amortized Break-Even (Theorem 4, Reconciling `BLC-09B`)

Direct CPU timings on finite bijective permutation composition ($S_N$, depth $D = 8$, exact verification `comp_inv[v] == u`):

| Group Size $N$ | Direct Forward `t_fwd` | Unindexed Reverse Scan (`BLC-07/08`) | Build Composed Inv `T_build` | Indexed Lookup `T_lookup` | Cold ($Q = 1$) Ratio vs. `fwd` | Amortized ($Q = 1024$) | Break-Even $Q^*$ vs. `fwd` | Break-Even $Q^*$ vs. Unindexed Rev | Cold Winner ($Q = 1$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `64` | `0.235 us` | `2.575 us` | `17.61 us` | `0.023 us` | **`75.1×` slower** | **`0.041 us`** | **`84`** | `10` | **`forward_only`** |
| `256` | `0.261 us` | `9.593 us` | `64.78 us` | `0.023 us` | **`248.8×` slower** | **`0.086 us`** | **`273`** | `9` | **`forward_only`** |
| `1024` | `0.282 us` | `44.402 us` | `364.54 us` | `0.027 us` | **`1,293.3×` slower** | `0.383 us` | **`1,431`** | `12` | **`forward_only`** |

*(Full `Q = 1..1024` amortization curve in [`receipts/compute_accounting.json`](receipts/compute_accounting.json) confirms `Q* = 78` on $S_{64}, D = 8$: `Q <= 64` loses to `forward_only` on cost; `Q = 128` achieves `1.56×` speedup; `Q = 1024` achieves `6.15×` speedup.)*

**Implication:** External inverse-table indexing (`BLC-09B`) is an amortized symbolic speedup (`Q >= Q*`), NOT a free cold-start operation. On single-use ($Q = 1$) fresh graphs, cold table construction is `75×–1,293×` more expensive than direct forward evaluation — bank `forward_only` when $Q < Q^*$, and bank the exact amortized symbolic index when $Q \ge Q^*$.
