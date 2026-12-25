# BLC-17 Exact & Empirical Stagecraft Counterexamples

**Experiment:** `BLC-17 — Stagecraft: Constraint Reasoning Beyond Sudoku`  
**Verified Receipts:**
- Qualification Audit: `receipts/qualification/stagecraft_qualification_receipt.json` (`qualification_passed = true`)
- Frozen Lattice Benchmark: `receipts/lattice_benchmark/stagecraft_lattice_summary.json` (`N = 324` unseen worlds)

Every witness below is an exact, reproducible Stagecraft world from the frozen unseen evaluation roster (`frozen_conditions_manifest.json`), independently verified by `StagecraftReplayEngine` and `solve_stagecraft_exact`. Together they delimit the exact boundaries where BLC helps, where BLC merely adds overhead, and where polynomial BLC still suffers false consistency.

---

## `CE-17A` — Temporal False Consistency Rescued by Multi-Hop BLC Where Equal-Cost Refinement Fails

**Claim illustrated:** When local single-encounter preconditions pass at every turn (`V_local = 0`), causal forward rollout (`forward_standard`) and even `23`-restart equal-cost forward refinement (`repeated_refinement_eq_cost`) repeatedly construct locally coherent yet globally invalid plays, whereas multi-hop BLC (`blc_bidirectional`) compacts upstream domains or refutes global infeasibility cleanly.

**Live Witnesses (`receipts/lattice_benchmark/stagecraft_lattice_summary.json`):**
1. **`eval_C05_G6_T4_K4_W2_01`** (`G=6, T=4, K=4, W=2`, `MULTIPLE`, `treewidth_ub = 3`, `oracle_nodes = 180`):
   - `forward_standard`: completes all 4 turns locally cleanly (`false_consistency = 1.0`, `verified = 0.0`).
   - `repeated_refinement_eq_cost` (`23` restarts): fails to find any globally valid staging (`verified = 0.0`).
   - `blc_bidirectional` (`4` restarts after multi-hop compaction): **succeeds (`verified = 1.0`, `false_consistency = 0.0`)**.
2. **`eval_C04_G6_T4_K3_W2_05`** (`G=6, T=4, K=3, W=2`, `UNSAT`, `treewidth_ub = 3`, `oracle_nodes = 201`):
   - `forward_standard`: emits a locally legal 4-turn play on an impossible world (`false_consistency = 1.0`, `verified = 0.0`).
   - `repeated_refinement_eq_cost` (`23` restarts): fails to certify UNSAT (`verified = 0.0`).
   - `blc_bidirectional`: **refutes UNSAT (`verified = 1.0`, `false_consistency = 0.0`)**.
3. **High-Branching Scale Regime (`C12_G10_T5_K4_W3`, `N = 27`, `4^10 = 1,048,576`, `tw = 6.0`, `span = 2.18`):**
   - `repeated_refinement_eq_cost`: `U = 0.52` (`1.28 ms` amort) vs. `blc_bidirectional`: **`U = 0.78` (`+25.9 pp`)** (`1.73 ms` amort).

---

## `CE-17B` — Shallow 1-Hop BLC Underperforms Equal-Cost Refinement on Temporal Chains

**Claim illustrated (Proposition 1):** Shallow 1-hop backward compaction (`blc_bwd_1pass`, analogous to `BLC-15` on static grids) fails to propagate prop custody, epistemic secrets, and corridor requirements across multi-act chains ($T \ge 4$).

**Empirical Witness (`N = 324` unseen worlds):**
- Across the full 4D lattice, `blc_bwd_1pass` (`U = 0.5741`) **loses significantly** to both `repeated_refinement_eq_cost` (`U = 0.7500`, paired diff `-0.1759`, `95% CI [-0.2284, -0.1265]`, `W/L = 13/70`, `holm_p = 5.33e-10`) and multi-hop `blc_bidirectional` (`U = 0.7531`, paired diff `+0.1790`, `95% CI [+0.1235, +0.2377]`, `W/L = 81/23`, `holm_p = 2.80e-08`).
- On `UNIQUE` worlds (`N = 108`), `blc_bwd_1pass` collapses to `U = 0.2407` vs. `0.4537` (`eq_cost_refinement`) and `0.5741` (`blc_bidirectional`).

---

## `CE-17C` — Pure Overhead Regime: Easy, Narrow-Width ($W = 1$), and Abundant-Solution (`MULTIPLE`) Worlds

**Claim illustrated (Proposition 2.2):** Where coupling is narrow ($W = 1$), the world is small (`G <= 6, K <= 2`), or multiple valid stagings abound (`MULTIPLE`), multi-hop BLC adds pure fixed-point compaction overhead and is certified-dominated on the `MAM-02` 3D frontier.

**Live Witnesses (`receipts/lattice_benchmark/stagecraft_lattice_summary.json`):**
1. **`eval_C01_G4_T2_K2_W1_07`** (`G=4, T=2, K=2, W=1`, `MULTIPLE`): `forward_standard` solves in `0.1937 ms` (`U = 1.0`), whereas `blc_bidirectional` pays `0.8802 ms` (**`4.5x` slower for identical outcome**).
2. **`eval_C01_G4_T2_K2_W1_05`** (`G=4, T=2, K=2, W=1`, `UNSAT`): `forward_standard` detects infeasibility in `0.1176 ms`, whereas `blc_bidirectional` pays `0.4515 ms` (**`3.8x` slower**).
3. **`easy_small_cold_Q1` Frontier (`G <= 6, K <= 2`, `N = 54`):** `exact_symbolic_reference` (`U = 1.000`, `0.230 ms`) **certified-dominates** `blc_bidirectional` (`U = 0.926`, `0.667 ms`, `2.9x` slower).
4. **`width_W1_amort64` Frontier (`W = 1`, `N = 54`):** `exact_symbolic_reference` (`U = 1.000`, `0.288 ms`) **certified-dominates** `blc_bidirectional` (`U = 0.815`, `1.124 ms`) and `repeated_refinement_eq_cost` (`U = 0.870`, `1.173 ms`).
5. **`regime_MULTIPLE_amort64` (`N = 108`):** `repeated_refinement_eq_cost` (`U = 0.8611`, `FC = 0.0000`, `0.882 ms`) outperforms `blc_bidirectional` (`U = 0.8148`, `FC = 0.0278`, `1.318 ms`), and both are certified-dominated by `exact_symbolic_reference` (`U = 1.0000`, `0.517 ms`).

---

## `CE-17D` — Cyclic False-Consistency Paradox on Unchecked `UNSAT` Worlds (Multi-Hop BLC Limit)

**Claim illustrated (Proposition 2.3 — Temporal Analogue of BLC-16 Theorem 1):** Polynomial multi-hop backward compaction (`blc_bidirectional`) is **incomplete** on cyclic constraint cores. Worse, on an unchecked agent, pruning mid-play local dead ends can *smooth the forward trajectory* so that it survives cleanly through turns $0 \dots T-1$ and emits a full-length **Class II false-consistent** play that fails only at the terminal curtain goal!

**Live Witnesses (`receipts/lattice_benchmark/stagecraft_lattice_summary.json`):**
1. **`eval_C02_G4_T4_K3_W2_11`** (`G=4, T=4, K=3, W=2`, `UNSAT`, `oracle_nodes = 33`) & **`eval_C02_G4_T4_K3_W2_14`** (`UNSAT`, `oracle_nodes = 51`):
   - Multi-hop AC-3 leaves non-empty cyclic domains; `blc_bidirectional` completes a 4-turn locally valid staging (`predicted_unsat = False`, **`false_consistency = 1.0`**, `verified = 0.0`), while `exact_symbolic_reference` proves `UNSAT` (`verified = 1.0`).
2. **`eval_C02_G4_T4_K3_W2_06`** (`G=4, T=4, K=3, W=2`, `UNIQUE`, `oracle_nodes = 36`):
   - Multi-hop BLC completes a locally valid staging that misses the unique global solution (`false_consistency = 1.0`, `verified = 0.0`).
3. **Regime-wide impact (`regime_UNSAT_amort64`, `N = 108`):** Unchecked `blc_bidirectional` exhibits **`FC = 0.1296` (`U = 0.8704`)**, higher false consistency than `repeated_refinement_eq_cost` (`FC = 0.0648`, `U = 0.9352`) and `blc_bwd_1pass` (`FC = 0.0185`, `U = 0.9815`). Thus **backward domain compaction is NOT a substitute for exact terminal verification** — pairing BLC with an exact verifier check (`0.04 ms`) is strictly necessary to eliminate Class II curtain false consistency.

---

## `CE-17E` — Live Frozen 3B Looped LLM (AMD XDNA2 NPU) Witnesses: Extra-Loop Collapse, Cyclic UNSAT & Cross-Style Divergence

**Receipt:** `receipts/npu_narrative_pilot/npu_stagecraft_pilot_summary.json` (`Nanbeige/Nanbeige4.2-3B`, `69,960` live XDNA2 NPU dispatches, `0 MiB` GPU VRAM, `16` rendered plays = `8` unseen worlds × `2` isomorphic styles `promptbook` & `elizabethan`).

1. **Out-of-distribution extra recurrent loop collapse (`loops = 2 -> 3`):** Adding `+50%` native recurrent depth (`npu_extra_loop_l3`, `233.8 s/play`) without backward constraints **degraded verified completion from `0.500` (`4/8`) down to `0.000` (`0/8`)** across all 8 `promptbook` plays, while `npu_blc_verified_l2` (`loops = 2`, `80.8 s/play`) achieved `0.875` (`7/8`).
2. **Live neural cyclic UNSAT false consistency (`npu_w5_G4T4K3W2_X2`, `UNSAT`):** Multi-hop AC-3 pruned `67%` of options without emptying the cyclic core; unchecked `npu_blc_projected_l2` emitted a Class II false-consistent play (`FC = 1.0`, `U = 0.0`) on both `promptbook` and `elizabethan` renderings, whereas `npu_blc_verified_l2` caught the violation and certified `UNSAT` (`U = 1.0`, `FC = 0.0`).
3. **Cross-style false-consistency divergence (`npu_w6_G6T4K3W2_U`, `UNIQUE`, identical canonical CSP SHA-256):** On the exact same latent world, `npu_blc_projected_l2` produced `FC = 0.0` (early local failure) under `promptbook` rendering yet `FC = 1.0` (locally legal full-play wrong staging) under `elizabethan` verse rendering.

