# BLC-16 Exact Counterexamples & Empirical Attractor Witnesses

**Experiment:** `BLC-16 — Energy Descent, Constraint Deficit and False Consistency`  
**Verified Machine Receipt:** `receipts/counterexamples_verified.json` (`all_assertions_passed = true`)  
**Verifier Script:** `verify_counterexamples.py` (CPU-only, exact `float64` & `fractions.Fraction`)

Every formal counterexample below is executable and machine-verified without approximation (`python mechinterp/bpd/experiments/blc16/verify_counterexamples.py`). Part I documents the four exact finite constructions (`CE-16A`–`CE-16D`) plus the constructive positive witness for Theorem 2 (`TH2-CERT`). Part II documents live empirical witnesses observed on frozen neural EBR trajectories (`wxingxu/ebr` checkpoints and frozen `MiniEBR`).

---

## Part I — Exact Finite Counterexamples & Positive Certificate Witness

### `CE-16A` — Monotonic Riemannian Energy Descent Into a Stable False-Consistency Attractor

- **Failure mode demonstrated:** Theorem 1(a) — strict monotonic energy descent ($E(z_{t+1}) < E(z_t)$ at every step), vanishing Riemannian tangential gradient ($\|\nabla_{\mathcal{M}} E\| < 10^{-6}$), vanishing step residual ($\|z_{t+1} - z_t\| / \|z_t\| < 10^{-6}$), high output confidence ($> 0.99$), and zero local constraint deficit ($V_C = 0$) can **all hold simultaneously** while global correctness remains identically $0$ and false consistency remains $1.0$ throughout the entire trajectory.
- **Exact construction (`verify_counterexamples.py`):**
  - Manifold: unit circle $\mathcal{M} = S^1 \subset \mathbb{R}^2$, unit vector $z = (z_0, z_1) = (\cos\theta, \sin\theta)$.
  - Symbolic CSP (`3`-class decode with temperature $5.0$, anchors $u_{\text{good}} = (1, 0)$, $u_{\text{bad}} = (-1, 0)$, $u_{\text{viol}} = (0, 1)$): $Y = \{0, 1, 2\}$ where $y^* = 0$ is the unique globally verified solution, $y = 1 \in S_C \setminus \{y^*\}$ is locally consistent ($V_C = 0$) yet globally wrong (Class II false-consistent state), and $y = 2 \notin S_C$ violates the local constraint ($V_C = 1$, Class III).
  - Smooth double-well energy on $S^1$ with $a_{\text{good}} = 1.0$, $a_{\text{bad}} = 0.75$, $\beta = 4.0$:
    $$E(z) = -a_{\text{good}} \exp(\beta(z_0 - 1)) - a_{\text{bad}} \exp(\beta(-z_0 - 1))$$
    which has its true global minimum at $u_{\text{good}} = (1, 0)$ ($E_{\text{good}} = -1.000252$) and a strict spurious local minimum at $u_{\text{bad}} = (-1, 0)$ ($E_{\text{bad}} = -0.750335$).
  - Projected Riemannian gradient descent with step size $\alpha = 0.12$ starting from $\theta_0 = 2.45\text{ rad}$ (inside the basin of $u_{\text{bad}}$):
- **Machine-verified metrics (`receipts/counterexamples_verified.json`):**
  - Trajectory length: `37` steps (`step 0..36`, strictly monotonic decrease across every step: $E_0 = -0.300007 \to E_{36} = -0.750335$, $\Delta E > 0$ on every transition).
  - Terminal Riemannian tangential gradient: $\|\nabla_{\mathcal{M}} E(z_{36})\| = 6.67 \times 10^{-7} < 10^{-6}$.
  - Terminal relative step move: $r_{36} = 8.01 \times 10^{-8} < 10^{-6}$.
  - Output confidence: rises monotonically $0.6596 \to 0.9933$.
  - Local constraint deficit: $V_C = 0.0$ at every step (`37/37`).
  - Exact symbolic correctness: `0.0` at every step; **false-consistency error = `1.0` at every step (`false_consistency_persists_all_steps = true`)**.

---

### `CE-16B` — Energy Inversion ($\gamma_{\text{sep}} < 0$) Defeating Best-of-$N$ Lowest-Energy Selection

- **Failure mode demonstrated:** Theorem 1(b) — when Sublevel Soundness (Hypothesis H1) fails and a Class II spurious consistent attractor has strictly lower learned energy than the genuine solution attractor, EBR's Best-of-$N$ lowest-energy selection ($\arg\min_k E(z_T^{(k)}; x)$) deterministically prefers the wrong trajectory over a genuinely solved trajectory in the same sample pool.
- **Exact construction (`verify_counterexamples.py`):**
  - Same $C^\infty$ double-well on $S^1$ with $a_{\text{good}} = 0.85$, $a_{\text{bad}} = 1.25$, $\beta = 4.0$ (analogous to EBR's Maze-Hard linear energy head):
    - Sample 0 at $u_{\text{good}} = (1, 0)$: $E_{\text{true}} = -0.850419$, $\|\nabla_{\mathcal{M}} E\| = 0$, $V_C = 0$, `exact = 1`.
    - Sample 1 at $u_{\text{bad}} = (-1, 0)$: $E_{\text{wrong}} = -1.250285 < -0.850419$ ($\gamma_{\text{sep}} = -0.399866 < 0$), $\|\nabla_{\mathcal{M}} E\| = 0$, $V_C = 0$, `exact = 0`.
- **Machine-verified outcome:**
  - Lowest-energy selection (`EBR Best-of-2`): `best_of_2_lowest_energy_picks_wrong = true` (selects Sample 1, `exact = 0`, `false_consistency = 1.0`).
  - Exact symbolic verifier selection (`Exact Best-of-2`): `exact_symbolic_verifier_picks_correct = true` (selects Sample 0, `exact = 1`, `false_consistency = 0.0`).

---

### `CE-16C` — Cross-Instance Energy Offset Invariance ($E'(z; x) = E(z; x) + c(x)$)

- **Failure mode demonstrated:** Theorem 1(c) — adding any state-independent function $c(x)$ of the input puzzle leaves every gradient $\nabla_z E'(z; x) \equiv \nabla_z E(z; x)$, every descent trajectory $z_t$, and every convergence-loss term $\mathcal{L}_{\text{conv}}$ **identically unchanged**, yet flips cross-instance energy ordering so an unsolved puzzle attains strictly lower energy than a solved puzzle.
- **Exact construction (`verify_counterexamples.py`):**
  - Same double-well ($a_{\text{good}} = 1.0$, $a_{\text{bad}} = 0.75$, $\beta = 4.0$) on two puzzles with shifts $c(x_1) = +0.50$, $c(x_2) = -0.50$:
    - Puzzle $x_1$ (solved at $(1, 0)$): $E'(z_1^*; x_1) = -1.000252 + 0.50 = -0.500252$.
    - Puzzle $x_2$ (wrong attractor at $(-1, 0)$): $E'(z_2^{\text{bad}}; x_2) = -0.750335 - 0.50 = -1.250335$.
- **Machine-verified outcome:**
  - `gradients_unchanged = true`; `wrong_puzzle_has_lower_energy_than_solved_puzzle = true` ($-1.250335 < -0.500252$); `global_threshold_auroc_inverted = true`.

---

### `CE-16D` — Class III Stationary Violating Attractor Refuted by Gold-Free `BLC-15` ($V_C > 0$)

- **Failure mode demonstrated:** When an energy model settles into a Class III stationary attractor at $z_{\text{viol}} = (0, 1)$ under $E(z) = -\exp(4(z_1 - 1))$ ($\|\nabla_{\mathcal{M}} E\| = 0.0$, $r_t = 0.0$, output confidence $= 0.9867 > 0.98$) whose decoded symbol (`pred = 2`) violates a known local constraint ($V_C = 1.0 > 0$), energy-gradient halting and confidence gating both **falsely accept** the wrong state, whereas `BLC-15`'s gold-free constraint check refutes it with `100%` precision at $O(1)$ cost.
- **Machine-verified outcome:**
  - `energy_halting_falsely_accepts = true`, `confidence_falsely_accepts = true`, `blc15_refutes_without_gold_labels = true` (`blc15_v_c = 1.0`).

---

### `TH2-CERT` — Constructive Positive Witness for Theorem 2 (Valid Progress Certificate)

- **Positive regime verified (`verify_counterexamples.py`):** Single-well Riemannian potential $E(z) = 1 - z_0 = 1 - \cos\theta$ on $S^1$ with solution region $G = \{|\theta| \le 0.35\}$, where H1 holds with $\gamma_{\text{sep}} = 1 - \cos(0.35) = 0.060627$, H2 holds with Riemannian PL constant $\mu = 0.5$, and H3 holds with step size $\alpha = 0.5$ (theoretical contraction factor $1 - \alpha\mu = 0.75$). Starting at $\theta_0 = 1.20\text{ rad}$ ($E_0 = 0.637642$), Theorem 2 gives upper bound $T^* = \lceil \ln(E_0 / \gamma_{\text{sep}}) / (\alpha\mu) \rceil = 10$.
- **Machine-verified outcome:**
  - Max observed per-step contraction ratio: `0.4358 <= 0.75`.
  - Actual entry into verified solution region: `actual_entry_step = 3 <= 10 = theorem2_t_star_upper_bound` (`bound_satisfied = true`).

---

## Part II — Live Neural Witnesses on Frozen EBR Models

The abstract failure modes in `CE-16A`–`CE-16C` are not mere pathologies; they materialize directly in frozen neural EBR trajectories across three benign domains (receipts in `receipts/published_ebr_vs_trm/published_ebr_vs_trm_summary.json` and `receipts/synthetic_complementarity/synthetic_complementarity_summary.json`):

1. **Published `EBR sudoku.pth` (`1.78M`, `N = 72` unseen automorphism-disjoint 9×9 boards):**
   - Board `blc16_s4_stalled_030` (`test_hard_row_18729`, stratum `S4_stalled`): learned energy **dropped** by `8.112` units from Segment 1 (`-177.030`) to Segment 6 (`-185.142`), with `conf_mean = 0.9582` and `v_m1 = 0.0` (100% locally given-peer consistent, `fc_given_board = True`), yet remained globally wrong (`cell_acc = 0.3273`, `v_board = 0.2469`).
   - *Nuance preserved:* Thanks to EBR's convergence supervision $\mathcal{L}_{\text{conv}}$, `sudoku.pth` **did** empirically satisfy H1 energy separation across all 72 boards at Segment 6 (all 68 solved boards had $E \le -311.35$ and mean $\|\nabla_{\mathcal{M}} E\| = 0.060$, while all 4 wrong boards stayed non-stationary with $E \ge -185.14$ and mean $\|\nabla_{\mathcal{M}} E\| = 4.642$).
2. **Published `EBR gc10.pth` (`7.09M`, `N = 64` fresh hard 10-vertex 3-colorable graphs):**
   - Across Segments 1 → 2 → 3, mean energy decreased monotonically (`-285.19 → -290.68 → -295.41`) and mean $\|\nabla_{\mathcal{M}} E\|$ fell monotonically (`1.415 → 1.332 → 1.179`), yet **total edge conflicts rose from `66` (Segment 2) to `82` (Segment 3)** while `19/64` graphs (`29.7%`) remained invalid, and **`1/64` invalid coloring falsely satisfied EBR's stationary gradient halting threshold ($\|\nabla_{\mathcal{M}} E\| < 0.5$)** (`1 - wrong_accept = 0.9844`).
3. **Frozen `MiniEBR` on `latin6_csp` (`N = 96` unseen 6×6 Latin squares) & `sudoku4` (`N = 96` unseen 4×4 Sudoku):**
   - **`latin6_csp`:** `9/96` boards (`9.38%`, `9/10` of all errors) exhibited **strict 5-step monotonic energy descent** into a locally consistent false-consistency attractor ($V_C = 0$, `exact = 0`); **`10/10` wrong boards** had energy below the maximum solved energy and **`3/10` wrong boards had strictly lower energy than the solved median (`-433.071`)** — e.g., trajectory descending monotonically `-299.234 → -435.086` ($\Delta E = 135.853$, `conf_mean = 0.937`, `V_C = 0.0`, `exact = 0.0`). Directly matching `CE-16B`, this energy inversion caused `mini_ebr_n2_lowest_energy` (`U = 0.9271`) to underperform `mini_ebr_n2_exact_verified` (`U = 0.9583`) by `-3.12 pp` while running `1.6x` slower (`1.850 ms` vs. `1.157 ms`).
   - **`sudoku4`:** The `3/96` wrong boards had a **lower mean energy (`-72.051`) than the `93/96` solved boards (`-70.177`, median `-70.452`)**, with `2/3` descending strictly monotonically into false-consistent attractors — e.g., `-65.613 → -84.758` (`14.3` units below solved median, $\|\nabla_{\mathcal{M}} E\| = 0.478 < 0.5$, `conf_mean = 0.901`, `V_C = 0.0`, `exact = 0.0`).
