# BLC-16 Verdict — Claim-Local Assessment & MAM-02 Frontier Summary

**Study:** `BLC-16 — Energy Descent, Constraint Deficit and False Consistency`  
**Base Anchor:** `BLC-15 @ 31e5f577ef8c9a106d24741989dbd93d6536c25f`  
**External EBR Reference:** `arXiv:2611.08977v1` / `wwillchen/ebr @ 5036bda850a3db12f0db381935d1a4cbbfda9c30` / `wxingxu/ebr` (`sudoku.pth`, `gc10.pth`)  
**Frontier Standard:** `MAM-02` (`MoralityLabAI/EvalMath` PR `#149` @ `dc5a0d28b731c2d25cfff02d5b08ec0062767577`)  
**Statistical Gate:** Frozen `EvalMath` `preflight.py` (`git blob bc45006d675378ab963aae42dd3270939e25e150`)  
**Compute Envelope:** CPU-only (`0 MiB` GPU VRAM, `0` paid GPU launches, `0` adapter training, Basil logic lane untouched, sealed cohorts intact)  
**Total Independent Unseen Evaluation Roots:** **`424`** (`72` automorphism-disjoint 9×9 Sudoku + `64` fresh 10-vertex 3-colorable graphs + `96` 4×4 Sudoku + `96` 6×6 Latin squares + `96` 10-node anchored 3-coloring)

---

## Executive Claim-Local Verdict

**Primary Diagnostic Question:** *Does learned energy ($E_\theta, \Delta E_\theta, \|\nabla_{\mathcal{M}} E_\theta\|, \|\nabla E_\theta\|$) supply statistically qualified diagnostic information about solution correctness that `BLC-15` constraint deficit and ordinary observables (output confidence, simple step residual norm, visit index) lack?*

> **VERDICT: RIGOROUS NEGATIVE (`HOLD` — DO NOT PROMOTE ENERGY AS AN INDEPENDENT PROGRESS CERTIFICATE OR DIAGNOSTIC ADD-ON).**
>
> Across **0 of 4** diagnostic complementarity domains (`Published EBR sudoku.pth N=72`, `Synthetic sudoku4 N=96`, `Synthetic latin6_csp N=96`, `Synthetic graph_3color N=96`; strictly dev-fitted, **zero refitting on evaluation roots**), adding learned energy observables to `base` (output confidence + simple step residual norm `rel_move` + visit index) fails to clear either the calibrated sham noise floor or the `0.02` mechanistic floor (**12/12 frozen `EvalMath` preflight checks `BLOCKED`, `confirmation_authorized = false`**). On `3/4` domains (`published_sudoku9`, `sudoku4`, `graph_3color`), adding energy features has a **negative** point mean difference on `1 - Brier` relative to `base`; on `latin6_csp`, the tiny point gain (`+0.00149`, `95% CI [-0.00263, +0.00573]`, `holm_p = 0.3115`) is `28x` below the calibrated sham floor (`0.0423`).

**Secondary Architectural & Mechanism Finding (Why EBR Works Without Energy Being a Valid Certificate):**
1. **Why decreasing energy implies progress *only* under strong extra guarantees (Theorem 2 vs. Theorem 1):** Monotonic descent of a learned energy $E_\theta(z; x)$ is **neither necessary nor sufficient** for progress toward an independently verified solution (`CE-16A`–`CE-16C`). A valid progress certificate requires **Sublevel Soundness (H1, $\gamma_{\text{sep}} > 0$)**, a **Riemannian PL condition (H2, $\mu > 0$)**, and **Sufficient Decrease (H3)**. Because H1 cannot be verified from $E_\theta$ alone without an external exact symbolic verifier, learned energy cannot certify correctness on its own.
2. **Published EBR `sudoku.pth` genuinely outperforms mature TRMs, *not* because raw energy is magic, but because $\mathcal{L}_{\text{conv}}$ shapes step-residual separation:** On `72` fresh automorphism-disjoint 9×9 Sudoku boards, frozen `EBR sudoku.pth` (`1.78M` params, `ebr_n1_adaptive_tau05`: `94.44%` exact, `485.1 ms` CPU) **certified-dominates** both mature `6.83M` TRMs (`trm_gaoxin_s6`: `80.56%`, `1102.0 ms`; `trm_yagiz_s6`: `65.28%`, `1170.7 ms`). Remarkably, EBR's convergence supervision $\mathcal{L}_{\text{conv}}$ empirically achieved H1 separation on `72/72` boards at Segment 6 (all `68` solved boards $E \le -311.35$, mean $\|\nabla_{\mathcal{M}} E\| = 0.060$; all `4` wrong boards $E \ge -185.14$, mean $\|\nabla_{\mathcal{M}} E\| = 4.642$). **Crucially, however**, $\mathcal{L}_{\text{conv}}$ trains on the **step residual norm `rel_move`**, so ordinary `base` observables (output confidence + `rel_move` + visit index) **already achieve `AUROC = 1.0000`, `1 - Brier = 0.99741`, `ECE = 0.0021` on all 72 unseen boards × 6 segments** — leaving zero residual diagnostic gain for the energy head (`energy_minus_base = -0.00029`, `ECE 0.0021 → 0.0056`).
3. **Exact symbolic verification certified-dominates learned energy selection (`Best-of-2`) everywhere:** On `published_sudoku9`, `latin6_csp`, and `graph_3color`, replacing lowest-energy Best-of-2 selection with a gold-free exact symbolic checker (`0.004–0.03 ms`) **certified-dominates** `ebr_n2_lowest_energy` in 3D `MAM-02` space (cutting latency `1.6x–1.9x`, driving false consistency to `0.0000`, and gaining `+3.12 pp` exact accuracy on `latin6_csp` where energy inversion caused lowest-energy selection to choose wrong trajectories).
4. **Preservation of `BLC-15` conditional law & negative results:** Just as `BLC-15` proved on mature TRMs, published `EBR sudoku.pth` already internalized 1-hop given-peer constraints (`v_m1 = 0.0000`, `blc15_m1_minus_base = +0.00000`, `100%` of errors are given-peer false-consistent). Conversely, where intermediate recurrent steps still exhibit positive constraint deficit (`sudoku4`, `graph_3color`), gold-free `BLC-15` adds genuine signal (`sudoku4`: `blc15_minus_base = +0.01135`, `95% CI [+0.00517, +0.01934]`, `holm_p = 4.03e-05`, `both_minus_energy = +0.00981`, `holm_p = 1.62e-07`, `AUROC 0.9716 → 0.9820`; `graph_3color`: `AUROC 0.9553 → 0.9698`), though still below the strict `0.02` EvalMath mechanistic floor.

---

## Claim-Local Verdict Ledger (`CLV-01`)

| Claim ID | Claim Statement | Evidence Scope & Root Count | Verdict | Exact Quantitative Anchor |
| :--- | :--- | :--- | :--- | :--- |
| **`CLV-16.1`** | Monotonic descent of a learned energy implies progress toward a verified solution without H1–H3. | Exact finite counterexamples (`CE-16A`–`CE-16C`) + neural EBR (`latin6_csp N=96`, `sudoku4 N=96`, `gc10 N=64`) | **REFUTED** | `CE-16A`: `37` steps strict descent, `gtan=6.67e-7`, `V_C=0`, `FC=1.0`; `latin6_csp`: `9/96` monotone-descent FC, `3/10` wrong `<` solved median; `gc10`: conflicts rose `66→82` while `E` fell `-290.7→-295.4` |
| **`CLV-16.2`** | H1 (Sublevel Soundness $\gamma_{\text{sep}} > 0$) + H2 (PL $\mu > 0$) + H3 (Sufficient Decrease) certify finite-time entry into verified solutions. | `THEORY_NOTE.md` Theorem 2 + `TH2-CERT` (`counterexamples_verified.json`) | **PROVED (CONDITIONAL)** | Exact contraction `max_ratio=0.436 <= (1 - alpha*mu)=0.75`; entry at `t=3 <= T*=10`; requires external verification of H1 (non-self-certifying) |
| **`CLV-16.3`** | Learned energy features add out-of-sample diagnostic accuracy beyond `base` (confidence + `rel_move` + visit index). | 4 domains (`N = 72, 96, 96, 96`, dev→eval, zero refit, shuffled & random controls) | **NEGATIVE (0/4 PASS)** | `1-Brier diff`: `-0.00029` (pub S9), `-0.00494` (s4), `+0.00149` (lat6, `holm_p=0.312`), `-0.00078` (g3c); `12/12` EvalMath `BLOCKED` |
| **`CLV-16.4`** | `BLC-15` gold-free constraint deficit adds diagnostic signal only when $V_C > 0$ (missing local constraint). | `published_sudoku9` (`v_m1=0`) vs. `sudoku4` & `graph_3color` (`v_m1 > 0` early steps) | **CONFIRMED (CONDITIONAL)** | Pub S9: `+0.00000` (redundant); `sudoku4`: `+0.01135`, `CI [+0.0052,+0.0193]`, `holm_p=4.0e-5`, beats energy (`+0.00981`, `holm_p=1.6e-7`), still `< 0.02` EvalMath floor |
| **`CLV-16.5`** | Published EBR `sudoku.pth` dominates mature 6.83M TRMs on CPU within the neural-only neighborhood. | `published_sudoku9` (`N = 72` fresh automorphism-disjoint boards, `MAM-02` simultaneous CIs) | **SUPPORTED (LOCAL ONLY)** | `ebr_n1_adaptive_tau05` (`U=0.9444`, `485.1 ms`) certified-dominates `trm_gaoxin_s6` (`U=0.8056`, `1102.0 ms`) and `trm_yagiz_s6` (`U=0.6528`, `1170.7 ms`), yet is globally dominated by `exact_sym_mrv_unbounded` (`U=1.0`, `20.6 ms`) |
| **`CLV-16.6`** | Exact symbolic checking dominates lowest-energy Best-of-2 selection on the `MAM-02` 3D frontier. | `published_sudoku9 N=72`, `latin6_csp N=96`, `graph_3color N=96` | **SUPPORTED (3/4; COLD FLIP ON S4)** | Certified dominance on S9 (`1409` vs `2669 ms`, `1-FC 1.0` vs `0.986`), `latin6` (`U 0.958` vs `0.927`, `1.16` vs `1.85 ms`), `g3c` (`0.49` vs `0.88 ms`); cold $Q=1$ setup reverses S4 until amortized |
| **`CLV-16.7`** | Cold ($Q=1$) vs. amortized ($Q=64$) symbolic setup costs can flip the certified global `MAM-02` frontier. | `synthetic_sudoku4` (`N = 96`, `cold_setup = 1.317 ms`) | **SUPPORTED (EXACT WITNESS)** | Cold $Q=1$: `mini_rnn` (`0.112 ms`) certified-dominates `exact_symbolic_solver` (`1.347 ms`); Amortized $Q=64$: `exact_symbolic_solver` (`0.050 ms`) flips to sole global winner |

---

## Diagnostic Complementarity & Calibration Table (Zero Refitting on Evaluation Roots)

All probes are L2-regularized logistic models cross-validated strictly on `dev` roots and frozen before touching unseen `eval` roots. Primary score: per-root `1 - Brier` (higher is better), paired two-sided bootstrap 95% CI, Holm-Bonferroni sign-test $p$, pooled AUROC, and calibration (`ECE` / `Brier`).

| Domain (Dev / Eval Roots) | `base` 1-Brier (AUROC / ECE) | `+blc15` 1-Brier (AUROC / ECE) | `+energy` 1-Brier (AUROC / ECE) | `+both` 1-Brier (AUROC / ECE) | `energy - base` (95% CI, Holm $p$) | `blc15 - base` (95% CI, Holm $p$) | `energy - shuf` (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Published EBR Sudoku-9** (`48` / **`72`**) | `0.99741` (`1.0000` / `0.0021`) | `0.99741` (`1.0000` / `0.0021`) | `0.99711` (`1.0000` / `0.0056`) | `0.99711` (`1.0000` / `0.0056`) | `-0.00029` (`[-0.00455, +0.00317]`, `4.1e-5`*) | `+0.00000` (`[+0.00000, +0.00000]`, `1.0`) | `+0.00073` (`[-0.00389, +0.00520]`) |
| **Synthetic Sudoku-4** (`64` / **`96`**) | `0.93956` (`0.9716` / `0.0499`) | `0.95091` (`0.9820` / `0.0396`) | `0.93461` (`0.9683` / `0.0384`) | `0.94443` (`0.9781` / `0.0377`) | `-0.00494` (`[-0.01282, +0.00128]`, `1.0`) | **`+0.01135`** (`[+0.00517, +0.01934]`, **`4.0e-5`**) | `-0.00046` (`[-0.00744, +0.00584]`) |
| **Synthetic Latin-6** (`64` / **`96`**) | `0.93069` (`0.9704` / `0.0482`) | `0.93122` (`0.9711` / `0.0488`) | `0.93218` (`0.9731` / `0.0458`) | `0.93260` (`0.9735` / `0.0438`) | `+0.00149` (`[-0.00263, +0.00573]`, `0.312`) | `+0.00054` (`[-0.00003, +0.00123]`, `0.376`) | `+0.00219` (`[-0.00259, +0.00691]`) |
| **Synthetic Graph-3C** (`64` / **`96`**) | `0.92843` (`0.9553` / `0.0277`) | `0.93622` (`0.9698` / `0.0355`) | `0.92765` (`0.9535` / `0.0310`) | `0.93452` (`0.9690` / `0.0332`) | `-0.00078` (`[-0.00316, +0.00144]`, `1.0`) | `+0.00779` (`[-0.00015, +0.02017]`, `1.0`) | `+0.00148` (`[-0.00112, +0.00408]`) |

*\*On Published EBR Sudoku-9, `energy_minus_base` has `W/L = 55/17` (tiny ~`1e-4` tweaks on already-near-perfect solved boards) offset by larger errors on hard trajectories, yielding a negative mean difference (`-0.00029`) and worse ECE (`0.0056` vs `0.0021`).*  
*Uncalibrated raw EBR terminal mean-confidence ECE: `0.0153` (`sudoku4`), `0.0865` (`latin6_csp`), `0.0550` (`graph_3color`); on Published Sudoku-9 the `4` wrong boards retain `conf_mean = 0.941–0.958` despite `exact = 0`.*

---

## MAM-02 3D Frontier Summary (Not a Binary Winner)

Per `MAM-02` (`dc5a0d28`), all methods are reported on the 3D upward frontier $F(m) = (\text{Verified Solution Rate } U,\; 1 - \text{False-Consistency Error},\; -\text{Complete Compute Cost ms})$ with Bonferroni simultaneous paired root-bootstrap uncertainty ($\alpha = 0.05$), separating **local neighborhood Pareto maximality** from **global Pareto maximality**, and explicitly accounting for **cold ($Q=1$)** vs. **amortized ($Q=64, 1024$)** verification/table setup costs (`receipts/mam02_frontier_consolidated.json`).

### 1. Published 9×9 Sudoku (`N = 72` fresh automorphism-disjoint boards; cold setup `0.112 ms`)

| Candidate | Verified Rate $U$ | $1 - \text{FC}$ | Cost Base / Cold $Q=1$ / Amort $Q=64$ (ms) | Certified Global Frontier | Certified Local Frontier ($|N|$) | Certified Dominated By |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`exact_sym_gprop_fp`** | `0.3333` | `1.0000` | `3.58` / `3.69` / `3.58` | **YES** | **YES** (`2`) | — |
| **`exact_sym_mrv_cap500`** | `0.5278` | `1.0000` | `5.48` / `5.59` / `5.48` | **YES** | **YES** (`3`) | — |
| **`exact_sym_mrv_unbounded`** | **`1.0000`** | **`1.0000`** | **`20.62`** / `20.73` / `20.62` | **YES** | **YES** (`3`) | — |
| `ebr_n1_seg2` (`1.78M`) | `0.6667` | `0.6806` | `444.91` | NO | **YES** (`4`) | `exact_sym_mrv_unbounded` |
| `ebr_n1_adaptive_tau05` (`1.78M`) | `0.9444` | `0.9444` | `485.08` | NO | **YES** (`3`) | `exact_sym_mrv_unbounded` |
| `ebr_n1_adaptive_tau02` (`1.78M`) | `0.9444` | `0.9444` | `766.24` | NO | NO (`3`) | `ebr_n1_adaptive_tau05`, `exact_sym_mrv_unbounded` |
| `blc15_gprop_plus_ebr_verified` | `0.9444` | `1.0000` | `893.44` / `893.55` / `893.44` | NO | NO (`4`) | `exact_sym_mrv_unbounded` |
| `trm_gaoxin_s6` (`6.83M`) | `0.8056` | `0.8056` | `1102.03` | NO | NO (`3`) | `blc15_gprop_plus_ebr_verified`, `ebr_n1_adaptive_tau02/05`, `exact_sym_mrv_unbounded` |
| `trm_yagiz_s6` (`6.83M`) | `0.6528` | `0.6528` | `1170.69` | NO | NO (`3`) | above + `trm_gaoxin_s6` |
| `ebr_n1_seg6` (`1.78M`) | `0.9444` | `0.9444` | `1334.73` | NO | NO (`5`) | `blc15_gprop_plus_ebr_verified`, `ebr_n1_adaptive_tau02/05`, `exact_sym_mrv_unbounded` |
| `ebr_n2_exact_verified` (`1.78M`) | `0.9861` | `1.0000` | `1408.95` / `1409.06` / `1408.95` | NO | NO (`3`) | `exact_sym_mrv_unbounded` |
| `ebr_n2_lowest_energy` (`1.78M`) | `0.9861` | `0.9861` | `2669.47` | NO | NO (`3`) | **`ebr_n2_exact_verified`**, `exact_sym_mrv_unbounded` |

*Key `MAM-02` structural lesson:* `ebr_n1_adaptive_tau05` and `ebr_n1_seg2` are **locally Pareto-maximal** inside restricted neighborhoods that omit `exact_sym_mrv_unbounded`, illustrating why `MAM-02` §7.2 mandates reporting local neighborhood scope alongside global Pareto maximality.

### 2. Published 10-Vertex Graph Coloring (`N = 64` fresh hard 3-colorable graphs; cold setup `0.004 ms`)

- **Certified Global Frontier:** `['exact_symbolic_solver']` (`U = 1.0000`, `1 - wrong_accept = 1.0000`, `0.0523 ms` CPU; `0.0563 ms` cold $Q=1$, `0.0524 ms` amortized $Q=64$).
- **Published `EBR gc10.pth` (`7.09M`):** `ebr_gc10_seg1` (`U = 0.6406`, `254.83 ms`), `ebr_gc10_seg3` (`U = 0.7031`, `764.49 ms`), `ebr_gc10_adaptive_tau05` (`U = 0.7031`, `1 - WA = 0.9844`, `461.88 ms`) — all certified-dominated by `exact_symbolic_solver` (`4,870x`–`14,600x` slower).

### 3. Multi-Family Synthetic Frontiers (`N = 96` unseen roots/family; Cold $Q=1$ vs. Amortized $Q=64$)

- **`sudoku4` (Cold-vs-Amortized Flip Witness):**
  - **Cold $Q=1$** (`cold_setup = 1.3173 ms`): Certified global frontier = **`['mini_rnn']`** (`U = 1.0000`, `1-FC = 1.0000`, `0.1121 ms`), certified-dominating cold `exact_symbolic_solver` (`1.3471 ms`) and all `MiniEBR` variants (`0.481–2.065 ms`).
  - **Amortized $Q=64$** (`setup/64 = 0.0206 ms`): Certified global frontier **flips to `['exact_symbolic_solver']`** (`U = 1.0000`, `1-FC = 1.0000`, `0.0504 ms`), certified-dominating `mini_rnn`.
- **`latin6_csp` (`N = 96`, `cold_setup = 0.1110 ms`):** Certified global frontier at both $Q=1$ and $Q=64$ = **`['backward_only', 'exact_symbolic_solver']`** (`exact_symbolic_solver`: `U = 1.0000`, `0.182 ms` cold / `0.073 ms` amortized; `mini_rnn`: `U = 1.0000`, `0.246 ms`; `mini_ebr_n1`: `U = 0.8958`, `0.925 ms`). Crucially, **`mini_ebr_n2_exact_verified` (`U = 0.9583`, `1-FC = 1.0`, `1.157 ms`) certified-dominates `mini_ebr_n2_lowest_energy` (`U = 0.9271`, `1-FC = 0.9271`, `1.850 ms`)**.
- **`graph_3color` (`N = 96`, `cold_setup = 0.0194 ms`):** Certified global frontier at both $Q=1$ and $Q=64$ = **`['backward_only', 'exact_symbolic_solver']`** (`exact_symbolic_solver`: `U = 1.0000`, `0.051 ms` cold / `0.032 ms` amortized; `mini_rnn`: `U = 0.9792`, `0.095 ms`; `mini_ebr_n1`: `U = 0.9479`, `0.441 ms`). Again, `mini_ebr_n2_exact_verified` (`0.489 ms`) certified-dominates `mini_ebr_n2_lowest_energy` (`0.881 ms`).

---

## Frozen EvalMath Preflight Status & Scope Boundaries

- **All `12/12` frozen `EvalMath` preflight runs (`bc45006d...`) return `statistical_gate = BLOCKED` and `confirmation_authorized = false`** (`receipts/mam02_frontier_consolidated.json`).
- **Why no confirmation run is requested:** Zero energy contrasts exceeded either the calibrated 95/95 sham tolerance floor (`0.0143`–`0.1163`) or the `0.02` mechanistic variation floor; even the strongest conditional `BLC-15` diagnostic contrast (`sudoku4`: `+0.01135`, `holm_p = 4.03e-05`) lies below the `0.02` floor (`PILOT_EFFECT_BELOW_FLOOR`). Any future statistically qualified confirmation would require (i) a pre-registered target domain with genuine non-zero constraint deficit where an unsealed pilot exceeds $\max(0.02, q_{95/95,\text{sham}})$, (ii) sealing a fresh held-out root cohort beforehand, and (iii) obtaining `confirmation_authorized = true` from `evalmath_preflight.py`.
- **Scope discipline preserved:**
  - `BLC-15`'s negative results (mature-model 1-hop redundancy, failure of local consistency to imply global correctness, cold vs. amortized `Q*` cost accounting) are strictly preserved and corroborated on published EBR checkpoints.
  - Zero overlap with *Nietzsche's Key* (representation stability across recurrent visits); `BLC-16` exclusively studies energy descent, computational constraint consistency, false-consistency attractors, progress certificates, and `MAM-02` operational frontiers.
  - No GPU compute spent (`0 MiB` VRAM), no mature-model adapter trained, Basil logic lane untouched, sealed cohorts intact.
