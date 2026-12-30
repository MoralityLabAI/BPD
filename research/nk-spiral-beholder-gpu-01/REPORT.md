# NK-SPIRAL-BEHOLDER-GPU-01 — RTX 5080 GPU Exploration Uniting `NK-SPIRAL-01` (Real-Model Audit) and `BEHOLDER-RIVER-01` (Canonicalized Cross-Family Transfer)

**Verdict:** `HOLD_DEV_BLOCKED_TRANSFER_REPAIRED_AND_SPIRAL_AUDITED` (`EvalMath --strict` [`bc45006d`]: `0/17` READY, `confirmation_authorized = false`, `protected_sealed_reserves_reads = 0`, `production_safety_claim = false`, `cryptanalytic_content = false`)

## 1. Upstream Pins Integrated
- **`GLN-ECC-ASSURANCE-01`:** [`patrickdugan/MathCan@4f597dff`](https://github.com/patrickdugan/MathCan/blob/4f597dfff3b9f916cfc90251a614f1eb2881a329/research/gln_ecc_assurance/REPORT.md) (PR [#368](https://github.com/patrickdugan/MathCan/pull/368))
- **`BEHOLDER-RIVER-01`:** [`MoralityLabAI/BPD@bf93bf39`](https://github.com/MoralityLabAI/BPD/blob/bf93bf39ab5ca2f20a873626cd0f2b4c3340fa44/mechinterp/bpd/experiments/beholder_river_01/REPORT.md) (PR [#462](https://github.com/MoralityLabAI/BPD/pull/462))
- **`BEHOLDER-RIVER-01` StrandA:** [`MoralityLabAI/BPD@cc1900e2`](https://github.com/MoralityLabAI/BPD/blob/cc1900e2ac7c864da69bb7b14115c0077c08a5c9/mechinterp/bpd/experiments/beholder_river_01/strandA/REPORT.md) (PR [#463](https://github.com/MoralityLabAI/BPD/pull/463))
- **`BEHOLDER-RIVER-01` StrandB3:** [`MoralityLabAI/BPD@d7ea2326`](https://github.com/MoralityLabAI/BPD/blob/d7ea23266fa1ae91ec178b5867f57d33161a8174/mechinterp/bpd/experiments/beholder_river_01/strandB3/COMPARE.md) (PR [#464](https://github.com/MoralityLabAI/BPD/pull/464))
- **`NK-RIVER-01`:** [`MoralityLabAI/BPD@01866ef3`](https://github.com/MoralityLabAI/BPD/blob/01866ef391e4165ff7431f982b7d8fb559db9db3/mechinterp/bpd/experiments/nk_river_01/EVAL.md) (PR [#465](https://github.com/MoralityLabAI/BPD/pull/465))
- **`NK-SPIRAL-01`:** [`MoralityLabAI/BPD@0532eada`](https://github.com/MoralityLabAI/BPD/blob/0532eada0a438c835772fe9a0c4141a7af1585b6/research/nk_spiral_01/THEORY.md) (PR [#466](https://github.com/MoralityLabAI/BPD/pull/466))
- **`TGR-OMEGA-14` remote pin located:** `patrickdugan/TranscendgramReals` `refs/heads/codex/tgr-omega-14` @ `f91b9efaea295be8b69360bb4caca09ad98ef672` (not previously fetched in local clones; verified via read-only `git ls-remote`).

---

## 2. Part A — First Real-Model RTX 5080 Audit of `NK-SPIRAL-01` (`R1–R6`)

Run via `vramorama run --vram 2560 --owner nk-spiral-partA` (`1,289.9 MiB` peak VRAM, `384.5s`, `3` seeds `[20261230, 20261231, 20261232]`, `16` unsealed files via `SealedReserveGuard`, `0` sealed reads) across 6 unsealed multi-visit looped-model banks: `nb43` (`6x3072`, `500/100`), `inky` (`6x2304`, `64/32`), `nb43_44v` (`44x3072`, `144/48`), `basil` (`6x2048`, `96/72/72`), `dory` (`4x2560`, `12/16/16`), and `huginn` (`4x5280`, `12/16/16`, geometry-only degenerate-output control).

![Part A Real-Model NK-SPIRAL-01 Audit](plots/fig1_part_a_nk_spiral_real_gpu.svg)

### 2.1 `R1` & `R5`: Linear ($M_v$-Orthonormal) vs. GPU Nonlinear `MLP-Semi-SN`
- **100% Telescope & Lipschitz Bound Validity:** `e_V <= TC(V)` holds for **100.0%** of dev trajectories across all 6 banks for `Lin-M`, `MLP-SN` analytic `TC_sn`, and empirical Jacobian `TC_emp` (`L_emp <= L_sn` verified to `< 1e-4`).
- **$M_v$-Orthonormalization Prevents 44-Visit Explosion:** On `nb43_44v_full44` ($V=44$), Euclidean-orthonormal `Lin-Eu` explodes (`L_max = 3.656`, `prod L_j = 6.04e8`), whereas $M_v$-orthonormal `Lin-M` stays bounded (`L_max = 1.171`, `prod L_j = 1.982`, `d_supp = 0.907`, `e_V = 2.612`, `TC = 54.91`, `recR2 = 0.993`, `AUROC = 0.9339`).
- **Nonlinear `MLP-Semi-SN` Tradeoffs:** Cuts per-visit defect `2–3x` (`nb43` `1.329 -> 0.547`; `inky` `2.300 -> 0.797`), boosts `inky` AUROC (`0.8046 -> 0.8391 ± 0.0060`), and rescues `Basil dev_unseen` OOD (`d_supp` `9.391 -> 0.613`, `AUROC` **`0.3637 -> 0.8147 ± 0.0052`**). **Honest negatives:** compresses effective rank to `1.2–2.7` despite covariance regularization, slightly degrades `nb43` (`0.971 -> 0.953`), `nb43_44v_macro8` (`0.934 -> 0.822`), `basil_seen` (`0.911 -> 0.807`), and `dory` (`0.897 -> 0.725`), and **nonlinear tangent ker-chain leakage remains `0.801–0.896`** (real looped LLMs do not admit an exact low-rank foliation-invariant quotient).

### 2.2 `R2` & `R3`: Local Jacobian Eigenmodes & Real-LLM `CE-W` Wrong-Answer Attractors
- Across all 6 banks, **`92%–100%`** of full-holonomy modes contract (`53%–81%` complex inward spirals `r < 0.95`, `19%–47%` real contracting, `0%–5%` outward `r > 1.05`).
- **Direct Real-LLM `CE-W` Witnesses (Lean `S5`):**
  - `inky` (`REINFORCE_WRONG`, `n=22`): `100%` strictly contracting (`rH_med = 0.724`); **`18/22 = 81.8%`** (`MLP-SN`) and **`15/22 = 68.2%`** (`Lin-M`) exhibit BOTH low defect (`<= cal median`) AND `r_max < 1`. Moreover, `REINFORCE_WRONG` has *lower* median defect than `PRESERVE_VALID` (`0.546` vs `0.612`, `AUROC = 0.352`, `p = 0.042`).
  - `nb43_44v_full44` (`REINFORCE_WRONG`, `n=61`): `100%` contracting (`r_max = 0.723`); **`34/61 = 55.7%`** are direct `CE-W` witnesses (`d_med = 0.903` vs `PV = 0.920`, `p = 0.222`).

### 2.3 `R4` (Closed vs. Open Chart-Change Trace Powers) & `R6` (`H-NEW` Sham Audit)
- **Closed gauge (`g_V = g_0`):** exact invariance across `m = 1..4` (`<= 5.5e-13`, `log10|det| = 0.0`). **Open Procrustes + RMS jump:** `rel_err` up to `2.70e10` (`log10|det| = 139.9` on `nb43_44v`). **Open pure orthogonal Procrustes (`|det| = 1`):** still breaks `m = 1..4` trace powers sharply (`nb43` `[0.70, 2.95, 31.65, 0.64]`; `nb43_44v` `[7.39, 9.68, 3929.2, 70.44]`; `basil` `[5.71, 8.75, 39.69, 758.45]`).
- **`R6` (`H-NEW` Stopped-$\Omega/\zeta$ vs. 30 Random Kraft Shams):** Explicitly flagged as a finite combinatorial hypothesis NOT derived from uncomputable $\Omega$ or shtuka theory. **`0/9` splits clear `p95` of 30 matched random Kraft-$\le 1$ shams** on dev AUROC, `TC(V)`, or `nb43` `lm_head` cosine. Apparent improvements over `uniform` (`inky` `0.880` vs `0.864`, `nb43_44v` `0.937` vs `0.929`, `dory_seen` `0.872` vs `0.617`, `basil_unseen` `0.649` vs `0.240`) stem from upweighting terminal/high-innovation visits, matched by random Kraft shams, while increasing full-loop `TC(V)` (`58.16` vs `41.40` on 44 visits).

---

## 3. Part B — `BEHOLDER-RIVER-02` GPU Canonicalized Cross-Family Transfer & Anti-Theta Audit

Run via `vramorama run --vram 2560 --owner beholder-partB --after owner:nk-spiral-partA` (`1,776.2 MiB` peak VRAM, `1,707.5s`, `3` seeds, `22` unsealed files, `0` sealed reads).

![Part B Canonicalized Transfer Audit](plots/fig2_part_b_canonical_transfer_gpu.svg)

### 3.1 Exact $O(d)$ & $S_d$ Canonicalization (`perm_audit`, seed `261232780`)
- `u_geom_36d` (visit-localized Gram rows `G^state, G^delta, G^sd` + prefix SVD spectrum + spiral turning cosines + unsupervised Mahalanobis/semiconjugacy/SAR invariants): **`perm_cos = 1.0000000` (`rel_l2 = 0.00`), `rot_od_cos = 1.0000000` (`rel_l2 = 1.14e-7`)**.
- `CanonSpiral_Looped` (`276,690` params) & `CanonSpiral_SSE_Tiny` (`15,858` params): **`perm_cos = 1.0000000`, `rot_od_cos = 1.0000000` (`rel_l2 <= 1.85e-7`)**.
- Controls fail $O(d)$ invariance: `CTRL_cheap_spectral` fails $O(d)$ (`rot_cos = 0.99685` due to coordinate kurtosis/skewness); `CTRL_raw_SSE_strandB3` fails both (`perm = 0.9266, rot = 0.8962`); `CTRL_cheap_pca_ridge` collapses (`0.0496 / -0.0903`).

### 3.2 Repairing StrandB3 Cross-Family & Cross-Width Transfer Collapse

| Suite / Transfer Pair | StrandB3 Raw SSE / PCA / Spectral Baseline | `CanonSpiral_SSE_Tiny` (`15.8K`) | `CanonSpiral_Looped` (`276.7K`) | `CanonSpiral_UDA` (`0` tgt labels) | `CanonSpiral_PassCal` (`2.32%` params) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Suite 1 Sample 64B `nb43 -> inky` (ZS)** | Raw SSE `0.4207` / Spec `0.4844` | **`0.6233 ± 0.0264`** (`+0.203`) | **`0.6088 ± 0.0365`** (`+0.188`) | — | — |
| **Suite 1 Sample 64B `inky -> nb43` (ZS)** | Raw SSE `0.4995` | `0.5621` | **`0.5791 ± 0.0099`** | — | — |
| **Suite 2A Full 64B Hive `nb43 -> inky`** | Raw SSE `0.4342` / PCA `0.4249` | `0.5698` (ZS) | `0.5865 ± 0.0320` (ZS) | `0.5654` (degrades vs ZS) | **`0.6120 ± 0.0147`** (`Brier 0.235`) |
| **Suite 2A Full 64B Hive `inky -> nb43`** | Raw SSE `0.4859` | — | `0.5637` (ZS) | `0.5512` | **`0.6158 ± 0.0046`** (`Brier 0.235`) |
| **Suite 2B Raw `H_6` `inky 2304d -> nb43 3072d`** | PCA N/A / Spec `0.5000` | **`0.7453 ± 0.0346`** (ZS) | `0.4592` (276K overfits ZS) | `0.4321` | `0.6639 ± 0.0062` (`Brier 0.165`) |
| **Suite 2B Raw `H_6` `nb43 3072d -> inky 2304d`** | PCA N/A / Spec `0.5000` | `0.5920` (ZS) | `0.4800` (ZS) | `0.3954` | **`0.7432 ± 0.0213`** (`Brier 0.156`) |
| **Suite 3 LOFO `nb43+inky -> basil_unseen_72` (`2048d`)** | PCA In-Dom **`0.0757`** (`Brier 0.764`) / Clock `0.611–0.644` | **`0.8109 ± 0.1285`** (ZS, `0` Basil data!) | `0.6319` (ZS) | `0.5840` (`Brier 0.332` vs ZS `0.485`) | On `MAM-02` frontier |

### 3.3 `NK-RIVER` T1/T2 Clock Purity, Calibrated Abstention, `EvalMath`, & Honest Controls

![Part B T1/T2, Abstention, and EvalMath Gate](plots/fig3_t1_t2_abstention_evalmath.svg)

- **Honest Control Negatives:** (1) Weight-tied `CanonSpiral_Looped` (`276,690` params) does **not** beat param-matched untied `P2 U4 C2` (`276,690` params: `0.8550` vs `0.8679` on `hive_nb43`; `0.9230` vs `0.9211` on `raw_nb43`); (2) `CTRL_shuffled_visit` matches unshuffled (`0.8573` vs `0.8550`; `0.9223` vs `0.9230`) because `u_geom`'s cross-visit Gram rows already encode sequence order; (3) UDA (`CORAL + RBF-MMD`) hurts transfer AUROC relative to Zero-Shot; (4) discarding coordinates trades `-0.086` in-domain AUROC vs coordinate `raw_SSE` (`0.9408`) on `hive_nb43_dev`; (5) midpoint regularizer (`lambda_interp = 0.2`) lowers L2 curvature (`0.260 -> 0.214`) without eliminating it (`cheap_spectral = 0.024`).
- **`NK-RIVER-01` T1 & T2:** `CanonSpiral_ClockFree` beats `CTRL_clock_only` across all `154` Type-A pairs (`0.5844` vs `0.4903`, `+0.0941`; `nb43` `1.000` vs `0.571`) and cuts `basil_dev_unseen` T2 clock contamination `>52%` (`0.5000 -> 0.2389`, `dory` Type-B `0.0156`, `inky` Type-B `0.0000`), while honestly still failing `basil_dev_seen` (`0.4870`).
- **Calibrated Abstention $\tau$ & OOD Safety:** Platt-calibrated `raw_nb43_dev` improves monotonically (`1 - Brier` `0.911 -> 0.938 -> 0.970`, `AUROC 0.926 -> 0.952 -> 0.961` at `100%/85%/70%` coverage), while unsupervised Mahalanobis $\tau_{\mathrm{OOD}}$ triggers **`100.0%` auto-abstention** (`OOD sep AUROC = 1.0000`) on unseen transfer (`basil_unseen_72`, `nb43 -> inky` raw ZS).
- **Unmodified `EvalMath preflight.py --strict --report` (`bc45006d`):** **`0/17` READY (`17/17` `BLOCKED`)**. Even with large point `(1 - Brier)` gains (`+0.4319` `basil_unseen72 UDA vs PCA`, `+0.0720` `raw_nb43 vs clock`, `+0.0674` `hive_nb43 vs clock`, `+0.0506` `hive_nb43 vs spectral`), root-level fit-seed Brier dispersion drives the exact 95%/95% nonparametric sham floor to `0.233–0.520`. On `MAM-02` 3D frontiers (`n_boot = 5000`), `CanonSpiral_PassCal` and `CanonSpiral_SSE_Tiny` sit on the nondominated transfer frontier, while uncalibrated `Looped` and `UDA` are dominated.

---

## 4. Verification
Run `python -u research/nk-spiral-beholder-gpu-01/tests/test_nk_spiral_beholder_gpu_01.py` to audit receipt parity, `EvalMath` blob SHA-1 (`bc45006d...`), `0` sealed reads, zero local paths/CRLF, and `SHA256SUMS`.
