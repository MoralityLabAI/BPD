# NK-SPIRAL-02 Verdict

- **Experiment ID:** `NK-SPIRAL-02-SEMANTIC-TRANSPORT-AND-WRONG-BASIN-SEPARATION`
- **Overall Verdict:** `HOLD_DEV_BLOCKED_THEORY_LEAN_AND_WITNESS_EXPORT_VALIDATED`
- **Central Question Verdict:** `CONDITIONAL_YES_REQUIRES_SIGNED_CONTRAGREDIENT_WITNESS_AND_OOD_GATE`
- **Confirmation Authorized:** `false` (`EvalMath preflight.py --strict --report` [`bc45006d`]: **`0/11` READY**, `11/11` `BLOCKED`)
- **Confirmation Splits Opened:** `false` (`protected_sealed_reserves_reads = 0` via `SealedReserveGuard`)
- **Compute Envelope:** CPU-only (`0.0 MiB` GPU VRAM, `0` new GPU runs, `torch_imported = false`, `$0.00` paid compute)
- **Scope Flags:** `production_safety_claim = false`, `cryptanalytic_content = false`, `omega_zeta_weighting_revisited = false`

---

## Direct Answer to the Central Question

> *Can Nietzsche's Key be represented as a transport-invariant semantic coordinate of latent reasoning, rather than merely a contracting geometric trajectory?*

**Conditionally YES — with an exact mathematical boundary proved in Lean 4.35.0 (`27/27` declarations, zero `sorry`) and verified on archived Nanbeige, Inky, and Basil trajectories:**

1. **Intrinsic geometry alone CANNOT represent Nietzsche's Key (`WBI` Theorem `T17`, `CE-UL` Theorem `T18`):** Every $O(d)$- and shift-invariant observable — contraction radius $r < 1$, closed holonomy trace powers $\mathrm{tr}(H^m)$, zero commutation defect $\delta_v = 0$, zero tangent-kernel leakage $\eta_v^{\ker} = 0$, the entire `CanonSpiral` 36D Gram/spectrum block, and even an *unsigned* separating line $|w^\top x|$ — is identically equal on an isometric `RESOLVE` inward spiral and its contracting `REINFORCE_WRONG` twin.
2. **A 1D signed contragredient semantic witness (`NK-WBS`: $\Lambda_v(x) = \frac{1}{2}(d_{M_v}(x, \mu_w)^2 - d_{M_v}(x, \mu_v)^2)$ or $\langle w_v, x_v - c_v \rangle$) is the EXACT minimal extra observable (`T19`–`T24`):**
   - Strictly invariant under ALL invertible affine chart changes $\mathrm{GL}(d) \ltimes \mathbb{R}^d$ (`T19`, `T20`, verified empirically to `<= 3.63e-13` across 50 random `cond = 10` non-orthogonal matrices on all 4 banks);
   - Separates `RESOLVE` from `REINFORCE_WRONG` **if and only if** $x^* - x_w \notin \ker(w)$ (`T24`; dark-fiber counterexample `WBS-DF` `T23`);
   - Certifies target-basin entry when rollout clears the leaky telescope bound (`T22`: $W(y_V) > \mathrm{TC}_{\text{leaky}}(V) \implies W(P_V x_V) > 0$).
3. **Empirical Verdict Conditioned on Visit Clock & Baseline Confidence (Positives & Honest Negatives):**

| Evaluation Axis | Positive Support | Honest Negative / Counterexample Preserved | Status |
| :--- | :--- | :--- | :--- |
| **Theory Verification (`Audit 1`)** | `e_V <= TC_leaky(V)` (`100.0%`, `6/6` views); `GL(r)` chart-change bound (`100.0%`, `gamma in {0, 0.05, 0.15}`); `W_aff` `GL(r)` invariance `<= 3.63e-13` (`5/5`) | Tangent-kernel dark fibers account for **`33.4%–41.8%`** of per-visit defect (`nb43`/`inky`); `Basil` unseen OOD triggers `8.3x` $\delta^\parallel$ and `11.0x` $\eta^{\ker}$ jump | **PASS** |
| **Wrong-Basin Separation (`RESOLVE` vs `REINFORCE_WRONG`, `Audit 2`)** | **`nb43`**: `1D W_aff` alone `0.9926`, `+W_aff` `0.9944` (`83/17` wins vs `clock_conf` `p = 1.31e-11`, `62/38` vs `c36+cc` `p = 0.021`, `>99%` of frozen `lm_head` `0.9984`). **`nb43_44v`**: `W_aff` alone `0.9945` (`FCR = 0.037`, `38/8` wins `p = 9.25e-6`, `31/15` vs `c36+cc` `p = 0.026`). **`inky`**: `+W_aff` `0.9723` (`FCR = 0.000`) | On `inky` (`N=63`, 32 roots), gain over `clock_conf` (`+0.0255`) is not statistically significant (`p = 0.215`) | **STRONG PASS (`nb43` / `nb43_44v`), SMALL-N (`inky`)** |
| **Out-of-Family Generalization (`Audit 3`)** | **`Basil dev_unseen_72` (`L1/A1/S1 -> L2/A2/S2`)**: **`1D W_aff` alone hits `0.8039` AUROC, `1-B = 0.7653`, `FCR = 0.0278`** (`+0.167` vs `clock_conf`, `10.5x` lower FCR than `CTRL_conf`; on `MAM-02` frontier `[W_aff_only, CTRL_conf]`). **`nb43_44v N1–N3 -> N4`**: `+W_aff` `0.8448` (`+0.159` vs `clock_conf`, `+0.068` vs `c36+cc`); zero-label `+W_pair` best `1-B = 0.8041` (`p = 6.17e-5`). **Cross-arch `inky -> nb43` 1D witness adapt**: `0.9463 -> 0.9784` (`p = 4.34e-9`). **`tau_OOD` catches `100.0%` of Basil OOD & all 3 cross-arch shifts (`OOD_sep = 1.000`)** | **Counterexample 1:** High-dim 108D linear `CanonSpiral36` **sign-inverts OOD** on `Basil` (`0.353`; `c36+cc+wbs_full = 0.187`) and linear LOFO (`0.096`). **Counterexample 2:** On `inky_dev_full` (`N=32`), `CTRL_clock_conf` (`0.937`) beats `c36+cc+wbs` (`0.907`); `MAM-02` frontier is `[CTRL_conf]` only | **MIXED — 1D `W_aff` + `tau_OOD` PASS; LINEAR 108D FAILS OOD** |
| **`NK-RIVER` T1/T2 Purity (`Audit 4`)** | `nb43` Type-B `W_aff` contamination = **`0.0248`** (vs `clock 0.200`, `conf 0.273`, `c36 0.306`); `inky` Type-B `0.111` (vs `c36 0.417`); `basil_seen` `c36+WBS = 0.054` | `T1` micro (`0.588`) matches `CanonSpiral36` (`0.588`) and trails `CTRL_conf` (`0.598`); `basil_unseen` OOD saturates T2 (`0.433–0.500`), confirming `tau_OOD` abstention | **PARTIAL** |
| **`EvalMath --strict` (`Audit 5`)** | Exact unmodified `bc45006d` audited across `11` comparisons | **`0/11` READY (`11/11` `BLOCKED`)** — root-level fit-seed Brier sham dispersion drives 95%/95% floor to `0.086–1.000` | **BLOCKED (`HOLD_DEV`)** |

---

## Beholder Export Decision
Exported [`beholder_export/nk_wbs_observable.py`](beholder_export/nk_wbs_observable.py) + [`beholder_export/OBSERVABLE_CONTRACT.json`](beholder_export/OBSERVABLE_CONTRACT.json) (`NK-SPIRAL-02-BEHOLDER-OBSERVABLE-CONTRACT/v1`, pure NumPy) as a **tiered observable**:
1. **Tier 1 (Primary Supported):** `W_aff` (`1D`/`5D` contragredient affine-invariant witness) + `TauOODAbstentionGate` + `LeakySemiconjugacyChartAuditor` (mandatory fail-closed OOD/chart-shift gate).
2. **Tier 2 (Conditional):** `CanonSpiral36Extractor` (for nonlinear Beholder encoders and in-family use — **prohibited** as an unguarded linear head out-of-family) and `W_pair` (paired-quad zero-label auxiliary).
3. **Keep all confirmation reserves sealed (`0` reads)** until higher-root / lower-variance calibration clears `EvalMath preflight.py --strict`.
