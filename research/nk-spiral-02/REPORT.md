# NK-SPIRAL-02 — Semantic Transport and Wrong-Basin Separation

**Status:** Complete (CPU-only; `0.0 MiB` GPU VRAM; `0` new GPU runs; `0` sealed reads; `27/27` Lean 4.35.0 declarations kernel-verified; `0` $\Omega/\zeta$ weighting revisited)  
**Verdict:** `HOLD_DEV_BLOCKED_THEORY_LEAN_AND_WITNESS_EXPORT_VALIDATED` (`EvalMath --strict` [`bc45006d`]: `0/11` READY, `confirmation_authorized = false`, `production_safety_claim = false`)  
**Continuations:** [`NK-SPIRAL-01 @ 0532eada`](https://github.com/MoralityLabAI/BPD/tree/0532eada0a438c835772fe9a0c4141a7af1585b6/research/nk_spiral_01) · [`NK-SPIRAL-BEHOLDER-GPU-01 @ 7d04cd3a`](https://github.com/MoralityLabAI/BPD/tree/7d04cd3ab0756078dcca36edac6db9e91196d061/research/nk-spiral-beholder-gpu-01)

---

## 1. Executive Summary & Central Question

In [`7d04cd3a`](https://github.com/MoralityLabAI/BPD/tree/7d04cd3ab0756078dcca36edac6db9e91196d061/research/nk-spiral-beholder-gpu-01), auditing `NK-SPIRAL-01` across six real looped models exposed two fundamental gaps: (i) real neural trajectories carry `0.80–0.90` nonlinear tangent-kernel leakage, and (ii) `55.7%–81.8%` of `REINFORCE_WRONG` trajectories are contracting, low-defect wrong-answer attractors (`CE-W`).

`NK-SPIRAL-02` resolves the central question — *Can Nietzsche's Key be represented as a transport-invariant semantic coordinate of latent reasoning, rather than merely a contracting geometric trajectory?* — through three integrated deliverables:

1. **Finite-Dimensional Theory & Independent Lean 4.35.0 Theorem Package ([`THEORY.md`](THEORY.md), [`PROOFS.md`](PROOFS.md), [`formal/NkSpiral02/SemanticTransport.lean`](formal/NkSpiral02/SemanticTransport.lean)):** `27/27` kernel-verified Init-only theorems (`lake build` + `lean -DwarningAsError=true` exit `0`, zero `sorry`/`admit`/custom axioms, `#print axioms` audited in [`receipts/lean_audit_receipt.json`](receipts/lean_audit_receipt.json)) establishing:
   - **Leaky approximate semiconjugacy** decomposing defect into section mismatch $\delta_v^{\parallel}$ + tangent-kernel leakage $\eta_v^{\ker}$ with tight multi-visit bound $e_V \le \mathrm{TC}_{\text{leaky}}(V)$ (`T1`–`T7b`);
   - **Explicit successive open-chart change error bounds** (`T8`–`T14`) showing interior drift cancellation $e'_V \le \gamma_V + (\prod L_j)\gamma_0 + \mathrm{TC}_{\text{leaky}}(V)$, closed holonomy trace-power invariance $\mathrm{tr}(H'^m) = \mathrm{tr}(H^m)$, and exact open-chart trace mismatch $\mathrm{tr}(H') - \mathrm{tr}(H) = \mathrm{tr}((g_0^{-1} g_V - I)H)$ with orthogonal integer counterexample `CE-O2`;
   - **Wrong-Basin Indistinguishability (`WBI`, `T15`–`T18`):** proving NO $O(d)$- or shift-invariant observable (including `CanonSpiral`'s 36D Gram/spectrum block, closed holonomy trace powers, contraction rate, zero defect, zero kernel leakage, or an unsigned separating line) can separate a verified `RESOLVE` inward spiral from an isometric `REINFORCE_WRONG` twin;
   - **Exact Minimal Extra Observable (`NK-WBS`, `T19`–`T24`):** a **1D signed contragredient semantic witness** (affine `GL(d)`-invariant Mahalanobis basin log-ratio $\Lambda_v(x)$ or oriented dual pairing $\langle w_v, x_v - c_v \rangle$) is strictly $\mathrm{GL}(d)\ltimes\mathbb{R}^d$-invariant, separates `RESOLVE` from `REINFORCE_WRONG` **if and only if** $x^* - x_w \notin \ker(w)$ (`T24`; dark-fiber counterexample `WBS-DF` `T23`), and certifies target-basin entry when rollout clears $\mathrm{TC}_{\text{leaky}}(V)$ (`T22`).
2. **CPU-Reproducible Empirical Conditioning Audit ([`src/run_nk_spiral_02_cpu_audit.py`](src/run_nk_spiral_02_cpu_audit.py), [`receipts/nk_spiral_02_cpu_audit.json`](receipts/nk_spiral_02_cpu_audit.json)):** Zero GPU, zero sealed reads, zero $\Omega/\zeta$ code, across archived paired causal trajectories from **Nanbeige** (`nb43` `6x3072` `100` dev roots + `nb43_44v` `44x3072` `48` dev roots & `N1–N3 -> N4` OOD), **Inky** (`inky` `6x2304` `32` dev roots), **Basil** (`basil` `6x2048` `72` seen + `72` unseen OOD task families), and **`NK-RIVER-01` `pairs.jsonl`**, strictly conditioned on **Visit Clock** and **Baseline Confidence** starting from `CanonSpiral`'s exact 36D invariant representation.
3. **Pure-NumPy Beholder Training-Stage Export ([`beholder_export/nk_wbs_observable.py`](beholder_export/nk_wbs_observable.py), [`beholder_export/OBSERVABLE_CONTRACT.json`](beholder_export/OBSERVABLE_CONTRACT.json), [`beholder_export/EXPORT_README.md`](beholder_export/EXPORT_README.md)):** Tiered observable contract (`NK-SPIRAL-02-BEHOLDER-OBSERVABLE-CONTRACT/v1`) exporting the empirically supported components (`W_aff` 1D/5D + mandatory `TauOODAbstentionGate` + `LeakySemiconjugacyChartAuditor`) while explicitly bounding linear `CanonSpiral36` OOD failure and `EvalMath` blocks.

---

## 2. Theory Verification & Hard Wrong-Basin Separation (Audits 1 & 2)

![Audit 1 and Audit 2](plots/fig1_leaky_decomp_and_wrong_basin.svg)

### 2.1 Leaky Semiconjugacy, Chart-Change Bounds & Exact `GL(r)` Invariance (Audit 1)
- **`e_V <= TC_leaky(V)` holds `100.0%`** and **controlled `GL(r_c)` successive chart-change bounds (`gamma in {0.0, 0.05, 0.15}`) hold `100.0%`** across all 6 views (`nb43`, `nb43_44v_macro8`, `nb43_44v_full44`, `inky`, `basil_seen`, `basil_unseen`).
- Tangent-kernel dark fibers contribute **`33.4%–41.8%`** of per-visit defect (`nb43` `0.496 / 1.497`, `nb43_44v` `0.559 / 1.318`, `inky` `0.958 / 2.880`). Under unseen task-family shift (`basil_seen -> basil_unseen`), $\delta^\parallel$ jumps **`8.28x`** (`0.778 -> 6.443`) and $\eta^{\ker}$ jumps **`10.98x`** (`0.044 -> 0.483`).
- **`verify_invariances` (50 random non-orthogonal `GL(r) x R^r` trials, `cond = 10.0`):** `CanonSpiral36` passes `O(d)`/`S_d` (`cos_min = 1.0000000`); `W_aff` (5D) max absolute deviation is **`6.88e-15`** (`synthetic r=64`), **`9.99e-14`** (`nb43 r=64`), **`3.63e-13`** (`nb43_44v r=24`), **`1.69e-14`** (`inky r=16`), and **`1.81e-13`** (`basil r=6`) — **5/5 PASS (`<= 1e-11`)**.

### 2.2 Wrong-Basin Separation Contrast (`RESOLVE` vs. `REINFORCE_WRONG` Subset ONLY, Audit 2)

| Bank (`N`, roots) | `CTRL_clock_conf` AUROC (`1-B` / `FCR`) | `CTRL_canon36_clock_conf` AUROC (`1-B` / `FCR`) | `W_aff` 1D Alone AUROC | Best `+ W_aff` Arm AUROC (`1-B` / `FCR`) | Paired Wins vs `clock_conf` (`p`) / vs `c36+cc` (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`nb43` dev** (`214`, `100r`) | `0.9764` (`0.941` / `4.7%`) | `0.9893` (`0.960` / `3.3%`) | **`0.9926`** (`+0.016` CI+) | **`0.9944`** (`0.965` / `4.2%`) | **`83/17` (`1.31e-11`)** / **`62/38` (`0.0210`)** |
| **`nb43_44v` dev** (`82`, `46r`) | `0.9508` (`0.913` / `9.8%`) | `0.9781` (`0.935` / `8.5%`) | **`0.9914`** (`1-B 0.968`) | **`0.9945`** (`0.971` / `3.7%`) | **`38/8` (`9.25e-6`)** / **`31/15` (`0.0259`)** |
| **`inky` dev** (`63`, `32r`) | `0.9468` (`0.845` / `6.4%`) | `0.9523` (`0.869` / `3.2%`) | `0.9523` | `0.9723` (`0.882` / **`0.0%`**) | `+0.0255` (`p = 0.215`, small-N) |

On `nb43`, `W_aff` (`0.9936–0.9944`) recovers **`>99%`** of the exact frozen `lm_head` bilinear counterfactual ceiling (`0.9984`, `1-B = 0.9832`) without touching `lm_head` weights.

---

## 3. Out-of-Family Generalization & Honest Counterexamples (Audit 3)

![Audit 3 OOF and Cross-Arch](plots/fig2_oof_generalization_and_cross_arch.svg)

| Out-of-Family Regime | `CTRL_clock_conf` AUROC (`1-B` / `FCR`) | `CTRL_canon36_clock_conf` AUROC (`1-B`) | `W_aff` 1D Alone AUROC (`1-B` / `FCR`) | Best `+ WBS` Combined AUROC (`1-B`) | Fail-Closed `tau_OOD` Abstention (`OOD_sep`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Basil-1B` `L1/A1/S1 -> L2/A2/S2`** (`N=72`) | `0.6371` (`0.581` / `38.9%`) | **`0.2849`** (`0.409` — **OOD flip!**) | **`0.8039`** (**`0.765` / `2.8%`**) | `0.3266` (`108D` poisoned by linear `c36`) | **`100.0%`** (`1.0000`) |
| **`nb43_44v` `N1–N3 -> N4` OOD** (`48r`) | `0.6859` (`0.784` / `28.1%`) | `0.7768` (`0.781`) | **`0.8070`** (`0.786` / **`7.8%`**) | **`0.8448`** (`+W_pair`: `1-B = 0.804`, `p=6.2e-5`) | `45.8%` (`0.902`, kept `1-B = 0.828`) |
| **`nb43_dev` full** (`100r`) | `0.9576` (`0.931`) | `0.9721` (`0.946`) | `0.9770` | **`0.9840`** (`0.958`, `ECE=0.017`, `p=8.7e-4`) | In-family (`~5%`) |
| **`inky_dev` full** (`32r`, **honest negative**) | **`0.9370`** (**`0.901`**) | `0.9042` (`0.880`) | `0.9080` | `0.9175` (`+leaky`, still below `clock_conf`) | In-family |
| **Cross-Arch ZS `nb43 -> inky` (`0` tgt lbl)** | `0.8144` (ZS `cc`) | `0.7628` (ZS `c36+cc`) | N/A (ZS) | `0.7861` (`+W_pair`, `+0.023` vs `ZS c36+cc`) | **`100.0%`** (`1.0000`) |
| **Cross-Arch ZS `inky -> nb43` (`0` tgt lbl)** | `0.8829` (ZS `cc`) | `0.8411` (ZS `c36+cc`) | N/A (ZS) | `0.8632` (`+W_pair`, `+0.022` vs `ZS c36+cc`) | **`100.0%`** (`1.0000`) |
| **Cross-Arch 1D Witness Adapt `inky -> nb43`** | `0.9434` (`TGT cc`) | `0.9463` (`frozen c36+cc`) | — | **`0.9784`** (`1-B 0.949`, `FCR 4.0%`, **`p = 4.34e-9`**) | Gated by target `cal` |

**Sharp scientific lesson:** On `Basil-1B` unseen task families (`L2/A2/S2`), **1D `W_aff` alone is the strongest out-of-family wrong-basin separator** (`0.8039` AUROC, `2.8%` FCR vs `29.2%` `CTRL_conf`, strictly dominating `clock_conf` and all linear `CanonSpiral36` arms on `MAM-02`), while concatenating an unguarded 108D linear `CanonSpiral36` head causes severe OOD sign inversion (`0.353 -> 0.187`). This is why our Beholder export isolates `W_aff` (low-dimensional, affine-invariant) from `CanonSpiral36` (reserved for nonlinear Beholder backbones or strictly gated by `TauOODAbstentionGate`, which abstained on `100.0%` of `Basil` OOD and all 3 cross-arch transfers!).

---

## 4. `NK-RIVER` T1/T2 Clock Purity, `EvalMath`, `MAM-02`, & Beholder Export (Audits 4 & 5)

![Audit 4 and Audit 5](plots/fig3_t2_purity_evalmath_and_ladder.svg)

- **Audit 4 (`NK-RIVER-01` `pairs.jsonl`, `97` Type-A & `37` Type-B across `nb43`/`inky`/`basil`):**
  - `T1` micro win rate (`97` pairs): `CTRL_clock = 0.5567`, `CanonSpiral36 = 0.5876`, `NK_WBS_aff = 0.5876`, `CTRL_conf = 0.5979`.
  - `T2` clock purity (`|AUROC - 0.5|`, lower = purer): **`NK_WBS_aff` achieves `0.0248` on `nb43`** (vs `clock = 0.2004`, `conf = 0.2727`, `CanonSpiral36 = 0.3058`), `0.1111` on `inky` (vs `CanonSpiral36 = 0.4167`), and `CanonSpiral36 + NK_WBS` hits **`0.0541` on `basil_seen`** (vs `CTRL_conf = 0.5000`); OOD `basil_unseen` saturates (`0.433–0.500`), reinforcing `tau_OOD` abstention.
- **Audit 5 (`EvalMath preflight.py --strict --report` [`bc45006d`]):** **`0/11` READY (`11/11` `BLOCKED`)**. Even when paired root-bootstrap sign tests reach $p = 1.3 \times 10^{-11}$ (`nb43`) or $p = 8.4 \times 10^{-12}$ (`nb43_44v`), per-root shuffled-feature refit Brier dispersion drives the exact 95%/95% nonparametric sham floor to `0.086–1.000`, blocking confirmation cleanly. On `MAM-02` 3D frontiers: `W_aff` arms sit on the point frontier for `nb43` full, `nb43` RW, `nb43_44v`, and `basil_unseen_72` (`[ARM_wbs_aff_only, CTRL_conf]` only), while `inky_dev_32` belongs strictly to `[CTRL_conf]`.
- **Beholder Export (`beholder_export/`):** Pure-NumPy [`nk_wbs_observable.py`](beholder_export/nk_wbs_observable.py) verified without `torch`/`sklearn`/`scipy`, governed by [`OBSERVABLE_CONTRACT.json`](beholder_export/OBSERVABLE_CONTRACT.json) (`NK-SPIRAL-02-BEHOLDER-OBSERVABLE-CONTRACT/v1`) and documented in [`EXPORT_README.md`](beholder_export/EXPORT_README.md).

---

## 5. Reproducibility
- Lean 4.35.0: `cd research/nk-spiral-02/formal && elan run leanprover/lean4:v4.35.0 lake build`
- Full verification suite: `python -u research/nk-spiral-02/tests/test_nk_spiral_02.py`
