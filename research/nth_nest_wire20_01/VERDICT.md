# `NTH-NEST-WIRE20-01` — Final Epistemic Verdict

**Overall Verdict:** **`QUALIFIED_RESEARCH_MILESTONE__CONFIRMATION_BLOCKED`**
- **Tier 1 (Kernel-Verified Formal Mathematics):** **`PASS`** — `50` audited headline theorems (`162` public, `46` private, `3,771` lines) in pure `Init`-only Lean 4.35.0 (`formal/NthNestWire20.lean`, exit `0`, `-DwarningAsError=true`, `0` errors, `0` warnings, `0` `sorry`, `0` custom axioms) + exact `fractions.Fraction` primal-dual strong duality (`gap == 0`) in `omega20_scheduler.py`.
- **Tier 2 (Verified CPU Empirical Evidence):** **`PASS (CONDITIONAL)`** — Reproducible across `5` real archived looped-LLM banks (`wire20/`, `11/11` pytest PASS) and `3`-seed CPU Stagecraft degree ladder (`nth_nesting/`, `11/11` pytest PASS, `0.000%` within-gate param/FLOP diff).
- **Tier 3 (Confirmation & Production Readiness):** **`HOLD / BLOCKED`** — `12/12` unmodified `EvalMath preflight.py --report --strict` contrasts exit `2` (`BLOCKED`, `confirmation_authorized = false`); zero sealed reserves opened; `0.0 MiB` GPU VRAM and `\$0.00` paid compute used.

---

## 1. What Is Established (High-Confidence Positive Results)

1. **$N$-th Degree Nesting Obeys a Diagonal Matching Law (`+43.98 pp`, $p = 4.45 \times 10^{-24}$):**
   - At exact `0.000%` parameter/FLOP parity (`V_tot = 30`, identical `(A:16, B:8, M:4, K:2)` histogram, bitwise-identical step-0 weights), matching architectural nesting degree $N$ to task compositional depth `D_task` yields `D4_nest = 87.04%` on `D_task = 4` (`+86.11 pp` vs flat `D1_flat`, `+87.04 pp` vs `D3_nest`) and `D3_nest = 71.30%` on `D_task = 3` (`+71.30 pp` vs `D1_flat`, `+58.33 pp` vs over-nested `D4_nest`).
2. **Positive Isotropic Gates + Henrici Regularization Are Mandatory for Deep Nesting Stability:**
   - Formally proved (`cascade_exponential_transient_amplification` `3^N`; `signed_gate_breaks_symmetry_and_normality` `8b²(a+d)² > 0`).
   - Empirically confirmed: `positive_isotropic_gate` beats `signed_per_channel_gate` by **`+8.56 pp`** ($p_H = 3.83 \times 10^{-4}$); unconstrained live Kreiss peak explodes **`1,467×`** across `D1 → D4` (`130.75 → 191,845.57`); Henrici regularization (`λ_H = 0.08`) slashes live Kreiss peak **`94.0×`** (`→ 2,040.24`) and $\Psi_8$ **`7.79×`** (`104.17 → 13.37`) with `0` Schur–Kreiss early-exit errors (`23.0%` steps saved) and statistically null accuracy cost (`-1.16 pp`, $p_H = 1.000$).
3. **`TGR-OMEGA-20` Direct Minimax Scheduling Beats Fixed Tree & Uniform Visit Budgets:**
   - Exact rational `W = 3 > 127/60 > 19/10 > 7/6` (`gap = 0`) and empirical **`+40.28 pp`** quad exact win (`58.33%` vs `18.06%`, $p = 3.73 \times 10^{-9}$) on heterogeneous-delay 4-level worlds (`48` roots, `3` seeds).
4. **`Wire-20` (`20 B/visit`) & `Wire-2.0` (`72 B/visit`) Advance the Real-Bank Trajectory Observability Frontier:**
   - **`WIRE-20 (20 B, 307.2× on nb43, < 2 ms/root wire-reuse)` certified-dominates both `64 B` (`#467`) and `68 B` (`SIDECAR4B-03`) on `6/6` `nb43` `MAM-02` 3D frontiers** (`+1.5..+3.3 pp` Holm-WIN) and packs `50B` Beholder-Hive patches onto **`1.0000 TB` (`1 × 2 TB` NVMe SSD, `~$276/yr` S3)**.
   - **`WIRE-2.0 (72 B)`** reaches `0.9736` `termfail` / `0.9935` `prem_vs_resolve` on `nb43`, **`100.00%` PERFECT `tau_95`/`tau_98` fail-closed `Basil` OOD abstention** (curing `68 B`'s `69.4%` `p/n` shrinkage collapse via disjoint OOF calibration), and **`0.8394`** raw dual-clock OOD AUROC (`WIRE-2.0_INV`).
   - Adding `+2 B/visit` signed contragredient `W_aff` breaks `Nested-WBI` (`D5–D8`) and lifts `nb43 → inky` cross-arch transfer to **`0.877 / 0.826` (`WIRE-20`)** & **`0.873 / 0.840` (`WIRE-2.0_INV`)** with zero target classifier re-fit (`+12..+14 pp` over `#461` ambient).

---

## 2. Banked Negative Results & Hard Boundaries (Explicit Non-Claims)

1. **Over-Nesting Tax & Flat Null:** `D4_nest` loses **`-58.33 pp`** to matched `D3_nest` on `D_task = 3` (`12.96%` vs `71.30%`) and is statistically null vs `D1_flat` on flat `D_task = 1` (`+4.63 pp`, $p_H = 1.000$). Deeper nesting is NOT universally superior.
2. **Degree-4 Nesting Fails Without Verified Transition Supervision:** `D4_ordinary_ce` (`0.00%`) and `D4_shuffled_transition` (`0.00%`) collapse completely across all 3 seeds.
3. **`Wire-20` (`20 B`) Is Observability/Routing Only — NOT a Live Causal Patching Codec:** `20 B/visit` lacks the `32d` subspace required for `F_causal = 0.999993` activation patching (use `Wire-2.0` `72 B` for causal replay).
4. **`20 B/visit` Is the Irreducible Per-Visit Floor (`TGR-OMEGA-20` `120 B` Wire Negative):** Trimming interior `nb43` visits below `20 B` (`[18,18,22,22,18,22]`) hurts `premconv confirm` (`-0.25 pp`, $p_H = 0.006$ LOSS) vs uniform `[20]×6`; reserve variable `OMEGA-20` wire allocation for `>= 240 B`.
5. **Un-Gated `Wire-20` OOD Inversion & `margin_reg` Sign Reversal:** Un-gated `WIRE-20` raw OOD inverts on `Basil` (`0.100`) — it MUST run behind its `100%` `G1/G5` abstention gate. `termfail`-fitted `W_aff` degrades 3-pass `nb43 → inky` `margin_reg` transfer (use zero-label `Q_shared` for `margin_reg`); native `Inkling margin_reg` still favors pass-specific `68 B` (`0.940 > 0.868 > 0.739`).
6. **Zero Confirmation Authorization:** `12/12` unmodified `EvalMath --strict` runs exit `2` (`BLOCKED`). Two contrasts clear their variation floor (`nb43_dev_termfail_wire20_vs_wire20_nowaff`: `+0.0514 > 0.0386`; `nth_nest d4_vs_ce`: `+0.3472 > 0.0500`) and return `ADD_FRESH_ROOTS` — quantifying the exact fresh development sample expansion needed before any confirmation review.

---

## 3. Smallest Decisive Next Steps (No Paid Compute Authorized Yet)

1. **Wire Deployment Adoption:** Adopt **`Wire-20 (20 B)` behind `G1/G5`** for large-scale Beholder-Hive fleet telemetry (`1 TB / 50B patches`, `< 2 ms/root`), paired with **`Wire-2.0 (72 B)` + disjoint OOF calibration** on the `5%` causal-replay audit tier.
2. **Real-LLM Nested-Architecture Bridge (Bounded `vramorama` GPU Pilot Later):** Test positive isotropic scalar gates + Henrici commutator regularization ($\lambda_H \in \{0.04, 0.08\}$) on a matched 2-level vs 3-level post-training graft of `Nanbeige4.3-3B` (only after local GPU queue clears and fresh development root count clears `EvalMath ADD_FRESH_ROOTS`).
