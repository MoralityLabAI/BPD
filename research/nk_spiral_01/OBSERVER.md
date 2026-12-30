# NK-SPIRAL-01 Implementable Observer Specification

**Study ID:** `NK-SPIRAL-01-FINITE-DIMENSIONAL-RECURRENT-REASONING-DYNAMICS`
**Purpose:** turn THEORY.md §1–§6 into a runnable observer for a frozen looped model's recurrent visits: chart/observer fitting, semiconjugacy testing, multi-visit certificate, attractor classification, verdict labels, abstention. CPU baseline; GPU only where a blocked measurement changes (not needed here).

---

## 1. Inputs (frozen model, calibration discipline)

- Visit stream `x_v ∈ R^{d_v}`, `v = 0..V` from the frozen looped model (no training, no checkpoint modification).
- Disjoint **calibration split** `cal` (charts, metrics, thresholds) vs **development** vs withheld **confirmation**; freeze charts and visit policy on `cal` (`NK-GDL-02` calibration rule).
- Semantic oracle: externally verified semantic transition `T : S → S` and target `s_target` (`BLC-21` Stagecraft quad contract style; `RESOLVE/PRESERVE_VALID/REINFORCE_WRONG/REGRESS` labels against canonical constraint states).
- Thresholds: `τ_sem` (certificate), `τ_OOD` (support envelope, 95th `cal` quantile of `d_{M,cal}`), `τ_margin` (posterior margin), horizon `V`, eps-ball `ε_attr = 1e-3`.

## 2. Chart fitting (per visit)

1. Metric `M_v = (Σ_v + λ_v I)^{-1}` regularized Mahalanobis fitted on `cal` visit-`v` states (NK-GDL-01 §2.1); contragredient dual form when `N_cal ≪ d_v`.
2. Admissible gauge group `G_v ≤ GL(d_v)` declared per visit; coordinate changes must transport metric covariantly `M'_v = (A_v^{-1})^⊤ M_v A_v^{-1}` and observer gauge-covariantly (THEORY.md Theorem 4 / Lean S7) — never silently retarget semantics.
3. Support envelope `K_v = {x : d_{M_v,cal}(x) ≤ τ_OOD}`; outside ⇒ `ABSTAIN_UNKNOWN` (NK-GDL-02).

## 3. Observer fitting: compressed coordinate maps `P_v`

- Default: visit-wise surjective `P_v : X_v → Y_v`, `k_v ≤ d_v`, rows orthonormalized in `M_v`.
- Selection options (R6): (a) **ordinary PCA** top-`k` of unweighted centered covariance; (b) **uniform** weighted covariance `w_v = 1/V`; (c) **stopped-Ω** `ω_v ∝ 2^{-|p_v|}`; (d) **ζ** `ζ_v ∝ (2^{|p_v|} + value(p_v))^{-1}` over finite prefix-free event codes `p_v` stopped at horizon `L` (Kraft ≤ 1), normalized on the finite support (TGR-OMEGA-13 §1 algebra; **flagged NEW hypothesis, not derived from uncomputable Ω or shtuka theory**).
- Freeze the scheme on `cal` before any development scoring; report the scheme with every verdict.

## 4. Semiconjugacy measurement (per visit)

Defect `δ_v = sup_{x ∈ K_v∩grid} ‖P_{v+1}(F_v(x)) − G_v(P_v(x))‖_{Y_{v+1}}` over a probe grid on the supported region; induced `G_v = P_{v+1}F_v P_v^{+}` on `im P_v` when semantic dynamics is not prescribed, else prescribed `T`. Exact criterion (THEORY.md Theorem 1/Corollary 1): check ker-chain residual `F_v(ker P_v) ⊆ ker P_{v+1}` numerically (`R1_kerchain_max_residual` style) — residual `≤ 1e-12` ⇒ exact up to float noise.

## 5. Multi-visit certificate (stopped horizon)

`TC(V) = Σ_{v=0}^{V-1} δ_v ∏_{j=v+1}^{V-1} L_j`, `L_j = Lip(G_j)` (linear: `σ_max(G_j)` in compressed metric). Verdict `APPROXIMATE_SEMANTICS` iff `TC(V) ≤ τ_sem`; else `ABSTAIN_UNKNOWN`. Under neutral irrational rotation `L_j = 1` ⇒ linear growth in `V`: stopped-horizon certification cannot bound infinite horizon — report `STOP_CONDITION` (THEORY.md Theorem 7). Chart-change gauge factor: re-express observers gauge-covariantly (defect invariant exactly); if observers kept in old coordinates, multiply certificate by `κ_g^{V}` worst case.

## 6. Attractor diagnostics (local eigenmodes)

Linearize `A_v = DF_v(x*_v)` at fixed-point chain; classify eigenmodes `λ = re^{iθ}`: inward spiral `r<1` (visit count to `ε_attr`-ball `⌈log(ε/‖x_0−x*‖)/log r⌉`), neutral rational periodic, irrational quasiperiodic abstain, outward/expansion unstable; real blocks likewise. Wrong-answer attractor: stable fixed point with `P(x_w) ≠ s_target` ⇒ `REINFORCE_WRONG` even at zero commutation defect (Lean S5/CE-W) — commutation gates alone never certify correctness; require separate semantic readout comparison.

## 7. Verdict labels

`RESOLVE` (`‖P_V x_V − s_target‖ ≤ τ_sem` within support), `PRESERVE_VALID` (valid ≠ target), `REINFORCE_WRONG` (stable wrong attractor), `REGRESS` (worsening vs earlier visit), `ABSTAIN_UNKNOWN` (outside support / nonconvergent within horizon / certificate exceeded). Report the four non-collapsed axes separately (counterfactual direction, rewrite invariance, factual preservation, calibration) per NK-GDL-01 Layer 3 — never one scalar.

## 8. Chart-change audit (invariant preservation)

Closed cycles: verify similarity `H' = g_0Hg_0^{-1}` numerically (trace powers equal ≤1e-12 for `m=1..d`) before trusting visit-varying gauges; open chains: report trace-power witnesses `m=1,2` (even powers can coincide — SYNTH R4) and conjugation repair attempt; if `open-chain not conjugate` (Lean S4c analogue) the chart change destroyed the invariant — downgrade cross-visit semantic claims.

## 9. Cost and environment

CPU-only numpy; per-visit `O(V · d^3)` fits; no GPU needed; deterministic seed receipts; zero cryptanalytic content; sealed cohorts untouched; `production_safety_claim = false`.
