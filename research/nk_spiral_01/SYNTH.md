# NK-SPIRAL-01 CPU Synthetic Experiment (deterministic, seed 20261230)

**Script:** [`src/nk_spiral_synth.py`](src/nk_spiral_synth.py) (CPU-only, numpy; `0.0 MiB` GPU VRAM; no network, no checkpoints, no sealed cohorts)
**Receipt:** [`receipts/nk_spiral_01_receipt.json`](receipts/nk_spiral_01_receipt.json) (`seed = 20261230`, script SHA-256 recorded inside)
**Reproduce:** `python research/nk_spiral_01/src/nk_spiral_synth.py`

Regimes R1–R6 map to THEORY.md §2–§6. All numbers below are from the receipt.

## R1 — exact semiconjugacy loop and multi-visit telescope (THEORY.md Theorem 3)

Random visit charts `X_v = R^8`, surjective observers `P_v : R^8 → R^4` (orthonormalized rows), random invertible semantic transitions `G_v`, visit maps `F_v = P_{v+1}^{+}G_vP_v` (exact by construction, `P_{v+1}P_{v+1}^{+} = I_4`).

| Check | Value |
| :--- | :--- |
| per-visit commutation defect max (200 probe points × 6 visits) | `2.66e-15` |
| multi-visit telescope error `‖P_6 F^{6:0}x_0 − G^{6:0}P_0x_0‖` | `3.77e-15` |
| ker-chain residual `F_v(ker P_v) ⊄ ker P_{v+1}` max | `3.79e-16` |

Exact semiconjugacy telescopes to machine precision; the kernel-chain criterion (THEORY.md Corollary 1) holds numerically.

## R2 — inward spirals and wrong-answer attractors (THEORY.md §4)

Spiral block `A = c·R(3/5,4/5)` (rational orthogonal rotation, exact isometry in Euclidean chart metric), fixed point `0`, semantic attractor `P(0) = 0`, target semantic `1` (wrong).

| Spiral | final norm after 300 visits | visit to `‖x‖<1e-3` | predicted `⌈log(ε/‖x_0‖)/log r⌉` | label |
| :--- | :--- | :--- | :--- | :--- |
| fast `c = 1/2` | `1.10e-90` | `12` | `12` | `REINFORCE_WRONG` |
| slow `c = 99/100` | `1.10e-1` | none within horizon | `768` | `NONCONVERGENT_WITHIN_HORIZON` |

The slow inward spiral needs ~768 visits to enter the `1e-3` ball (log-bound matches the visit-count formula exactly for the fast case); within a stopped horizon it looks nonconvergent while the attractor is already determined — chart observers must not label by horizon truncation alone.

## R3 — neutral rotations: periodic vs quasiperiodic nonconvergence

| Rotation | max orbit deviation from start (200 visits) | final settle step | label |
| :--- | :--- | :--- | :--- |
| rational `θ = π/2` (order 4) | `2.0` | `1.00` (periodic return) | `NONCONVERGENT_PERIODIC` |
| irrational `θ = atan(4/3)` (3-4-5) | `2.0` | `0.84` (never settles) | `NONCONVERGENT_QUASIPERIODIC_ABSTAIN` |

Quasiperiodic orbits never settle within horizon ⇒ observer abstains (`ABSTAIN_UNKNOWN`) rather than forcing a label (NK-GDL-02 abstention discipline).

## R4 — chart changes: closed preserves, open destroys (THEORY.md §5)

Two-visit cycle, transports `Φ_0 = diag(2,3)`, `Φ_1 = [[1,1],[0,1]]`, vertex gauges.

| Chain | trace-power diffs m=1..4 vs original holonomy | eigenvalues | verdict |
| :--- | :--- | :--- | :--- |
| closed `g_2 = g_0` | `0,0,0,0` (≤1e-15) | preserved | invariant survives chart change |
| open `g_2 = swap ≠ g_0` | `−4, 0, −16, 0` | `{−2,3}` vs `{2,3}` | invariant destroyed |

Cross-check with the Lean kernel witness **CE-O** (exact integers, `NKSpiral.open_chain_trace_defect`): `tr H' = −2 ≠ 5 = tr H`, `tr(H'^2) = 16 ≠ 13 = tr(H^2)` — receipt `R4_CE_O_*` matches the Lean `decide` values exactly. Note even powers `m=2,4` coincide here (`(−2)²+3² = 2²+3²`), so single-power gates are unreliable; the Lean theorem certifies `m=1` and `m=2` witnesses and `open_chain_not_conjugate`.

## R5 — approximate transport: cumulative bound vs measured (THEORY.md Theorem 5)

`V = 12` visits, `d = 6` rotation–contraction blocks, perturbation `ε = 1e-3` per visit map; induced `G_v = P_{v+1}F_vP_v^{+}`; bound `TC(V) = Σ_v δ_v ∏_{j>v} L_j`, `L_j = σ_max(G_j)`.

| Regime | max per-visit defect `δ_max` | bound `TC(V)` | measured `e_V` | slack `TC/e_V` | max `L` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| contraction (radii ≤ 0.7) | `2.09` | `3.26` | `1.45e-3` | `2257` (holds, pessimistic) | `0.577` |
| expansion (radii 1.2–1.6) | `5.33` | `347.1` | `93.3` | `3.72` (holds, tight) | `1.474` |

The bound holds in both regimes; contraction weights decay geometrically (bound loose because defects are worst-case over probes while the actual trajectory stays near the attractor), expansion amplifies (`κ^V` growth visible in `TC` vs flat defect sum).

## R6 — stopped Ω/ζ spectral event weighting vs uniform vs ordinary PCA (NEW hypothesis, THEORY.md §9)

`V = 24` visits, `d = 6`; semantic axis coordinate 4 with rare semantic events at visits `{1,9,16,20,23}`; strong rotation variance in coordinates 0–3; prefix-free event codes with lengths `{5,6,4,5,4,3,5,5,…}` (Kraft ≤ 1). Weights: stopped-Ω `ω_v ∝ 2^{-|p_v|}`, ζ `ζ_v ∝ (2^{|p_v|}+value(p_v))^{-1}` (denominator binary integer `1p`), uniform `1/V`, ordinary PCA unweighted covariance. Compressed coordinate map = top-2 eigenvector frame of the weighted covariance; measured commutation defect with induced `G` over random probes (including kernel components) and top-1 overlap with the semantic axis.

| scheme | commutation defect max | top-1 overlap semantic axis |
| :--- | :--- | :--- |
| stopped Ω | `0.4409` | `0.8406` |
| ζ | `0.4943` | `0.8476` |
| uniform | `0.5193` | `0.8335` |
| ordinary PCA | `0.5193` | `0.8335` |

In this seed the stopped-Ω weighting gives the lowest commutation defect (`0.4409` vs `0.5193` uniform/PCA, ≈15% lower) and ζ the best semantic-axis overlap among weighted schemes; ordinary PCA ties uniform (as expected: unweighted covariance on mean-centered data). **Caveat:** single deterministic seed, synthetic regime, small margins — exploratory only; the hypothesis remains explicitly **not** derived from uncomputable Ω or shtuka theory (THEORY.md §9).

## Environment & scope

- CPU-only numpy `1.x` (version in receipt), Python kernel venv, Windows x64; `0.0 MiB` GPU VRAM used; local RTX 5080 not needed (parent note: CPU baseline).
- No cryptanalytic content anywhere in this study.
