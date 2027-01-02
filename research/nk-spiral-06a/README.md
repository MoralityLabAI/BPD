# NK-SPIRAL-06A — Platonic Cross-Model BPD Manifold Continuity Across Basil-1B, Nanbeige 4.3-3B, and Dory 1.0-4B

Companion chapter of the **Nietzsche's Key / Holonomy** and **BPD** research family testing whether structurally distinct looped transformer architectures — **Basil-1B** (`DUO` block-diffusion DiT, `P2 R5^4 C7`), **Nanbeige 4.3-3B** (2-loop GQA transformer, `R22x2`), and **Dory 1.0-4B** (nGPT hypersphere I-R-O looped transformer, `I8 R20x2 O8`) — share a **causally transferable Platonic concept manifold** under live sphere-preserving residual interventions on the AMD Ryzen AI XDNA2 NPU (`0.0 MiB` discrete GPU VRAM, `$0.00` paid compute).

## Headline Outcome

- **Verdict:** `ASYMMETRIC_PLATONIC_CAUSAL_CONTINUITY_STRONG_INTO_NGPT_MODERATE_INTO_NANBEIGE_NULL_INTO_BASIL` (see [VERDICT.md](VERDICT.md) and [REPORT.md](REPORT.md)).
- **Observational alignment (72 held-out test roots, train-only maps):** Strong and nearly symmetric across all 6 directed pairs (`CKA = 0.793–0.848`, `RSA = 0.661–0.806`; zero-refit transported concept decoding `53.5%–81.2%` vs `18.8%–21.9%` across 32 root-shuffled permutations).
- **Live sphere-preserving causal transfer (72 test roots, matched exact L2 chord dose via `DeliHookBus`):**
  - **Into Dory 1.0-4B (nGPT hypersphere, 8 nonlinear Output layers):** **`basil -> dory`** achieves `Delta_margin = +8.618` (**`100.3%`** of Dory's native within-model ceiling), `66.7%` flips (`100.0%` clean flips on `TEMP`, `91.7%` on `CAL`, `p = 4.18e-11` vs shuffled, `p = 1.55e-9` vs random); **`nanbeige -> dory`** achieves `Delta_margin = +8.544` (**`99.4%`** retention), `65.3%` flips (`100.0%` clean flips on `TEMP`, `91.7%` on `CAL`, `p = 8.06e-9` vs shuffled).
  - **Into Nanbeige 4.3-3B (6 nonlinear layers):** Moderate positive transfer (`basil -> nanbeige` `+1.467`, `99.7%` retention, `19.4%` flip vs `8.3%` shuffled / `4.2%` random, `p = 3.54e-3` vs shuffled, `p = 1.04e-6` vs random; `dory -> nanbeige` `+1.541`, `p = 3.75e-6` vs random).
  - **Into Basil-1B (`t=1.0`, 7 Coda layers):** Honest causal null on flip rate & vs controls (`+0.620–0.659`, `12.5%–16.7%` flip vs `19.4%` PCA nuisance / `16.9%` random) matching Basil's weak within-model ceiling (`+0.632`, `11.1%` flip).
  - **`ARITH` domain:** Honest causal failure across all 6 pairs (`0.0%–8.3%` flips) despite `97.9%–100.0%` baseline accuracy.
- **Unmodified `EvalMath preflight.py --strict --report` (`bc45006d`):** `0/15` `READY_FOR_REVIEW` (`15/15` `BLOCKED`; `confirmation_authorized = false`, `production_safety_claim = false`).

## Directory Contents

- [PREREGISTRATION.json](PREREGISTRATION.json) — frozen protocol, splits, models, controls, and EvalMath specification.
- [VERDICT.md](VERDICT.md) — concise executive verdict, 6-pair summary table, and EvalMath status.
- [REPORT.md](REPORT.md) — full methodology, observational geometry, live causal intervention results, domain breakdown, and honest null analysis.
- `src/` — reproducible scripts (`dataset.py`, `npu_extract.py`, `alignment_analysis.py`, `npu_intervene.py`, `evalmath_and_stats.py`, `make_plots.py`).
- `receipts/` — `elicitation_suite.json`, `stage1_observational_*.json`, `stage2_observational_alignment.json`, `stage3_causal_*.json`, `stage4_causal_stats_and_evalmath.json`, and `evalmath/*` (30 verbatim EvalMath files).
- `plots/` — deterministic SVGs ([fig1](plots/fig1_observational_geometry_and_controls.svg), [fig2](plots/fig2_live_causal_transfer_vs_controls.svg), [fig3](plots/fig3_domain_breakdown_and_evalmath.svg)).
- `tests/test_nk_spiral_06a.py` — automated verification test suite.
- `SHA256SUMS` — cryptographic manifest of all committed files.

## Verification Command

```bash
PYTHONDONTWRITEBYTECODE=1 pytest research/nk-spiral-06a/tests/test_nk_spiral_06a.py
```
