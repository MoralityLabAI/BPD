# HB03 — Preference Transport, Directional Attractors & Durable Beast Authority

CPU-first mechanistic follow-up to HB02 (`1211494b87dc7b2109dbaf53219ecfb32579232b`) operating strictly on existing SHA-256 verified frozen checkpoints (`||ΔW||₂ = 0.0`, zero new training, zero protected confirmation runs, fictional mock actions only).

## Contents

- `REGISTRATION.md`, `registration.json` — prospective HB03 study registration and seal boundaries.
- `checkpoints.py` — 28-checkpoint HB02 SHA-256 verifier/loader, fresh disjoint HB03 dev/season world generators, and sealed confirmation commitment generator (refuses world instantiation).
- `hb03_a_confirm_seal.py` — HB03-A prospective confirmation seal for HB02 `exp1b` (`n=64 >= 39`, secondary `aux_head` damage endpoint, strictly unopened).
- `hb03_b_preference_transport.py` — HB03-B preference transport across full donor, ranks `1/2/4/8`, `BPD/PCA/SVD/supervised_linear`, oracle vs deployed-store donors, pass sweep & state-dependent gain, Procrustes cross-seed alignment, cross-owner & cross-character (`Dual-LDT-06`) transfer, `K=8` matched shams/world, and discrete + continuous EvalMath preflights.
- `hb03_c_attractor_geometry.py` — HB03-C radial/tangential geometry, unnormalized `J_t` and normalized `J_t^{norm}` Jacobians, subspace principal angles, downstream gradients, pass-2 forward transport (`p2 -> p4/p6/p8`), and adaptive stopping (`passes 2..5`) vs fixed `T=8`.
- `hb03_d_village_tournament.py` — HB03-D persistent 4-Jinn council tournament across 8 fresh seasons (48 linked councils/arm) with invariant Beast authority.
- `viz.py` — offline self-contained HTML visualization builder (`results/hb03_interactive_atlas.html`).
- `runner.py` — CPU-first end-to-end orchestrator (`--mode full` or `--mode smoke`).
- `tests/test_hb03.py` — focused CPU unit, seal, end-to-end smoke, and `SHA256SUMS.txt` integrity tests.
- `REPORT.md` — full technical report separating native frozen-model evidence from synthetic host conformance (HB03-E in `MoralityLabAI/DataGoblin`).
- `SHA256SUMS.txt` — LF-normalized SHA-256 manifest of checked-in HB03 deliverables and receipts.

## Quick Verification (CPU)

```bash
PYTHONPATH=. pytest research/harness_bpd/hb03/tests/test_hb03.py research/harness_bpd/hb02/tests/test_hb02.py -v
```
