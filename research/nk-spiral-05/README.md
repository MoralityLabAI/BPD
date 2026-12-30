# NK-SPIRAL-05 — Selective Extra EBR/Loop Control via Frozen `NK_WBS_1d` Witness on Fresh Nanbeige 4.3-3B Roots

Tests **active inference control** (not offline prediction): on **108 brand-new disjoint fresh Stagecraft roots (`432` plays)** executed on AMD Ryzen AI XDNA2 NPU (`0.0 MiB` discrete GPU VRAM, `cuda_initialized = false`), the unmodified frozen `NK_WBS_1d(L40)` scalar witness from `NK-SPIRAL-03` decides pre-terminally whether to spend an extra Riemannian EBR loop pass (`+0.50` standard 2-pass forwards) versus matched fixed-budget random routing, terminal & Pass-0 confidence routers, 32 frozen shuffled-witness routers, and an unguided native 3rd-loop (`loop3`) negative control.

## Key Results

- **Verdict (`receipts/nk_spiral_05_verdict.json`):** `SELECTIVE_EBR_CONTROL_BEATS_FIXED_BUDGET_AND_CONFIDENCE_ID_AND_OOD` (`confirmation_authorized = false`, `production_safety_claim = false`, `0` sealed reserve reads, `432/432` strict 4-stage monotonic causal order).
- **Fresh In-Distribution (`64` fresh `N1–N4` roots, `256` plays; `base2 = 64.45%`, Always-On EBR = `98.83%`):**
  - Frozen `L40 cal50` (`35.55%` budget = `+0.178` extra full fwds/play): **`94.14%`** solve rate (**`1.670`** solves/extra full fwd; **`92.12%`** valid untouched), beating matched Fixed-Budget Random (`76.67%`, `0.688` solves/fwd, `+17.47 pp`, `53W/7L`) and `Terminal_Conf` (`80.47%`, `0.901` solves/fwd, `+13.67 pp`, `31W/3L`, `p = 7.7e-7`).
  - Frozen `L40 cov70` (`48.83%` budget): **`98.83%`** (100% of Always-On EBR at `< 50%` extra compute, `24W/0L` vs `Terminal_Conf`).
- **Fresh Zero-Shot Unseen-Regime `N4` OOD (`60` fresh `N4` roots, `240` plays; ZERO `N4` training in witness OR EBR; `base2 = 66.25%`, Always-On `ebr_ood` = `91.25%`):**
  - Frozen `L40 cal50` (`43.75%` budget = `+0.219` extra full fwds/play): **`88.75%`** solve rate (**`1.029`** solves/extra full fwd), beating matched Fixed-Budget Random (`77.19%`, `0.500` solves/fwd, `+11.56 pp`, `47W/2L`) and `Terminal_Conf` (`78.33%`, `0.552` solves/fwd, `+10.42 pp`, `25W/0L`, `p = 6.0e-8`). At `10%` budget (`k=24`), `Terminal_Conf` gets `0.000` solves/fwd vs `1.083` for `NK_WBS_1d(L40)`.
- **Live Wall-Clock Speedup (Batch 0, XDNA2 NPU):** `5/16` routed plays execute EBR replay in **`5.562 s`** vs **`15.812 s`** full batch (**`2.843×` faster**, `64.83%` EBR time saved).
- **Native `loop3` Negative Control (`64` fresh plays):** Collapses **`62.50% → 0.00%`** (`-1.250` solves/extra full fwd, `0` fixed / `40` regressed).
- **Honest Boundaries:** `L21` Pass-0 remains weak in OOD (`+1.25 pp` at frozen `cal50`, `-8.33 pp` behind `L40` at matched `k` — no large early-exit savings claimed); `EvalMath --strict` (`bc45006d`) returns `0/12` `READY_FOR_REVIEW` due to 4-play single-root sham quantization (`floor = 0.367–0.391 >` always-on ceiling).

## Files

- [VERDICT.md](VERDICT.md) — Executive verdict, tables, and honest limitations
- [REPORT.md](REPORT.md) — Full experimental methodology, matched-budget sweeps, plots, and EvalMath audit
- [PREREGISTRATION.json](PREREGISTRATION.json) — Locked experiment specification
- [receipts/nk_spiral_05_verdict.json](receipts/nk_spiral_05_verdict.json) — Machine-readable verdict receipt
- [receipts/nk_spiral_05_control_evaluation.json](receipts/nk_spiral_05_control_evaluation.json) — Full matched-budget & paired-test evaluation receipt
- [plots/](plots/) — Deterministic SVG figures (`fig1`, `fig2`, `fig3`)
- [tests/test_nk_spiral_05.py](tests/test_nk_spiral_05.py) — 5-test cryptographic causality, zero-leak, and `SHA256SUMS` verification suite

## Verification

```bash
python tests/test_nk_spiral_05.py
```
