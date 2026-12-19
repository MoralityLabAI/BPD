# BPD-CYBORG-03: Unlabeled Per-Visit 24D I/O Interface Calibration of the Frozen 4-State FSM on Disjoint Fresh Tied Roots

Follow-up stacked strictly on `BPD-CYBORG-02` (`#430`, commit `95f0a13f99472a93e67cb017aed77359bc36e8f6`) and `BPD-CYBORG-01` (`#428`, commit `d02a4a3d86b925e88168e59e073092e4202b703d`), kept completely separate from untied 8D studies (`#427` / `#429`).

## Question
`BPD-CYBORG-02` (`#430`) showed that output-only calibration (`96` ints) sweeps Visit 2 (`100.00%`) but fails at Visit 3 (`57.71%` vs `60.11%` shared) due to two independent bottlenecks: `H_2 ≠ H_3` readout-frame shift and Visit-3 2D input-slice (`H_2[3][0:2]`) shrinkage.

In `BPD-CYBORG-03`, we keep the **48 transition rules** and **8 Visit-1 2D centroids** from `#428` 100% frozen, keep every target model and its native readout head 100% frozen, and fit a tiny per-root **unlabeled 24D I/O interface** (`192` ints total: `P_v2` [`4 × 24`] reused as both Visit-2 output prototypes and Visit-3 24D input centroids, plus chained `P_v3` [`4 × 24`] Visit-3 output prototypes) strictly on `N_cal = 16` disjoint `TRANSPORT_FIT_OPS` prefixes (`0` `DEV_OPS`, `0` oracle labels, `0` readout-head queries). We evaluate on a **brand-new disjoint cohort of `n = 64` fresh tied 3-visit roots (`seeds = [401..464]`)**, paired with **two mathematically non-isomorphic wrong-rule controls** given the identical unlabeled calibration.

## Verdict
**`QUALIFIED_REUSABLE_ALGORITHM_WITH_MODEL_SPECIFIC_24D_IO_INTERFACE`** — **ALL FIVE PREREGISTERED GATES (`R1–R5`) CLEARED** on the disjoint `n = 64` fresh tied cohort (`full ITT`, `0` roots dropped, `heldout_sealed = false`, `confirmation_authorized = false`).

- **Visit 2 (`full_bundle_24d`, `0%` complement leakage):** `fsm_cal_24d_io_n16` = **`99.02%`** (`63/64` at `100.0%`, `rst_sim = 100.00%`, `rst_c2w = 0.00%`) vs `81.59%` shared (`+17.43 pp`, Holm `p = 2.33e-10`), `7.28%` max non-isomorphic wrong-rules (`+91.75 pp`, Holm `p = 3.25e-19`), and `98.14%` intact (`+0.88 pp`).
- **Visit 3 Direct (`full_bundle_24d`, `0%` complement leakage):** `fsm_cal_24d_io_n16` = **`96.78%`** (`48/64` at `100%`, `60/64 >= 90%`, `rst_sim = 100.00%`, `rst_c2w = 0.00%`) vs `66.31%` shared (`+30.47 pp`, Holm `p = 5.70e-11`), `52.39%` `#430` output-only (`+44.38 pp`, Holm `p = 5.70e-11`), and **`0.00%`** max non-isomorphic wrong-rules (`+96.78 pp`, Holm `p = 5.42e-19`). Rescued **`40/42` (`95.24%`)** of Visit-3 shared failures to `>= 90%`. At `N_cal = 32`: `98.24%` (`0/64` zeros, beating `intact`).
- **Simultaneous Visit-2 + Visit-3 replacement (`fsm_both_v2_v3_n16`, 2/3 of transformer deleted):** **`98.44%`** (`63/64` exact `100.0%`, `rst_sim = 100.00%`, beating `98.14%` intact) with **`2.664×`** amortized CPU E2E speedup at `N = 1,000` (break-even `27` traj)!
- **End-to-end cost (including 48-block calibration AND 24D Visit-3 encoder, `R5` PASS):** CPU exact-integer `25.81 ms` one-time calibration, break-even `54` traj (V2 & V3), **`1.430×` (V2) / `1.438×` (V3)** amortized at `N = 1,000`; RTX 5080 batched (`B = 4096`) **`2.648×`** single-step speedup (`10`-batch break-even).
- **Pinned `EvalMath@64108859 --report --strict` (`R6`):** Raw exit code **`2`** (`heldout_sealed = false`, `confirmation_authorized = false`); `sham_quantile_uncalibrated` cleared on all 7 contrasts (`n = 64 >= 59`), and **4/7 core mechanism-vs-control contrasts reached `SEAL_FRESH_CONFIRMATION`** (`approx_worlds_for_80pct_power = 7`, only `heldout_unsealed` remaining).

See [RESULTS.md](RESULTS.md) and [PROTOCOL.md](PROTOCOL.md) for full tables, outlier inspection, EvalMath receipts, and the next decision.

## Reproducibility Commands

```bash
# 1. Hygiene, non-isomorphism, zero-leakage & smoke tests (CPU, ~3s)
python -m unittest discover -s research/bpd-cyborg-03/tests -v

# 2. Bit-exact CPU deterministic replay over all 64 saved fresh + 12 exposed models
python research/bpd-cyborg-03/verify_bundle.py --replay

# 3. Verify LF-canonical SHA-256 manifest
python research/bpd-cyborg-03/verify_bundle.py --verify-manifest

# 4. Pinned EvalMath preflight (--report --strict; raw strict exit code 2)
python research/bpd-cyborg-03/run_preflight.py
```
