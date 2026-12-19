# BPD-CYBORG-02: Output-Encoding Calibration of the Frozen 4-State FSM on Fresh Tied Roots

Follow-up strictly on the **tied-model lead** in `BPD-CYBORG-01` (PR `#428`, commit `d02a4a3d86b925e88168e59e073092e4202b703d`), kept separate from untied 8D studies (`#427` / `#429`).

## Question
Freeze the 4-state transition rules (`48/48` exact rules) and 2D input centroids (`8` ints) from `BPD-CYBORG-01` (`results/fitted_artifacts/tied_artifacts.json`), keep the native model and native readout head 100% frozen, and calibrate **only the `4 × 24 = 96`-int output encoding** per root from a tiny bank of strictly disjoint, unlabeled `TRANSPORT_FIT_OPS` prefixes (`N_cal ∈ {8, 16, 32}`, zero `DEV_OPS`, zero oracle labels, zero readout-head queries). Does output-only calibration rescue both Visit 2 and Visit 3 full-24D replacement (`0%` complement leakage) on `n = 64` fresh independent tied 3-visit roots (`seeds = [301..364]`)?

## Verdict
**`NOT_QUALIFIED_SEE_FAILED_GATES`** (`Q1–Q4` FAIL, `Q5` PASS, `EvalMath --strict` exit `2`, `heldout_sealed = false`, `confirmation_authorized = false`).

- **Visit 2 (full 24D replacement):** Complete success — `fsm_cal_proto_v2_n16` reaches **`100.00%` (`64/64` fresh roots)** vs `84.77%` shared (`+15.23 pp`, `27/27` Visit-2 failures rescued, Holm `p = 2.98e-8`, `rst_sim = 100.00%`, `rst_c2w = 0.00%`), even beating intact native accuracy (`99.02%`, `+0.98 pp`).
- **Visit 3 (full 24D replacement):** Decisive failure — `fsm_cal_proto_v2_n16` scores **`57.71%`** vs `60.11%` shared (`-2.39 pp`, `17/64` roots degraded, `18/64` exact zeros vs `5/64`, rescue rate `3/44 = 6.82%`, `rst_sim` drops `96.88% -> 78.12%`).
- **Why Visit 3 failed (post-hoc mechanistic diagnosis):** Two independent bottlenecks that a single Visit-2 output encoding cannot resolve: (1) `H_2` and `H_3` occupy different readout frames on drifted roots (`head 4/4` drops `59/64 -> 46/64` under `cal_v2_n16`), and (2) `LVMI-02`'s `v1_causal_iit` pins `H_1[3][0:2]` (`100.0%` separable) but not `H_2[3][0:2]` (`66.99%` mean accuracy; `50/64` fresh roots shrink `H_2[3][0:2]` and route state into the remaining 22 persistent dims). A read-only post-hoc check using **24D unlabeled I/O interface calibration** (frozen 48 rules, zero labels, zero head queries) lifts Visit 3 to `95.65%` (`0/64` zeros, `rst_sim = 100.00%`).
- **End-to-end cost (including calibration):** Passes `Q5` — `9.29 ms` CPU calibration, break-even at `42` (V2) / `32` (V3) trajectories, `1.39×` (V2) / `1.57×` (V3) amortized speedup at `N = 1,000`; `2.64×` batched single-step GPU speedup (`B = 4096`, `8`-batch break-even).

See [RESULTS.md](RESULTS.md) and [PROTOCOL.md](PROTOCOL.md) for complete tables, failure decompositions, EvalMath receipts, and the next experiment decision.

## Reproducibility Commands

```bash
# 1. Unit & hygiene tests (CPU, <1s)
python -m unittest discover -s research/bpd-cyborg-02/tests -v

# 2. Full evaluation replay from saved fresh tied models (CPU, bit-exact)
python research/bpd-cyborg-02/verify_bundle.py --replay

# 3. Verify LF-canonical SHA-256 manifest
python research/bpd-cyborg-02/verify_bundle.py --verify-manifest

# 4. Pinned EvalMath preflight (--report --strict; expected exit code 1 because EvalMath strict exits 2)
python research/bpd-cyborg-02/run_preflight.py
```

## Directory Layout
- `PROTOCOL.md`, `REGISTRATION.json`: Frozen pre-readout preregistration (committed at `ce446d5b`).
- `calibration.py`, `run_cyborg02.py`, `run_preflight.py`, `verify_bundle.py`, `tests/test_cyborg02.py`: Frozen implementation & hygiene tests (committed at `bd21729d` prior to readout).
- `results/ANALYSIS.json`: Aggregate fresh (`n = 64`), exposed `#428` diagnostic (`n = 12`), E2E cost benchmark, and gate verdict.
- `results/fresh_evaluation.json`, `results/exposed_cyborg01_diagnostic.json`: Full per-root records.
- `results/fresh_tied_models/seed_{301..364}/model.json`: All 64 exact-integer fresh tied 3-visit checkpoints (`0`-mismatch parity verified).
- `results/preflight/`: Pinned `MoralityLabAI/EvalMath@64108859` strict receipts.
- `SHA256SUMS.json`: LF-canonical SHA-256 digest of every shareable artifact in the bundle.
