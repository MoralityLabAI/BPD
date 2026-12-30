# BAE-03: Sparse Coupled-Trajectory Observer Tournament & Looped-BAE vs Non-Looped-SAE Contrasts

Stacked cleanly on `research/bae02-qwen-observer-tournament@13e2df2dcf7b33b08c1814d07de5fa915332f71e` with zero edits to `bae02/` or any other directory in `MoralityLabAI/BPD`.

- **Verdict:** **`EXPLORATORY_AND_FRESH_LOCKED_CONFIRM_COMPLETE / NO_UNIVERSAL_WINNER / EVALMATH_PREFLIGHT_BLOCKED`**
- **Read first:** [VERDICT.md](VERDICT.md)
- **Pins:**
  - Basil `BAE-01` prior (read-only, confirmation cohort untouched): `da63520fbf4af789da38ca18f725269663fd3712`
  - `BAE-02` Qwen parent: `13e2df2dcf7b33b08c1814d07de5fa915332f71e`
  - `POSITRON-02`: `be90b2fb10050a9a1693ae4078c79274c176976d`
  - `EvalMath` `MAM-02`: `dc5a0d28b731c2d25cfff02d5b08ec0062767577`
  - Unmodified `evalmath_preflight.py` blob SHA-1: `bc45006d675378ab963aae42dd3270939e25e150`
- **No diffusion clock** is invented for autoregressive `Qwen3.5-0.8B` (strictly recurrent visit `r in {0,1,2,3}`).
- **Base model edits:** `base_weight_updates = 0` (`weights_sha256_before == weights_sha256_after` on all 3 arms across every run).

## Contents
- `PREREGISTRATION.json` — preregistered work packages, disjoint seed bands, preserved floors
- `stage1_qwen_geometry.py` — Basil-01-style kurtosis/Hoyer/rank/redundancy diagnostics on Qwen
- `sct_observers.py` — bit-exact `fp16 + uint16` `256/512 B` codecs, `h_hat = mu + U z + D s` hybrid, trace-normalized Gramian factor
- `run_sct_tournament.py` — two-phase `--phase lock` (`LOCKED_PREREG_BEFORE_CONFIRM.json`, SHA `04827d34...`) and `--phase confirm` (`36` fresh roots / `72` plays, live full-vocab `TV`)
- `sct_equal_horizon_check.py` — `256 B` 3-fold CV at exact equal horizons `[19,27,31,35]` and `[11,15,19,35]`
- `fresh_confirm_cohort.py` — fresh confirmation generator (`970001..970060`, `0` overlap)
- `bae03_observers.py` & `run_bae03_suite.py` — Phase A `15`-variant fair-budget / `2×` / `4×` scaling + `LoopedGatedBAE` / `LoopedBidirBAE` + `alt_depth36` CV + `MAM-02` + unmodified `evalmath_preflight.py`
- `live_interventions_3050.py` — `WP3` live residual-stream splice (`3A`) and counterfactual top-`k` swap patching (`3B`)
- `implicit_conflict_cohort.py`, `extract_implicit_3050.py`, `analyze_implicit_and_ood.py` — zero-cue implicit conflict cohort (`960001..960060`) & cross-cohort OOD comparison
- `receipts/`, `test_bae03.py`, `generate_manifest.py`, `SHA256SUMS.txt`
