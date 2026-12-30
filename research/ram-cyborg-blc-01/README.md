# RAM-CYBORG-BLC-01: Cross-Reference Synthesis & Unified Support-Mismatch / Gated Cyborg Pilot

**Verdict:** **`PARTIAL_PASS_5_OF_6_GATES (STRONG_DISCRETE_REPAIR_AT_BOTH_VISITS / VORONOI_FALSE_CONSISTENCY_BOUNDARY_EXPOSED)`** (`G1, G2, G3, G5, G6 PASS`; `G4` missed solely on full-range Spearman `rho` = `0.5756 / 0.5972` vs frozen `0.6000` due to the inverted-U Voronoi false-consistency turnover at `sigma = 48..64`, zero post-readout retuning).

- **Evidence tier:** `exposed_development_unified_pilot` (`heldout_sealed = false`, `confirmation_authorized = false`, `n = 12` primary `tied/v1_causal_iit` + `12 untied/v1_causal_iit` + `12 tied/task_only` = **`36` saved LVMI-02 development roots `[101..112]`**, full ITT, `0` dropped, `0` new models trained, `0 MiB` GPU VRAM, `0` sealed confirmation cohorts touched).
- **Stacked base:** `origin/research/bpd-cyborg-04-confirmation` (`04ec618e15ba1bd34c34b2163f38f6f48110ba43`), zero edits outside `research/ram-cyborg-blc-01/`.
- **Pre-readout commit chain:**
  - Commit 1 — Preregistration (`PROTOCOL.md`, `REGISTRATION.json`), `22/22` git-verified [`CROSS_REFERENCE.md`](CROSS_REFERENCE.md), and fit-only gate calibration (`transport_fit [10..17]`): `a642cea4`
  - Commit 2 — Frozen exact-integer runner, analysis/EvalMath script, replay verifier, and `8/8` passing pre-readout tests: `19e33f1c`

## Key Takeaways

1. **Programmatically verified `RAM-BPD` × `BPD-CYBORG` × `BLC` synthesis ([`CROSS_REFERENCE.md`](CROSS_REFERENCE.md)):** `22/22` commit SHAs and artifact blobs across `RAM-BPD-01..04`, `LVMI-02`, `BPD-CYBORG-01..04 / SCALE / SCALE-CONF`, `BLC-09B / 14 / 15 / 16 / 17 / 23 / 24`, and `CENTIPEDE-BLC-BAE-01` verified in [`results/cross_reference_audit.json`](results/cross_reference_audit.json).
2. **`RAM-03/04` support-mismatch repair on real frozen 3-visit TRMs (`0%` complement flow, `sigma = 32`):**
   - **Visit 2:** `intact_noisy = 5.21%` → **`cyborg_cal_24d_io = 78.65%`** (**`+73.44 pp`**, `12/12` roots positive, Holm `p = 0.001465`, `rst_sim = 100.00%`); beats continuous `tiny_mlp_h16` (`34.64%`) by **`+44.01 pp`**, non-isomorphic wrong rules (`7.29%`) by **`+71.35 pp`**, and exact-$L_2^2$-matched shams (`1.56%`) by **`+77.08 pp`**.
   - **Visit 3:** `intact_noisy = 3.91%` → **`cyborg_cal_24d_io = 87.24%`** (**`+83.33 pp`**, `12/12` roots positive, Holm `p = 0.001465`, `rst_sim = 100.00%`); beats `tiny_mlp_h16` (`22.14%`) by **`+65.10 pp`**, wrong rules (`0.00%`) and exact-$L_2^2$-matched shams (`0.00%`) by **`+87.24 pp`**.
3. **`BLC-15/16/17` gold-free conditional gate (`vc_gated_cyborg`) & structural boundaries:**
   - Thresholds fit strictly on `transport_fit [10..17]` (`tau_v2 = 0.592952`, `tau_v3 = 0.462625`, zero dev peeking, zero oracle labels, zero readout-head queries).
   - Preserves clean accuracy at `sigma = 0` (`95.83%` V2 / `98.96%` V3; clean-to-wrong `3.91%` / `0.26%`), AND protects structurally mismatched negative comparators at `sigma = 0` where unconditional splicing collapses (`untied`: `16.67% → 65.10%` V2, `0.00% → 61.98%` V3; `task_only`: `26.30% → 72.66%` V2, `38.02% → 73.18%` V3).
   - Honestly exposes **both** boundaries: (i) a sub-nuisance blind spot at `sigma = 8, 16` where isotropic noise sits inside the clean `DEV`-vs-`FIT` nuisance envelope, and (ii) a high-noise Voronoi **geometric false-consistency** cliff at `sigma = 48, 64` ($\Delta_{\text{FC}}^{\text{splice}} = 30.5\text{–}37.0\%$ at exact $V_{\text{exc}}(\text{post}) = 0$), which turns `repair_gain` into an inverted-U and causes `G4` to miss `mean_spearman_rho >= 0.60` (`0.5756 / 0.5972`).
4. **`BLC-15` Theorem 4 cold vs amortized CPU break-even:** One-time `48`-block calibration (`38.89 ms`) makes cold `Q = 1` slower (`0.0215×` V2 stage / `0.0122×` V3 stage), breaking even at **`Q* = 92`** (V2) / **`Q* = 89`** (V3) and reaching **`1.839×`** (V2+V3+head) and **`6.542×`** (V3+head) at `Q = 1,000`.
5. **Pinned `EvalMath@64108859 --report --strict`:** `8/8` contrasts report `PILOT_SIGNAL_ABOVE_FLOOR`, `verdict = CALIBRATE_SHAMS`, `statistical_gate = BLOCKED`, `confirmation_authorized = false`, raw exit code **`2`** preserved verbatim (`n = 12 < 59` sham-calibration minimum, `heldout_unsealed`).

## Reproduction

```bash
python -B research/ram-cyborg-blc-01/verify_crossref.py --allow-missing-sibling-refs
python -B -m unittest discover -s research/ram-cyborg-blc-01/tests -v
python -B research/ram-cyborg-blc-01/verify_bundle.py --replay
python -B research/ram-cyborg-blc-01/analyze_and_preflight.py  # raw EvalMath strict exit code = 2
```

See [`CROSS_REFERENCE.md`](CROSS_REFERENCE.md), [`PROTOCOL.md`](PROTOCOL.md), [`REGISTRATION.json`](REGISTRATION.json), and [`RESULTS.md`](RESULTS.md).
