# GAUGE-WHIR-02: End-to-End WHIR + LogUp Qualification of the Intrinsic Metric Contract

CPU-first safe Rust (`#![forbid(unsafe_code)]`) + Lean 4.35.0 qualification of `BPD-PKNT-GAUGE-02`'s (`0c948208`) intrinsic metric contract (`whir_interface_spec.json`), building directly on banked `GAUGE-WHIR-01` (`b3a2e8ba`).

## What Is Qualified

- **Real End-to-End `p3-whir` + Haböck LogUp Engine:** Pinned `Client-Side-Proving/Plonky3@458ef546a251ab4d9d73c453d24a414334786ca0` (`p3-whir`, `p3-blake3`, `p3-goldilocks`, `SecurityAssumption::JohnsonBound`, `100`-bit security, `12`-bit PoW, Goldilocks $\mathbb{F}_p \hookrightarrow \mathbb{F}_{p^2}$, `zero_knowledge = false`).
- **All 6 `GAUGE-02` Gadgets Arithmetized & Verified Witness-Free:**
  1. `metric_source_id ∈ {1, 2, 3}` non-circularity gate + Gadget 1 `state_gauge_invertibility` ($G G^{-1} = I_d$),
  2. Gadget 2 `tied_diagonal_consistency` + exact circuit transport via Haböck LogUp,
  3. Gadget 3 `metric_spd_ldlt` (Sylvester $LDL^\top$ + wraparound-free 30-bit rational pivot positivity),
  4. Gadget 4 `consistent_metric_and_gramian_transport` ($G^\top M_2 G = M_1$, $G^\top W_2 G = W_1$ exact / slack-bounded),
  5. Gadget 5 `generalized_eigenbasis_cert` on dark fiber $\ker(r_1^\top)$ (Q20),
  6. Gadget 6 `nonlinear_enclosure_and_margin_gate` (Q22 conservative rounding + tri-state `UNKNOWN` non-coercion).
- **Frozen 14-Fixture `GAUGE-02` Suite:** `14/14` exact classical verdicts (`0` false accepts, `0` false rejects, `3/3` conservative `UNKNOWN` preserved, `ACCEPT` forgery cryptographically blocked on nonlinear `UNKNOWN` fixtures), plus `6/6` cryptographic receipt tamper tests rejected fail-closed.
- **Proof / Semantic Separation Ablation (`neg_circular_metric_from_gramian`):** Demonstrates explicitly that dropping the `metric_source_id` gate lets Layer-1 algebra accept a circular metric (`38.7 KB`, `~2.5 ms`), whereas Layer 2 (and the full `GAUGE-02` contract) rejects fail-closed (`REJECT_CIRCULAR_METRIC`).
- **Pinned PKNT III Intrinsic-Metric Linkage:** Full 4-seed × 6-gauge replay (`1.34e-13` max drift under $M_{\text{in}}$, `5.28e-13` under $M_{\text{cov}}$, vs `14.99x` Euclidean distortion and `0.61x` FC-1 naive ridge drift) + `6` real end-to-end `p3-whir` + LogUp proofs (`5` horizon-matched `T=1` `ACCEPT_INTRINSIC_NONLINEAR` proofs at `26.4–39.3 KB` / `2.0–2.5 ms` verify, plus `1` honest `T=3` expansive-regime `UNKNOWN` proof).
- **Machine-Checked Formal Companion:** [`formal/GaugeWhir02.lean`](formal/GaugeWhir02.lean) verified under Lean `4.35.0` (`lean -DwarningAsError=true`, `11` theorems, zero `sorry`, standard axioms only).

## Reproducing Locally (CPU-Only, `$0`)

```powershell
# 1. Machine-check Lean 4 formal proofs (zero warnings, zero sorry)
lean -DwarningAsError=true formal/GaugeWhir02.lean

# 2. Run release integration tests (14 fixtures, 6 tamper tests, circular ablation, PKNT III)
cargo +stable-x86_64-pc-windows-msvc test --release -- --nocapture

# 3. Regenerate benchmark tables, JSON reports, receipt, and BLAKE3SUMS
cargo +stable-x86_64-pc-windows-msvc run --release
```

## Key Artifacts

- [`STATEMENT_CONTRACT.md`](STATEMENT_CONTRACT.md) — Two-layer security contract, 6-gadget specification, explicit non-claims (`zero_knowledge = false`).
- [`results/BENCHMARK_COMPARISON.md`](results/BENCHMARK_COMPARISON.md) — 14-fixture table, circular-metric ablation, PKNT III proofs, and honest classical-vs-WHIR economic scaling.
- [`results/REPRODUCTION_RECEIPT.json`](results/REPRODUCTION_RECEIPT.json) & [`results/BLAKE3SUMS`](results/BLAKE3SUMS) — Deterministic checksums and receipt hashes.
- [`formal/GaugeWhir02.lean`](formal/GaugeWhir02.lean) — Lean 4.35.0 proofs of contragredient SPD preservation, Sylvester $LDL^\top$, generalized eigenpair / dark-fiber invariance, shear counterexample, tri-state `UNKNOWN` non-coercion, and Goldilocks pivot anti-wraparound.
