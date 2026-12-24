# GAUGE-WHIR-03 — Certified Metric Provenance

CPU-only safe Rust (`#![forbid(unsafe_code)]`) + Lean 4.35.0 implementation certifying intrinsic-metric **provenance** on frozen learned recurrent models (`BPD-PKNT-GAUGE-03` Cohort B: 16 `d = 8` GRU & TanhRNN checkpoints + readout-blind `RevReg2Track` sealed splits), comparing **Regime 1 (Independent Replay)**, **Regime 2 (RFC 8032 Ed25519 Signed Receipts)**, and **Regime 3 (Two-Phase Amortized `p3-whir` + Haböck LogUp)**.

- **Full Report & Economic Decision:** [`REPORT.md`](REPORT.md)
- **Formal Provenance Contract:** [`PROVENANCE_CONTRACT.md`](PROVENANCE_CONTRACT.md)
- **Lean 4.35.0 Machine-Checked Proofs (12 theorems, zero `sorry`):** [`formal/GaugeWhir03.lean`](formal/GaugeWhir03.lean)
- **Three-Regime Amortization Benchmark:** [`results/BENCHMARK_AND_ECONOMIC_DECISION.md`](results/BENCHMARK_AND_ECONOMIC_DECISION.md)
- **Reproduction Receipt & Integrity Digests:** [`results/REPRODUCTION_RECEIPT.json`](results/REPRODUCTION_RECEIPT.json), [`results/BLAKE3SUMS`](results/BLAKE3SUMS)

## Key Measured Results
- **Rust-vs-Python Implementation Agreement:** `96/96` model-visit cells (`16` checkpoints × `6` visits, `16/16` Visit-1 natural rank `4/8`, `max |Δd_eff_pr| = 4.95e-5`, `max rel Δcond_supp = 7.66e-5`).
- **Statement-Contract Vectors:** `17/17` exact matches vs. frozen `whir_02_vectors_results.json`, `5/5` WHIR Phase B proved & verified, `3/3` `UNKNOWN → ACCEPT` forges blocked.
- **Learned-Model Qualification:** `8/8` scenarios (rank-4 Visit 1 quotient `ACCEPT`, strict full-space `UNKNOWN`, null-space leakage `UNKNOWN`, Visit 3 full-rank `ACCEPT`, multi-step Taylor/Weyl `UNKNOWN`, covariant blend `α=0.05`, and Axis-4 `TanhRNN` behavioral-separation witnesses) with 100% 3-regime agreement and `4/4` `UNKNOWN` `ACCEPT`-forges blocked.
- **Malformed & Tampered Receipts:** `10/10` rejected fail-closed across Phase A/B WHIR and Ed25519.
- **Amortized Cost (`gru_s00` V1/V3, `Q=1..64`):** Phase A `73.8–74.9 KB` (`48.7–51.4 ms` prove / `13.8–14.5 ms` verify); Phase B `58.7–58.8 KB/q` (`40.3–41.9 ms` prove / `12.5–14.4 ms` verify); Replay `16.5–19.6 ms` cal + `1.34–1.69 ms/q`; Ed25519 `0.20–0.24 ms/q` verify, `1.56 KB/q` (signature only).

## Reproducing From Scratch (CPU-Only)

```powershell
# 1. Run Rust integration tests (implementation agreement, 17 vectors, learned 3-regime, 10 tamper cases)
cargo test --release

# 2. Run full audit + Q=1..64 amortization benchmark and regenerate results/
cargo run --release

# 3. Machine-check all 12 Lean 4.35 theorems with warnings-as-errors
lean -DwarningAsError=true formal/GaugeWhir03.lean
```

## Non-Claims
- **`zero_knowledge = false`:** `p3-whir` provides transparent, succinct, witness-free verification — NOT witness confidentiality.
- **External Behavioral Assumption:** Neither cryptographic proof validity nor readout-blind metric provenance certifies external task accuracy or behavioral safety.
