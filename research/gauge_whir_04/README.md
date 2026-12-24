# GAUGE-WHIR-04 — Mature-Model Certification Economics (Banked)

CPU-only safe Rust (`#![forbid(unsafe_code)]`) + Lean 4.35.0 economic qualification of mature-model certification over frozen `BPD-GAUGE-04` (`4706a6e5`) Nanbeige receipts (**zero new model runs, zero steering, zero paid compute**).

- **Full MAM-01 Economic Report & Banking Verdict:** [`REPORT.md`](REPORT.md)
- **Independent Example-Disjointness Specification:** [`DISJOINTNESS_SPEC.md`](DISJOINTNESS_SPEC.md)
- **Measured vs. Projected Crossover Tables:** [`results/CROSSOVER_AND_ECONOMIC_VERDICT.md`](results/CROSSOVER_AND_ECONOMIC_VERDICT.md)
- **Lean 4.35.0 Proofs (`10` theorems, zero `sorry`):** [`formal/GaugeWhir04.lean`](formal/GaugeWhir04.lean)
- **Reproduction Receipt & BLAKE3 Integrity Digests:** [`results/REPRODUCTION_RECEIPT.json`](results/REPRODUCTION_RECEIPT.json), [`results/BLAKE3SUMS`](results/BLAKE3SUMS)

## Economic Verdict
**`BANK_GAUGE_WHIR_04_AND_STOP_PROOF_SYSTEM_EXPANSION`** (`crossover_demonstrated_on_real_mature_measurements = false`).
- `97.1%–98.9%` of mature Nanbeige wall time (`169.9 s` NPU / `357.5 s` CPU BF16) is 3B forward-pass activation acquisition, which post-acquisition WHIR proofs do not certify.
- Under **matched post-acquisition assurance scope**, classical projected replay (`R1B`: `0.712 ms` / `34.3 KB` on C1 `Q=96`; `0.464 ms` / `22.9 KB` on C2 `Q=64`) dominates batched WHIR (`R3B`: `22.86 ms` / `130.9 KB` on C1; `33.38 ms` / `115.1 KB` on C2) by `32x–72x` in latency and `3.8x–5.0x` in transfer size.
- **Keep & standardize:** the provenance contract, **D2 `SortedUnionDisjointnessCert`** (`0.687 ms`, `6.27 KB` for `96+96`, closing the unequal-hash overlap gap), MAM-01 three-axis accounting, and classical replay / Ed25519 receipts. Preserve `GAUGE-05` as a separate reliability track.

## Reproducing From Scratch (CPU-Only)

```powershell
# 1. Run integration tests (GAUGE-04 SHA-256 + 19/19 vectors + D1/D2/D3 overlap rejection + batched WHIR)
cargo test --release

# 2. Regenerate crossover tables, disjointness benchmarks, and BLAKE3 receipts
cargo run --release

# 3. Machine-check all 10 Lean 4.35 theorems
lean -DwarningAsError=true formal/GaugeWhir04.lean
```
