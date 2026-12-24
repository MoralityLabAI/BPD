# GAUGE-WHIR-01: Verifiable Recurrent-Circuit Alignment

CPU-first Rust research prototype testing whether legal architectural symmetries of small, public synthetic recurrent circuits can be independently certified using a real **WHIR + Haböck LogUp + BLAKE3** proof-engine interface.

- **Status:** Research prototype companion to `BPD–PKNT-GAUGE-01`; **not** a production verifier, **no** zero-knowledge claim (`zero_knowledge = false`), **no** quantum speedup claim, **no** GPU/QPU spend, **no** private checkpoints, **no** custody integration.
- **Pinned Proof Backend:** `Client-Side-Proving/Plonky3` rev `458ef546a251ab4d9d73c453d24a414334786ca0` (`p3-whir`, `p3-blake3`, `p3-goldilocks`, `SecurityAssumption::JohnsonBound`, 100-bit security, Goldilocks $\mathbb{F}_p \hookrightarrow \mathbb{F}_{p^2}$).

## Directory Layout

- [THEORY.md](THEORY.md) — Phase 1 & 4 specification: independently verified `arXiv:2612.37693v1` theorem/definition transfer audit, four-relation separation (R1–R4), admissible symmetry groups, six prerequisite operator identities, refuted complexity myths, and PKNT/BPD/CGC-01 observer linkage.
- [STATEMENT_CONTRACT.md](STATEMENT_CONTRACT.md) — Phase 3 public statement, witness schema, 5-sumcheck + 2-WHIR-opening LogUp/R1CS arithmetization, three-layer trust boundary (Polynomial Commitment vs. Semantic Obligation vs. Hash-Bound Metadata), non-ZK disclosure, and fail-closed rejection rules.
- `Cargo.toml` / `Cargo.lock` / `src/` — Pure-CPU safe Rust (`#![forbid(unsafe_code)]`) implementation:
  - `src/rat.rs` — Exact `BigInt`-backed canonical rational arithmetic & linear algebra.
  - `src/circuit.rs` — Typed LSA-02 recurrent MLP (`OddCubic`, `Relu`) and 44-parameter PKNT III attention+MLP cells, exact replay, and independent Lipschitz/defect certifiers.
  - `src/group.rs` — Schreier–Sims stabilizer-chain factored permutation witness (ADS26 Theorem 2.3(3)), exhaustive finite orbit controls over $B_m$, Abelian $\mathbb{F}_2^m$ sign-cocycle checker (§5.4), and Nonabelian Scott factor-graph checker (Lemma 5.15).
  - `src/verifier.rs` — Independent fail-closed classical CPU reference verifier.
  - `src/whir_logup.rs` — Real `p3-whir` + Haböck LogUp + multilinear sumcheck prover and independent checker.
  - `src/pknt.rs` — Frozen PKNT III Seed 0 gauge invariance, contractive/neutral/expansive distortion vs. certified bound sweep, and SC-1..SC-4 structural-passes / behavioral-fails counterexamples.
  - `src/fixtures.rs` / `src/main.rs` — Frozen public synthetic fixture generator, tamper tests, benchmark runner, and receipt exporter.
- `formal/GaugeWhir01.lean` — Machine-checked Lean 4.35.0 formalization (25 theorems, zero `sorry`, standard axioms only).
- `fixtures/` — Frozen public synthetic fixture JSONs + `FROZEN_FIXTURES_MANIFEST.json`.
- `results/` — [BENCHMARK_COMPARISON.md](results/BENCHMARK_COMPARISON.md), `benchmark_results.json`, `negative_cases_report.json`, `pknt_linkage_report.json`, `sample_whir_logup_receipt.json`, `REPRODUCTION_RECEIPT.json`, and `BLAKE3SUMS`.

## Reproduction Commands (CPU-Only)

```powershell
# 1. Machine-check Lean 4.35.0 formalization (zero sorry, warnings as errors)
lean -DwarningAsError=true formal/GaugeWhir01.lean

# 2. Run Rust unit + integration test suite (classical, factored witness, WHIR/LogUp, tamper, PKNT)
cargo +stable-x86_64-pc-windows-msvc test --release

# 3. Regenerate frozen fixtures, 100-bit JohnsonBound WHIR/LogUp benchmarks, PKNT study, and receipts
cargo +stable-x86_64-pc-windows-msvc run --release
```
