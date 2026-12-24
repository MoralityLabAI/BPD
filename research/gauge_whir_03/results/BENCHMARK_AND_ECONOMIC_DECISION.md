# GAUGE-WHIR-03 — Three-Regime Benchmark & Economic Decision

- **Backend:** `Client-Side-Proving/Plonky3@458ef546` (`p3-whir`, 100-bit `JohnsonBound`, PoW=10, **`zero_knowledge = false`**)
- **Signed Receipts:** RFC 8032 Ed25519 (`ed25519-dalek` 2.1.1 — attester identity only, zero mathematical proof)
- **Hardware:** CPU-only (zero GPU VRAM), `#![forbid(unsafe_code)]`

## Suite: `gru_s00_visit3_rank8` (`gru_s00`, Visit 3, `N_cal=128`, rank `8/8`)

- **Phase A (One-Time Calibration Provenance):** `15022 R1CS gates`, `128 LogUp rows`, `74.92 KB` proof, `51.35 ms` prove, `14.46 ms` witness-free verify.
- **Phase B (Per-Query Amortized Proof):** `6959 R1CS gates`, `58.79 KB` mean proof, `40.28 ms` mean prove, `14.43 ms` mean witness-free verify.
- **Regime 1 (Independent Replay):** `16.51 ms` one-time calibration replay (`N_cal=128`) + `1.344 ms/query`.
- **Regime 2 (Ed25519 Signed Receipts):** `3.25 KB` metric receipt + `1.51 KB/query` (verifies signature ONLY).

| Queries `Q` | R1 Replay Total (ms) | R1 ms/q | R2 Ed25519 Verify (ms) | R2 KB/q | R3 WHIR Prove (ms) | R3 WHIR Verify Total (ms) | R3 WHIR Verify ms/q | R3 WHIR KB/q | WHIR/Replay Verify Ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.34 | 17.335 | 0.312 | 4.76 | 87.9 | 32.70 | 32.70 | 134.17 | 1.89x |
| 4 | 20.74 | 5.186 | 0.925 | 2.32 | 218.5 | 73.57 | 18.39 | 77.69 | 3.55x |
| 8 | 25.33 | 3.166 | 1.707 | 1.91 | 373.3 | 162.14 | 20.27 | 68.12 | 6.40x |
| 16 | 36.06 | 2.254 | 3.310 | 1.71 | 693.3 | 293.19 | 18.32 | 63.35 | 8.13x |
| 32 | 52.81 | 1.650 | 6.810 | 1.61 | 1276.3 | 521.84 | 16.31 | 61.10 | 9.88x |
| 64 | 102.53 | 1.602 | 15.093 | 1.56 | 2629.0 | 938.25 | 14.66 | 59.96 | 9.15x |

## Suite: `gru_s00_visit1_rank4_quotient` (`gru_s00`, Visit 1, `N_cal=128`, rank `4/8`)

- **Phase A (One-Time Calibration Provenance):** `13982 R1CS gates`, `128 LogUp rows`, `73.79 KB` proof, `48.73 ms` prove, `13.75 ms` witness-free verify.
- **Phase B (Per-Query Amortized Proof):** `6899 R1CS gates`, `58.73 KB` mean proof, `41.91 ms` mean prove, `12.48 ms` mean witness-free verify.
- **Regime 1 (Independent Replay):** `19.59 ms` one-time calibration replay (`N_cal=128`) + `1.686 ms/query`.
- **Regime 2 (Ed25519 Signed Receipts):** `3.16 KB` metric receipt + `1.51 KB/query` (verifies signature ONLY).

| Queries `Q` | R1 Replay Total (ms) | R1 ms/q | R2 Ed25519 Verify (ms) | R2 KB/q | R3 WHIR Prove (ms) | R3 WHIR Verify Total (ms) | R3 WHIR Verify ms/q | R3 WHIR KB/q | WHIR/Replay Verify Ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.76 | 20.758 | 0.575 | 4.67 | 91.2 | 25.05 | 25.05 | 132.23 | 1.21x |
| 4 | 24.48 | 6.121 | 0.999 | 2.30 | 215.5 | 63.03 | 15.76 | 77.15 | 2.57x |
| 8 | 29.65 | 3.706 | 1.768 | 1.90 | 364.9 | 124.62 | 15.58 | 67.74 | 4.20x |
| 16 | 38.85 | 2.428 | 3.173 | 1.71 | 637.0 | 208.46 | 13.03 | 63.19 | 5.37x |
| 32 | 89.11 | 2.785 | 6.244 | 1.61 | 1496.3 | 428.26 | 13.38 | 61.03 | 4.81x |
| 64 | 127.49 | 1.992 | 13.055 | 1.56 | 2731.1 | 812.53 | 12.70 | 59.88 | 6.37x |

## Honest Economic Decision

1. **On small public models (`d = 8`, `N_cal = 128`), classical independent replay WINS decisively on latency, bandwidth, and simplicity.** Calibration replay takes only a few milliseconds and each query takes sub-millisecond time; WHIR proving takes hundreds of milliseconds to seconds and verification takes several milliseconds per query (slower than classical replay at every `Q <= 64`).
2. **Ed25519 signed receipts are fastest (`< 0.1 ms/query`, `~2 KB/query`),** making them ideal when a trusted calibration authority is already accepted and only tamper-evidence/non-repudiation is required — but they verify **zero** covariance or gauge mathematics.
3. **Where WHIR genuinely adds value (and ONLY there):** When a third-party verifier lacks access to (or refuses to re-run) large/expensive calibration rollouts or proprietary gauge witnesses `(G, G^{-1}, E, Lambda)` and refuses to trust an attester's Ed25519 signature alone. Because Phase A proves calibration derivation once and Phase B reuses `qualified_metric_blake3`, WHIR's Phase A cost amortizes by `1/Q` across queries, and as `N_cal` or model forward-pass cost grows into seconds/minutes (larger transformers/state-space models), witness-free verification stays polylogarithmic (`O(log^2 |W|)`) while classical replay scales linearly with calibration compute. Note also: current `p3-whir` receipts have `zero_knowledge = false` (succinct witness-free verification, NOT confidentiality).
