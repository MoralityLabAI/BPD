# GAUGE-WHIR-04 — Mature-Model Certification Economics & Crossover Surface

- **Frozen Upstream Receipts:** `BPD-GAUGE-04 @ 4706a6e57e8bef353cf41fb02ef2292728d91039` (`0` SHA-256 mismatches, **zero new model runs**)
- **WHIR Backend:** `Client-Side-Proving/Plonky3@458ef546a251ab4d9d73c453d24a414334786ca0 (p3-whir + p3-blake3 + p3-goldilocks)` (`100`-bit `JohnsonBound`, PoW=`12`, **`zero_knowledge = false`**)
- **Economic Verdict:** **`BANK_GAUGE_WHIR_04_AND_STOP_PROOF_SYSTEM_EXPANSION`** (`crossover_demonstrated_on_real_mature_measurements = false`)

## 1. Measured Frozen Nanbeige Cost Decomposition (`MEASURED_NANBEIGE`)

| Stage | Cohort 1: `nanbeige-4.2-3b-npu` (`Q4_1` XDNA2 NPU, `N_cal=96, N_eval=96`) | Cohort 2: `nanbeige43-3b-bf16` (`BF16` CPU, `N_cal=64, N_eval=64`) | Proved by WHIR-03/04? |
|---|---:|---:|---|
| Model load (one-time) | 15.27 s | 33.12 s | **NO** (external) |
| Calibration activation acquisition (`44` visits, `d=3072`) | 88.04 s (917.1 ms/root) | 148.98 s (2327.8 ms/root) | **NO** (external) |
| Eval activation acquisition | 66.57 s (693.5 ms/root) | 175.39 s (2740.4 ms/root) | **NO** (external) |
| Full GAUGE-04 diagnostic observer (13 SVDs + 200 boot + 3 `GL_3072` transforms) | 5.090 s (53.02 ms/eval) | 4.101 s (64.08 ms/eval) | Optional diagnostics |
| Narrow projected metric fitting (`W3_G1..G4`, pure Rust `MEASURED_CLASSICAL_RUST`) | 0.0128 ms | 0.0142 ms | **YES** (Phase A) |
| Narrow batched query gate (`W3_G5..G6`, pure Rust `MEASURED_CLASSICAL_RUST`) | 0.0127 ms (`Q=96`) | 0.0645 ms (`Q=64`) | **YES** (Batched Phase B) |
| Independent D2 example disjointness (`MEASURED_GAUGE04_SPLITS`) | 0.6870 ms (6.27 KB) | 0.3850 ms (4.20 KB) | **YES** (D2 / D3) |

## 2. Independent Example/Root-Disjointness Validation Costs (`4/4` Adversarial Cases Rejected)

| Split / Scale | Tag | D1 Classical Set (ms / raw KB) | D2 Sorted-Union Cert (ms / KB) | D2+Ed25519 (ms) | D3 WHIR Disjoint (gates / prove ms / verify ms / KB) |
|---|---|---:|---:|---:|---:|
| `gauge04_cohort1_96_plus_96` (`96+96`) | `MEASURED_GAUGE04_SPLITS` | 0.449 / 35.1 | 0.687 / 6.27 | 1.401 | 12226 / 166.9 / 18.80 / 81.7 |
| `gauge04_cohort2_64_plus_64` (`64+64`) | `MEASURED_GAUGE04_SPLITS` | 0.332 / 23.2 | 0.385 / 4.20 | 0.288 | 8130 / 91.2 / 12.63 / 64.0 |
| `synthetic_scale_256_plus_256` (`256+256`) | `MEASURED_SYNTHETIC_SCALE` | 1.135 / 44.2 | 1.213 / 16.58 | 1.437 | 32706 / 191.3 / 110.20 / 101.8 |
| `synthetic_scale_1024_plus_1024` (`1024+1024`) | `MEASURED_SYNTHETIC_SCALE` | 10.818 / 180.2 | 19.371 / 66.08 | 18.406 | not run (CPU budget) |

## 3. Batched Phase B WHIR Scaling (`B = 1..96` Queries in ONE Proof, `MEASURED_WHIR_BENCHMARK`)

| Batch `B` | Gates | WHIR Prove (ms) | WHIR Verify (ms) | WHIR ms/q | WHIR KB | WHIR KB/q | Speedup vs `B=1` | Size Red. vs `B=1` | R1B Classical (ms) | R2 Ed25519 (ms / KB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 96 | 68.8 | 0.84 | 0.843 | 9.1 | 9.09 | 1.0x | 1.0x | 0.0127 | 0.089 / 1.78 |
| 4 | 384 | 25.4 | 1.45 | 0.363 | 21.6 | 5.40 | 2.3x | 1.7x | 0.0148 | 0.141 / 2.48 |
| 8 | 768 | 19.6 | 3.20 | 0.400 | 26.8 | 3.34 | 2.1x | 2.7x | 0.0447 | 0.154 / 3.42 |
| 16 | 1536 | 30.9 | 3.44 | 0.215 | 38.0 | 2.37 | 3.9x | 3.8x | 0.0142 | 0.241 / 5.29 |
| 32 | 3072 | 52.0 | 9.46 | 0.296 | 46.5 | 1.45 | 2.9x | 6.3x | 0.0163 | 0.168 / 9.02 |
| 64 | 6144 | 144.0 | 14.14 | 0.221 | 61.8 | 0.97 | 3.8x | 9.4x | 0.0645 | 0.371 / 16.50 |
| 96 | 9216 | 140.8 | 12.95 | 0.135 | 72.9 | 0.76 | 6.3x | 12.0x | 0.0127 | 0.633 / 23.97 |

## 4. Full Crossover Surface (Strictly Separating `MEASURED` vs. `MODEL_PROJECTION`)

| Cohort / Point | Source Tag | `N_cal` / `Q` | R1A Full Model Replay (s, **Stronger Scope**) | R1B Post-Acq Replay (ms / KB, **Same Scope**) | R2 Ed25519+D2 (ms / KB, **Weaker Math**) | R3A Unbatched WHIR (ms / KB) | R3B Batched WHIR (ms / KB, **Same Scope**) | R3B/R1B Ratio (ms / KB) | Same-Scope Latency Crossover? |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `nanbeige-4.2-3b-npu` | `MEASURED_NANBEIGE_PLUS_WHIR` | `96` / `1` | 104.00 s | 0.712 / 22.9 | 0.776 / 8.0 | 10.8 / 67 | 10.76 / 67.1 | 15.1x / 2.93x | **NO** |
| `nanbeige-4.2-3b-npu` | `MEASURED_NANBEIGE_PLUS_WHIR` | `96` / `4` | 106.08 s | 0.715 / 23.2 | 0.828 / 8.8 | 13.3 / 94 | 11.37 / 79.6 | 15.9x / 3.42x | **NO** |
| `nanbeige-4.2-3b-npu` | `MEASURED_NANBEIGE_PLUS_WHIR` | `96` / `8` | 108.86 s | 0.745 / 23.7 | 0.841 / 9.7 | 16.7 / 131 | 13.12 / 84.8 | 17.6x / 3.57x | **NO** |
| `nanbeige-4.2-3b-npu` | `MEASURED_NANBEIGE_PLUS_WHIR` | `96` / `16` | 114.41 s | 0.714 / 24.7 | 0.928 / 11.6 | 23.4 / 203 | 13.36 / 96.0 | 18.7x / 3.89x | **NO** |
| `nanbeige-4.2-3b-npu` | `MEASURED_NANBEIGE_PLUS_WHIR` | `96` / `32` | 125.50 s | 0.716 / 26.6 | 0.855 / 15.3 | 36.9 / 349 | 19.38 / 104.5 | 27.1x / 3.93x | **NO** |
| `nanbeige-4.2-3b-npu` | `MEASURED_NANBEIGE_PLUS_WHIR` | `96` / `64` | 147.69 s | 0.764 / 30.4 | 1.058 / 22.8 | 63.9 / 640 | 24.06 / 119.8 | 31.5x / 3.94x | **NO** |
| `nanbeige-4.2-3b-npu` | `MEASURED_NANBEIGE_PLUS_WHIR` | `96` / `96` | 169.88 s | 0.712 / 34.3 | 1.320 / 30.2 | 90.8 / 931 | 22.86 / 130.9 | 32.1x / 3.82x | **NO** |
| `nanbeige43-3b-bf16` | `MEASURED_NANBEIGE_PLUS_WHIR` | `64` / `1` | 184.84 s | 0.412 / 15.3 | 0.474 / 6.0 | 20.1 / 62 | 20.08 / 62.3 | 48.7x / 4.07x | **NO** |
| `nanbeige43-3b-bf16` | `MEASURED_NANBEIGE_PLUS_WHIR` | `64` / `8` | 204.02 s | 0.444 / 16.2 | 0.539 / 7.6 | 26.0 / 126 | 22.44 / 80.0 | 50.5x / 4.95x | **NO** |
| `nanbeige43-3b-bf16` | `MEASURED_NANBEIGE_PLUS_WHIR` | `64` / `32` | 269.79 s | 0.415 / 19.0 | 0.553 / 13.2 | 46.2 / 344 | 28.69 / 99.8 | 69.1x / 5.24x | **NO** |
| `nanbeige43-3b-bf16` | `MEASURED_NANBEIGE_PLUS_WHIR` | `64` / `64` | 357.49 s | 0.464 / 22.9 | 0.756 / 20.7 | 73.2 / 635 | 33.38 / 115.1 | 72.0x / 5.03x | **NO** |
| `PROJECTION_nanbeige_npu_N1024_Q1024` | `MODEL_PROJECTION` | `1024` / `1024` | 1664.46 s | 7.604 / 365.0 | 14.291 / 329.8 | 891.8 / 9453 | 171.03 / 946.5 | 22.5x / 2.59x | **NO** |
| `PROJECTION_nanbeige_npu_N16384_Q1024` | `MODEL_PROJECTION` | `16384` / `1024` | 15750.86 s | 64.605 / 3500.0 | 69.251 / 824.8 | 967.2 / 9979 | 246.43 / 1472.9 | 3.8x / 0.42x | **NO** |
| `PROJECTION_nanbeige_npu_N65536_Q4096` | `MODEL_PROJECTION` | `65536` / `4096` | 62957.61 s | 258.409 / 13999.6 | 276.371 / 3274.9 | 3756.6 / 39602 | 860.37 / 5504.2 | 3.3x / 0.39x | **NO** |

## 5. Economic Verdict

- 97.1%-98.9% of mature Nanbeige wall time is activation acquisition (C1 NPU: 169.88s load+cal+eval; C2 BF16: 357.49s), which post-acquisition WHIR-03/04 proofs DO NOT prove. Comparing WHIR verify against full 3B replay conflates assurance scope (MAM-01 Axis 3).
- Under MATCHED post-acquisition assurance scope (R1B classical projected replay vs R3B batched WHIR + D2 disjointness), classical replay dominates on EVERY measured Nanbeige point: C1 Q=96 R1B=0.712ms/34.29KB vs R3B=22.86ms/130.89KB (32.1x slower, 3.8x larger); C2 Q=64 R1B=0.464ms/22.88KB vs R3B=33.38ms/115.08KB (72.0x slower, 5.0x larger).
- Batching Phase B (B=96 queries in ONE proof) cuts WHIR verify by 6.3x and proof bytes by 12.0x vs unbatched B=1 (to 0.135 ms/q and 0.76 KB/q), confirming batching is essential if WHIR is ever used, yet still does not cross over R1B on N_cal<=96.
- Projected same-scope latency crossover does NOT occur even at N_cal=65,536, Q=4,096 (MODEL_PROJECTION: 3.3x slower than R1B); projected bandwidth crossover vs 44-visit Z_cal occurs only around N_cal>=16,384 (0.42x) if Phase A binds Z_cal by commitment without shipping raw states, while bandwidth crossover vs unprojected 44-visit H_cal_44 (49.5 MB at N=96) would require proving 13M+ dot-product gates in-circuit (prohibitive prover cost).
- Independent example/root-disjointness (D2 SortedUnionDisjointnessCert) closes the WHIR-03 hash-inequality gap at negligible cost (0.687 ms verify, 6.27 KB compact binary for 96+96 roots, revealing zero prompt text) and should be kept as a permanent requirement alongside classical replay / Ed25519 receipts.
