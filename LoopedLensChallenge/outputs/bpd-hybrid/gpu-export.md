# Full-vocabulary hybrid GPU export

The CUDA replay exported both fixed hybrids on the same 72 development captures. At visits 17, 29 and 41, the scorer computed the frozen BPD L5 or L6 vocabulary vector from one individual residual and used the native NDIF coda vector from the same visit. Native coda BF16 bits were reinterpreted losslessly. Each vector was promoted to FP32 before softmax over 200,058 text-token IDs. The scorer averaged the two probability vectors with equal weights and took the top ten only after this average.

The pure coda vectors reproduce the supplied reference top-ten token IDs in exact order on all 216 blended root-visits. Both hybrid branches retain byte-identical reference token arrays at visits 12, 24, 36, 42, 44, 46 and 47. All 216 coda vectors, 432 BPD vectors and 432 full mixtures were finite. The mixtures' probability mass ranged from 0.99999976 to 1.00000036. Local GPU export took 3.04 seconds. No answer labels entered the scorer.

| Hybrid | Visit 17 changed sets | Visit 29 changed sets | Visit 41 changed sets |
|---|---:|---:|---:|
| Coda + BPD L5 | 70/72 | 72/72 | 72/72 |
| Coda + BPD L6 | 72/72 | 72/72 | 72/72 |

The NPZ contains aligned `ids` and `visits`, and three `[72,10,10]` integer arrays named `reference`, `L5`, and `L6`. The receipt records source and output checksums, finite-vector counts, and visit-level parity. [Token bank](hybrid-ids.npz) · [Export receipt](hybrid-ids-receipt.json)

Replay with the local CUDA Python environment using `python -B work/bpd-hybrid-gpu/hybrid.py . <old-workspace>`. The scorer uses the development capture at `work/bpd-hybrid/captures.npz` and the verified native shard receipt from `work/bpd-readout/export.py --prepare`.
