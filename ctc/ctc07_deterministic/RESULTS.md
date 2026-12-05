# Local execution receipt summary

CTC-07: 36 roots, 216 arm records. Correctness tolerance and certification threshold: 0.02.

| Arm | Accurate | Certified | Total calls | Median calls | Median microseconds |
|---|---:|---:|---:|---:|---:|
| Forward | 22 | 12 | 6498 | 256 | 2242.87 |
| Anderson | 36 | 36 | 290 | 8 | 396.63 |
| Krylov | 36 | 24 | 252 | 7 | 202.61 |
| Random | 0 | 0 | 324 | 9 | 225.86 |
| Dense | 36 | 24 | 3492 | 97 | 800.21 |
| Hybrid | 30 | 28 | 2378 | 9 | 214.46 |

CTC-07b: 36 fresh roots, 144 arm records.

| Arm | Accurate | Certified | Total calls | Median calls | Median microseconds |
|---|---:|---:|---:|---:|---:|
| Anderson | 36 | 36 | 305 | 8 | 451.06 |
| Krylov | 36 | 12 | 258 | 7.5 | 209.35 |
| Joint | 36 | 36 | 304 | 9 | 211.84 |
| Joint hybrid | 36 | 36 | 304 | 9 | 180.83 |

All observed certificates/bounds covered their oracle error. All 360 non-timing records matched replay. Five tests passed. The full original JSON receipts and scripts are in the import archive. Timings are local CPU measurements, not a CI receipt.
