# Visibility by pass at fixed Inkling sites

The historical BPD and SVD pass-specific L5 readouts put the same roots in the top ten at every measured pass and site. Their top-ten counts fell from pass 1 to pass 3 at both sites. The shared L4 readouts gained late visibility under both BPD and SVD orientations. At layer 11, both L4 arms peaked at pass 2 before losing some of that coverage. The stronger full-affine L2 readout lost net top-ten coverage at both sites. These are paired timing diagnostics, with each physical site and pass scored independently.

## Historical verified intermediate integers

There are 92 roots per arm and physical site. Two labels lack a single-token representation and contribute zero reciprocal rank and no top-ten hit at every pass. The table reports absolute counts. **Held** means top ten at both endpoints. **All** means top ten at all three passes, and is a subset of Held. **Gain** and **Loss** exclude roots that held their visibility. The machine-readable receipt gives equal-root MRR by pass and all eight visibility patterns for each arm, site and family.

| Arm | Layer 11 P1 / P2 / P3 | Gain / Loss / Held / All | Layer 17 P1 / P2 / P3 | Gain / Loss / Held / All |
|---|---:|---:|---:|---:|
| acquisition/bpd-1 | 30 / 29 / 30 | 5 / 5 / 25 / 21 | 33 / 31 / 30 | 4 / 7 / 26 / 22 |
| acquisition/bpd-2 | 28 / 26 / 24 | 4 / 8 / 20 / 19 | 35 / 34 / 32 | 3 / 6 / 29 / 22 |
| acquisition/error-1 | 31 / 30 / 25 | 4 / 10 / 21 / 19 | 29 / 31 / 29 | 4 / 4 / 25 / 22 |
| acquisition/error-2 | 30 / 32 / 27 | 3 / 6 / 24 / 21 | 29 / 31 / 32 | 6 / 3 / 26 / 24 |
| acquisition/random-1 | 30 / 30 / 25 | 4 / 9 / 21 / 18 | 29 / 31 / 29 | 4 / 4 / 25 / 22 |
| acquisition/random-2 | 29 / 33 / 25 | 2 / 6 / 23 / 21 | 29 / 32 / 31 | 5 / 3 / 26 / 24 |
| acquisition/seed | 32 / 28 / 29 | 5 / 8 / 24 / 20 | 31 / 29 / 30 | 5 / 6 / 25 / 20 |
| acquisition/uncertainty-1 | 33 / 30 / 30 | 4 / 7 / 26 / 23 | 32 / 26 / 30 | 3 / 5 / 27 / 20 |
| acquisition/uncertainty-2 | 32 / 36 / 29 | 3 / 6 / 26 / 26 | 30 / 28 / 34 | 5 / 1 / 29 / 23 |
| ladder/L2 | 34 / 30 / 25 | 4 / 13 / 21 / 20 | 34 / 34 / 32 | 3 / 5 / 29 / 26 |
| ladder/L3 | 32 / 31 / 26 | 4 / 10 / 22 / 19 | 34 / 32 / 30 | 5 / 9 / 25 / 24 |
| ladder/bpd.L4 | 17 / 31 / 24 | 14 / 7 / 10 / 10 | 17 / 32 / 26 | 10 / 1 / 16 / 16 |
| ladder/bpd.L5 | 32 / 35 / 29 | 2 / 5 / 27 / 26 | 32 / 30 / 30 | 1 / 3 / 29 / 25 |
| ladder/bpd.L6 | 34 / 34 / 34 | 4 / 4 / 30 / 29 | 32 / 32 / 33 | 2 / 1 / 31 / 28 |
| ladder/native_L0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| ladder/permuted.L5 | 33 / 31 / 30 | 2 / 5 / 28 / 28 | 33 / 30 / 30 | 1 / 4 / 29 / 25 |
| ladder/prior | 3 / 2 / 3 | 2 / 2 / 1 / 0 | 0 / 3 / 6 | 6 / 0 / 0 / 0 |
| ladder/random.L4 | 33 / 19 / 29 | 5 / 9 / 24 / 17 | 32 / 28 / 29 | 3 / 6 / 26 / 22 |
| ladder/random.L5 | 33 / 32 / 33 | 4 / 4 / 29 / 25 | 33 / 33 / 32 | 2 / 3 / 30 / 27 |
| ladder/random.L6 | 31 / 33 / 31 | 4 / 4 / 27 / 24 | 34 / 34 / 33 | 4 / 5 / 29 / 26 |
| ladder/svd.L4 | 17 / 31 / 25 | 15 / 7 / 10 / 10 | 17 / 32 / 29 | 13 / 1 / 16 / 16 |
| ladder/svd.L5 | 32 / 35 / 29 | 2 / 5 / 27 / 26 | 32 / 30 / 30 | 1 / 3 / 29 / 25 |
| ladder/svd.L6 | 34 / 34 / 34 | 4 / 4 / 30 / 29 | 32 / 32 / 33 | 2 / 1 / 31 / 28 |

## Current native greedy tokens

There are eight roots per arm and site. Only the direct native L0 readout reached the top ten. At layer 11 it reached 1, 2 and 3 roots across the three passes, gaining 2, losing 0 and holding 1 at both endpoints and across all three passes. At layer 17 it reached 0, 2 and 2 roots, gaining 2 with no losses, held roots or three-pass hits. Each of the other 22 arms had zero hits across all three passes at either site. These targets are captured model continuations on open-ended prompts.

## Site-17 query reconstruction

The fitted float operator beat native SVD8 on every root at every pass. Its advantage narrowed on all eight current roots and on 90 of 92 historical development roots. These equal-root means compare relative L2 against the native dense query projection, with positive differences favoring the fit.

| Cohort | Roots | P1 SVD minus fit | P2 SVD minus fit | P3 SVD minus fit | P3 minus P1 | Roots increased / decreased / tied |
|---|---:|---:|---:|---:|---:|---:|
| Current | 8 | 0.153668 | 0.150734 | 0.112462 | −0.041206 | 0 / 8 / 0 |
| Historical development | 92 | 0.251214 | 0.205101 | 0.197267 | −0.053948 | 2 / 90 / 0 |

The timing results describe visibility on frozen captures. Some arms use pass-specific readouts, so a pass comparison includes any effect of those fitted readout parameters. The analysis keeps every pass fixed and uses no pass-selection or pass-combination rule at inference.

## Reproduction and receipts

Run `python -B work/ram-contenders/pass_timing.py` from the sprint root. The script reads only the six verified RAM input JSONL files. It pairs by root identity, capture hash and physical layer, and checks the expected three pass visits. The output receipt includes the source and input SHA-256 hashes, separate cohorts, family slices and output checksums. [Summary](summary.json)

- Current paired ranks and reconstruction errors. [Token rows](current-native-dev-token-transitions.jsonl) · [Query rows](current-native-dev-site17-query-timing.jsonl)
- Historical paired ranks and reconstruction errors. [Token rows](historical-development-token-transitions.jsonl) · [Query rows](historical-development-site17-query-timing.jsonl)
