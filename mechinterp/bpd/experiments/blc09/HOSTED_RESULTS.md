# BLC-09B hosted representation diagnostic

At depth 4 under a 512-token cap, forward and indexed inverse lookup each scored 64/64. Reverse search scored 35/64, with 29 capped responses. Indexed lookup gained 45.31 percentage points over search (paired root bootstrap 95% interval [32.81, 57.81]). It used 459.3 reported tokens per correct answer, compared with 1197.2 for reverse search.

Indexed inverse and forward lookup had 0 accuracy discordances across 64 roots. The one-sided 95% upper bound for discordant outcomes is 4.57% under independent root sampling. The representation change recovered observed forward-level accuracy at the primary cap. The indexed representation combines reversed row order, inverse tables and a forward-lookup instruction. Table precomputation runs externally.

The replay scored 640/640 scheduled attempts. All four regression tests passed. The CPU reference returned 1,024/1,024 exact answers on 128 graphs, with 256 oriented hashes and 1,024 verified node roundtrips.

## Per-arm outcomes

| Depth | Cap | Arm | Exact | Capped | Tokens/correct | Median latency (s) | P95 latency (s) |
|---:|---:|---|---:|---:|---:|---:|---:|
| 4 | 512 | Forward lookup | 64/64 | 0 | 461.1 | 1.90 | 5.40 |
| 4 | 512 | Reverse search | 35/64 | 29 | 1197.2 | 2.89 | 5.19 |
| 4 | 512 | Indexed inverse lookup | 64/64 | 0 | 459.3 | 1.78 | 4.74 |
| 4 | 512 | Repeated indexed lookup | 64/64 | 0 | 459.3 | 1.75 | 8.43 |
| 4 | 1024 | Forward lookup | 32/32 | 0 | 468.2 | 1.93 | 2.37 |
| 4 | 1024 | Reverse search | 32/32 | 0 | 683.4 | 3.35 | 4.71 |
| 4 | 1024 | Indexed inverse lookup | 32/32 | 0 | 447.3 | 1.71 | 3.67 |
| 4 | 1024 | Repeated indexed lookup | 32/32 | 0 | 447.3 | 1.90 | 2.73 |
| 8 | 512 | Forward lookup | 30/32 | 2 | 703.2 | 1.95 | 4.60 |
| 8 | 512 | Reverse search | 0/32 | 31 | — | 2.78 | 5.78 |
| 8 | 512 | Indexed inverse lookup | 31/32 | 1 | 679.5 | 1.87 | 3.31 |
| 8 | 512 | Repeated indexed lookup | 31/32 | 1 | 679.5 | 2.02 | 4.88 |
| 8 | 1024 | Forward lookup | 32/32 | 0 | 666.6 | 1.87 | 7.49 |
| 8 | 1024 | Reverse search | 31/32 | 1 | 1037.6 | 3.84 | 8.66 |
| 8 | 1024 | Indexed inverse lookup | 32/32 | 0 | 660.3 | 1.94 | 9.86 |
| 8 | 1024 | Repeated indexed lookup | 32/32 | 0 | 660.3 | 1.90 | 5.59 |

Tokens per correct include reported input and completion tokens for failed, wrong and capped attempts. The ratio is undefined when an arm has zero correct answers or incomplete usage. Latency is wall time per request. The JSON reports retain validity, token totals and matched-root cap contrasts. Higher-budget and depth comparisons are exploratory.

The most capped depth-8 arm at budget 1,024 recorded 1 truncations. The predeclared trigger for testing cap 2,048 was eight truncations in one arm.

## Matched indexed repeats

| Depth / cap | Paired requests | Both valid | Same answer | Same wrong answer | Same total tokens |
|---|---:|---:|---:|---:|---:|
| 4/512 | 64 | 64 | 64 | 0 | 64 |
| 4/1024 | 32 | 32 | 32 | 0 | 32 |
| 8/512 | 32 | 31 | 31 | 0 | 32 |
| 8/1024 | 32 | 32 | 32 | 0 | 32 |

The repeated request has the same prompt and settings. Agreement characterizes behavior under the observed provider configuration. Failed answers count in accuracy denominators and can reduce the number of valid repeat pairs.

## Preflight and train handoff

Pinned EvalMath returned `REDESIGN_OR_PILOT_ONLY` using the registered indexed-minus-search effect and repeated-indexed behavioral sham. The primary improvement concerns observable task behavior with externally normalized representation. A native mechanism requires activation interventions and physical sham measurements. Historical confirmation cohorts stayed sealed.

DataGoblin independently replayed 384 exact-solver chat targets and their state witnesses. Both orientations of every exported graph fall in the train bucket. The export had zero overlap with all 256 registered development orientation hashes. The repeat arm contributes no duplicate training prompt.

See [the evidence index](hosted_results/README.md) for raw receipts, checksums and replay commands.
