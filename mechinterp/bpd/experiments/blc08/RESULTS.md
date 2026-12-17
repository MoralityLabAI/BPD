# BLC-08 cloud CPU results

The main sweep scored **512/512** solution cells using 979 request attempts. Inference used the free Inkling-2-Mini API. The exact-reference replay reached 512/512 and passed eight regression tests. The transport smoke verified eleven responses.

## Primary comparison at depth 16 and 2048 tokens

| Arm | Exact | False accepts | Total tokens | Tokens per exact | Calls | Truncated calls | Median solution API latency (s) | p95 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 8/8 | 0 | 10,258 | 1,282.2 | 8 | 0 | 3.95 | 6.49 |
| chunk | 8/8 | 0 | 14,939 | 1,867.4 | 32 | 0 | 8.41 | 9.13 |
| chunk_repeat | 0/8 | 0 | 4,146 | — | 10 | 8 | 1.59 | 4.40 |
| chunk_inverse | 0/8 | 0 | 3,742 | — | 9 | 8 | 2.04 | 3.79 |

Total tokens include prompt and completion usage for every attempted solution with provider usage, including rejected and truncated solutions. A dash marks an undefined ratio or missing usage. Solution latency sums client request times, excluding pacing.

Inverse checking changed exact accuracy by +0.0 percentage points across 8 matched roots. The registered threshold was +8 percentage points with no increase in failure-inclusive tokens per exact solution.

## Main sweep exact solutions

| Depth | Completion ceiling | Full-chain | Compact | Forward repeat | Inverse |
|---:|---:|---:|---:|---:|---:|
| 8 | 512 | 7/8 | 0/8 | 0/8 | 0/8 |
| 8 | 1,024 | 8/8 | 8/8 | 0/8 | 0/8 |
| 8 | 2,048 | 8/8 | 8/8 | 8/8 | 0/8 |
| 8 | 4,096 | 8/8 | 8/8 | 8/8 | 8/8 |
| 12 | 512 | 0/8 | 0/8 | 0/8 | 0/8 |
| 12 | 1,024 | 6/8 | 4/8 | 0/8 | 0/8 |
| 12 | 2,048 | 8/8 | 8/8 | 4/8 | 0/8 |
| 12 | 4,096 | 8/8 | 8/8 | 8/8 | 8/8 |
| 16 | 512 | 0/8 | 0/8 | 0/8 | 0/8 |
| 16 | 1,024 | 6/8 | 0/8 | 0/8 | 0/8 |
| 16 | 2,048 | 8/8 | 8/8 | 0/8 | 0/8 |
| 16 | 4,096 | 8/8 | 8/8 | 8/8 | 2/8 |
| 32 | 512 | 0/8 | 0/8 | 0/8 | 0/8 |
| 32 | 1,024 | 0/8 | 0/8 | 0/8 | 0/8 |
| 32 | 2,048 | 1/8 | 0/8 | 0/8 | 0/8 |
| 32 | 4,096 | 8/8 | 8/8 | 0/8 | 0/8 |

Across matched root, depth and budget cells, compact alone was exact in 2 pairs, full-chain alone in 18 pairs, and the arms tied in 108. Repeated conditions share roots. The machine report includes paired bootstrap intervals, false acceptance, truncation, latency and costs for each condition.

| Arm | Exact | Accepted | False accepts | Truncated calls |
|---|---:|---:|---:|---:|
| full | 84/128 | 84 | 0 | 44 |
| chunk | 68/128 | 68 | 0 | 60 |
| chunk_repeat | 36/128 | 36 | 0 | 92 |
| chunk_inverse | 18/128 | 18 | 0 | 110 |

The main sweep exposed 0 independently incorrect proposals that reached a checker across 184 checks. This limits what the main grid can show about detection of natural errors. The supplied-candidate probes target that question directly.

## Allocation on fresh depth-16 roots at 2048 tokens

| Arm | Exact | False accepts | Total tokens | Tokens per exact | Calls | Truncated calls | Median solution API latency (s) | p95 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 8/8 | 0 | 9,530 | 1,191.2 | 8 | 0 | 3.39 | 5.63 |
| chunk_2 | 0/8 | 0 | 5,774 | — | 16 | 8 | 3.80 | 6.88 |
| chunk | 8/8 | 0 | 15,244 | 1,905.5 | 32 | 0 | 8.39 | 18.81 |
| chunk_8 | 8/8 | 0 | 11,138 | 1,392.2 | 16 | 0 | 5.02 | 5.56 |
| chunk_reallocate | 8/8 | 0 | 15,244 | 1,905.5 | 32 | 0 | 8.57 | 11.05 |
| chunk_adaptive | 8/8 | 0 | 14,150 | 1,768.8 | 27 | 0 | 6.87 | 10.85 |

The allocation policy used only earlier completion usage as its signal. The matched-cap full-chain and fixed-size baselines were rerun on these same fresh roots.

## Checker discrimination on supplied candidates

| Call cap | Checker | Wrong detected | Wrong accepted | Wrong unavailable | Correct retained | Truncated | Check tokens per wrong detected |
|---:|---|---:|---:|---:|---:|---:|---:|
| 256 | repeat | 1/8 | 0 | 7 | 1/8 | 14 | 6,630.0 |
| 256 | inverse | 0/8 | 0 | 8 | 0/8 | 16 | — |
| 512 | repeat | 8/8 | 0 | 0 | 8/8 | 0 | 995.5 |
| 512 | inverse | 1/8 | 0 | 7 | 1/8 | 14 | 10,802.0 |

Detection requires a usable mismatch. Truncation is reported as unavailability. The controlled error rate reflects the probe design.

## DataGoblin training handoff

DataGoblin independently replayed 16 train-only trajectories, 48 exact Inkling boundary steps and 0 natural same-prompt repairs, and 15 controlled boundary-state repair pairs. The controlled pairs preserve the actual Inkling continuation from the corrupted state and an exact solver correction from the true state. Both prompts are included. The train archive passed the graph-hash disjointness check. [DataGoblin intake PR](https://github.com/MoralityLabAI/DataGoblin/pull/299)

## EvalMath preflight

The pinned native strict preflight exited 1 because physically matched activation shams were unavailable.
The same-prompt behavioral repeatability surrogate returned `REDESIGN_OR_PILOT_ONLY` with strict exit 2. The eight-root behavioral run provides limited repeatability calibration.

## Evidence scope

The model receives a node and the relevant rows at each boundary. The results concern external state passed between API calls. Native latent compaction and training gains remain unmeasured. The development root is the independent sampling unit under the fixed model. The held-out historical cohorts stayed sealed.

Replay commands and receipt locations are in [REPLAY.md](REPLAY.md).
