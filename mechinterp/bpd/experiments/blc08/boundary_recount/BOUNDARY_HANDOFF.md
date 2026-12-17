# Archived BLC boundary recount

Fixed four-row boundaries recovered two solves that exhausted the full-chain
budget. Both were at depth 12 and a 1,024-token completion ceiling. In that
slice, full-chain also solved four graphs that compact missed and had a lower
failure-inclusive cost per exact answer, 1,380.50 tokens versus 1,885.75.
Full-chain was cheaper per exact answer in every main-grid condition where
the two arms tied with nonzero accuracy. On the fresh depth-16 panel, adaptive
allocation saved tokens relative to fixed four-row chunks. Full-chain was
the cheapest equally accurate arm by tokens and calls. These results
describe observable development behavior under one model checkpoint.
Native latent compaction remains unmeasured.

## Main BLC-08 sweep

Each root contributes 16 matched depth–cap cells per arm. The compact-only
and full-only columns count which arm alone produced the exact endpoint.

| Root | Compact only | Full only | Both exact | Neither |
|---|---:|---:|---:|---:|
| 202612051800 | 0 | 1 | 8 | 7 |
| 202612051801 | 0 | 2 | 8 | 6 |
| 202612051802 | 0 | 3 | 8 | 5 |
| 202612051803 | 1 | 2 | 8 | 5 |
| 202612051804 | 0 | 3 | 9 | 4 |
| 202612051805 | 0 | 3 | 8 | 5 |
| 202612051806 | 0 | 2 | 9 | 5 |
| 202612051807 | 1 | 2 | 8 | 5 |
| Total | 2 | 18 | 66 | 42 |

The 18 full-only wins split across depth/cap 8/512 (seven), 12/1024
(four), 16/1024 (six), and 32/2048 (one). All 20 discordant cells
ended in a `length` finish on the losing side. The four main arms had
zero malformed completions and zero usable wrong answers, including on
individual calls. Full-chain finished with 84 exact and 44 truncated cells.
Four-row compact finished with 68 exact and 60 truncated. Forward-repeat
compact produced 36 exact cells and 92 truncated cells, with zero gains
and 48 losses against full-chain. Inverse-checked compact produced 18
exact and 110 truncated, with zero gains and 66 losses.

| Compact-only root | Gold | Compact boundary outputs | Compact completion / total tokens | Full completion / total tokens |
|---|---:|---|---:|---:|
| 202612051803 | 6 | 7 → 1 → 6 | 706 / 1,186 | 1,024 / 1,328 |
| 202612051807 | 2 | 2 → 1 → 2 | 727 / 1,207 | 1,024 / 1,328 |

For both wins the archived full-chain provider response reached exactly
1,024 completion tokens, reported `length`, and carried null final message
content. The compact calls all stopped normally and their boundary nodes
replay exactly. The receipts establish the immediate failure mode. Whether
full-chain would have answered correctly with additional headroom and why
it used more completion tokens on these two runs remain uncertain. The
machine output records the archived cell IDs and graph hashes.

## Fresh depth-16 panel at 2,048 completion tokens

Eight new roots contribute one matched graph per arm. Every cost includes
all attempted calls and provider prompt plus completion tokens. A missing
ratio means the arm produced zero exact answers.

| Arm | Exact | Truncated | Total tokens | Calls | Tokens per exact | Calls per exact |
|---|---:|---:|---:|---:|---:|---:|
| Full-chain | 8/8 | 0 | 9,530 | 8 | 1,191.25 | 1 |
| Fixed two-row | 0/8 | 8 | 5,774 | 16 | — | — |
| Fixed four-row | 8/8 | 0 | 15,244 | 32 | 1,905.50 | 4 |
| Fixed eight-row | 8/8 | 0 | 11,138 | 16 | 1,392.25 | 2 |
| Four-row with reallocation | 8/8 | 0 | 15,244 | 32 | 1,905.50 | 4 |
| Adaptive | 8/8 | 0 | 14,150 | 27 | 1,768.75 | 3.375 |

Adaptive went 0 wins, 0 losses, and 8 jointly exact against full-chain.
Fixed two-row chunks lost all eight pairs through truncation. This panel
had zero malformed or usable wrong answers. Full-chain was the cheapest
equally accurate control. Adaptive used 48.5% more total tokens per exact
answer and 3.375 times as many calls per exact answer. Fixed eight-row was
the cheapest equally accurate boundary arm. Adaptive spent fewer tokens
than full-chain only on root 202612051810, with 1,586 tokens in three calls
versus 1,659 in one. Fixed eight-row also saved tokens on that root, with
1,412 tokens in two calls.

| Root | Full tokens / calls | Fixed eight-row tokens / calls | Adaptive tokens / calls |
|---|---:|---:|---:|
| 202612051808 | 1,113 / 1 | 1,511 / 2 | 1,997 / 4 |
| 202612051809 | 1,125 / 1 | 1,438 / 2 | 2,194 / 4 |
| 202612051810 | 1,659 / 1 | 1,412 / 2 | 1,586 / 3 |
| 202612051811 | 1,136 / 1 | 1,345 / 2 | 1,599 / 3 |
| 202612051812 | 1,125 / 1 | 1,336 / 2 | 1,649 / 3 |
| 202612051813 | 1,137 / 1 | 1,341 / 2 | 1,953 / 4 |
| 202612051814 | 1,122 / 1 | 1,349 / 2 | 1,479 / 3 |
| 202612051815 | 1,113 / 1 | 1,406 / 2 | 1,693 / 3 |

## BLC-07 context and denominator

BLC-07 evaluates single-call strategies and boundary demonstrations. Its
bidirectional and forward-CoT prompts share the same binary task. Its
backward-derived and prefix demonstrations share the same example and
answer task. Both comparisons used the 1,024-token cap in the published
source. They are separate from BLC-08's multi-call compact arms.

| BLC-07 comparison | Matched cells | Treatment only | Control only | Both exact | Neither |
|---|---:|---:|---:|---:|---:|
| Bidirectional vs forward CoT | 160 | 15 | 50 | 12 | 83 |
| Backward-derived vs prefix demo | 96 | 0 | 2 | 0 | 94 |

The bidirectional-only wins split into eight unusable truncations and seven
usable wrong answers from forward CoT. In the other direction, bidirectional
failed on 47 unusable truncations, two usable wrong answers, and one other
unavailable response. Both prefix-only wins involved a truncated
backward-derived response. Across all 2,112 selected BLC-07 development
receipts, the mutually exclusive outcomes were 862 exact, 1,145 unusable
truncations, three malformed, 94 usable wrong, and eight other unavailable.
The published scorer accepted two parseable exact replies with a `length`
finish, giving 1,147 total length finishes. The training and effort-pilot
receipts are outside these denominators.

The BLC-07 receipts cover 72 distinct development generator roots, with
64 reused across two initial depth bands and eight reused across four
extension depths. The direct-answer addenda reuse those roots. The 160
BLC-07 case/depth cells and the 128 original BLC-08 root/depth/cap pairs
are repeated observations. BLC-08 uses eight main roots and eight fresh
allocation roots. The three development panels contain 88 distinct
generator seeds and share a model checkpoint.

Both published behavioral EvalMath preflights reproduced their strict
`REDESIGN_OR_PILOT_ONLY` decisions. They use behavioral sham surrogates
and do not measure physical intervention dose. The recount uses exposed
development data and is descriptive.

## Reproduce on CPU

Input commit `bf5bbc657e4d51b2c787533cb9874c15c6733308`. SHA-256 of the
published `hosted_results/receipts.tar.gz` files follows.

| Archive | SHA-256 |
|---|---|
| BLC-07 | `1940971b194e9228fb8313e946816060655fd999231baf6c93001afd031a5862` |
| BLC-08 | `93453238e8880413d1d29e1edf465f0bfbe328eabafddd43bae37c5fc0a4e054` |

The [replay instructions](REPLAY.md) cover the offline checks and artifact
verification. The [manifest](manifest.json) pins both source archives and
checksums the bundle files. [Machine-readable recount](boundary_recount.json)
