# LDT-COMP-19: stationary version-space acquisition

Exact finite development campaign, appended to LDT18 PR #211. No new neural runs, physical intervention, or confirmation release. This studies acquisition costs under a stated finite prior, not actual verifier latency.

A version space S contains static deterministic transition tables compatible with observations. C(S) counts planning words with unanimous outputs. Query j partitions S into nonempty reply classes A,B. All compatible completions have equal prior mass; each query costs one certified-word equivalent. Let F(S,h)=|S|J(S,h). Then F(S,0)=|S|C(S), and for h>0 the maximum is taken over stopping and F(A,h-1)+F(B,h-1)-|S|. This is an exact integer Bellman recursion. The worst-case recursion uses max(stop, min(child values)-1). The uniform prior is a declared toy assumption, not calibrated uncertainty.

A five-state witness has three unknown binary cells. One gate transition chooses one of two branch states, each with an unknown outgoing transition to a terminal state. Certifying [0,1] is worth four units (represented by four repeated copies of the word, i.e. a weight, not four independent observations). Every single query has zero immediate gross certificate benefit. With two queries, learning the gate and then the selected branch achieves four units at cost two. Greedy with stopping buys nothing; the best fixed subset has expected net zero. Forced greedy can solve the example because its tie-breaking picks the gate. Neither fixed pair guarantees certification on every completion. Independent explicit policy-tree enumeration agrees on the witness and 16 tiny variants.

Main experiment: 64 roots, six uncertain cells with two candidate destinations each, all 64 stationary completions equally weighted, 32 unique planning words and 32 separate unique evaluation words per root, word lengths 6–18, budget three, unit query cost. The allowed destinations include the original extracted LDT18 reference transition and one randomly selected alternative. No reference answer is used for query selection, except that the experiment generator constructs the allowed set around that table. Both planning and evaluation distributions are synthetic. Roots are not independent model checkpoints.

| Arm | Mean evaluation net | Mean queries | Mean planning net |
|---|---:|---:|---:|
| Stop | 21.15625 | 0 | 20.8125 |
| Random fixed order | 23.263671875 | 3 | 23.248046875 |
| Greedy with stopping | 23.84375 | 2.75390625 | 25.96484375 |
| Greedy full budget | 23.974609375 | 3 | 25.947265625 |
| Best fixed subset | 23.87890625 | 2.84375 | 25.671875 |
| Minimax adaptive | 23.673828125 | 2.64453125 | 25.607421875 |
| Bayes adaptive | 23.87109375 | 2.82421875 | 25.99609375 |

Exact adaptive dominates the compared policies on expected planning utility, as required by the Bellman optimum. On separate evaluation words, forced greedy wins by a small descriptive margin. No generalization or superiority claim. Test coverage is verified by iterating all 917,504 arm/completion/word combinations: when an answer is issued, it agrees with the complete true table; abstentions are permitted. The reference-table-only metrics are retained separately from averages over the completion prior.

The smallest useful version-space representation must preserve query reply partitions and terminal output unanimity, not merely marginal possible states. The next research target is prospective workload estimation, cost-aware verification and symbolic constraint representations that avoid explicit enumeration of all completions.

Replay (Node 22, no dependencies):
    node verify.mjs

The exact campaign function ran in a JS runtime and the fetched committed source matched its executed text. The replay wrapper is provided for clean checkout; it has not been run in that checkout here. This is an exact finite benchmark rather than a learned-model intervention, so the LDT18 preflight remains pilot-only and no new mechanistic preflight claim is made.
