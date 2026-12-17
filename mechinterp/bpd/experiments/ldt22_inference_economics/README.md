# LDT-COMP-22: hierarchical inference economics

Two exposed synthetic development experiments; no new pretrained model, native physical intervention, or confirmation. Prior LDT19–21 exact checkout workflows passed before this addition. The LDT18 resolution gate and existing BPD confirmation seals remain unchanged.

## Contract and bounds

Uniform prior over independent binary completion variables. Each deterministic query reveals one variable at cost 1–3; at most h distinct queries. Stop utility is the number of workload output functions constant on the current nonempty version space. Duplicate functions count with multiplicity. Planning uses 32 function draws; separate evaluation uses 96 draws with utility scaled to 32-word equivalents. Work prices are in certified-word equivalents per counted operation. The generator samples machine, parity, mux, and mixed workloads. These are finite toy mechanisms, not production verification tasks.

Let L be any feasible policy value and U a valid upper bound on the best value. If U-L <= the lower bound on the cost of an additional planning procedure, that procedure cannot strictly improve net value over the incumbent on the declared planning workload. This statement does not show that a procedure whose cost is below the gap is profitable. Already incurred computation is sunk.

For an initial feasible stop policy C and an additional counted-compute budget D in utility units, maintaining an incumbent L>=C and charging at most D additional planning cost proves L - extra_cost >= C-D. The theorem applies to the planning objective and counted operations only; it does not bound test-workload regret or uncounted physical runtime.

An exact analytical bound uses mandatory variables: a variable j is mandatory for a Boolean workload function f if f(x xor 2^j) != f(x) for every assignment x. In a product-cube version space obtained by individual variable queries, a certificate of f requires querying every still-unknown mandatory variable: each unqueried variable admits a paired assignment with opposite output. Therefore functions with more remaining mandatory variables than available queries cannot be certified in any continuation. Let P be the count of functions not excluded (with multiplicity), cmin the cheapest remaining query, and C current coverage. Any continuation either stops with C, or pays at least cmin and certifies at most P, so max(C,P-cmin) is an upper bound. With correlated constraints or more general observations, the paired assignment may be excluded and this argument needs revision. Candidate query upper bounds average child bounds and subtract the actual query cost. The branch-and-bound solver prunes candidates whose upper bound cannot exceed a feasible incumbent. Learned scores only reorder candidates and never enter a proof of correctness.

## A: depth-staged planner and branch-and-bound

Train 32 roots (4–6 variables, horizon three); dev 16; pilot 48 (6–8 variables, horizon four, includes unseen mux and mixed workload families). Ridge fit to 5,622 exact action residuals. Compare stop, receding one-step greedy, forced greedy, receding two-step, full DP, analytical branch-and-bound, mandatory-variable bounds, learned candidate ordering, and two depth-staged planners. The latter share coverage caches between stages, but interrupted stages are discarded. At each completed depth, preserve the best feasible whole policy. Stop when spending gate/cap rejects the next stage. The root upper bound is max(C,32-cmin) until exact full depth is reached. Development selects downside budget from .5/1/2/4 separately for each price; .5 at all prices. Price zero disables the cap.

192 exact planning-value cross-checks and 1,280 lower/upper comparisons pass across dev and pilot. Capped spending and incumbent lower-value properties checked for every priced run. Issued certificates checked on all completions. Ties may produce different policies with the same planning value.

| Pilot fixed solver | Mean planning states | Mean units | 48-root measured compile ms |
|---|---:|---:|---:|
| Exact | 1087.3333 | 36729.875 | 1898 |
| Analytical B&B | 771.3125 | 39709.5833 | 3034 |
| Mandatory B&B | 771.3125 | 53045.5833 | 3161 |
| Learned B&B | 772.7083 | 54931.9167 | 3290 |

Pruning saves memoized states but its overhead exceeds savings. The mandatory bound adds little pruning on this panel. Learned ordering incurs more computation than the analytical alternative. Equal exact planning value does not imply equal evaluation utility. All four costs/timings retained.

At prices 0/.0001/.001/.005/.02, staged hierarchy evaluation net = 8.37370/5.99454/6.04106/5.82611/5.78611. Direct stop = 6.48611/6.48281/6.45311/6.32111/5.82611. All 48 priced pilot staged searches encounter aborts. Unsuccessful stages still pay work. This is a negative economics result despite valid downside caps. The learned final stage is not reached under these positive prices.

Unit accounting: uncached word coverage inspections; candidate arcs (ranking and evaluation); mandatory scans, bound calls, linear score terms, gates and policy assembly. Mask generation and model fit are offline; split creation, hashing, popcount, arithmetic and other bookkeeping incompletely counted. Work is a hypothetical proxy, not CPU FLOPs or a price calibrated to time.

Timing: actual Date.now aggregate wall clock in the execution runtime; one serial compile per pilot root and arm, engine initialization and assembly included, workload generation/training/evaluation excluded. Coarse clock and sequential nonrandomized arm order, no independent timing repetitions. Measurements are descriptive; small timings near resolution are unreliable. Timing is not used to select a policy and is not included in deterministic receipt replay.

## B: micro-commit policy search

Fresh dev 16 roots (26101..26116), pilot 48 (26201..26248), all deeper 6–8 cell worlds from four families. Redesign motivated by A's negative result, not blinded confirmation. Group identical planning function masks and charge grouping once per root, then count distinct function inspections. All fixed and incremental arms use the same grouped representation; this is not a matched comparison of grouping against A because roots differ.

Maintain a mutable feasible policy tree. At each currently unexpanded stop leaf, prioritize branch-mass-weighted optimistic gross improvement. Evaluate candidate single queries in cost/index order. In bundle modes, evaluate complete two-query subtrees with independently greedy second queries (stop is available in each child). The limited bundle arm tries only the first two candidate first queries for bundle proposals, after single-query proposals. Keep the best completed improving proposal even if interrupted; no incomplete subtree enters the incumbent. Recompute ancestor values exactly after accepted edits. Every acceptance weakly increases feasible planning value. Enforce the counted-cost cap on proposals and path edits. Development selects D from 0/.5/1/2/4 at each price and arm; at .001 and higher it selects 0, which returns the original stop policy at identical counted cost. All 2,688 additional bound/cap comparisons pass. Certificates checked on all completion assignments; no certificate failures under the supplied contract.

| Pilot at price .0001 | Net | Units | Total coarse compile ms |
|---|---:|---:|---:|
| Stop | 6.549820 | 57.354 | 2 |
| Greedy | 7.108870 | 1276.75 | 27 |
| Forced greedy (best dev algorithm) | 8.460749 | 3508.833 | 67 |
| Two-step | 8.232553 | 7774.292 | 335 |
| Exact | 6.515007 | 24658.958 | 1557 |
| Micro | 7.131392 | 1281.563 | 33 |
| All first-query bundle proposals | 8.467451 | 5985.208 | 133 |
| Two-first-query bundles | 8.718584 | 4289.854 | 86 |

At .0001 the limited bundle arm has descriptive +0.257835 utility vs dev-selected forced greedy, at greater measured/counted work. It uses much less compute than exact on this panel. At price zero, the development-selected limited bundle arm has 9.147569 test utility; all-first-query bundles 9.157118; exact 8.980903. Planning utility of limited bundles is 11.710938 vs exact 12.373698. Evaluation difference can arise from workload estimation and different policy choices, not better solution of the planning problem. At higher prices the zero cap only ties stop. No significance, universal gain, or actual neural inference claim.

Unit accounting differs from A: grouping, distinct function inspections, candidate arcs, gates, and accepted tree path edits. Leaf traversal/ranking, map export (evaluation representation), uncharged bookkeeping, generator and training excluded or incompletely counted. Actual coarse timing includes these planner operations, and excludes generation/scoring. Do not compare priced results across A/B as if the proxy or root sets were identical.

## Reproduction

Node 22, no dependencies:
    node verify.mjs

Both campaign functions executed in the JS runtime, source fetched and byte-matched. The verifier checks deterministic receipts and source blob provenance; timing receipts are observations, not expected reproducible numbers. Repository checkout CI added separately. Full all-root receipts include costs, stages, selected downside limits, and negative arms. No new mechanistic-resolution clearance; the proper next step is prospective workload and measured-compute evaluation, including an exact low-overhead baseline and charging preprocessing, before any native neural test.
