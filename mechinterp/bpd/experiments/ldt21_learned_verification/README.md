# LDT-COMP-21: learned verification strategies and their computation costs

Follow-up to LDT18–20 in draft PR #211. All experiments are synthetic development studies, not native BPD mechanistic interventions or tests on pretrained models. Four executable campaigns (A, B/C, D, E) with all-root receipts. No prior confirmation cohort opened.

## A. Diagram ordering

Satisfiable planted pairwise Boolean constraints on randomly relabeled graphs. Train 60 roots (540 candidate/order pairs), dev 24, pilot 48 (12–16 variables, deeper than train's 8–12, plus ladder family absent from train/dev). Nine candidate orders: natural, two random, degree, BFS, DFS, greedy frontier, min-fill, reverse min-fill. Compile the same constraint under every order in one ROBDD manager per order. Verify planted truth, exact model counts across all orders, and independent enumeration of truth functions on the first eight train roots. The ridge model predicts log2(1+reachable nonterminal nodes) using graph/frontier/edge statistics. Choose regularization from .001/.03/.3 on dev; selected .3. The strongest fixed heuristic chosen on dev is BFS. The analytic frontier score compares the mean of 2^frontier, then edge span.

Pilot mean reachable nodes: natural 67.22917; random A 74.9375; random B 76.375; degree 65.625; BFS 19.83333; DFS 20.04167; frontier 19.97917; min-fill 23.91667; reverse min-fill 23.52083; analytic score 19.85417; learned 19.83333; hindsight candidate portfolio oracle 19.625. Learned and BFS each attain the candidate optimum on 42/48 roots. No learned advantage over strongest simple control; features and generating all candidate orders are uncharged here, so the learned selector has no demonstrated total-compute benefit. 101,376 direct truth comparisons and 1,188 order/model-count checks pass. Counts of repeated enumerations are not independent experimental units. The oracle is only the best of the nine orders, not the globally optimal variable permutation.

## B. Query value prediction

Uniform prior over binary unknown cells; stationary deterministic completions. Each available query reveals one cell. Stop or purchase up to three distinct queries, costs one or two certified-word units. Objective is unanimous output certificates minus query costs. Workloads are 32 planning and 64 evaluation draws, with evaluation coverage normalized to equivalent 32-word units. Repeated workload functions are allowed and weighted. Train 48 roots, 4–5 unknown cells, machine and parity workloads. Separate meta-train 32 roots, dev 20, pilot 48 with 6–7 unknown cells and unseen three-variable mux workload family. All are deterministic PRNG-generated development samples.

Train a ridge residual predictor of full exact Bellman action advantage minus immediate greedy net value on 6,051 state/query labels from train roots. Features include immediate certification gain, current coverage, remaining budget, cost, marginal sensitivity and paired-completion influence on each unresolved function. Choose stop bias from -1,-.5,0,.5,1 on dev evaluation; selected -1. The learned policy buys the best predicted positive-enough query, then replans; tie order fixed. Compare stop, greedy with stopping, forced greedy, receding two-step, learned, full exact horizon three. Compile complete reachable policy trees offline per root and score all compatible truth assignments. All emitted certificates checked against truth; exact plan utility equals Bellman optimum.

| Policy | Pilot evaluation net | Planning net | Work units |
|---|---:|---:|---:|
| Stop | 6.625 | 6.54167 | 32 |
| Greedy | 7.59635 | 9.66927 | 1555.44 |
| Forced greedy | 8.95964 | 11.91667 | 2367.94 |
| Two-step | 8.71094 | 12.32031 | 6222.48 |
| Learned | 9.08203 | 11.77344 | 3949.19 |
| Exact | 8.67448 | 12.35156 | 10505.31 |

The learned controller's small uncharged advantage over forced greedy is descriptive, selected on a development panel and partly driven by the synthetic mux family. It incurs greater planning work. No claim of statistical significance or neural transfer. The exact policy optimizes the planning sample, not evaluation; workload transfer error explains why the evaluation ordering need not follow the planning ordering. The learned controller has no general exact-optimality guarantee.

Work units = uncached planning-word certification inspections (including terminal coverage when first needed), per-query feature word scans, DP/greedy candidate arcs and linear score terms. All terms weighted one in the toy cost contract. These are operation counters, not CPU seconds or FLOPs. Masks, feature arithmetic within scans, BigInt width/popcount complexity, cache/hash overhead, preprocessing, final evaluation and offline training are not fully charged. Report all components in the receipt. The experiment does not establish measured latency.

## C. Planning-compute controller

Fit six separate pairs of regressors on the 32 meta-train roots to predict planning utility and log1p(work) from root features, using the frozen B model. For each price lambda, predict net minus lambda times predicted work and select an algorithm. Pay actual counted work of selected algorithm plus the separate root-feature pass and two linear predictions per candidate. Compare strongest fixed algorithm selected on dev at each price and hindsight evaluation portfolio oracle.

| lambda | Learned net | Dev-selected fixed net | Fixed |
|---:|---:|---:|---|
| 0 | 8.82943 | 9.08203 | learned query |
| .0001 | 8.50687 | 8.72284 | forced greedy |
| .001 | 5.80345 | 6.59170 | forced greedy |
| .005 | 2.426875 | 6.465 | stop |
| .02 | -9.655 | 5.985 | stop |

Negative result at every price. At .02 meta chooses stop on every pilot root but still averages 814 work units, vs 32 for direct stop. Do not invoke an expensive meta-controller when its maximum attainable improvement cannot pay its own cost. In particular, if a valid upper bound U on post-selection utility and known baseline value L satisfy U-L <= a lower bound on selection cost, then the controller cannot yield strictly positive net advantage over that baseline, regardless of its selected algorithm. This elementary bound assumes common utility and cost units and valid bounds; it does not supply those bounds for real deployments.

## D. Routing

Partial deterministic four-state transition contracts; each unknown cell has two permitted destinations including the reference. A known reset operation (symbol 8) resets to start. Each root contains 32 words. Train 48 roots (1536 words), dev 24, pilot 48 with 8–12 unknown cells and longer inputs; repeated+reset grammar is new. Certified outputs from conservative state-set propagation or stationary recursive search, plus a cascade. Exact stationary recursion lazily assigns unknown cells along the path; repeated cells reuse the assignment. Stops early on two possible output values; bounded variant returns unresolved on budget exhaustion. Independent explicit completion checks on first six train roots, and all issued certificates checked under reference truth. Initial attempt produced nonfinite features on empty suffix after terminal reset; repaired by guarding denominator and explicitly checking the empty suffix (227 cases). Preserve reset contract and reject uncertified semantics in any deployment.

Train ridge success and log-work predictors for each symbolic candidate. Cost of immediate fallback is F; symbolic candidate pays counted branches, reset scan, plus F if unresolved. Learned route additionally pays a scan and six linear predictions; hard gate skips model if this feature/score budget is already >=F. Costs are hypothetical, no neural inference or latency measured. On pilot, best simple cost vs learned vs gated learned at F=16/64/256/1024: 16/91.04362/17; 64/128.86849/65; 165.30273/234.86263/235.86263; 493.39714/576.59115/577.59115. Best simple here is descriptive minimum of fixed fallback/set/stationary/cascade on pilot; dev-selected fixed arm is preserved separately (fallback at 16; stationary at 64,256,1024). No learned improvement under the simulated price contract.

## E. Cheaper routing after D

Fresh roots 24101..24148 train, 24201..24224 dev, 24301..24348 pilot; same generator and new PRNG streams. Charge only inspected symbols in backward search for the latest certified reset instead of entire word scan; same symbolic algorithms otherwise. Fit empirical expected-cost tables by coarse unknown count and either full or suffix length; charge one lookup, charge suffix scan even if falling back. Last-symbol reset-only rule is a strong inexpensive baseline. This is a pilot-informed redesign, not a blind confirmation.

Pilot F=64: immediate fallback 64, last-reset 62.04167, suffix lookup 60.859375, dev-selected fixed set 74.89193, hindsight per-word portfolio oracle 43.62370. Modest improvement in this cost regime. At F=16 direct fallback beats the lookup; at 256 the simple set policy (165.64193) beats both lookup variants (~186.7); at 1024 cascade (517.48958) beats both (~527.7). Do not claim universal controller benefit. Combined D/E: 45,568 explicit completion checks and 389 empty-suffix checks; no issued certificate errors for reference tables, conditional on a valid contract. Independent completion enumeration is an oracle cross-check, not independent statistical evidence. D includes cap-abort checks; E uses exact stationary search only. Uncharged preprocessing/training, other feature arithmetic and actual runtime remain limitations.

## Replay and custody

From this directory (Node 22, no dependencies):

    node verify.mjs

All four campaign functions executed, committed, fetched again and replayed against their receipts with exact JSON equality in the execution runtime. Checkout wrapper pins source blob SHAs; recursive numeric comparison allows small floating-point differences in fitted regression coefficients across JS engine builds (integers, discrete actions, strings exact). Full train/dev/pilot ordering rows, meta/dev/pilot acquisition rows, per-root routing metrics, model coefficients and selection decisions retained. CI checks clean checkout.

No new neural mechanism experiment, physical intervention dose, or independent model roots; therefore no new mechanistic-resolution clearance asserted. LDT18's REDESIGN_OR_PILOT_ONLY remains in force, and all existing BPD confirmation cohorts stay sealed. The development panels are exposed. A future native experiment needs prospective root-level design, matched physical shams and the current EvalMath preflight before any confirmation release. Before claiming speed, measure actual feature extraction, solver cost, amortization, model fallback and scheduling latency under the same workload and compare against strong analytical controls.
