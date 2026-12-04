# LDT-COMP-20: correlation-preserving symbolic version spaces

Companion to LDT18–19 in draft PR #211. Exact synthetic finite development, with no new neural checkpoint execution, physical BPD intervention, or confirmation release. This implementation uses a shared reduced ordered binary decision diagram (ROBDD) manager with exact BigInt model counts. It is not a general efficient solution to arbitrary verification problems.

## Certificate contract

Every unknown binary transition cell has one Boolean variable, shared over all occurrences. Let B be a nonempty constraint on complete stationary tables; the true table must satisfy B. For a word w, maintain one predicate p_s over assignments for each current machine state, initialized to true at the start and false elsewhere. For each operation a, distribute p_s to its successor: a known cell transports p_s unchanged; an uncertain cell transports p_s AND (NOT x_j) and p_s AND x_j to its two possible destinations. Merge arrivals by OR. Induction gives a partition of the assignment universe and an exact predicate for each state. OR the final predicates with output 1 to obtain f_w. Under B, output 1 iff B AND NOT f_w is unsatisfiable, output 0 iff B AND f_w is unsatisfiable, otherwise abstain. The router rejects an empty version space.

A conservative overapproximation B' containing B preserves soundness (assuming B contains the true table) but may lose coverage. Conversely, dropping compatible tables can create incorrect certificates. Even a tiny extra set of tables can destroy many unanimity certificates if those tables disagree on the outputs. Probability approximation alone does not certify a universal claim.

## Query planning and relevance

Use uniform prior over assignments satisfying B, nonnegative integer query costs, and workload C(B)=sum of certified-word multiplicities. Querying x_j gives two nonempty partitions B0, B1; skip queries with deterministic replies. With F(B,h)=#B times the optimal expected net value, use exact integer recurrence

    F(B,0) = #B*C(B)
    F(B,h) = max(#B*C(B), max_j(F(B0,h-1)+F(B1,h-1)-cost_j*#B)).

An ROBDD canonically represents each resulting constraint for the fixed variable order. Query replies update the constraint, not just marginal possible machine states. Same function roots within the workload are counted by multiplicity.

Support pruning theorem: suppose the workload outputs depend only on variables R, and the prior factorizes between R and its complement (including the unrestricted uniform product prior). Queries reveal one variable, cost nonnegative, do not modify the machine, and the objective is expected certified workload value minus cost with a maximum query budget. For each possible observation of the irrelevant variables, the resulting continuation policy on R is feasible without those queries. The outside observations give no information about R; randomizing among such policies cannot beat the optimum on R, and removing their nonnegative costs weakly improves value. Thus an optimal policy exists using only R. This argument fails for correlated constraints. Witness: output x0, constraint x0=x1, four certified-word units, costs (3,1), horizon one. The cheap proxy x1 lies outside output support and achieves net 3 vs 1 when restricted to output support. Preserve conditional reply laws and costs, not just terminal function support.

## Executed exact campaigns

- Reuse all 64 LDT19 roots (six binary cells; 64 completions, 32 planning and 32 distinct evaluation words per root, horizon three). Independent explicit-table oracle matches root optimum and first query. Cross-check all 256 stored LDT19 adaptive root aggregates (certificates, calls, evaluation net, planning net). All match. Mean evaluation net 23.87109375; mean planning net 25.99609375. Mean reachable nonterminal output nodes 39.578125; mean allocated manager nodes 479.53125 (includes terminals, intermediate operations and constraints). These counts are not memory or wall-time speedups.
- 16 new constrained roots: x0=x5 and (x1 OR x2), 24 completions per root and unequal costs. Explicit and symbolic planners agree; enumerate the constraint independently on accepted assignments and check exact cardinality.
- Large structured case: 64 uncertain cells, 2^64 completions, workload uses only states 0,1 and symbols 0..3. Eight variables in planning support [0,1,2,3,8,9,10,11]; 1,733 reachable output nodes across planning/evaluation, 23,418 total allocated nodes, 577 planner states. Exact value matches explicit 256-completion reduced oracle times 2^56; policies agree on all reduced assignments. Mean planning net 9.5 in units of the declared 64-word workload. This is a structured support-reduction witness, not evidence of tractability for arbitrary 64-variable workloads.
- Across the preceding explicit audits: 363,072 direct checks (includes truth-function evaluations and bundled root conditional count/certification checks), 68,160 symbolic per-prefix partition checks (counts from original, correlated and large/reduced panels), 83 planner/root comparisons (includes proxy and large checks). All assertions pass. Counts are deterministic finite checks, not independent observations.
- Variable ordering: equality of k-bit registers has 3k reachable nonterminal ROBDD nodes in interleaved pair order and 3*(2^k)-3 in grouped register order. Verified for k=2..12, exact model count 2^k in both. At k=12: 36 vs 12,285 reachable nodes (260 vs 24,571 allocated including intermediates). The grouped order must remember each first-register assignment before reading the second register. This is the familiar equality-function ordering obstruction, not a claim of novelty in BDD theory.

## Workload uncertainty

Normalize each certificate indicator c_S(w) to [0,1]. For a fixed starting constraint and m binary cell queries, at most K=sum_{j=0}^h binom(m,j)2^j partial query assignments are reachable (constraints can merge or eliminate states). For n IID workload words from a stationary law, simultaneous Hoeffding + union bound gives sup_S |empirical_mean c_S - true_mean c_S| <= sqrt(log(2K/delta)/(2n)) with probability >=1-delta. For any fixed feasible policy, its terminal-state distribution over version spaces depends on the completion prior and its query decisions, not a subsequent independently drawn workload word. Uniform error therefore transfers to every policy, including the empirical-selected one. With workload total value W and common query costs, policy value error <=W*epsilon, so an empirically eta-suboptimal policy has population regret <=2W*epsilon+eta. This is a sufficient finite-sample bound, not a guarantee for nonstationary workloads, misspecified completion priors, or an evaluation oracle selected on the same data. If the query interface depends on each workload word or observations are correlated with the word draw, the theorem needs a revised contract.

A two-cell witness changes the entire workload from words depending on x0 to words depending on x1. A planning-optimal query then yields evaluation net -1 versus evaluation optimum 3, despite exact planning and valid certificates.

Fresh workload-size development panel: 48 roots 21001..21048, same six-cell uncertain-table generator. Separate deterministic PRNG streams draw 512 planning words and 256 evaluation words with replacement; nested planning prefixes 32/128/512. These are pseudorandom samples from the declared synthetic generator, not a certified physical IID process. Duplicate words are permitted and correctly weighted. Scale query cost by sample size/32, then express utilities in equivalent 32-word workload units. Evaluate over all 64 stationary completions. Compare with hindsight optimum on the evaluation sample, which is not available to a deployed planner.

| Planning words | Mean evaluation net | Regret to evaluation-sample oracle | Mean queries |
|---:|---:|---:|---:|
| 32 | 23.74609375 | 1.0758463542 | 2.796875 |
| 128 | 24.3141276042 | .5078125 | 2.9895833333 |
| 512 | 24.5387369792 | .283203125 | 2.984375 |
| Hindsight evaluation oracle | 24.8219401042 | 0 | n/a |

The panel is a development sample of one finite grammar; no confidence interval or independent model transfer claim. The larger sample reduces observed regret by ~73.7% relative to 32 words. It does not eliminate distribution shift.

## Bounded acquisition audit

An executable depth-d policy that stops at the cutoff gives a lower bound L on the full-horizon optimum. At the cutoff, a cheap upper bound is max(current certificates, workload size minus the minimum cost of one query) when queries remain, otherwise current certificates. A tighter upper bound grants a separate optimal query sequence to each true compatible completion, while preserving the ordinary requirement that certificates be unanimous over the version space after the chosen queries. This is an information relaxation: a real adaptive policy cannot use hidden truth to select a query. Sum the per-completion optima to upper bound the Bayesian objective. Propagate both bounds through the same Bellman max/sum recurrence for d steps. Then optimality gap of the feasible truncated policy is at most U-L. At full horizon, the bounds coincide. The lower-bound action alone is deployed in this audit; the privileged upper bound is only an offline certificate, never used as a reply or to select the action.

Separate bitmask implementation replays 64 exposed LDT19 planning roots, checks all 64 original exact values and 768 lower/upper inequalities, plus monotonic tightening with search depth.

| Depth | Lower | Cheap upper | Clairvoyant upper | Actual regret |
|---:|---:|---:|---:|---:|
| 0 | 20.8125 | 31 | 26.25146484 | 5.18359375 |
| 1 | 23.1328125 | 30 | 26.232421875 | 2.86328125 |
| 2 | 24.84765625 | 29.0078125 | 26.19848633 | 1.1484375 |
| 3 | 25.99609375 | 25.99609375 | 25.99609375 | 0 |

Depth-two DP uses 73 main states vs 233 full, but its cheap certified gap averages 4.16015625. The clairvoyant gap averages 1.35083008 and needs 2,240 auxiliary memo states and 3,840 auxiliary arcs on average; it is more work than full DP on this small panel. No latency or general scaling claim. Actual compute overhead is not charged to the synthetic utility; these are counters of specified search operations, not wall-clock measurements.

## Reproduction and limits

Node 22, no dependencies:
    node verify.mjs

Both campaign functions were executed in the JS runtime, source text retrieved from GitHub and verified against the executed source, all-root receipts committed, and the 64 previous exact values and 256 previous root aggregates cross-checked. The standalone replay wrapper checks the Git blob hashes and reproduces the receipts, including the previous-receipt comparisons. All results are exact toy computation or descriptive synthetic workload development results; no new preflight clearance is asserted. PR remains draft; the LDT18 native-mechanism gate remains REDESIGN_OR_PILOT_ONLY. Future work: smarter BDD ordering, branch-and-bound that actually saves measured computation, and verification against realistic correlated workloads with version-integrity checks.
