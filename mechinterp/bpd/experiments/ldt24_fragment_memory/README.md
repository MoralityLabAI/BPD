# LDT-COMP-24: compositional fragment memory

Synthetic finite development experiments following LDT23 in draft PR #211. No new neural checkpoint execution, native BPD mechanistic intervention, measured latency or confirmation release. All existing confirmation seals remain intact.

## Exact residual equivalence

Let S be a nonempty version space, with uniform independent binary variables conditioned on a partial assignment. For each workload function f, restrict it to S. Functions constant on S stay constant after further queries; their total weight C0 is an additive constant in every continuation value. Canonicalize each remaining restricted Boolean function modulo its complement on S, preserving multiplicities. If two subproblems have the same residual weighted multiset, corresponding query costs, reply laws and remaining horizon, every feasible continuation policy has the same relative expected utility after removing C0. Thus an optimal continuation is transferable. This is a sufficient criterion, not a complete policy-equivalence test, and it does not preserve answer labels. Certificates are always computed against current functions and the current version space. Correlated priors or changed query interfaces require separate equivalence evidence.

## A: scalar DP fragments

Eight shared and eight unrelated sessions, 40 requests each, 6–7 independent binary variables and horizon three. Each task joins two banks of 24 planning functions (48 evaluation functions) by known gate x0. Shared sessions reuse eight independently generated banks in different pairings; unrelated sessions generate new banks for every request. Repeated whole-task IDs are possible only in shared sessions. Both panels deliberately use a supplied gate grammar, not real neural workloads.

Compare immediate stop, receding greedy, unrestricted exact DP, whole-task handles, persistent generic fragments at all nonterminal depths, generic fragments at deeper states, and structural handles for subproblems after fixing x0. Generic key includes session scope, exact residual version space, horizon, query costs, and the sorted weighted nonconstant truth masks modulo complement; stored value subtracts the constant offset. Structural handle uses the trusted bank identity and normalizes the gate branch to zero. The fragment stores a scalar optimal value and action; reconstructing the executable subtree may require further solves. Cache capacity 64 or 256 toy slots. Scalar records cost one slot; whole policies cost their number of tree nodes. Key sizes and registry storage are excluded from capacity, so this is not equal physical memory.

All 6,400 root optimum checks and 4,080 cache-hit value/action checks agree with an independent ungrouped explicit-mask dynamic program. All 15,249,664 emitted-certificate checks pass under the supplied true-function contract. These counts involve repeated finite completions and are not independent statistical observations. On shared sessions, 256 slots:

| Algorithm | Mean work | Net at .001 |
|---|---:|---:|
| Greedy | 65076.125 | 208.673875 |
| Exact | 291380.625 | -18.154063 |
| Whole handle | 223100.5 | 50.126063 |
| Generic all | 2082091.625 | -1808.865063 |
| Generic deep | 480314.375 | -207.087813 |
| Structural fragments | 302379.625 | -29.153063 |

Generic all averages 233.875 hits, including 215.25 between distinct requests. Signature creation dominates saved work. Structural fragment handles still lose against recompiling exact or greedy policies. Unrelated workloads also lose; all arms retained. Work includes grouped coverage scans, candidate arcs, assembly, explicit insertion-sort comparison counts and key lengths, lookup/registration/insertion/eviction and specified metadata checks. Mask generation, independent validation and actual latency are unpriced. The structural adapter is trusted, not an authenticated implementation.

## B: complete gate-first subtrees

Fresh development sessions 35001–35008, both shared and unrelated. Restrict the root policy class to stop or query the known gate x0 first; then solve each branch exactly. A branch fragment is a complete executable subtree in gate-zero canonical coordinates. Transport gate-one by shifting each complete-assignment index by one, preserving all remaining coordinate labels. Cache bank identity, session scope, costs, horizon and dimension; register the full branch descriptor once. On each reuse, audit the descriptor independently and compare all actions and value with an independent full DP oracle. Full per-hit audit is outside the hypothetical priced workload; a trusted adapter is assumed to attest the bank identity. No real authentication or version-drift service. Session scope fixes the semantics for this experiment.

The gate-first optimum is max(stop, expected exact continuation after querying gate minus its cost). This is exact in the restricted class, not necessarily globally optimal. Compare cold gate-first and whole-task gate-first cache to isolate reuse from restricting search; include unrestricted exact, whole exact and receding greedy. The greedy arm is evaluated by its executed policy, not its stored one-step root estimate. The initial validation attempt caught precisely this mismatch; no result from that aborted attempt is included.

Shared sessions, 256 slots:

| Algorithm | Gross evaluation utility | Counted work | Net at .001 |
|---|---:|---:|---:|
| Greedy | 275.445313 | 63943.625 | 211.501688 |
| Unrestricted exact | 277.609375 | 291347.375 | -13.738 |
| Whole exact | 277.609375 | 230545.5 | 47.063875 |
| Gate-first cold | 264.8125 | 92461.5 | 172.351 |
| Whole gate-first | 264.8125 | 84748.5 | 180.064 |
| Complete subtree cache | 264.8125 | 18141.875 | 246.670625 |

Matched gate-first work reduction ~80.38%; average 72 of 80 branch requests hit, 63.125 cross-whole-task hits, 8 builds and 8 registrations. All three gate-first variants have identical policy value in the restricted class; mean planning regret versus unrestricted exact is 15.9375 per 40-task session. At .0001, greedy net 269.05095 beats subtree net 262.998313. In unrelated sessions at .001, greedy net 197.509875 and cold gate-first 173.285688 beat subtree net 127.191313 (256 slots); no cache hits. All 2,560 unrestricted exact checks, 3,840 restricted optimum checks, 7,948 cached subtree action checks, and 14,895,296 emitted-certificate checks pass. All results are finite exact evaluations or descriptive exposed development sessions. Cost proxy differs from actual runtime; no physical-memory or measured-speed claim.

## C: approximate reuse

For fixed feasible policies, common costs, prior and query semantics, represent workloads by equally weighted multisets of functions modulo complement. Let d be their L1 multiplicity difference (equivalently 2W*TV for equal total weight W). Every feasible policy's change in expected coverage has magnitude at most d/2: the positive and negative differences each sum to d/2 and certificate probabilities lie in [0,1]. Thus the regret of the old optimum on the new workload is at most d (plus old optimization error if relevant). This bound is on decision utility; it cannot justify replaying old answer labels. The experiment evaluates fixed donor policies under current masks, so soundness is separate from regret.

48 base workloads; replace 1,2,4,8 planning functions, evaluate donor vs independent exact optimum. All 576 inequalities (nonnegative regret, regret <= d, d <= 2k) pass. Mean regret .1354167/.2109375/.4244792/.7994792. Mean d 1.875/3.875/7.625/15.25. Max regret .625/.625/1.25/2.375. A budget-2 reuse gate accepts 48/3/0/0 respectively. This is an offline audit of a conservative admission bound, not a deployed adaptive approximate-cache experiment.

## Reproduction

Node 22, no dependencies: node verify.mjs

Campaign functions executed, fetched from committed sources and replayed. Root-level receipts, source blob identities and previous source provenance included. The first attempted larger script did not parse; the committed smaller solver replaces it. The LDT23 engine-dependent native sort counter failure is corrected separately using explicitly counted insertion sort; old receipts preserved in git history. No inference from failed launch attempts. LDT24 checkout CI added; completion pending. LDT18 remains REDESIGN_OR_PILOT_ONLY. No new mechanistic-resolution clearance or confirmation release.

Next: automatically infer candidate decomposition gates, estimate expected reuse without trusting future arrivals, and use approximate utility bounds with independently validated versioned contracts. Measure real signature, compilation, memory and execution cost before claiming production benefit.
