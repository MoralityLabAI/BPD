# LDT-COMP-25: discovering reusable computational structure

Synthetic finite development only. Follows LDT23–24 in draft PR #211. No native neural intervention, actual inference latency, production cache, or confirmation release.

## Conditional policy transport

Let a known finite product-cube version space have uniform independent binary variables. After querying a candidate gate g, restrict every Boolean workload function to each reply and remove the fixed coordinate, preserving the order of remaining coordinates. Group nonconstant residual functions modulo complement with multiplicities. Constant functions contribute an additive offset C0 to every continuation's value. Matching residual multisets, conditional priors, remaining query costs, query interface and horizon imply equal relative continuation utility for every feasible tree, and hence exact transport of an optimal policy. Evaluate the transported tree and issue certificates against current functions, never replay cached output labels. This is sufficient equivalence under the specified contract, not arbitrary Boolean equivalence or automated discovery of arbitrary coordinate permutations.

A branch-normalization algorithm selects the fixed gate bit and packs the remaining assignment-index bits. Independently compare every packed output bit with the explicit assignment-index embedding on small random functions: 3,056 comparisons per campaign, all pass. Query labels are lifted back into original coordinates. Conditional exact policy values use a uniform prior, 24 weighted planning functions, 48 separate evaluation functions normalized to 24-word units, and integer query costs 1–2.

## A: gate discovery with sorted exact residual keys

Randomly relocate the synthetic decomposition gate on every new request. Independently shuffle branch-bank functions and complement their outputs before joining. In shared sessions, eight reusable banks are paired and about 18% of arrivals repeat a previous whole task. In unrelated sessions, new banks appear at every request. Uniform product prior and preserved ordered remaining coordinates are supplied. Gate identity is available only as a training label and in known-gate controls, not to the tested discovery algorithm. No trusted bank identity supplied to fragment cache. Whole-task issued-ID cache is a privileged baseline. Families are mixed, parity, conjunction, mux; mux absent from training families. Eight 24-request train sessions (1056 gate-candidate rows, 5–6 variables), four 24-request development sessions, six 36-request pilot sessions per shared/unrelated panel (6–7 variables; same six seeds across both panels). These are exposed synthetic development data, not independent native model roots.

Fit ridge regression on exact hidden-gate labels from eight features: intercept, average Boolean influence, active-function fraction, conditional constant fraction, conditional coverage imbalance, mean branch bias, query cost, and minimum branch coverage. Compare immediate one-step coverage minus query cost, analytical influence, learned gate ranking, and learned plus recent fingerprint-frequency ranking. Choose history coefficient from 0/.15/.5 and admission count from 1/2 on dev net at price .001; selects 0 and 1, respectively. History scoring/updates still charged in that arm. A cache miss compiles exact conditional continuation, a hit transports a stored executable subtree and adjusts its constant offset. First query is restricted to chosen gate, or stop if gate-first value is worse than stop. Receding greedy baseline scored by its realized full policy. Every reused subtree audited against an independent ungrouped exact conditional DP. All policies checked for feasibility and soundness under current masks.

| Shared pilot, 36 requests | Gate accuracy | Mean cross-task hits | Counted work | Gross evaluation utility | Net at .0001 |
|---|---:|---:|---:|---:|---:|
| Greedy | n/a | 0 | 33072.1667 | 121.375 | 118.067783 |
| Exact | n/a | 0 | 255779.5 | 127.291667 | 101.713717 |
| Whole handle | n/a | 0 | 243961.5 | 127.291667 | 102.895517 |
| Known gate cold | 1 | 0 | 106086.3333 | 126.65625 | 116.047617 |
| Known gate cache | 1 | 59.3333 | 59393.8333 | 126.65625 | 120.716867 |
| Immediate gate cache | .222222 | 10.6667 | 163571.5 | 130.510417 | 114.153267 |
| Influence cache | .777778 | 43.5 | 112658.5 | 127.90625 | 116.6404 |
| Learned cold | .949074 | 0 | 130501.6667 | 126.25 | 113.199833 |
| Learned cache | .949074 | 55.6667 | 88780.1667 | 126.25 | 117.371983 |
| History cache | .949074 | 55.6667 | 120466.6667 | 126.25 | 114.203333 |

Learned gate identification is 94.9074% in both panels. On shared sessions mean planning regret per 36-task session is 0.916667 for learned vs 43.395833 for greedy and .5625 for known gate. Work reduction vs matched learned cold is ~32.0%; still loses to greedy after work price at all three reported prices. No unrelated fragment hits, and reuse machinery adds overhead. The history coefficient selected as zero illustrates no benefit from the added history machinery in this pilot. All 1509 hit audits, 3888 exact/restricted-policy value checks and 6267120 emitted-certificate checks pass. Planning and evaluation sample objectives differ; higher evaluation utility from suboptimal planning is not a proof of better planning.

## B: sampled features and collision-verified residual index

Fresh train/dev/pilot sessions (37001–37008, 37101–37104, 37201–37206 per panel), same generator contract. Fit separate ridge models using first 4,8,12,24 randomly ordered planning functions. Select sample count by dev net at price .0001, chooses 8. Dev gate accuracy .645833/.739583/.854167/.927083. Full-profile model retained as control. Avoid sorting and serializing full multisets for cache indexing: use a commutative 64-bit hash of normalized masks/multiplicities and exact metadata. The index is not a proof: every candidate hit must match full residual Map and metadata, and a mismatched bucket is treated as a cache miss. One candidate per hash bucket; collisions can reduce reuse but cannot create an incompatible hit. Store complete trees and their relative exact value; recompute offsets and score on current functions. Independent DP validates actual conditional tree value. A deliberately forced single-bucket test on seed 37301 produced 45 rejected collisions, 2 verified hits and 46 builds over 48 branch requests, with zero root planning regret on that particular stream. No claim of cryptographic collision resistance, malicious memory integrity or general no-regret under collisions.

| Shared pilot | Gate accuracy | Mean work | Net at .0001 |
|---|---:|---:|---:|
| Stop | n/a | 900 | 3.826667 |
| Greedy | n/a | 31727 | 111.348133 |
| Exact | n/a | 278859.3333 | 90.60365 |
| Known gate cache | 1 | 53273.8333 | 113.19345 |
| 8-function influence | .722222 | 97811.1667 | 111.531383 |
| 8-function learned cold | .787037 | 128376.6667 | 107.099833 |
| 8-function learned cache | .787037 | 88933.6667 | 111.044133 |
| 24-function learned cache | .976852 | 80154 | 110.505433 |

The sampled learned cache does not beat greedy; the tiny descriptive influence advantage at .0001 is not a confirmation. Full-feature discovery more accurately finds reusable banks, giving less total work than sampled learned discovery on the shared panel, despite higher feature cost. At higher prices, cheap baselines dominate. No unrelated hits. All 1320 pilot hit checks, 2592 root checks, 4463608 emitted-certificate checks pass, plus separate forced-collision and cofactor audits. Gate detection estimates structure, not its economic value; correct discovery may still be unprofitable.

## Accounting and limitations

Costs are hypothetical work units: grouped coverage scans, solver arcs, tree assembly, feature inspections/popcount proxy, linear score terms, cofactor bitwise operations, explicit sorted signature comparisons/length or unordered signature arithmetic, equality lookups, storage/eviction and history. The whole handle baseline assumes trusted whole-task identity. Both exact cache keys are scoped to a common versioned toy schema, uniform prior, residual costs and horizon; no arbitrary semantic identity is inferred. Cache capacity 128 policy tree nodes; residual maps, key bytes, metadata and history not fully included in capacity. Signature construction/matching charged, but BigInt operand widths, actual hashing and map overhead, generator, model fitting, independent audit and scoring not priced. No real cryptography, measured latency, or native transformer inference. This is an exploratory synthetic finite experiment. Strong analytical controls retained. Two initial attempts stopped on syntax/helper errors and yielded no data; committed scripts are successful corrected implementations. B is a pilot-informed redesign with fresh roots. No release of existing BPD confirmation cohorts. LDT18 remains REDESIGN_OR_PILOT_ONLY; no new mechanistic-resolution clearance.

## Reproduction

Node 22, no dependencies:

    node verify.mjs

Both functions executed and replayed against receipts from their committed GitHub sources. Receipt includes session-level aggregates, dev choices, learned coefficients and all audit counts. Per-request traces regenerate. Checkout workflow verifies source blob identities and deterministic results, allowing tiny floating point differences in ridge coefficients. Timing not measured. Next: content-addressed reusable policy DAGs and an admission gate that estimates value of reuse before paying full structural discovery and policy compilation costs.
