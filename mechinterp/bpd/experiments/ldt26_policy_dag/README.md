# LDT-COMP-26: immutable content-addressed policy memory

Synthetic finite development follow-up to LDT25 in draft PR #211. No new neural checkpoint, native intervention, measured runtime, actual memory-byte comparison or confirmation release.

## Policy and contract separation

An executable policy is a finite tree with Stop and Query(j,left,right) nodes. Interning an exact structural tuple (query index, ordered child IDs) shares immutable syntax without changing the sequence of executed queries. By induction on the original tree, following any observation history through the interned graph executes the same ordered queries and stops at the same point. The DAG shares syntax, not a semantic claim that the policy is optimal or that a certificate is valid. Root records carry the residual function multiset modulo complement, costs, horizon, fixed uniform-product prior/schema, relative value and origin. Every candidate cache hit requires exact residual-map equality and metadata equality; hash collisions cannot authorize a hit. Coordinates and costs are transported as in LDT25. Constant-output offsets are recomputed for the current contract. Actual certificates are evaluated from current masks, never cached answer labels.

Do NOT eliminate Query(j,left,right) when left=right. The query can improve certification even if the remaining policy is identical. A two-bit witness with 24 copies of x0, query cost one and horizon one gives net 23 from Query(0,Stop,Stop), versus zero from Stop. The same query syntax gives net -1 on 24 copies of x1. Hence shared syntax does not imply shared utility. Both child edges count as separate references even when they target the same node.

## Ownership and admission contract

The graph intern index uses exact structural keys and immutable node objects. Each node's reference count equals its number of incoming live edges (with multiplicity) plus the number of resident root records referencing it. Each edge points to an older node ID. Releasing a root recursively deletes nodes only when their counts reach zero; child edges are then released. An independent audit reconstructs counts from all resident roots and edges, traverses reachability, and checks index consistency, acyclicity and frozen nodes. Session teardown releases all roots and must leave zero graph nodes.

Sequential request lifecycle: borrow any resident roots for the two branches, compile misses, execute the chosen gate-first policy directly through tree or DAG pointers, then admit pending misses. No evictions/writes occur during execution. During DAG admission, the candidate root is temporarily pinned while the LRU eviction routine runs. If its own metadata plus unique reachable nodes cannot fit, release the candidate without evicting existing entries. Steady-state occupancy never exceeds the configured logical cap. Staging may temporarily exceed it; separate peak reported. This is NOT a concurrent or strict peak-memory budget protocol. Reference counting, intern index, history, object overhead and metadata have actual byte costs not measured here.

The comparable tree/DAG capacity model charges one slot per cache root, one slot per residual-function/multiplicity entry, and one per stored tree occurrence or unique DAG node, respectively. This improves on earlier node-only capacity, but key lengths, history, map/object overhead and varying BigInt widths are still not byte-priced. Staging, node-count and tree-equivalent metrics are reported separately. "Second-touch" counts previous/current branch requests to a hash bucket, not distinct tasks or verified identity; collisions may affect admission, never correctness. First-touch and second-touch share LRU; no marginal-cost admission model trained.

## Experiment

Reuse frozen LDT25 full-profile ridge gate coefficients from receipt blob 8ffac86d8a3141afbc25cead6cde226a99b01fb2; vendored generator/compiler/packed cofactor/profile code from source blob 8f3c3edbc8a493e7cf20b614df98d59620beefe5. New seeds 38001–38006, 48 requests per session; shared and unrelated panels use the same six seeds. 6–7 independent binary variables, hidden gate moves across coordinates, shuffled/complemented branch functions, 24 planning and 48 evaluation functions, horizon three, integer query costs one or two. Shared sessions draw recurring banks; unrelated sessions generate fresh banks. No true gate/bank identities supplied to tested discovery/cache arms. No model retraining in this campaign. Capacities 64/128/256 slots applied to repeated sessions, not 36 independent roots.

Compare greedy, unrestricted exact, cold learned-gate-first, and content-verified tree/DAG caches with first-touch or second-touch admission. Gate-first is optimal only within the chosen root-query-or-stop class; its branch subtrees are exact. Exact and restricted values cross-checked against independent ungrouped DP; every hit's realized value independently checked; each cache arm executes the same full query path as cold gate-first for each completion. Costs include profile inspection, linear score, cofactor operations, residual canonicalization/hash arithmetic, grouped solver scans/arcs, assembly, lookups/equality checks, interning, reference edits, admission, metadata, storage/eviction, teardown. Mask generation, BigInt operation widths, actual Map/key/object costs, final scoring, independent audits and historical memory storage unpriced. These are deterministic operation counters, not FLOPs or measured CPU time.

A cold-baseline accounting correction removes unused signature creation from the no-cache arm. Original source c248c1982bd8e53e7431bd6dffcb210cb90dd705 and receipt 6c989715f3d30fbb3d37796ee7fcadf51b815bf8 remain in history. Updated source bb0af59b6a0758c267e58174655ab9426718251b and receipt de116bc9cefc407dc80782a2c092d074ed9f0b48 replay with every cached-arm aggregate unchanged.

### Shared panel results (mean per 48-request session)

| Capacity | Tree hits/96 | DAG hits/96 | Tree work | DAG work |
|---:|---:|---:|---:|---:|
| 64 | 21.8333 | 29.5 | 180279.8333 | 174092.6667 |
| 128 | 52.5 | 64.1667 | 146247.1667 | 133538.3333 |
| 256 | 82.3333 | 84.6667 | 106915.6667 | 103384.1667 |

Both caches here use first-touch. At 128 slots the DAG's mean resident policy storage is 9.673611 unique nodes versus 37.888889 tree-equivalent occurrences, ~74.5% compression of the DAG's resident policy-node content. This is not a 74.5% reduction in total cache bytes or a comparison holding root residency identical. Mean total logical occupancy 112.451389 vs tree 115.076389. Mean DAG staging peak 142.333333 exceeds cap 128 transiently. At this capacity tree/DAG work differs ~8.69%; DAG's 11.6667 additional hits out of 96 branch requests decrease recompilation. Mean cross-task hits 47.5 vs 58.5. Both output exactly the same policies as the cold gate solver.

| Shared 128 slots | Gross evaluation utility | Work | Net at .0001 |
|---|---:|---:|---:|
| Greedy | 137.989583 | 42251 | 133.764483 |
| Exact | 141.604167 | 369177.6667 | 104.6864 |
| Cold gate | 141.947917 | 178256.3333 | 124.122283 |
| Tree all | 141.947917 | 146247.1667 | 127.3232 |
| DAG all | 141.947917 | 133538.3333 | 128.594083 |
| Tree second | 141.947917 | 146695 | 127.278417 |
| DAG second | 141.947917 | 135658.8333 | 128.382033 |

Greedy wins economically at all three reported positive prices on this panel; DAG modestly improves matched cache economics at equal capacity. No actual latency or statistical superiority claim. At 256 slots DAG all reduces cold planning work ~42.0% but still loses to greedy. On unrelated sessions zero hits; second-touch skips all 96 branch insertions, preventing storage churn but not the residual signature scan. A completely cache-free gate solver remains cheaper than either second-touch arm there. More compact intern nodes can help storage without reducing semantic discovery costs.

## Verification

- 3,056 packed cofactor checks and five query/contract witness checks.
- Main campaign: 10,368 policy-value comparisons, 3,905 independent hit audits, 663,552 exact executed-query-path comparisons, 18,051,192 emitted-certificate checks, 151,539 graph/root/storage audit counts. No disagreements. These are repeated finite completion and capacity checks, not independent statistical samples.
- Separate stress fixture: 16 seeds x 64 admissions with repeated syntax, overwritten keys and small capacity; 39,844 expansion/lifecycle checks, five oversize rejections and 526 root evictions. Reconstructed root trees match inserted syntax; teardown leaves no live nodes.
- Forced one-bucket collision fixture: 35 rejected incompatible candidates and 11 verified hits each for tree and DAG. Same realized value and path as cold; no arbitrary hash equality trusted.

## Replay

Node 22, no dependencies:
    node verify.mjs

Deterministic receipt pins current source and LDT25 source/model receipt identities. Checkout verifier reproduces all results. No new mechanistic-resolution clearance; LDT18 remains REDESIGN_OR_PILOT_ONLY and prior sealed BPD cohorts stay sealed. Next: cheap exact metadata interning, stricter memory-accounted admission, approximate policy reuse with explicit utility regret and prospective demand prediction. Native inference integration and real storage/latency evaluation are still open.
