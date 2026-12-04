# LDT-COMP-28: amortized semantic verification

Synthetic exact finite development after LDT27. No new trained neural model, native BPD intervention, measured latency or physical-memory claim. Existing REDESIGN_OR_PILOT_ONLY and confirmation seals remain unchanged.

## Mathematical contract

Use m independent uniformly weighted Boolean variables, complete assignments indexed by bits, fixed deterministic partial-assignment cube topology through query horizon h, and deterministic single-variable queries with nonnegative integer costs. A version space S is nonempty. A weighted workload of Boolean functions has coverage

    C_W(S) = sum_f n_f * kappa_f(S),
    kappa_f(S) = 1 iff f is constant on S.

Constancy is unchanged by output complementation and is monotone under nonempty refinement. A coverage fact depends only on the function and cube, not query costs, prior weights or other workload functions. The Bellman objective here uses the declared uniform prior; different priors would require a different value checker. Cache keys must bind dimension, coordinate semantics and enumeration of the represented topology. Full bitmap keys in this implementation are exact normalized BigInt truth masks within a single fixed-topology session; no hash-only match. These facts certify constancy, not which output bit to issue. Truth must be recomputed under the current semantic contract.

For each function store a bitmap of all cube constancy indicators. To sum weighted columns, represent the integer coverage vector by binary bitplanes, one bit per cube in each plane. To add a multiplicity n times a bitmap B, for each set bit b of n add B to plane b and propagate carries by AND and XOR. Each position implements ordinary binary addition independently. Six planes suffice for the 24-unit workload. Decode the planes and check the exact integer Bellman certificate using the resulting coverage. This replaces semantic evaluation inside the checker, not the requirement to check every legal competing query.

The producer independently computes exact upper numerators from ungrouped truth masks and constructs an optimal feasible tree. Checker validates every state's stop inequality, every legal query inequality, exact achieved lower value and root claims. For each state, the recurrence uses child numerators minus query cost times the parent completion count. Exhaustive direct coverage comparison against the producer is a separate offline audit, excluded from checker operation counts. The proof producer and topology construction are common/unpriced unless stated otherwise.

## A. Dense versus packed coverage cache

Six 32-request main sessions per recurring/fresh-draw panel (seeds 40001..40006 shared across panels and capacity settings), 6–7 variables, horizon three. Two 16-request wide sessions per panel (40101..40102), 8 variables, horizon four. 24 functions per workload; independent costs 1–3 on each request. Recurring workload functions sampled from a 48-function bank with probability 92%; fresh-draw panel has no intended bank reuse, but incidental equality occurs because the Boolean grammars have limited diversity. Each function may be complemented. Families mixed, parity, conjunction, mux. Compare direct grouped checker, dense uint8 column LRU, packed bitmap LRU, and cold packed computation without cache. Payload capacities 2048/8192 bytes count truth masks and coverage arrays/bitmaps, excluding actual Map/object/key/allocator costs and working arrays. Topology states/arcs: m6 h3 233/306; m7 h3 379/511; m8 h4 1697/3032.

| Main panel at 8192 payload bytes | Recurring work | Fresh-draw work |
|---|---:|---:|
| Direct | 235194.6667 | 276069.3333 |
| Dense | 420360.6667 | 601162.8333 |
| Packed | 113363.3333 | 154291.1667 |
| Packed cold | 299562.8333 | 341572.8333 |

Packed cuts counted checking work by ~51.8% and ~44.1%, respectively. In the fresh-draw main panel it still averages 482.5 cache hits per session. Do not interpret it as a no-reuse control. Cold packing costs more than direct checking; reuse is necessary for this scheme. Wide and lower-capacity results retained. 501,705 topology checks, 32 import/complement checks, 6,145 monotonicity checks, 19 rejected deliberately malformed proofs/lemmas, 1,374,464 coverage comparisons and 3,328 complete optimality-proof checks all pass. Imported packed facts are recomputed before acceptance in the isolated import fixture; ordinary internal cache facts are constructed by the checker. No authenticated or malicious-memory guarantee.

## B. Support-normalized antichain lemmas

If f depends on variable set R, then for any nonempty cube S, f is constant on S iff its reduced function is constant on the projection of S to R. This holds because f factors through projection and all projected assignments have a preimage in S. Exact support is tested by paired assignments differing in one coordinate. Remove irrelevant coordinates while preserving ordered support labels, normalize reduced truth table modulo complement. For a depth-bounded ternary cube lattice, every unanimous cube is a refinement of a minimal unanimous cube: repeatedly delete constraints while preserving constancy, until no immediate parent is constant. Minimal cubes form an antichain. Conversely any refinement of one is constant. All such minima necessary for cubes through h are in the topology through min(h,|R|). Lift a reduced minimal cube into the full topology by intersecting precomputed state bitmaps fixing each relevant coordinate to its required value; OR these bitmaps over all minimal cubes. This recovers the full coverage column exactly. A depth-limited cache key includes reduced dimension, reduced horizon and exact reduced truth table. Ordered support coordinates permit relocation; arbitrary coordinate permutations are not canonicalized. Different horizon keys are not blindly shared.

Fresh sessions (main 40201..40206, wide 40301..40304 per panel); same direct and packed baselines and workload generator, plus support-only and hybrid full-column/pattern cache (fixed half-capacity split). Pattern payload proxy counts two header bytes, reduced truth-mask bytes and two one-byte masks per minimal cube (m<=8); full bitmaps use A's convention. Precomputed lift masks and support topology construction charged by disclosed operation proxies once per session/shape; their actual memory footprint and intermediate topology arrays are excluded from payload cap. Other preparation and BigInt arithmetic widths not fully priced.

| Wide h4, 8192 payload bytes | Recurring work | Fresh-draw work |
|---|---:|---:|
| Direct | 736663.5 | 852124.5 |
| Packed | 559999.5 | 921757 |
| Minimal cubes | 314880.25 | 382411.75 |
| Hybrid | 310842.75 | 382085.5 |

Hybrid cuts counted work by ~57.8% and ~55.2%. Support-only mean peak payload 280.25 bytes on recurring wide panel versus 8085 for packed; this is a serialized logical fact-payload comparison, not peak process memory or equal resident content. Wide panel largely contains sparse functions, so the reduced fact cache can find new equivalences even without repeated full masks. Main panel results in receipt. All 3584 projection, 48 direct pattern, 352 antichain pair and 3 relocation checks pass. Relocation fixtures check equality of reduced truth functions; they do not assert identical depth-keyed cache hits across different horizons. 1,808,896 coverage comparisons and 3,584 full proof checks pass.

## C. Dense entropy controls and a guard

Fresh seeds 40401..40404, reused across three 16-request kinds: unique dense random truth tables (zero observed repeated normalized functions), recurring dense (48-mask bank, 92% bank probability), mixed (sparse parity/and/mux and fresh dense). Same 8-variable h4 topology, 8192-byte lemma payload capacity. Guard rule fixed before executing this control: consult full bitmap first; compute exact support; use antichain path only when support <=4; evaluate first dense sightings directly and allow repeated dense sightings to construct/admit a full bitmap. Allocate 75% of lemma payload to full bitmaps, 25% to patterns. Bounded 128-key exact LRU history incurs at most 4096 additional truth-mask payload bytes plus unpriced metadata outside the lemma cap. History lookup/eviction and duplicated sparse support scan charged. This is an engineering rule, not a trained or hindsight-optimal selector.

| Mean counted work | Unique dense | Repeated dense | Mixed |
|---|---:|---:|---:|
| Direct | 727724 | 603421.5 | 819077.25 |
| Packed | 891790.25 | 542767.5 | 963440 |
| Minimal cubes | 1582140.25 | 526574.25 | 931890 |
| Hybrid | 1583012.25 | 525938.25 | 932411 |
| Guarded | 741036 | 638642.25 | 639152.25 |

Unique dense defeats unguarded antichains. Guard adds ~1.8% counted work to direct in this panel and reduces work ~22.0% on mixed workloads; it loses to ordinary hybrid on repeated dense. Report all arms, no universal speedup or strict equal total memory claim. All 1,629,120 coverage comparisons and 960 complete proof checks pass.

## Accounting and custody

Work is the sum of deterministic named counters (grouping, semantic tests, numeric reads/additions, packing, packed arithmetic and decode, lookup/eviction, proof traversal, support/restriction/pattern/lift/preparation where relevant). Stored bytes reported separately, not counted as work. Counter units do not correspond to calibrated time, FLOPs or equal physical operation costs; BigInt width and native Map behavior, allocation, topology generation except stated proxies, proof producer, generator and independent audits are not fully charged. All methods retain proof traversal and legal-query checks. No measured latency or whole-system savings asserted. The packed representation is exact by construction under the fixed function/topology contract; the finite audits are not independent statistical observations or evidence of a native neural mechanism.

All three campaign functions executed and replayed exactly from their committed source. Total 4,812,480 independent-reference coverage comparisons and 7,872 complete proof checks, across repeated finite development cases. Receipts retain all session aggregates and component counters. Run Node 22 with no dependencies:

    node verify.mjs

CI added. No new mechanistic-resolution clearance or confirmation release. Next step: measure physical runtime/peak memory under a strong optimized direct checker, then evaluate true proof-checking economics when reusable semantic facts are derived from actual model mechanisms rather than supplied truth tables.
