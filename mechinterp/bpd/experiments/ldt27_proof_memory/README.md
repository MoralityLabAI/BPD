# LDT-COMP-27: proof-carrying computational memory

Synthetic exact finite development following LDT26. No new neural model, native BPD causal intervention, actual latency/heap measurement, or confirmation release. All eight preceding checkout workflows passed before this addition.

## Contract and proof envelope

Uniform independent binary variables, finite product-cube version space, deterministic single-cell observations, fixed remaining horizon and integer nonnegative query costs. Workload comprises 24 Boolean output functions counted with multiplicity. A second 48-function evaluation workload is normalized to 24-unit equivalents where used. Normalization removes functions constant on the root (their weight is an additive offset) and represents remaining masks modulo output complement. Matching dimension, prior/schema, costs, horizon and normalized multiset is sufficient for relative policy-value equivalence. Current output labels must be computed from current masks. The metadata dictionary uses local IDs, not authenticated or cryptographic content identities.

Let C(S) be weighted coverage at a nonempty version space S, with M=|S|. Values are stored as integer numerators, so the exact Bellman optimum is max(M*C(S), max_q(V(S0,h-1)+V(S1,h-1)-M*c_q)). For a policy tree the feasible lower value is independently computed by the same conditional branch weighting, following only its chosen actions. A proof of an upper bound assigns upper numerators to expanded states: each must exceed the stop value and every legal query's sum of child upper numerators less query cost. Cut records instead satisfy a checked analytical relaxation. Induction on remaining horizon proves the upper bound. The checker starts at the root, requires all needed records, rejects extra records, checks safe integer claims and feasible query actions, and verifies the claimed lower, upper and gap. Stop is a legal action. Queries that split no remaining hypotheses are excluded. The proof contains no answer labels. Upper bounds can overestimate; a verified gap is conservative, not necessarily exact regret.

Cheap cut bound: max(C(S), W-cmin) times M when queries remain, otherwise M*C(S). Mandatory-variable variant excludes functions whose number of globally mandatory variables still unknown exceeds the remaining horizon. For every mandatory variable, flipping that variable changes the function at every assignment; in a product cube, leaving it unqueried precludes unanimity. Therefore any such function is uncertifiable within that horizon. This reasoning assumes independent binary completion coordinates and does not extend automatically to correlated constraints or arbitrary observation interfaces.

## A: proof envelopes, dictionary and reuse

32 fresh full-task roots 39001–39032, 6–7 variables, horizon three, same synthetic bank/gate grammar as LDT26. Build depth-truncated lower policies and upper-bound proof records at depths 0..3, using free and mandatory cuts. Compare realized policy value with independent ungrouped DP/evaluation oracle. All 896 bound comparisons, 256 policy-value checks, and 11 invalid-proof/contract rejection cases pass. Rejected fixtures include wrong lower/upper claims, missing child record, illegal or repeated query, invalid claimed gap, invalid analytical cut, and incompatible costs/masks/prior schema. These are deterministic fixtures, not general adversarial software-security guarantees.

| Depth | Mean actual regret | Mean free gap | Mean mandatory gap |
|---:|---:|---:|---:|
| 0 | 4.77734375 | 22.5625 | 22.5625 |
| 1 | 3.69921875 | 20.390625 | 20.328125 |
| 2 | 2.03515625 | 17.4453125 | 17.0703125 |
| 3 | 0 | 0 | 0 |

No truncated proof passes a two-unit regret gate. Full proof construction and checking each average 7922.625 counted operations at depth 3. Mandatory cuts increase work while tightening the bound only slightly. These are intentionally conservative upper bounds and a negative cheap-verification result.

Lifecycle: 6 shared and 6 unrelated sessions (39101–39106 reused across panels), 24 requests / 48 residual branch tasks each; known gate supplied to isolate this layer. Each task is conditioned on one gate value and packed into ordered remaining coordinates, 5–6 variables, horizon two. Cache limit is 12 roots across representations, not equal physical memory. Compare exact solver per task, build/check proof per task, inline exact-policy cache, inline checked-proof cache, and dictionary checked-proof cache. Cache hit performs exact normalized contract comparison. Checked proof objects are owned by the cache and assumed unmodified after validation; this is not an adversarial mutable-memory protocol. Dictionary tokens acquire a reference per distinct normalized mask; pending references are released on a hit or transferred on admission; eviction and teardown release all references, auditing live IDs. Each root binds its own value and proof. Repeated contracts can reuse the checked proof; dictionary entries can be shared across otherwise distinct roots.

| Shared-session arm | Mean work | Mean peak metadata chars | Mean peak proof chars | Mean peak combined chars |
|---|---:|---:|---:|---:|
| Solve each | 60839.1667 | 0 | 0 | 0 |
| Proof each | 128158.3333 | 0 | 0 | 0 |
| Inline solver | 35577.1667 | 3147.1667 | 1160.3333 | 4307.5 |
| Inline proof | 46522.1667 | 3147.1667 | 13440.1667 | 16587.3333 |
| Dictionary proof | 39350 | 2631.3333 | 13440.1667 | 16071.5 |

All cached shared arms average 40.1667 hits / 48. Same gross evaluation utility 214.291667. Dictionary reduces counted work about 15.4% and metadata about 16.4% relative to inline proof; combined payload about 3.1% smaller. Proof records dominate payload. Ordinary inline solver caching remains cheaper than checked-proof caching; independent proof checking is extra work. In unrelated sessions no hits: dictionary proof averages 145614.6667 units vs 60406.1667 for fresh exact solve. Keep negative control. 482 verified-proof hit checks, 2880 lifecycle value comparisons, 2546600 emitted-certificate checks, 37225 dictionary/root audit counts. Serialized character lengths are ASCII JSON payload proxies (metadata keys + dictionary entries, proof representation), excluding actual heap, index duplication, object headers and refcount/history storage. Mean peaks are per-session peaks; transient staging not byte-bounded. Costs separately count producer, checker, normalized grouping, key comparisons/length, dictionary intern/ref updates and LRU operations. Mask/cofactor preparation, actual JS/BigInt/map costs, independent audit and final scoring unpriced.

A transfer audit on 32 additional roots checks 640 inequalities under 1/2/4/8 function replacements. With unchanged prior/cost/horizon and equally weighted multisets, old gap + L1 distance bounds regret. Loose truncated proofs authorize no reuse at budget 2. Full proofs authorize all 32 one-replacement cases, only one two-replacement case. No deployed approximate-cache policy asserted.

## B: macro-checkable compact proofs

A fresh 32 whole-task and 32 corresponding conditional-task roots (39301–39332). Producer constructs full exact Bellman proof. Omit all records at remaining horizon <=k and have verifier solve those bounded subproblems exactly. The checker memoizes recomputed and checked states separately, validates every legal query's inequality in the retained records and recomputes actual feasible lower value. No dependence on omitted claims. At k=h this degenerates to full exact recomputation with only a policy and root value claim. This is a storage/verification-work tradeoff, not a succinct proof of arbitrary optimality or a general cheap-verification result. Producer costs include full proof construction and compression pass; no direct compact producer optimization claimed.

| Whole task, horizon 3 | Mean retained records | Mean payload chars | Mean checker work |
|---|---:|---:|---:|
| Full | 296.875 | 11051.78125 | 7983.5625 |
| Terminal recomputation | 84.375 | 3261.1875 | 7771.0625 |
| One-step macro | 13.875 | 747.03125 | 7771.0625 |
| Two-step macro | 1 | 267.09375 | 7771.0625 |
| Full recomputation | 0 | 229.40625 | 7771.0625 |

One-step reduces payload ~93.2%, checker still ~97.3% of full proof work. Conditional horizon-two full payload 1654.46875 versus one-step macro 160.625; checker 1276.25 vs 1227.5. These payload measurements do not integrate macro envelopes into the lifecycle dictionary cache; the savings cannot simply be applied to its total cost. 736 policy/proof comparisons, 107928 certificate checks and 6 invalid macro-proof rejection tests pass.

## Refined transfer bound

For equal total weighted workloads P,Q on the same space of feasible policies and same prior/query costs, let d be the L1 difference of function multiplicities modulo complement (include constants in distance). For every fixed policy, certificate utility changes by at most d/2 because certificate probabilities lie in [0,1], and positive and negative weight differences each sum to d/2. Costs cancel. Thus V*_Q <= U_P + d/2 for a verified donor upper bound U_P. Evaluate the feasible donor policy on current Q to get exact L_Q; then regret <= U_P+d/2-L_Q. Also L_Q >= L_P-d/2, so the refined bound cannot exceed old gap+d. It is a utility guarantee under compatible policy/query semantics, not a guarantee about an answer label or hidden semantic drift.

48 additional roots 39401–39448. Donor depth-two policy with exact upper bound established by macro checker; compare transfer to the full-optimal donor. Replace 1/2/4/8 planning functions (actual d=2/4/8/16 in this sample). Recompute donor policy value via its tree without searching target optimum; independent target optimum only for audit.

| Replacements | Actual mean regret | Old gap+d | Refined gap | Old accepts at budget 4 | Refined accepts |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.953125 | 3.9010417 | 2.8958333 | 29/48 | 39/48 |
| 2 | 2.0703125 | 5.9010417 | 3.890625 | 9/48 | 29/48 |
| 4 | 2.28125 | 9.9010417 | 5.8020833 | 0/48 | 11/48 |
| 8 | 2.4427083 | 17.9010417 | 9.7604167 | 0/48 | 0/48 |

All 1728 transfer/value comparisons pass. At budget 2, refined exact-optimal donor accepts 30/48 two-replacement cases versus zero under d alone. Normalized target construction plus two donor-policy evaluations cost ~255–262 counted units on average, excluding multiset-distance calculation, donor search, independent audit and full system overhead. No lifecycle economics or speed claim for this approximate path. Strong upper bound came from exact source optimization, paid in advance; useful when reused. All panels are exposed development, not statistical confirmation or native inference.

## Replay

Node 22, no dependencies:
    node verify.mjs

Both committed functions executed and replayed exactly against receipts; verify source blob identities and pinned earlier source. CI added. LDT18 remains REDESIGN_OR_PILOT_ONLY; no new physical intervention or independent model roots, no mechanistic-resolution clearance. No cryptographic attestation or actual cache timing. Next: derive tighter and cheaper upper bounds, verified approximate admission with complete lookup/distance costs, and a real proof-check/compilation benchmark.
