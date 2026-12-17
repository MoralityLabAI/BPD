# SW-ROTATE-19-compiled | Scaling frontier

**REDESIGN_OR_PILOT_ONLY** for reward learning. Parent SW-ROTATE-18-compiled c9f9a152c8af49f3ccc2d403dfa8c99cc7a0d455 (draft PR #305). Registration e8654220327107c645c7bf755acf612a0f25b5ab; frozen runner b11f756c242c2d12ccfe41b6837db5384522fcec. Separate branch research/sw-rotate-19-compiled-frontier; existing drift branch left untouched. CPU-only, no protected cohorts or training.

## Structural policy frontier

Known prior, signed parity model inherited from SW18, theta=.75, public independent flip e=1/16, sixteen fresh physical samples per query, seventeen possible counts. U means uniform cell prior; N23 weights its six cells 1:2:3:4:5:6 with uniform signs. The policy solves a fixed total horizon of 3 or 4. All histories under arbitrary query choices through depth h-1 are present. Unordered query/count symbols commute in the likelihood. Canonical orbit enumeration uses generators (adjacent group/cell swaps, group side swaps, endpoint sign flips) that preserve the actual prior. Group/cell swaps removed for the distinct weighted prior. The integer history index is a multiset colex rank plus depth offset. Exact Bellman values are evaluated backward at orbit representatives; near-optimal action masks are transported through the generator BFS to dense indices. Tie tolerance 1e-12, no posterior quantization.

| Workload | Raw histories | Canonical states | Packed action bytes | Dense action bytes | Compile terminal terms | Compile ms |
|---|---:|---:|---:|---:|---:|---:|
| U22H3 |14706|604|4832|14706|99450|358|
| U23H3 |28680|604|4832|28680|139230|609|
| U32H3 |32896|604|4832|32896|149175|805|
| U22H4 |848046|16675|133400|848046|2732070|17196|
| N23H3 |28680|4129|33032|28680|965328|1819|

All five compiled under the registered caps. Exact counts of orbit representatives by depth in receipts. Uniform prior group orders 512,4608,24576; N23 stabilizer 64. Packed format estimates u32 rank plus u32 mask, not the actual JSON bytes; dense payload is one byte per action, stored as hex for connector transport. H4 dense hex split into five chunks. Compiler time includes history enumeration, orbit BFS, backward value evaluation and mask propagation, but excludes subsequent audits/policy integration, transport and table loading. Runtime JS arrays/maps/generator memory and peak RSS were not measured. Compilation and latency clock is connector V8 Date.now in milliseconds. No production/cross-host speed claim.

| Workload | Optimal T | V | VR | Receding bounded B |
|---|---:|---:|---:|---:|
| U22H3 |68.9992%|66.0983%|67.0313%|65.8186%|
| U23H3 |62.6661%|59.9417%|61.3542%|60.5458%|
| U32H3 |62.6661%|57.7237%|61.8319%|60.5458%|
| U22H4 |74.7489%|73.6547%|74.4450%|not registered|
| N23H3 |66.7014%|64.7697%|66.1798%|66.1408%|

These are exact prior-predictive expectations under each supplied prior, within float64 numerical precision. T matches optimal O for all five. Comparisons across priors/horizons are structural, not randomized causal contrasts. B is a restricted two-step planner at every step, which can lose to VR before the last two decisions. The smaller horizon in B's optimization is not a full-horizon upper bound.

## Timing and cache diagnostic

Original benchmark: 64 seeded physical histories per config after h-2 V queries, two queries remain. Identical history states used for timing; first eight only for sparse/expensive bounded. Three timed fixed-work batches per method. Dense 16384 lookups/batch; packed 128; V 2048; sparse and B 8. Posterior setup excluded except sparse reconstruction intrinsic to the tested solver. Median milliseconds, divide by queries for per-query latency. Original packed lookup accessed a full indexed history array, so its memory footprint cannot be inferred from the packed payload. Sparse two-step cache was reset on every decision and had zero within-decision hits for these unique first-action/count symbols; it reconstructs child beliefs from histories, an avoidable cost.

Exposed-data lookup_diagnostic.cjs adds a standalone packed orbit BFS without the dense history/index array; its timing path holds a map of packed records, generators and current orbit. Also adds direct exact online two-step with normalized child belief and warm raw-history action cache. It uses the same 64 histories, not a new independent test. All 320 standalone-packed/direct-online/dense actions agree. Warm cache cold fill includes parity checks and receipt generation, so it is not an isolated cache-construction timer. Warm lookup is entirely same-history reuse and does not measure novel-state misses. Original bounded and sparse actions matched teacher 8/8 in every config; bounded exact on all 128 U23 development/calibration conditional values as well.

| Workload | Dense us | Standalone packed us | V us | Direct exact 2-step ms | Bounded 2-step ms | Warm cache us | Distinct warm keys |
|---|---:|---:|---:|---:|---:|---:|---:|
| U22H3 |0.244|23.438|5.371|34.500|7.500|0.122|14|
| U23H3 |0.244|39.063|6.348|80.125|10.875|0.183|13|
| U32H3 |0.305|54.688|6.348|88.875|12.375|0.183|11|
| U22H4 |0.427|156.250|7.813|39.875|7.125|0.305|52|
| N23H3 |0.244|7.813|7.324|77.250|11.875|0.183|13|

Medians derived from recorded integer-ms batches; timings are coarse, nondeterministic, different batch sizes, single runtime; no posterior update, physical parity collection, terminal decoder, process startup, network or table-load latency. Warm cache ideal rank/action bytes 65 for U23, not JS map footprint. Cold diagnostic and warm timings not scientific confirmation or evidence of generalization. Dense direct lookup is a stronger latency baseline than online canonicalization for these small fixed worlds. Receding B does not dominate VR at the prior.

## Larger projections

Projection receipts give exact integer unordered-history counts and dense bytes, not compiled policy sizes. G4,K8,h3 669903 histories (within raw cap, projection only by registration), h4 258805859 bytes, h6 17427468933342 bytes. G8,K12,h3 5785101 bytes, h4 6562232901 bytes, h6 3803017395349431 bytes. All beyond 1M raw histories are skipped by cap, not OOM failures. Orbit lower bound ceil(raw/group order) can be extremely loose; actual canonical orbit counts or memory for projected worlds are unknown. In particular, large raw history counts alone do not establish that compact policies are impractical.

## Registered pilot and gate

64 fresh U23 development roots and 64 separate calibration roots, one common observed V query of 16 fresh physical samples, then two future queries integrated exactly on the same posterior (32 hypothetical samples). Development T-VR +1.351541 pp, 50 wins/14 ties/0 losses at tolerance; calibration +1.589265 pp, 48/16/0. Maximum 3.279920 pp. B-VR same to roundoff, T-B 64 ties in both, VR-V +1.692891 pp dev. Four registered comparisons executed. Conditional tie shams inert after serialization: max actual calibration 1.11e-16, conservative external floor 1e-9. Independent unit procedural family, repeated future count branches not additional roots; no independence audit, heldout unsealed. Scientific floor .08, hypothetical target .15, serialization grid 1e-9, external max conditional on independence. Strict EvalMath exit 2, local Python 3.13.5 with upstream script and pilot SHA-256 byte matched. Approx resolvable effect 0.0847533100 at hypothetical n64; hypothetical 7-root target calculation does not establish readiness. No neural fit, confirmation, protected data, paid compute or native model claims.

## Verification and limits

Original-coordinate successor value and mask check at eight fixed histories per depth per config, independent direct h1 and h2 enumeration at relevant depths, and generator likelihood/prior/utility checks. No exhaustive independent dense Bellman audit for every state (unlike SW18); complete orbit coverage and integer indexing checked, with sampled numerical action/value validation. All 128 fixed history mask and packed checks passed, max observed value discrepancy 9.99e-16, regret 1.11e-16. All five deterministic compiler/policy/audit/table results replayed byte-identically in connector V8, including 128 procedural dev/cal families and full H4 dense chunks. Timings preserved from original runs, not claimed byte-replayed; separate lookup diagnostic executed once, 320 action agreements checked. Standalone Node verifier, cross-host and hosted CI not yet executed. No full deployable memory or end-to-end latency benchmark. The primary pilot does not clear the reward gate; separate compute-saving objective requires prospective resource limits and equal-quality comparison to dense, standalone packed and lazy cache controls.

## Reproduction

node verify.cjs checks manifest and serialized table dimensions. node verify.cjs --replay regenerates all five deterministic results without timings; the large h4 workload can be slow. node lookup_diagnostic.cjs reruns the exposed-state diagnostic with new timing measurements. python preflight.py --pilot pilot.json --strict --out /tmp/sw19_preflight.json (expected 2); compare PREFLIGHT.json. Source/input hashes in SHA256SUMS. No build dependencies beyond Node/Python stdlib.

## Next decision

SW-ROTATE-20 should test a prior-indexed lazy policy cache over continuously varying known cell weights. Measure misses, bounded-plan regret and memory against exact per-prior planning, including prior quantization error and a safe fallback. Hold out entire prior families, not just histories from the same prior. A learned controller earns consideration only if cache coverage or compute constraints survive strong direct and sparse analytical baselines. The raw projected table size is insufficient to authorize training.
