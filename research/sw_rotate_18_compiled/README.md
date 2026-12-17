# SW-ROTATE-18-compiled | Complete finite-horizon policy

**REDESIGN_OR_PILOT_ONLY.** Parent SW-ROTATE-17-early 5d7a6c914903786e4e69d806cf861914fb6f427d (draft PR #304). Registration 885385bbd0a3f2a116f806927cd9dd81dd69e411, frozen runner d485e6751399cc9e9680d64db55be50654186961. Separate branch research/sw-rotate-18-compiled-policy; the pre-existing prior-acquisition branch was untouched.

## Exact finite model

Known prior, d12 G2 K2; 16 signed hypotheses, 10 parity queries, 17 count outcomes, 16 independent fresh samples per query; public bit-flip noise e=0,1/16,1/8. Fixed total horizon 3 (48 samples). Conditional model and clean parity reward inherited. All likelihoods positive. Every history of length 0,1,2 under any acquisition policy is represented by sorted query/count symbols. Commutation makes ordered histories equivalent for posterior, budget and optimal Q. The 1+170+14535=14706 unordered histories per noise reduce under 512 exact relabelings to 1+18+585=604 canonical states. Backward compilation uses terminal h1 exact expected reward, then posterior-predictive weighted sums of next-state optimum. Original-coordinate lex tie selection uses the near-optimal mask with 1e-12 tolerance. No approximation except floating-point evaluation and tie tolerance.

| Noise | V | VR | Optimal table | Immediate greedy |
|---|---:|---:|---:|---:|
|0|73.434216%|73.496298%|76.925363%|71.838588%|
|6.25%|66.098305%|67.031341%|68.999217%|65.394006%|
|12.5%|54.352417%|58.690398%|60.253051%|58.396502%|
|uniform mean|64.628313%|66.406012%|68.725877%|65.209699%|

All values integrate the full prior-predictive tree. V=posterior variance, VR=variance then exact last query, T=compiled policy, O=exact optimal Bellman, B2=V first then exact tail, R=greedy. B2=T at the prior for each noise. T matches O within 1.2e-16 on the three prior-predictive expectations. Uniform mean T-V +4.097564 pp, T-VR +2.319865 pp. At e=0, first bridge count exactly 8/16 gives maximum conditional B2-VR gain 7.912551 pp and predictive probability 10.287254%; conditional mean integrated over first count matches prior B2-VR. This is a three-query fixed horizon, distinct from SW17's moving three-query tail.

## Compilation versus lookup

| Counter or data payload | Per noise | All three noise settings |
|---|---:|---:|
| original histories |14706|44118|
| canonical states |604|1812|
| dense action bytes |14706|44118|
| packed action records (u16 index,u16 mask) |2416|7248|
| canonical records including ten float64 Qs |50736|152208|
| dense backward terminal count terms |2470950|7412850|
| canonical compile terminal count terms |99450|298350|
| intermediate weighted outcome sums/lookups |3230|9690|

Orbit generation is shared: 309248 transform visits. Canonical compilation reduces terminal terms versus dense backward by 24.846x; compared to an uncached online three-query Bellman episode (4942070 terminal terms), its per-noise 99450 terminal terms are about 2.01% of one episode. This is a counter-only amortization observation, not measured break-even latency. It excludes orbit construction, dense audit, policy evaluation, table loading, other arithmetic and memory overhead. Dense lookup uses a direct history index and one action byte. Packed lookup uses 512 transforms, dictionary lookup and at most 10 mask tests; no Bellman arithmetic or posterior needed for query selection. Both still need the terminal decoder using actual observations.

Standalone action data: policy.hex (14497 stored ASCII bytes including newline; decoded binary 7248 bytes); dense.txt (44121 stored ASCII bytes including newlines, 44118 digits); compiled.json (402019 bytes) includes value vectors, dense actions and structural receipt. Packed record format little endian u16 history index and u16 near-optimal mask, 604 records for each noise setting in order. Unordered history index is 0 empty, 1+a singleton, 171+a*170-a*(a-1)/2+b-a for 0<=a<=b<170. Symbols a=17*q+count. Actual JS map/transform memory and parser overhead are excluded. Dense text is also one-byte ASCII per action rather than binary uint8 values; decoder reads digits as numbers. Independent standalone lookup verifier checked every original history across all three noise settings; 44118 exact packed/dense action agreements, 7529472 transform visits (canonicalization shared across noise), 208970 mask tests. Query example: node lookup.cjs packed 0 0:8 (noise index 0, bridge query 0, count 8); expected query 6. Use dense instead of packed to avoid canonicalization online. Terminal posterior/answer is outside standalone acquisition lookup.

## Audits

Exhaustive dense backward solver evaluated every original history separately, using inherited exact h1 evaluator and original-coordinate successors; all 441180 action values matched remapped canonical values with maximum absolute discrepancy 7.771561172376096e-16. All 44118 masks and selected actions matched; maximum selected-action regret 6.417089082333405e-14. 4177920 likelihood equivariance comparisons, 44118 utility checks, 30 uncached prior h3 Q comparisons, 555 direct normalized h1 / uncached h2 / canonical lookup checks and 3 prior predictive normalization checks. Registration described 8 fresh audit worlds; the actual additional direct checks used 8 seeded arbitrary reachable query/count histories repeated across noise settings, not physically drawn audit worlds. All histories have positive likelihood. This deviation limits the interpretation of the extra audit sample, while the complete dense audit still covers every state. The dev/cal common first observation uses actual independent-bit-flip physical batches. Numerical finite audit, not formal proof.

## Development and gate

64 fresh dev, 64 separate calibration families, common first V query physically observed. Compare exactly two hypothetical future queries on common posterior; all future counts integrated. Primary B2-VR +2.251547 pp dev (53 wins,11 ties,0 losses at 1e-12), +2.349284 pp cal (51 wins,13 ties,0 losses), maximum 7.912551 pp both cohorts. Secondary B2-V +4.780863 pp dev, VR-V +2.529317 pp, T-B2 zero within tolerance. All four registered contrasts and noise strata preserved. Shams VR1/VR2 randomized tie orders are inert on these one-observation states: conditional sham max zero. This is not a generic null or independence certificate. No empirical confidence claim on the exact finite expectation. Units are procedural families, not states/branches; independence unaudited and heldout unsealed.

Strict pinned EvalMath preflight executed locally Python 3.13.5, source Git blob 0ff062f76f5534d9f18425f986ae3e750397f50c, pilot blob 17375909ae435dd984ab7f6a982b641a67efc10f, both independently reconstructed with byte-matching Git SHA1. Exit 2. Scientific minimum 8 pp, target 15 pp, 1e-9 serialization grid, conditional sham proxy floor 0 (inert), nominal 95/95 max rank conditional on independence. At hypothetical 64 roots approx resolvable effect 8.877495 pp; hypothetical target planning n=7 is not readiness. No training, protected cohort, paid compute or confirmation. The structural exact policy plus inexpensive dense lookup is a strong baseline; no learned runtime advantage measured.

## Reproduction

Full compiler, dense audit, 128 procedural families, summary/pilot and lookup verification regenerated byte-identically in connector V8. All 15 manifest entries hashed or verified against final remote content. Run node verify.cjs for hashes and packed/dense check, node verify.cjs --replay for full recompilation; python preflight.py --pilot pilot.json --strict --out /tmp/sw18_preflight.json (expected 2), compare PREFLIGHT.json. Standalone Node and hosted CI not executed here.

## Next decision

SW-ROTATE-19-compiled should build a scaling frontier before any recurrent fit: larger group/core rosters and longer horizons, public versus variable/nonuniform prior, with exact orbit counts, compact policy/table memory, compile work and measured lookup/solver latency. Include dense/packed lookup and prior-aware analytic variance/greedy controls; restrict to CPU-budgeted sizes and archive any resource-limit failure. Treat novel priors as separate models unless symmetry is provably preserved. If full table size grows beyond practical memory, compare sparse cache and online bounded Bellman at matched quality before learning. Register a new compute-saving objective and an independent fit/readout split if teacher compression becomes justified.
