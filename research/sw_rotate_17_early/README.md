# SW-ROTATE-17-early | Early epistemic decisions and exact cache

**REDESIGN_OR_PILOT_ONLY.** Parent SW-ROTATE-16 ce73e38d94bef1b5ef3bcecdaa5b5dce5b8706f0, draft PR #300. Registration add8036194074d1cfdbc0cef66e983a059174eb6; frozen runner 09b9085d695dfab47659715d9f7c52cdd66abdd3. Separate research/sw-rotate-17-early-bellman branch because research/sw-rotate-17-shared-priors already existed; that branch is untouched.

## Estimand and results

Inherited tiny known-prior G2 K2 d12 model. 64 development families, 64 separate calibration families, 8 audit families. Each family supplies a common variance-acquisition prefix of zero, one or two observed parity counts, then every compared policy gets three hypothetical fresh queries, with every future count integrated under the exact conditional model. Prefixes therefore have different total hypothetical budgets (3/4/5 queries); within a prefix, policies have the same dose. One count uses 16 physical observations. These are exact conditional expectations in the supplied model up to float64 roundoff and tie tolerance, not realized reward, a six-query global optimum, or a claim about learned policies. The primary contrast was registered at one observed query.

V uses variance throughout. VR uses V twice then exact final reward maximization. B2 uses V once then exact two-step planning. B3 uses exact three-step planning. E chooses the B3 first query then V and exact final reward maximization. VR1/VR2 vary variance tie order with fixed seeded permutations.

| Common observed prefix | Dev V | Dev VR | Dev B2 | Dev B3 | Dev E |
|---|---:|---:|---:|---:|---:|
|0|66.485918%|67.875539%|70.404210%|70.404210%|67.875539%|
|1|74.174864%|75.389497%|75.866230%|76.120472%|75.665675%|
|2|77.416611%|78.160683%|78.592873%|78.860853%|78.431186%|

B3-VR gains at prefixes 0/1/2 respectively: development +2.528672/+0.730975/+0.700170 pp; calibration +2.237045/+0.911565/+0.797613 pp. Primary 52 positive, 12 ties, 0 negative within 1e-12. Maximum primary gain 2.677799 pp in each cohort. Maximum gain over all examined states 5.829118 pp at dev prefix 2. At the prior, B2=B3 and E=VR because V already chooses an optimal first query. The prior gain comes from later decisions. At prefix 1, B3-B2 +0.254241 pp, B2-VR +0.476733 pp, E-VR +0.276178 pp, VR-V +1.214633 pp, B3-V +1.945608 pp. All eight registered contrasts are in summary.json. At the primary prefix under 12.5% physical noise, B3-VR mean +1.853281 pp (16 dev) and +1.761026 pp (26 cal); both other strata much smaller. Noise strata are descriptive.

## Exact cache and verification

Use 512 transformations: group/cell relabeling, side swap within group and sign flips, transforming both query IDs and observed counts. The canonical likelihood history is sorted and reconstructed from the uniform prior; the exact action-value vector is computed in canonical coordinates and remapped. Baseline policies use original coordinates/tie order, so non-equivariant tie rules are not cached under relabeling. Within each canonical solve, an unordered pair cache reuses the identical product of two hypothetical query/count likelihood vectors. Each cold solve has 14,535 pair misses and 14,365 pair hits in place of 28,900 terminal solver calls. No approximate posterior merging or probability truncation.

| Counter | Dev | Cal |
|---|---:|---:|
| Label requests |192|192|
| Canonical misses |66|71|
| Canonical hits |126|121|
| Logical uncached terminal count terms |943296000|943296000|
| Actual cached terminal count terms |163082700|175437450|
| Transform probes |98304|98304|

Combined terminal count-term reduction 5.573x, from 1,886,592,000 to 338,520,150. Includes both canonical and commutative caches, excludes cache management, posterior reconstruction, policy evaluation and other overhead. No wall-clock/FLOP/energy speedup claim. Unique canonical states within each cohort, including the noise key, do not imply independent families or independent labels.

Audit: 4,177,920 likelihood equivariance checks over all three noise levels, all transformations, queries, counts and hypotheses; 12,288 utility checks; 240 cached action values compared to uncached Bellman on 8 audit families x 3 prefixes; all three prior optima agree with SW16. Maximum action error 2.220446049250313e-16 and posterior error 1.1102230246251565e-16. These finite numerical checks are not a formal proof.

## Calibration, preflight and gate

Unit is procedural family, repeated observations and duplicated priors/states not extra roots. The supplied-model conditional expected-value estimand uses two tie-order VR shams and separate calibration max. Absolute sham floor 0.001426065 (0.1426065 pp) after conservative rounding, nominal 95/95 order statistic only conditional on independence. This floor is not directly comparable to the earlier realized-reward sham floor. Serialization grid 1e-9, not a certified floating-point bound. Primary effect 0.007309746, scientific floor 0.08, target 0.15, 8 registered and executed comparisons, hypothetical 64 confirmation roots. Exact pinned EvalMath preflight in local Python 3.13.5 exit 2; variation floor 0.08, approximate resolvable effect 0.08356440752008601, hypothetical target planning n=8 (not a readiness result). Reasons: heldout unsealed, independence unverified, effect below floor. The positive primary effect does not clear the training gate.

Source provenance: upstream script Git blob 0ff062f76f5534d9f18425f986ae3e750397f50c and SHA256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494; local pilot blob 6f6c069bb886375dcfd25627caf5a63c323070a9. Initial local transcription differed in line wrapping of two result-dictionary entries; corrected from upstream line contents, verified both exact Git blobs, and reran strict preflight. Output SHA256 36ee44dfc62fa262e2c8ea9f4e200d7a1c59194d8af6911712fd626e17ec3860. No GPU, paid compute, learned training, confirmation, or protected data.

## Reproducibility and next decision

All 136 families (384 dev/cal labels plus 24 audit labels), audit checks, work counters, aggregate and pilot regenerated byte-identically with frozen library in connector V8. Hash manifest covers all 11 non-manifest files. Standalone Node.js and hosted CI remain unverified here. Run node verify.cjs for hashes and aggregation; node verify.cjs --replay for all computations. Run python preflight.py --pilot pilot.json --strict --out /tmp/sw17_preflight.json (expected 2); compare PREFLIGHT.json.

The next analytical comparator should be a canonical policy table compiled over all reachable prefix histories, with exact prior-predictive integration rather than duplicate-state sampling. Register its generation/query/storage work and compare table lookup, variance/final-greedy hybrid and exact Bellman. A larger or misspecified shared-prior family could test whether a learned recurrent policy can amortize decisions where exact table size becomes prohibitive. This experiment alone provides neither a meaningful reward advantage for training nor a measured runtime saving for a neural policy.
