# BPD-FIBER-03 results (2026-12-14)

**Finite class-conditional action certificate verified. Active certification-targeted query selection has no positive primary pilot signal; statistical gate BLOCKED.** OMP remains the strongest observed full-coverage method. Most important failure: agreement of every fitted hypothesis can give false certainty when the true mechanism is excluded from the fitted class.

Registration locked at a06b86da1eb1a0f396d96c3e25686a00c6e13359 before scoring; base FIBER-02 4b00b3a83f9180f3b992cc009210764a805b14ad. Authorized repo MoralityLabAI/BPD; branch research/bpd-fiber-03-identifiability. 64 fresh pseudorandom independent constructed worlds, four per family x instrument severity stratum. 2,984 paired-target development cases; 19 arms. Each forced action flips one latent bit at norm 2 with conserved state radius. Adaptation uses only two query labels from a disjoint pool of eight states in withheld contexts; evaluation endpoints disjoint from pool. Geometry is transductively available to all query policies. No native BPD factor learning, pretrained models, GPU, protected roots or confirmation. Actuator IDs and oriented source edges are privileged synthetic instrument metadata, not learned from arbitrary activations; no labels used to estimate axes.

## Finite certificate

Let V be a nonempty set of functions, A(h) a finite legal action set, and t the desired target. A(h,t;V)={a in A(h): for all f in V, f(h,a)=t}. If the actual response function belongs to V on the evaluated support, every action in A(h,t;V) succeeds. For any nonempty V' subset V, A(h,t;V) subset A(h,t;V'); conditional coverage cannot decrease when a valid new label removes hypotheses. If the true response function lies outside V, consensus alone supplies no soundness guarantee. This is elementary finite set logic, independent of unresolved Twin/Gold machinery.

Enumerated all 34,752 distinct gated signed-parity functions. Verified 32,768 finite unanimity checks and 3,584 hidden-pair alias checks. Alias example: a model switching parity sign on an unseen two-context gate and an unmodified model agree identically on six source contexts and disagree at every state in the unseen pair. A perfect source fit alone cannot identify the held mechanism. Note certificate code accepts minimum-source-error version sets (including inexact fits), then invalidates after an inconsistent query; validity of the finite certificate is conditional on true membership, not on its being the empirical best-fit set. The exact checks are executable JS enumeration, not Lean kernel proofs.

## Empirical pilot

Metrics are means over roots (recovery and corruption conditioned on incorrect/correct prestate respectively). Certificate coverage here is root-mean fraction of cases with selected unanimous-success action and no inconsistent query. False certificate counts are pooled counts, not independent units.

| Policy | Accuracy | Recovery | Corruption | Certificate coverage |
| --- | ---: | ---: | ---: | ---: |
| Targeted two-query forced vote | 63.660% | 71.626% | 44.306% | 45.662% |
| Entropy two-query forced vote | 63.672% | 72.255% | 44.911% | 43.645% |
| Direct joint spectral OMP, same entropy labels | 67.951% | 72.727% | 36.825% | n/a |
| Raw context/state 5-NN, same entropy labels | 58.543% | 64.095% | 47.009% | n/a |
| Restricted affine version set, same entropy labels | 63.605% | 71.032% | 43.822% | 48.837% |
| Zero-query first member | 61.254% | 68.262% | 45.753% | 38.315% |
| Zero-query vote | 59.712% | 68.025% | 48.600% | 41.393% |
| Targeted abstain (unmatched no-op) | 63.240% | 37.704% | 11.224% | 45.662% |
| Entropy abstain (unmatched no-op) | 61.950% | 35.510% | 11.609% | 43.645% |
| Zero-query abstain (unmatched no-op) | 58.727% | 30.640% | 13.186% | 41.393% |
| Oracle, legal edits only | 86.514% | 89.846% | 16.819% | n/a |

Eight random-query sham arms fully recorded. Primary targeted minus entropy = -0.0113225 pp; 11 positive, 5 negative, 48 tied roots; descriptive root-bootstrap interval -1.473 to 1.144 pp, 20,000 post hoc resamples, xorshift seed 0x67140399. Different query sequences on 25/64 roots; two queries often had no effect on the fitted model or did not resolve the hidden pair. Coverage gain +2.017 pp is descriptive; it did not improve the registered primary. Ten targeted roots and ten entropy roots received at least one inconsistent query response. No population refutation or equivalence claim.

| Family | Targeted | Entropy | OMP | Targeted coverage |
| --- | ---: | ---: | ---: | ---: |
| Affine switch | 82.417% | 82.417% | 82.304% | 88.341% |
| Hidden pair switch | 54.962% | 53.609% | 49.419% | 16.894% |
| Composed majority | 67.279% | 69.459% | 85.437% | 45.162% |
| Random lookup | 49.983% | 49.201% | 54.645% | 32.252% |

The gated parity class is misspecified for composed majority and random lookup in this experiment. OMP adapts to composed parity structure that this finite dictionary cannot represent. The adversarial unseen-pair teacher places its switching gate exactly on the held context pair by design, not by IID sampling. All subgroups, comparisons other than primary and the screening analysis below are development-exposed.

## Misspecification and certificate triage

Targeted policy issued 1,366 certificates; 282 false (20.64%). Across 21 truth-compatible roots, 497 targeted certificates were correct, zero false. Remaining 43 roots produced 869 certificates, 282 false. Compatibility is an audit-only test of whether at least one surviving function matches all 32 held-context labels (including pool states); it is stronger than membership on evaluation endpoints alone. No certificate failed when this sufficient condition and query validity held. Across all repeated arms, 7,252 membership-conditional certificate entries passed with zero false; not independent trials.

18 roots fit source perfectly (all switched-family); issued 435 targeted certificates, zero false. On 46 inexact-source roots, 931 certificates, 282 false. Post hoc stricter screen: use targeted-abstain only on exact-source roots, no-op elsewhere. 435/2,984 pooled coverage (14.58%), 1,714/2,984 correct (57.44%), 222/1,492 recovery (14.88%), 0/1,492 corruption. Screen was chosen after exposure and is not an independent validation or a theorem; source consistency alone is insufficient to guarantee the class contains the actual held response. A new root family can match all source states and adaptation labels yet disagree at a held endpoint if the class omits it. The reduced corruption also spends much less physical intervention dose: report it only as a selective policy, not equal-dose causal gain.

Instrument severity 0 and .35: zero code errors in these 32 roots. Severity .7: 197 of 2,048 context-state codes mismatched; severity 1: 887 of 2,048. Total 1,084/8,192 (13.23%). This is code mismatch to the planted orientation, not bit-level error. The exact-source gate rejects all highest-severity roots.

## Strict preflight and replay

One comparison, +8 pp scientific minimum, +15 pp target, +1 pp measurement floor. 64 independent root seeds stratified equally; four pairs of random query policies per root, max absolute root difference. Under independent equal-stratum draws the sample-maximum quantile bound for the equal-weight mixture follows from AM-GM of stratum CDFs. Worst/rootwise 95/95 tolerance floor 41.667 pp, above the proposed target; planning resolution 43.563 pp at 64 future roots. No finite required-root estimate for target below floor, no sealed confirmation population. Random query shams measure query-choice variation, not learned model/fit seed variation. Strict pinned EvalMath returned NO_POSITIVE_PILOT_SIGNAL, BLOCKED, exit 2. Do not scale this query contrast.

Source and audit ran in CPU V8 isolate; Python 3.13.5 ran exact source-pinned EvalMath script in research container. Pinned EvalMath commit 814bc8f4bdac895f13c2811a204ba711503b8516; script blob bc45006d675378ab963aae42dd3270939e25e150; SHA256 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602. Transferred pilot and preflight checked byte-exact SHA256. Independent audit recomputed all 2,224,128 candidate/root source fit scores, 1,280 query entries, 1,822 nonrandom candidate query scores, 50,728 certificate/action rows, and all 56,696 outcome entries (51,653 one-bit and 5,043 unmatched no-op). Query choices and certificate outcomes independently checked from discrete receipts; floating-point geometry and OMP fit/KNN scoring checked by deterministic source replay, not a separate implementation. Standalone Node host, cross-host numeric replay, Lean and hosted CI not run. No full-head native model parity claim.

```sh
node experiment.cjs --test
node experiment.cjs --run > replay.json
cmp receipt.json replay.json
node audit.cjs receipt.json > replay-audit.json
cmp AUDIT.json replay-audit.json
sha256sum -c SHA256SUMS
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot pilot.json --strict --report --out replay-preflight.json
# expected strict exit 2
cmp PREFLIGHT.json replay-preflight.json
```

## Next decision

Keep source-CV joint spectral OMP as reference. Discontinue the active query ranking advantage claim for this protocol. The useful engineering target is class-conditional action verification with an independent model-adequacy/coverage gate. FIBER-04 proposal: choose fresh source/qualification/eval roots and add broader sparse Walsh score families (including composed mechanisms), independent held-source-context coverage tests, factor uncertainty sets and explicit out-of-class sentinels. Report certified selective risk and coverage separately, plus fixed-dose forced action accuracy against OMP, source-only held-out context model adequacy, and intervention recovery/corruption. Challenge with exact-source-fit but out-of-class held response adversaries; no accuracy claim from abstention alone. Native CPU recurrent model pilot needs full-head parity, physical intervention dose and radius, independent checkpoint roots, and a new registration. No GPU allocation under this gate.
