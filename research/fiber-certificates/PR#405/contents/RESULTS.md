# BPD-FIBER-05: Exact local causal verification (2026-12-14)

**Exact local verification and the narrow registered calibration risk gate pass. The equal-dose query-ranking advantage has zero observed signal.** Strict EvalMath NO_POSITIVE_PILOT_SIGNAL; confirmation BLOCKED. Keep OMP as query reference. Stop scaling the coverage-targeted ranking contrast; improve model fidelity and donor headroom first.

## Protocol and evidence boundary

Registration locked at f19600118ed92b8305f1594396625bf8ef6389e6; base FIBER-04 2c6eada7415a2b5cd065b31b344cdcc894a0d081. Repo MoralityLabAI/BPD; branch research/bpd-fiber-05-local-verification. 64 separate IID-mixture calibration roots and 64 balanced development roots (16 per task family), fresh pseudorandom seeds and trained model per root; seed independence is a generator assumption. Each root trains an 8-dimensional, three-step shared-weight ReLU RNN with a two-logit head, 160 minibatches of 24 (momentum SGD), quantizes parameters to multiples of 1/64, and verifies this quantized model. 320 training, 128 source and 64 development sequences per root, disjoint out of 512. Total 128 distinct trained models, 491,520 sampled training examples (with replacement); 8,192 development/calibration intervention cases, all geometrically eligible. No full BPD parameter decomposition, native transformer, pretrained checkpoints, GPU, protected data or confirmation. Donor candidates from actual learned prefix states; source-only Walsh OMP uses the three largest-variance learned activation coordinates, sign thresholding, and six suffix bits. This is a learned-state donor proxy. Task-correct target is supplied to every policy; this is target-conditioned repair with privileged labels, not autonomous task solving.

Forced policies use identical legal state edits. Project a donor onto the origin tangent, rotate by cos=.8 and sin=.6, then round to Q=65536 grid. Required Euclidean displacement sqrt(.4)*origin norm, radius unchanged, both with 5e-5 rounding tolerance. Independently observed maximum absolute radius error 1.915e-5, displacement error 1.599e-5. Two unique queried centers per suffix-target group; exactly matched forward counts for primary and eight random-query controls. Same source OMP fit, same exact verifier, same group candidate geometry and labels, same fallback rule. Query ranking cannot see unqueried outcome audit. Selective policies reuse the parent query trace; zero recorded extra probes in these derived arms does not mean zero total query cost. Score actual task outcomes, with recovery and corruption denominators pooled across cases with incorrect/correct original model output respectively. Accuracy and coverage are root means (equal 64 cases per root).

## Exact mathematical result

For fixed rational quantized weights and suffix inputs, let g(z)=logit_1(z)-logit_0(z), computed by the remaining two recurrent ReLU steps. Represent the initial box endpoints at denominator Q, then multiply denominator by S=64 at each affine/ReLU step and the two-logit head. Each integer affine interval is formed by the positive/negative parts of its weights, then monotone ReLU preserves inclusion. Hence if [l,u] is the exact interval-arithmetic enclosure of g on B_inf(p,r), l>0 (target 1) or u<0 (target 0) proves that target for every real state in the box. The bound may be conservative. For another candidate q, if ||p-q||_inf+epsilon<=r, its entire epsilon-box is contained in that of p by the triangle inequality; the same target proof applies with no direct forward probe at q. Epsilon=1/64. Radii are binary-searched integer grid widths; largest certified width within registered group bound, not actual largest safe neighborhood. Strict margin excludes ties. Arithmetic guarded by safe-integer assertions; independent verifier uses BigInt. This proof depends on the actual fixed model and suffix, not on the OMP hypothesis class, learned factor truth membership, or any unresolved Twin/Gold assumption. It does not establish task truth, perturbation of weights, numerical behavior of arbitrary deployment kernels, other suffixes, or global safety. Exact arithmetic here is executable verification, not Lean kernel formalization.

768 fixture box-corner checks, three zero-radius checks, deterministic fixture replay passed. Actual trained model full two-head parity between quantized float evaluation and integer evaluation: 131,072 scalar logit comparisons over both cohorts, max absolute difference 0. Independent BigInt audit reconstructs each legal edited center, all point margins and all issued EPS proofs, verifies anchor interval binary search, query rank/trace and outcomes.

## Development results

64 roots, 4,096 cases, all eligible. Original quantized model accuracy 55.127%; training accuracy 58.735%. The low fidelity and low donor-oracle ceiling constrain mechanistic conclusions. In additive family, training accuracy 74.746%, development pre-edit 73.633%; other families training accuracy roughly 53-54%. No trained root discarded.

| Policy | Task accuracy | Recovery | Corruption | EPS coverage |
| --- | ---: | ---: | ---: | ---: |
| Unedited | 55.127% | 0% | 0% | n/a |
| Zero-query OMP | 55.859% | 3.428% | 1.461% | n/a |
| OMP-ranked two-probe forced | 56.592% | 4.135% | .709% | 54.370% |
| Coverage-targeted two-probe forced | 56.592% | 4.135% | .709% | 53.735% |
| OMP robust-selective | 56.226% | 2.448% | 0% | 54.370% |
| Targeted robust-selective | 56.177% | 2.339% | 0% | 53.735% |
| Targeted point-only selective | 56.885% | 3.917% | 0% | point coverage 48.242% |
| Privileged legal-edit oracle | 57.813% | 6.202% | .177% | n/a |

Every one of the 64 development root accuracy effects targeted minus OMP-query is exactly zero; same all 64 calibration roots. The ranking changes query sequences on 101 development groups and 100 calibration groups but has no net root accuracy benefit. All eight random query policies and each outcome retained in split raw receipts. The primary is +0.000 pp, not an equivalence proof. In development, OMP query beats zero-query OMP by +.732 pp, targeted robust coverage is .635 pp lower than OMP query. The forced oracle improves over original by only +2.686 pp; remaining headroom over OMP-query is +1.221 pp, far below the +8 pp scientific minimum. The oracle only considers legal fixed-angle donor edits, not arbitrary edits or task optimality.

| Family | Pre-edit | Both forced query policies | Legal oracle |
| --- | ---: | ---: | ---: |
| Additive | 73.633% | 75.488% | 76.855% |
| Composed parity | 48.730% | 50.684% | 52.246% |
| Switched parity | 46.680% | 47.363% | 48.633% |
| Random lookup | 51.465% | 52.832% | 53.516% |

## Verified neighborhoods and cost

Targeted development queries: 6,488 forward probes, 56,094 interval bound calls (binary search), 2,201 EPS-certified action selections (53.735%). 281 selected centers had never been directly probed, and on those 281 cases no positive directly probed legal center was available. Exact proof transfer therefore adds 6.860 percentage points of case coverage in this diagnostic; 56 cases had a successful direct center but no EPS certificate. Point-only availability 1,976 cases, net robust vs point coverage +225 cases (+5.493 pp). OMP query same 6,488 forwards, 56,048 interval calls, 2,227 EPS certificates including 278 transfers. This demonstrates local verified coverage, not an advantage of targeted ranking. Calibration targeted: 6,504 forwards, 55,607 interval calls, 2,171 certificates including 267 transfers. Robust selective arms abstain on remaining cases, unmatched dose; no corruption among executed certified repairs follows from the supplied correct target and exact proof, not a natural-world safety outcome.

The audit exhaustive legal candidate evaluation uses 28,672 candidate forwards per cohort. 6,488 vs 28,672 means 77.37% fewer test-time center forwards for this target-conditioned policy, but source ranking consumes 57,344 extra candidate forwards per cohort (source labels are actual model margins), and the verifier executes many intervals. Source + test forward budget 63,832 exceeds exhaustive one-batch audit, without counting interval/rank costs. No end-to-end latency or compute saving established; amortization over future batches and cheaper proof algorithms required. Clean forward, training and audit counts separate. No timing benchmark.

## Independent registered risk gate

64 independent calibration roots, all 64 issue robust certificates, zero roots with any observed false certificate and zero false of 2,171 entries. One-sided 95% exact binomial upper bound for issuing-root failure: 1-.05^(1/64)=4.572970%, below registered 5% limit. Mean coverage 53.003% exceeds registered 20% threshold. **Narrow registered risk gate passes**, separate from blocked accuracy gate. It applies to this synthetic generator mixture and exact quantized fixed-suffix verifier only; not proof of population safety, target correctness, unverified model changes, or deployment. Development 64 balanced roots also zero errors among 2,201 certificates, descriptive only. Finite proof soundness comes from the interval theorem and independently checked bounds, not from treating repeated entries as independent risk trials.

## Strict EvalMath

Registered single comparison alpha .05, scientific floor +8 pp, target +15 pp, measurement floor +1 pp. Independent root random query sham pairs, rootwise max, sample max rank 64 gives 95/95 tolerance floor 4.6875 pp (equal strata mixture under independence), combined mechanistic floor 8 pp. This captures query-choice variation at matched dose, not repeated-fit variation. Primary observed mean 0 and root sigma 0: power extrapolation uninformative; no required-root or resolvable-effect estimate. Future cohort not generated/sealed. NO_POSITIVE_PILOT_SIGNAL, BLOCKED, strict exit 2. Exact upstream EvalMath script fetched at 814bc8f4bdac895f13c2811a204ba711503b8516, blob bc45006d675378ab963aae42dd3270939e25e150, SHA256 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602. Reconstructed in local Python 3.13.5 with exact Git blob and SHA256; local pilot blob b1c4ec9c034af5ba494647bdb62d214a8952ea25 matched remote, strict report SHA256 d50f59bab5c2a3712f9f6ff0ceda69106291c97eb483c2c02dd77886b3a60f39. No confirmation authorization.

## Reproducibility

CPU V8 isolate ran the actual training, scoring and independent BigInt audit. Full source-pinned replay of both cohorts from remote bytes matched every 8-root receipt chunk and summary byte-for-byte. Independent audit: 57,344 candidate exact margins, 122,880 decision entries (111,027 edits and 11,853 no-ops), 51,587 certificate checks, 129,920 probe records, 25,984 deterministic query ranking checks, 1,102,986 anchor interval checks, 4,652 repeated transfer entries. Fit training and random-query RNG checked by source replay, not a separate trainer; BigInt audit independently reconstructs geometry and checks ranking from stored OMP coefficients. Standalone Node host, cross-host numerical replay, Lean and hosted CI not run. No GPU consumption. All 16 raw chunks include weights, data partition, labels, candidate centers, query traces, integer margins and choices. Replays may vary across floating-point training environments; source parity is exact for the tested dyadic inference.

```sh
sha256sum -c SHA256SUMS
node experiment.cjs --test
node replay.cjs
node audit.cjs cal_0*.json
node audit.cjs dev_0*.json
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot pilot.json --strict --report --out replay-preflight.json
# expected exit 2
cmp PREFLIGHT.json replay-preflight.json
```

## Next decision: FIBER-06

Use the exact verifier as a separate engineering layer and retain OMP baseline. Before ranking research, require a predeclared CPU-trained recurrent model fidelity floor and audit-only legal donor headroom above 8 pp (plus sham floor); retain failures in intention-to-treat and stop if delivery fails. Choose a trainable sequential computation with a genuinely separable intermediate state, e.g. finite-state register update with later conditional readout; compare learned BPD factor directions against raw/cosine and matched random directions, exact state geometry, full-head parity, query budgets and recovery/corruption. Evaluate weight/activation uncertainty separately, including realistic finite precision. Try cheaper verifier bounds and certificate amortization only with explicit wall-clock and forward-cost accounting. No GPU or confirmation under the current blocked accuracy gate.
