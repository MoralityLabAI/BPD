# SW-ROTATE-12 | Latent parity support discovery from noisy physical observations

**REDESIGN_OR_PILOT_ONLY; learned training veto.** Parent [SW-ROTATE-11](https://github.com/MoralityLabAI/BPD/tree/63b7a75fe0b695275cbc4f3fa057783c09163eb0/research/sw_rotate_11). Registration committed before sampling at 65b205c4f7a31a3dde0ddd3d23d18de3e67739a3. Executed runner blob 906fcc150b287a03665356c0c3f0a39defb95919. CPU finite synthetic development only. No native model, external weights, protected cohorts or confirmation.

## Structural model and exact decoder

Two unknown disjoint weight-four parity supports A,B on 12 physical bits, 495 candidate supports and 17,325 unordered pairs. Hidden signs independent uniform and shared theta in {1/2,7/8}. For physical bit vector x and parity character chi_A(x)=(-1)^popcount(A & x), clean law is

P(x)=2^-12 (1+theta*s_A*chi_A(x))(1+theta*s_B*chi_B(x)).

Only Fourier masks 0,A,B,A xor B are nonzero. The two-character code has dimension 2, minimum weight 4 and 1,024 physical preimages per logical assignment. All nonconstant moments of degree <=3 vanish. Under independent physical flips at public rate epsilon, both degree-four coefficients are attenuated by (1-2 epsilon)^4 and the degree-eight coefficient by its square. Disjointness implies the noisy density again factors with a=theta*(1-2 epsilon)^4. Known nonzero amplitude and channel make the signed supports identifiable in the infinite-data observed law. The learner never gets the planted masks or signs.

The exact finite candidate posterior uses sufficient counts k_A=sum chi_A(x_t), calculated by histogram FWHT. For an amplitude a and sign s, the single-factor log likelihood (constant removed) is n/2 log(1-a^2)+s*k_A/2 log((1+a)/(1-a)). For disjoint A,B their likelihoods multiply. The algorithm integrates both amplitudes, signs and all candidate pairs. The final decision chooses two disjoint masks with signs maximizing summed absolute posterior clean moments, since reward is the expected correctness of a constant sign prediction for one uniformly selected recovered coordinate on a new clean sample. True conditional reward is 0.5+theta*signed_overlap/4. Signed coordinate discovery and exact pair recovery are reported separately. This is latent support discovery, not a sequential active-query benchmark. Public channel reliability and the prior over disjoint supports and amplitudes are supplied.

An additional structural identity explains the strong baseline: maximizing over signs gives a pair log likelihood increasing in |k_A|+|k_B| for either positive amplitude. Maximizing over the two amplitudes preserves the ordering. Hence the joint MAP support pair and maximal spectral pair coincide with shared deterministic pair ordering (up to numeric tie tolerance); zero-count sign ties choose +1. Joint Bayes optimizes an additive decision utility rather than the probability of an exact pair. Its conditional expected reward is optimal for this known model and observed data. On a finite sampled roster another policy can have higher truth-conditioned reward, as observed for I. The privileged known-code O is not an achievable sample-matched comparator.

Eight audit roots, 64 development and 64 separate calibration roots; three nested prefixes 16,64,256 from each root. 11,880 direct count checks, 2,384 low-order moment checks, 32,768 Fourier noise identities, 1,728 sample-by-sample likelihood comparisons, 35,640 subset checks and 24 normalizer checks passed as specified (inclusion-exclusion discrepancies retained; stable zeta audited). All structural moment checks numerical to stated tolerances, with algebraic identities above. No formal Lean certificate.

## Development results

| Prefix | J exact Bayes reward | I independent posterior reward | S/MAP reward | J coordinate recovery | J exact signed code |
|---:|---:|---:|---:|---:|---:|
| 16 | 56.8848% | 56.2012% | 55.8594% | 16.4063% | 10.9375% |
| 64 | 70.4590% | 71.1426% | 70.2637% | 53.1250% | 46.8750% |
| 256 | 82.0801% | 82.1289% | 81.7383% | 86.7188% | 81.2500% |

O known-code expected accuracy 85.546875%; lower-order fair prediction L 50%. All eight arms, including two MAP tie controls, scored at every budget; see summary.json and raw family receipts. I integrates amplitudes independently for each support before the disjoint decision, whereas J integrates the joint prior. Mean posterior entropy over pairs falls 11.0697 -> 6.1128 -> 1.7509 bits. Mean posterior probability of the true pair rises 9.4271% -> 38.0507% -> 76.4511%. Posterior-conditional Bayes reward 57.1455% / 69.8464% / 80.5895%; truth-conditioned sample means above are distinct estimands.

Registered comparisons, pp (wins/ties/losses over development roots): primary J-MAP@64 +0.1953125 (1/62/1); J-S@64 +0.1953125 (1/62/1); J-I@64 -0.68359375 (1/61/2); J-L@64 +20.458984 (38/26/0); O-J@64 +15.087891 (34/30/0); J256-J64 +11.621094 (29/35/0); J64-J16 +13.574219 (30/34/0); J-MAP@256 +0.341797 (1/63/0). All retained. No equivalence inference. The registered eight-point gap over each sample-matched approximate analytical baseline fails at 64. Exact Bayes already supplies the optimal population decision for the known prior and data. Do not count privileged oracle O-J as learnable headroom. Stage B neural training not run.

Noise strata (descriptive, uneven groups): epsilon=0 (13 roots), exact signed-code recovery 53.85/100/100%; epsilon=1/16 (26), 0/57.69/92.31%; epsilon=1/8 (25), 0/8/60%, across the three budgets. Fourth-order attenuation at 1/8 is (3/4)^4=0.31640625, reducing weak-signal parity evidence roughly quadratically in amplitude. A small-signal heuristic predicts sample requirement scales as (1-2 epsilon)^-8 for fixed signal-to-noise, not a fitted scaling law. Unknown-channel witness outside prior: theta=.5 at epsilon=0 and theta=.5/(7/8)^4 approximately .85297793 at epsilon=1/16 yield identical full noisy distribution for the same signed supports, distinct clean parity accuracy. No amount of observed data distinguishes these two clean strengths without additional channel information. Support identifiability remains intact in this witness.

## Numerical stability and arithmetic

The registered inclusion-exclusion sum of disjoint weights is algebraically correct but unstable when posterior weights concentrate. At 16 development samples all 63,360 disjoint-weight comparisons (64 x 2 x 495) meet relative tolerance 1e-9. At 64, 7,306 exceed tolerance or become negative; at 256, 26,606 do. The worst development normalizer relative discrepancy at 256 is 1.2467e-7, and separate calibration reaches 0.0678579. Very large relative errors for near-zero disjoint masses should not be interpreted as equally large absolute probability errors. Direct nonnegative pair enumeration is authoritative throughout, rather than using inaccurate inclusion-exclusion values. Fallback counts record how many entries would require fallback. An additional nonnegative subset zeta sum was added during implementation before sample execution as a stability cross-check. Maximum relative discrepancy for disjoint sums is <4.3e-15 across reported development and calibration budgets, with posterior normalizers, inclusion probabilities and clean moment calculations agreeing to 1e-12. These are numerical finite-domain checks, not claims of error-free floating-point arithmetic on arbitrary data.

For each prefix, dense FWHT uses 49,152 additions/subtractions. Enumeration visits 17,325 pairs; brute MAP diagnostics examine 138,600 pair/amplitude/sign combinations. The spectral pair identity eliminates the need to scan sign/amplitude combinations for MAP in this model. Per amplitude inclusion-exclusion requires 7,920 subset accumulation terms and 7,920 evaluation terms; stable nonnegative zeta uses 24,576 additions plus initialization and complement reads. No measured runtime or equal-compute claim. This is a same-data structural/decision benchmark, and the strong analytical result removes justification for training a neural approximator at this scale.

## Strict preflight

Exact upstream EvalMath script blob 0ff062f76f5534d9f18425f986ae3e750397f50c, SHA-256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494. Python 3.13.5 executed strict preflight on a reconstructed pilot matching remote blob a2409c05f8a350cf1bdcfa08c972963cac95969d and SHA-256 684692b8ca1bd8db398a2932620860567b128e125b37581dde1997460cf1bf87. Exit 2; result blob 7a108f32b18fe3c1891ff57d116571abc009193a, SHA-256 738bfb9333146c0ba927cc02b256973e6f9eb298d0b4f159b59ca705c449c069. Primary mean .1953125 pp, root SD 3.51597 pp, development maximum absolute MAP tie effect 43.75 pp, external 64-root calibration maximum 12.5 pp. Order statistic rank 64 conditional on independence; roots are procedural draws from one generator and independence unaudited. Shams change pair and hypothesis tie-order only, not a physical intervention; shared baseline also makes two sham effects dependent. Registered science floor 8 pp, effective conservative variation floor 43.75 pp, target 15 pp below floor, resolution 1/64, eight comparisons, hypothetical 64 confirm roots, MDE 45.3216 pp at that hypothetical roster, no defined 80%-power sample size at target. Readout unsealed and primary below floor. No confirmation generation or native mechanism claims.

## Replay

Complete deterministic JS runner executed twice with identical JSON output; locked remote runner re-executed and summary/audit/pilot matched before archiving development and calibration receipts. All 136 raw family receipts, including physical samples, sufficient counts, actions, truth-conditioned reward and posterior diagnostics, retained in audit.json and dev/cal chunks. Parameter-free finite analytical methods only. No native neural training or external compute. Same-runtime replay verified; cross-host standalone Node and hosted CI unverified.

```sh
sha256sum -c SHA256SUMS
node verify.cjs
node run.cjs > replay.json
node verify.cjs replay.json
python preflight.py --pilot pilot.json --strict --out replay-preflight.json
# expected exit 2; then
cmp PREFLIGHT.json replay-preflight.json
```

## Next decision

A useful subsequent benchmark should remove the supplied disjoint-support family and enforce a real inference budget: overlapping unknown factors, unknown channel reliabilities with an identifiable calibration channel, or a large physical dimension that makes exhaustive degree-four search expensive. Freeze strong spectral search, approximate sparse Walsh recovery, posterior search and explicit work/measurement budgets before sampling new development families. Preserve the identifiable target and no-noise/confounded-channel controls. Require positive exact-oracle headroom over a strong *bounded* solver, meaningful shams and a learned fit gate before recurrent training. This pilot establishes sample-limited hidden coordinate recovery in a small known family and a numerical stability repair; it does not establish a benefit from recurrence.
