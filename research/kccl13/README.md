# KCCL-13A: uncertainty-aware acquisition certificates

Evidence class: exact algebraic construction and finite engineering checks. Parent: [KCCL-12](https://github.com/MoralityLabAI/BPD/tree/83e56ad11970d1f55a10442ec6c27c4277211d86/research/kccl12). Historical scientific verdict remains PILOT_EFFECT_BELOW_FLOOR. No sealed data, external compute, neural training or confirmation.

## Model and theorem

Vectorize the d coordinates of a bilinear rule M. Assume the unknown teacher m = D c + r, where D is a fixed public rational d-by-k dictionary, c is unrestricted, and |r_i| <= rho_i. Observe y = S m + eta, with S selecting k distinct coordinates and |eta_j| <= eps_j. All bounds must come from a justified external contract; they cannot be inferred from the same incomplete measurements without further assumptions. Require A = S D invertible and set T = D A^{-1}. Then the observation-centered estimator is m0 = T y and

    m - m0 = (I - T S) r - T eta.

For query weight w = vec(x y_input^T), or any rational w, let t = T^T w and u = w - S^T t. The exact worst-case acquisition radius is

    R(w) = sum_j eps_j |t_j| + sum_i rho_i |u_i|.

Proof: apply the identity and the triangle inequality. For each sign direction, choose independent box endpoints r_i and eta_j to attain it. Every such choice is compatible with the observed y via c = A^{-1}(y - S r - eta), since c is unrestricted. Thus the interval [w^T m0 - R(w), w^T m0 + R(w)] is tight for this model. No independence distribution is required. In particular a probed coordinate has radius eps_j; its model residual cancels. A naive independent acquisition/residual split double-counts the selected residuals, and is never tighter. Additional observations, coefficient restrictions and correlated residual constraints can tighten the set further; this formula is then a sound outer bound if one uses a nonsingular subset.

For a stored dyadic vector h = 2^e N, suppose ||h_old - m0||_2 <= b_q and ||h - h_old||_2 <= b_c, with exact verified rational nonnegative bounds. Cauchy-Schwarz gives

    |w^T(h - m)| <= R(w) + (b_q + b_c) ||w||_2.

To certify the stored sign with no floating point, calculate p = w^T h and a = |p| - R(w). Certify only if a > 0 and a^2 > (b_q + b_c)^2 (w^T w). The certificate is sufficient; it can abstain even if the sign is correct. This is a conditional teacher certificate, not a learned confidence calibration. It covers repeated consolidation by summing certified successive drift bounds; one may use a tighter direct comparison to the initial center when retained. Storage-bound verification must be done at acquisition/consolidation time before discarding reference vectors.

Identifiability caveat: without bounds on unobserved directions, partial coordinate acquisition cannot certify arbitrary unobserved queries. A low-rank dictionary by itself is insufficient if arbitrary residuals are allowed. A model error contract must have independent evidence or be labeled an assumption. Singular probe designs fail closed.

## Executable finite witness

`node research/kccl13/kernel.js` emits the receipt (requires Node with BigInt). Source was executed as JavaScript in V8 Code Mode. `receipt.json` is the output; compare fields after rerun. The tests exhaust all 64 residual/noise box corners for each of three explicit 4-coordinate, rank-two dictionaries and all 81 ternary query vectors. These are algebraic test cases, not independent development worlds. The witness verifies tight endpoints, the loose split comparison, observed-coordinate cancellation, a two-stage storage drift certificate, rejection of malformed designs, and strict inequality at the decision boundary. The kernel uses normalized BigInt rationals; the caller must supply exact integers/rational pairs, not pre-rounded floating inputs. It does not implement a storage codec, a general LP for extra observations, or a neural learner. It assumes bounded exponents and full materialized vectors in the certificate helper. A cross-runtime Node replay and hosted CI have not been run here.

## Proposed development gym (freeze separately before generating roots)

Use the KCCL-12 6x6, 56-ID stream, rank cap ten and 1,200-byte serialized cap. In the first controlled lane the generator exposes a common source-safe dictionary and deterministic per-rule residual/noise bounds; teacher coefficients and residual realizations remain hidden. Select k independent coordinate probes from the dictionary only (deterministic pivoting), then observe labels. A dictionary acquired using full prior labels is a later lane; charge every prior label and all serialized metadata. Use fixed-size measurement patterns or account for per-rule pattern indices, bounds and any cached transport matrix. Require exact codec roundtrip, serialized bytes, old-function preservation, and audit truth-in-set and certified query signs. Time and peak workspace must be measured separately. Uncertified outputs, denied admissions and deferred tasks remain in the unconditional denominator.

Primary proposed contrast: tight support-driven allocator versus an otherwise identical allocator with the naive split radius, at equal serialized capacity, candidate enumeration, acquisition labels, probe sequence and precision options. Observable: correct certified new-query fraction (all offered queries denominator), measured per independent world. Both may abstain. Include an acquisition-only oracle (full labels, charged, descriptive), uncertainty-blind comparator (audit-only unsafe), fixed INT8, and sham radius-order tie-breaking with identical physical dose. Equal realized labels and candidate budget are required; if varying measurement or retraining effort, register a separate contrast with equal total effort and a fixed available-label schedule. Consolidation runs should compare equal bytes and update count, including a no-update baseline; retain all failures.

Provisional scientific floor +8 pp, one primary comparison, 64 fresh independent development worlds, at least 59 independent sham worlds for 95/95 calibration, four matched sham choices per world. Freeze noise/residual tiers, query generator, allocation objective, root seeds, controls, all thresholds and multiplicity before execution; stratify certificates by noise and rank. Run the pinned EvalMath preflight on root-level effects and matched shams after development, using --strict --report; retain the strict exit. No confirmation authorized. Prior KCCL-12 data are selection exposed and its negative result remains unchanged. No new empirical contrast, resolution, power, sham floor or registered root population exists yet.

The decision for KCCL-13B is whether source-safe dictionary uncertainty and metadata overhead permit certified coverage under the same byte and observation budgets. Exact support improvement on this finite witness cannot predict that population effect. 
