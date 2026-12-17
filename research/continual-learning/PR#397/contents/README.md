# KCCL-12: error-bounded dyadic storage for acquired functions

2026-12-14. CPU development only. Follow KCCL-11 3f6d39980968aa127ee4b23f6839c896119c361a. Registered source and protocol 6e64137259017c3ae54328d9a831327592eb9f0f. **All registered engineering gates pass. Primary PILOT_EFFECT_BELOW_FLOOR.** Earlier seals unchanged.

## Scope

64 independent seeded synthetic worlds. Each contains a family of ten integer-valued 6x6 bilinear matrices. Random coefficient combinations are acquired as 36 coordinate-pair labels, giving the full observed matrix. This deliberately trivializes feature acquisition; it isolates the storage of real-valued functions, not neural representation learning. Eight prior rules, six eight-rule batches, nominal family widths 4,6,8,10,4,10. All 56 rules are charged acquisition labels even if deferred. Query entity coordinates are integer-valued, sampled independently of the selection logic; duplicates are possible. Sign uses >=0. Thirty-two query pairs per rule. Every admitted rule has a mathematically checked relative Frobenius error bound <=1/16 to its acquired integer matrix.

Persistent capacity is 1,200 serialized bytes including all 56 three-bit tags, four-byte header, per-column int8 basis values and signed exponent (37 bytes per column), per-head exponent and 32-bit integer absolute error bound, packed signed 4/8/16-bit coefficients or raw int8/int16 spills. Shared heads are individually byte-rounded, not packed across head boundaries. Basis vectors remain unchanged; append zero-extends old coefficients. Encode/decode roundtrip and exact equality of old decoded matrices checked on every commit. This preserves quantized acquired predictors, not necessarily the original teacher matrices exactly. Certificates are computed at admission with the acquired anchor available; the deployed bytes contain the bound, not an independently checkable proof of the bound without that anchor. The evaluator retains anchors for audit. No claim of peak working memory, runtime, native TRM or BPD fitting.

Batch mixed enumerates no expansion, one expansion, and two residual directions in increasing donor-index order, using least-squares residuals against decoded basis. Choose lowest-byte certificate-passing head width or spill, then cheapest new records under cap, then best candidate by admission count, bytes, rank. Greedy mixed makes up to two successive single-donor improvements with the same encoder/objective. Uniform8 uses shared int8; flat prohibits spills. Fixed SVD uses prior-only covariance Jacobi eigenspace, raw stores full quantized masks. Privileged offline SVD sees all offered masks before constructing its ten-column basis, then admits chronologically. SVD names refer to finite-sweep covariance eigenspace implementations; no independently certified eigensolver-optimality bound. The offline SVD arm is a descriptive future-informed comparator within the same quantization format, not an upper bound on arbitrary codecs. All arms and roots included.

## Engineering results

3,072 new offered rules; 98,304 query rows/arm; deferrals count zero. Prior acquisition shared, 512 more rules.

| Arm | Served /3072 | Service | Unconditional sign accuracy | Mean final serialized bytes | Complete 56-rule worlds |
|---|---:|---:|---:|---:|---:|
| Batch mixed | 3060 | 99.609% | 98.982% | 1178.688 | 58 |
| Greedy mixed | 2634 | 85.742% | 85.320% | 1187.844 | 15 |
| Batch uniform8 | 2872 | 93.490% | 93.091% | 1190.094 | 0 |
| Batch flat | 3050 | 99.284% | 98.655% | 1172.656 | 56 |
| Fixed SVD | 2041 | 66.439% | 66.203% | 1195.453 | 0 |
| Raw | 1280 | 41.667% | 41.557% | 1173.000 | 0 |
| Offline SVD (future-informed) | 2906 | 94.596% | 94.329% | 1192.969 | 0 |

Batch mixed serves 426 more rules than greedy (+13.867 pp) at the same cap. This is a registered engineering gate on the deployed streams, not the primary matched-dose diagnostic. All 64 roots finish within cap, six roots defer at least one rule. Batch mixed's 97,303/97,920 correct conditional on admission is 99.370%; 617 signs differ from the acquired anchors. 88,142/97,920 (90.014%) served new-query predictions satisfy the pointwise certificate, zero violations. Across all final stored rules including priors: 3,572 rules, 114,304 served query rows, 113,612 correct, 103,119 certified and zero violations. All 10,752 repeated old-rule-preservation checks for batch mixed pass (each refers to a rule at a batch boundary, not independent roots). Maximum recorded relative bound .06248493545600809. The other six arms also have zero observed certificate violations and preserve all previously admitted decoded functions. Exact arithmetic guards check the inequality, so empirical absence of violations is supplementary. All four engineering gates pass: preservation/certificate/capacity, service >=90%, unconditional accuracy >=90%, service >=greedy.

| Nominal family width | 4 | 6 | 8 | 10 | 4 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| Batch mixed served /512 | 512 | 512 | 512 | 512 | 512 | 500 |
| Greedy mixed served /512 | 512 | 512 | 512 | 509 | 424 | 165 |
| Batch flat served /512 | 512 | 512 | 512 | 506 | 512 | 496 |

Final stored record types for mixed: 732 int4 heads, 2,828 int8 heads, 12 raw int8 spills, zero int16 records. The shared-only batch arm loses just ten admissions, suggesting that basis expansion and mixed precision drive much of the gain in this regime. No factorial causal attribution from these descriptive comparisons. Both adaptive mixed and uniform8 evaluate about 7,100 proposals across all roots; greedy mixed 3,043. Counts exclude arithmetic cost differences within proposals. Materialization proxy for mixed 875,448 dense MACs, query proxy 3,525,120 for new offers; greedy 494,712 and 3,034,368 on its smaller served workload. BigInt bit complexity, QR/Jacobi solves, candidate search, memory movement and serialized repacking unmeasured. No actual end-to-end speed or energy claim.

## Exact arithmetic certificate

Let M be the integer acquired matrix, and decoded dyadic matrix M_hat = 2^e N with integer N, e<=0. Set q=2^(-e). Then R=q*M-N is integral. Choose

    b = ceil(sqrt(sum R_ij^2)/q).

Compute the ceiling using integer square root and integer division. Admission compares 256*b^2 <= sum M_ij^2, entirely in integer arithmetic. This implies ||M_hat-M||_F <= b <= ||M||_F/16. Floating-point linear algebra may choose a poor basis or coefficient proposal, but it cannot make a candidate pass this exact arithmetic test incorrectly, assuming the integer inputs and implemented decoder are as specified. For integer vectors x,y, compare

    (x^T N y)^2 > q^2*b^2*||x||^2*||y||^2.

By Cauchy-Schwarz the decoded sign is then identical to the acquired sign. Strict inequality excludes ambiguous zero margins. This is an exact mathematical certificate for the dyadic model, not a rigorous error bound for an arbitrary floating-point inference kernel. Full anchor labels are supplied by the generator; validity against a latent teacher depends on that acquisition assumption. No claim about neural model calibration. A failure to certify a query is not automatically a wrong prediction.

At rank ten and 56 shared heads, the fixed-int8 layout costs 25+370+56*(5+10)=1,235 bytes. Each int4 head saves five bytes. Seven int4 heads suffice to fit all 56 within 1,200 bytes provided all other heads are int8 and no spills are required. In general, with 56 rules at rank ten,

    L = 1235 - 5*n4 + 10*n16 + 26*n_raw8 + 62*n_raw16.

Here the remaining heads are int8. The equation accounts for the header, tags, basis and every stored scale/bound. It does not ensure that the low-precision heads satisfy the accuracy certificate. Exact proof of the best global code is not claimed.

## Registered primary matched diagnostic

Common six-column QR basis acquired from prior and first two batches. Eight fresh eight-rule batches/root from nominal width ten. All 512 diagnostic batches admit two basis additions as candidates, and use int8 basis and int8 shared heads. Exhaustive pair enumeration selects maximum number of certificate-eligible rules, greedy first selects best one-direction eligibility then best pair containing it. Four uniform valid-pair shams; all match insertion count and basis bytes. This matches discrete allocation dose, not a parameter-norm or function-norm intervention. Eligibility computed from acquired masks only. Score chosen eligible predictors on queries after selection, deferrals zero. 2,048 repeated query rows/root.

Exact pair 45,892/131,072 (35.0128%), greedy 39,835/131,072 (30.3917%), random pairs 34,334, 34,339, 34,439, 34,658. Pair eligibility counts 1,442 vs 1,250 for exact and greedy. Primary +4.621124 pp; 59 positive, 5 tied, zero negative roots, root SD 2.338389 pp. Descriptive root percentile bootstrap 95% [4.056549,5.192566] pp, 10,000 draws (Python random.Random(31200), indices 250/9750). One planned comparison, alpha .05, scientific minimum .08, target .20, resolution 1/2048. Root-aggregate 95/95 sham tolerance 4.6875 pp (96/2048, order statistic 64); scientific floor dominates. Approximate resolvable effect at hypothetical 64 confirmation roots 8.8189 pp. Strict EvalMath exit 2, PILOT_EFFECT_BELOW_FLOOR, BLOCKED for heldout_unsealed and pilot_effect_not_above_mechanistic_variation_floor. No confirmation authorized. Do not promote this below-floor diagnostic based on the larger engineering effect of a different trajectory-level comparison. All development reads exposed.

## Costs and next decision

Common 129,024 acquisition labels total (2,016/world), plus 147,456 diagnostic labels (2,304/world). No sample efficiency advantage demonstrated; acquisition uses full coordinate probes. Storage exact serialized bytes, not actual heap/workspace. Repacking and exact certification cost could offset storage benefits; benchmark on local target hardware with equal admitted workload before claiming speed. Follow-up KCCL-13 should replace full coordinate acquisition with learned masks from finite noisy support, use independent confidence/interval certificates for acquisition error, and combine that bound with exact quantization and cumulative-update bounds. Add an honest online covariance/SVD comparator operating on previously serialized predictors only, account for temporary buffers, and predeclare fixed service, end-to-end fidelity and total cost gates. Native TRM/BPD transfer and actual continuous neural learning remain untested. No new GPU or confirmation authorization.

## Verification

All 64 roots executed in ChatGPT V8 isolate; 4,663,091 source assertions. Eight independently replayed shards match the exact original JSON bytes. Independent root ledger, final binary framing, score and preservation counts audit: 58,548 checks. All eight raw shards, source, protocol, summary, pilot, preflight and provenance in Git. Local CPython 3.13.5 executed byte-identical pinned EvalMath planner on reconstructed remote-matching pilot (Git SHA-1 and SHA-256 match), strict exit 2; local bootstrap also ran. Standalone Node/Python audit CLI, full repo suite, hosted CI, cross-host numeric portability, native training and confirmation unrun. No artifact or data omitted from the registered root receipts; query/anchor arrays regenerated from source/seed on replay, not serialized separately.

Replay from this directory:

    python audit.py
    python audit.py --replay
    python preflight.py --pilot pilot.json --strict --report

Strict preflight exit 2 is expected. The optional standalone audit wraps the equivalent checks performed in the isolate and invokes Node, rather than asserting that this CLI itself already ran.
