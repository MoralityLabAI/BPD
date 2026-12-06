# PF-BPD-01: probabilistic recurrence and backward local credit

Status: Stage 0 constructed fixture verified on CPU. Native pretrained model experiments pending. No training, test-unseal, checkpoint edits or external inference calls performed.

Inspiration: ProbFormer, https://arxiv.org/abs/2612.05810 and https://github.com/Hleephilip/ProbFormer_public . This package is an independent tangent-linear recurrence extension, not a port of their visual-generation implementation.

## Reproduce

From this directory, Python with PyTorch 2.10 CPU:

    python pf_bpd.py > replay.json

Compare replay.json with fixture_receipt.json (floating-point tolerance across PyTorch versions). The source uses explicit full Jacobians only for the 32-dimensional reference. Source blob 052a46466bb9820c682495b945d3e8334a12f90e matched the locally executed file. Second run was byte-identical, 2.94 seconds elapsed, 344416 KiB process peak RSS on the available CPU runtime.

## Mathematics

Let h[t+1] = F[t](h[t]), J[t] = DF[t], and local independent innovations delta[t] = U[t] z[t], with E z = 0, Cov z = I. The state tangent factor A[t+1] = [J[t] A[t], U[t+1]] represents the exact first-order covariance for these innovations. Differentiation must span the complete residual map, preserving covariance between skip and residual paths. The diagonal full-block comparator uses diag(J[t] diag(d[t]) J[t]^T); branch-independent residual propagation is a separate approximation. The scalar recurrence h -> h - h/2 disproves the latter in general: after 8 passes 0.25^8 versus 1.25^8.

For scalar terminal score s, g[t] = J[t]^T g[t+1]. Initial-only propagated credit g[t]^T A[t] A[t]^T g[t] is invariant. With independent local innovations, terminal variance decomposes as sum_t ||U[t]^T g[t]||^2. Correlated injections require cross terms and are outside that identity. Rank-four signed Hadamard factors are unbiased in expectation over random signs/subsets; this fixture builds a dense Hadamard matrix and must not be used at native latent dimensions. Pad/slice or use Rademacher factors for non-power-of-two dimensions. The rank of concatenated factors grows with depth, and fixed-rank compression loses the exact identity.

The optimal linearized edit in coefficient ball ||a|| <= epsilon is U a with a proportional to U^T g. This is a predicted score increase, not a proof of repair. Matching coefficient norms alone does not match state norms for anisotropic factors. Native arms must additionally match delivered state norm, boundary, scope and continuation compute, with receipts.

The fixture validates exact covariance parity, conservation, local additivity, delayed observability, full Hadamard basis, finite score edits, and nonlinear Monte Carlo. It uses random fixed weights and a synthetic score; it establishes neither correctness calibration nor causal localization on real tasks.

## Stage 1 native protocol (prospective)

1. Read BPD README and existing depth_steering_gym, dark-fiber and inkling_component_flow interfaces; read EvalMath skills/evalmath-mechinterp-power before registering power. Find an already available frozen small TRM with differentiable recurrent-step access and verifier (Sudoku first; pointer chase/Boolean repair as transfer). Pin checkpoint hash, source SHA, runtime, deterministic seed and fresh disjoint roots. Never touch ARG-03-N sealed split. No native checkpoint available in this cloud run.
2. Adapt the full recurrent transition with all input conditioning, clock, normalization and cache semantics unchanged. Include all coupled recurrent states; state-only differentiation with detached context must be labeled conditional. Record exact baseline-logit parity and state ordering; compare JVP against centered finite differences, VJP adjoint and zero-edit replay. If unavailable, stop and archive blockers. API-only inference cannot expose native JVP/VJP unless endpoint supplies those operations.
3. Use CPU pilot cap 6 GiB RSS, 25 seconds per arm/root, one thread initially. Reject dense d-by-d allocations. For scalable sketches use implicit signed Hadamard columns or Rademacher directions; record rank 4/8/16, seed, scope and scale. Local credit can be computed from reverse pullback and local factors without materializing accumulated covariance. For forward uncertainty use a fixed rank budget and explicitly record lost energy/compression. Register a small exact reference before using sketches. Record wall time, JVP/VJP count, continuation transitions, memory, skipped and timed-out roots.
4. Use development roots only to select score definition, intervention layer, fixed depth and rank. For deployable score, use a predeclared verifier-derived differentiable surrogate or model-only margin, never true answer logits as the deployed selector. A ground-truth direction can be a labeled oracle diagnostic. Low variance is sensitivity under specified perturbations, not epistemic confidence. Report confident wrong solutions.
5. Separate uncertainty ranking from repair direction. For localization, select one allowed preterminal site by local credit; compare against entropy, displacement, forward diagonal proxy, forward covariance sketch, random site and shuffled credit. Match factor rank and direction family across selectors; measure actual score changes and task outcome after the same remaining steps. For direction comparison, fix site and compare backward-directed edits to sign-reversed, shuffled and same-norm random directions. Include zero-edit and fixed-depth baselines. For compute, compare a matched extra-depth/no-edit policy and charge derivative calls; report budget failures. Monte Carlo is an offline reference unless compute-matched.
6. Pilot 128 fresh independent roots per task family (or record shortage), report paired gains/losses, cost and exact outcome with confidence intervals. Freeze parameters and confirmation root generator before evaluating confirmation. Target 5 pp paired improvement, two-sided alpha .05, 80% power; size using development discordance with EvalMath, cap 1024 per family and report if underpowered. Do not interpret pilot-only estimates as confirmation. For multiple ranks/scores/families, predeclare a single primary contrast and correct secondary comparisons. Count all assigned roots including failures in intention-to-treat. No reuse of held-out roots across tuning.
7. Primary contrast: backward local-credit selector versus shuffled-credit selector with identical edit family and compute budget, exact task success. Secondary: finite score change, localization rank correlation with controlled edits, wrong-answer AUROC and Brier/calibration only after a development-fitted map to probabilities, accuracy per measured inference cost, root-level paired bootstrap CI. No claim of uncertainty calibration from variance alone.
8. Register all arms and root manifests before execution. Preserve raw per-root receipts, source/checkpoint identifiers, signed state-norm and delivery evidence, exact commands and resource counters. A failed gate is a result. Separate constructed, pretrained observational and pretrained intervention evidence.

## Integration

BPD supplies intervention factor bases and component-write sites. LoopScope can display local credit by pass together with latent displacement, current readout sensitivity and delayed readout sensitivity. For actual BPD component bases, compare against rank/Frobenius-matched random and rotated bases; parameter-space components must first be mapped to their delivered state-space writes. Do not conflate state perturbation covariance with uncertainty over parameters. LDTs require explicit treatment of extra hidden recurrent states. Use existing native interfaces rather than changing model semantics.

## Claim boundary

No accuracy, generalization, reasoning improvement, calibration or pretrained mechanism result has been established. Native integration is pending. The fixture is a correctness harness, not an empirical reproduction of ProbFormer.
