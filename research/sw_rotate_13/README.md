# SW-ROTATE-13 | Overlap-aware bounded parity search

**REDESIGN_OR_PILOT_ONLY.** CPU finite synthetic development; no trained recurrent model, confirmation, protected roots, or native-model claim. Parent [SW-ROTATE-12](https://github.com/MoralityLabAI/BPD/tree/46d2278d31817f0db727e592f5693e881f110bfa/research/sw_rotate_12). Registration 1be33f1456528abd98cb4032ec6c0fdb441e1b3d; frozen runner 38d2904f30376904eab439b2df8774fe28fb5347.

## Model and objective

Clean law for physical bits x is 2^-d (1+theta*sA*chiA)(1+theta*sB*chiB). Supports are weight four with intersection k=1 or 2. The observed law expands as 2^-d (1+a*sA*chiA+a*sB*chiB+c*sA*sB*chi(A xor B)), a=theta*(1-2e)^4, c=theta^2*(1-2e)^(8-2k). The likelihood can be evaluated from the three parity counts; the Fourier expansion of its log is exact for each candidate and sign hypothesis. Overlap two places the XOR on the weight-four roster, so reward scoring includes its true clean moment theta^2*sA*sB; planted signed-coordinate recovery is distinct.

The registered runner calls its score MAP, but actually maximizes likelihood with equal pair-hypothesis weights. The world prior samples k uniformly then samples partners uniformly conditional on k. Therefore it is ML under the actual generating prior. This nomenclature flaw is documented without rewriting the frozen run. The post-registration prior audit subtracts log(4*C(d-4,3)) for k=1 and log(6*C(d-4,2)) for k=2. It is exact joint MAP scoring over the evaluated pairs with the supplied prior. No full Bayesian action or exact large-dimension posterior computed.

## Registered results

Expected clean parity prediction reward, mean over 64 development families per dimension. G = global ranked spectral proposals scored by ML; A = fixed anchors after 32 proposals; R = adaptive anchors after 32; all three evaluate 120 eligible pairs. G1024 evaluates 1024; S spectral only.

| d | samples | S | G | A | R | G1024 | planted oracle | G exact signed pair |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
|18|64|63.7329%|64.9109%|64.9109%|64.9109%|64.9109%|84.6680%|31.25%|
|18|256|78.7964%|78.1616%|78.1616%|78.1616%|78.1616%|84.6680%|67.1875%|
|24|64|68.3655%|68.0237%|68.0237%|68.0237%|68.0237%|83.7891%|37.5%|
|24|256|78.5828%|79.0771%|79.0771%|79.0771%|79.0771%|83.7891%|71.875%|

All eight registered contrasts have 64 ties, zero wins/losses and zero mean; G/A/R also choose identical unordered signed pairs on every development family/prefix. G1024 changes one d18/64 action, improving likelihood but leaving reward unchanged. At d24/64, G averages 224.875 eligibility probes versus A/R 273.28125; R has no work advantage in these counters. Common work includes all 10,626 candidate counts, 63,756 support XOR words and 21,252 support popcounts for d24/64, plus sorting and 240 XOR parity words per 120-pair arm. Heap comparisons, RNG, JS allocation, time and energy are not fully charged. Equal pair counts are not equal end-to-end compute. The 24-bit eligible roster contains 30,284,100 unordered pairs. The full support scan remains affordable in this toy regime.

## Prior correction: exposed data only

The diagnostic preserves all samples and reruns both scores; prior_audit.json records every changed signed action and aggregate arm results, including calibration. For d18/64, d18/256, d24/64 and d24/256, corrected G/R reward is respectively 65.0085%, 78.2593%, 67.8284%, 79.8584%. Corrected d24/256 signed-pair recovery 75%. All eight adaptive reward contrasts still have zero mean and zero nonzero root differences. Prior correction changes 624 arm/root/prefix records across exposed development and calibration. These are post-hoc diagnostics, not extra independent roots or additional prospective tests.

## Exact checks and scope

8 separate audit families at d12, two prefixes each, 495 direct parity-count checks per prefix (7,920 total), 32 direct log-likelihood comparisons per prefix (512 total), 16 explicit 4096-state normalization/moment checks, exhaustive 97,020 eligible pairs per prefix (1,552,320 pair evaluations). G, R and G1024 attain exhaustive ML score on all 16 small audit cases, with the corrected score also matching exhaustive MAP. This does not certify global large-dimension optimality. Normalization/moment enumeration tests the expanded observed law, not an independently implemented bit-flip convolution. The source uses exclusive pivots and explicit bit flips for sampling. No full posterior regret certificate.

## Preflight and evidence

Unit: procedural noisy family; 128 dev, 128 separate calibration, 8 exact audit families, 2 prefixes repeated within each; 64 primary root pairs, 8 planned and executed contrasts; 10 arms per family/prefix including four tie-order shams and privileged reference. Physical information dose is the same samples and public noise; 120 evaluated eligible pairs for primary, not a physical model intervention. Primary R-A d24/64 effect 0, science floor 0.08, resolution 1/256, target 0.15. Two fixed-anchor rank-tie shams per family. Primary development worst absolute sham 0.125; separate 64-root calibration max 0.21875, used as external floor. 95/95 maximum-rank tolerance is conditional on independence, which is unaudited. These shams test tie sensitivity, not a native causal mechanism.

Pinned EvalMath source blob 0ff062f76f5534d9f18425f986ae3e750397f50c. Reconstructed local pilot bytes verified against remote blob 84f400badac8042bbcabde2782065db3edba2e60. Python 3.13.5 strict exit 2; zero-variance zero-effect pilot has undefined extrapolated power/MDE. Mechanistic variation floor 0.21875. Eight exact sign-test roots is a theoretical minimum, not a readiness claim. Unsealed development, procedural independence unaudited. No confirmation generated or opened; zero training runs. Evidence: exact finite likelihood/count checks plus exposed structural search pilot.

## Replay

Node.js (stdlib):
- `node run.cjs > /tmp/sw_rotate_13_replay.json`
- `node prior_audit.cjs > /tmp/sw_rotate_13_prior.json`
- `node verify.cjs` (regenerates all receipts and verifies manifest)
- `python preflight.py --pilot pilot.json --out /tmp/sw_rotate_13_preflight.json --strict` (expected exit 2).
- `cmp /tmp/sw_rotate_13_preflight.json PREFLIGHT.json`

Initial and repeated frozen runner executions in the connector V8 environment returned identical full JSON; separate repeated replay generated the committed receipts. Exact preflight ran locally using source and input blob-verified bytes. Standalone Node verifier and cross-host/hosted CI remain unexecuted/unverified at handoff. The first attempt to upload all receipt blobs in one connector call exceeded its tool-call limit, so the receipts were committed in two batches. No credentials or protected inputs used.

## Next unresolved decision

SW-ROTATE-14 should charge the expensive stage: extracting parity statistics from physical samples. Give all policies a fixed subset of accessible parity queries, or an equal bit-operation budget, and introduce a structured shared prior across tasks with genuinely new roots. Compare sparse spectral sketching, analytical adaptive acquisition and learned recurrent acquisition at matched budgets. Randomized tie order alone is not a causal intervention; a physical evidence-ablation control is needed. Include a bounded exact oracle at small d and a matched stronger baseline. The current full-roster scan already makes search cheap; simply expanding pair-search depth is unmotivated. Preserve all prior negative results and register a fresh experiment before any fit.
