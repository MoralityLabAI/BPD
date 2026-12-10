# LENS-CAT-NATIVE-01: qualify useful lens gradients before retraining Inkling

Scope: local Inkling-2-Mini and the free hosted Inky API only. No NDIF,
competition status, authentication, qualification or submission. Reuse
the TRN08 GPU supervisor and direct-reader receipts. CI has qualified
the finite local/edge-loss adjoint; neither native backward parity nor
useful native lens-guided weight updates have been demonstrated.
TRN08's static BPD-SAE maps and auxiliary predictors failed their entry
gates. Do not train the loop to satisfy those unqualified maps.

## Stage 0: executable derivative contract

Pin the actual checkpoint, tokenizer, adapter implementation and physical
module identities. Keep one resident model. Use one actual shared dense
projection (q_proj.linear or another qualified differentiable loop
projection) with a rank-four LoRA delta, FP32 trainable leaves and frozen
base weights. Freeze head and expert weights. The exact target module is
chosen by a backward-support and resource check before any task outcomes
are consulted. Do not create independent adapters per visit.

Test a real full-sequence native forward and backward on tiny prompts.
Confirm that the frozen packed expert execution propagates gradients to
earlier residuals and the shared adapter, not just to a terminal trainable
head. Compare against full-tape autograd at the same dtype and actual
invocations, and directional finite differences with a preregistered
resolvable perturbation ladder. Require full-head and state replay parity,
nonzero finite gradients for supported paths, correct parameter identity,
and measured supervisor-safe RAM/VRAM. Use exact deterministic masks,
position/loop addresses and complete restart states; no mutable KV cache.
Allow a bounded differentiable expert reference only with native forward
parity and explicit accounting. If this fails, stop full-loop retraining;
record a blocked receipt. Detached activation training or a surrogate
gradient cannot be relabeled end-to-end native differentiation.

Read lens_adjoint.py. The additive local loss and adjacent edge loss have
exact finite pullbacks under deterministic replay. The CI reference uses
local autograd, not a port of Elliott's compiler. Use a native graph or
checkpointed segments where the existing single-tensor interface is
inadequate. Never assume an inverse of the pretrained block. Verify
actual gradient parity rather than assuming CPU float64 tolerances hold
on CUDA/BF16.

## Stage 1: exact semantics and frozen lens qualification

Create a new reversible instruction gym: explicit finite permutations
on a small, context-tokenizer-verified state alphabet. Generate independent
mapping libraries, compositions and starts. Include a different
held-out grammar such as invertible Boolean affine programs. In a separate
storyworld lane use goal-conditioned Relay Audit, exact posterior support
and decision/ending oracle. For non-injective evidence updates use
verified admissible state sets, not an inverse. Include clean variants
where latent state changes while final decision is fixed, changed final
decisions, and label-preserving nuisance variants.

A root groups every starting-state, rendering, counterfactual, inverse
and direct-query variant of the same abstract problem. Disjoint hashes
are insufficient; split logical systems, permutation libraries and
canonical semantics. Register root pools and all task generators before
capture. Small first development budgets: 16 lens/map discovery roots,
16 additional lens-training roots, 8 separate calibration roots, 16
loop-update roots, 16 final development roots plus a separate retention/
long-depth/held-grammar pool of at least 16 roots. Balance state labels.
These are caps for an initial development pilot, not confirmation power.
Count every variant and forward. If the local checkpoint is incompetent
on the grammar, reduce difficulty on engineering roots or report the gate
failure before opening the registered eval cohort.
Register the engineering decoding budget before execution. The native
runner defaults to effort 0.2 and 2,048 tokens, matching the free hosted
engineering protocol in BPD #259. A budget stop leaves its oracle outcome
unresolved. Score correct and incorrect answers from completed generations.

The semantic tick is a verifier step, not a physical loop visit. Create
matched public prefix/direct-query prompts with an exact transition P
between their semantic states. Also collect full final-answer prompts
with unspoken intermediate targets. A direct intermediate query tests
behavioral competence; it does not prove a latent stage in the full
prompt. Initially inspect actual visits 17/29/41 at the same site if
available, then select a small fixed qualified roster using discovery
and calibration only. The original TRN08 eight roots are exposed.
Use the free hosted endpoint separately for oracle-verified continuations
and retention/competence checks; hosted logits are not local native
causal evidence.

Fit two small shared activation-only translators through the frozen
native head with identical labeled captures, seeds, parameter budget,
optimizer steps and full-vocabulary CE. Fwd: exact intermediate targets.
Rev: same plus symmetric KL between verifier-related semantic
distributions from clean prefix pairs; use a fixed global semantic token
roster for the auxiliary distribution, never per-eval answer masking.
Report full-vocab target mass and exact accuracy as well as conditional
semantic consistency. Use explicit allowed-state mass loss when multiple
states are valid. Native readout qualification must include matched
counterfactual and nuisance controls and gains over raw/family-prior
diagnostics. A wrong or shuffled transition loss is an optional matched
negative control. Neither oracle targets nor other live prompt/visit
activations enter the deployed lens.

Use BPD/SAE observation maps only if the TRN09 semantic/effect gates pass
on separate calibration data. Multi-component supported source roster,
independent root-seeded equal-dose random-source controls, actual
delivered BF16 vectors, zero shams, held-out semantic response alignment
and better-than-zero effect prediction. If unavailable, continue only
with a qualified raw forward/reversible lens, explicitly label the atlas
arm blocked. A native head or frozen translator may supply useful
gradients without a BPD-specific mechanism claim.

## Stage 2: gradient utility, frozen adapter and finite rollback tests

At the same initial tied adapter parameters compute separately:
g_T = exact shared-parameter gradient of actual terminal-answer CE;
g_F and g_R = exact gradients of frozen forward/reversible lens losses.
If qualified, g_B and g_N use BPD-SAE and equally supervised random-source
maps. At each qualified site report norms, dot products, cosines,
orthogonal gradient component, actual per-parameter scales, and any
zero-support condition. Record the norm of the summed auxiliary gradient
rather than only the triangle bound. Use actual loop-wide cotangents for
mechanistic write attribution, and check finite signed native effects.
The reverse-trained lens must remain differentiable w.r.t. its input
while all its parameter gradients are disabled.

Choose a scale on the calibration cohort by a fixed rule. Initial
diagnostic ratio roster gamma in {0.1,0.3}, with
a=gamma*||g_T||/max(||g_aux||,epsilon), capped at a declared maximum
and rejected if near-zero support makes normalization unstable.
Record achieved ratio and clipping. For each direction form
g_T+a*g_aux, normalize to a common feasible physical parameter update norm,
and compare the actual terminal loss and oracle answer at that norm on
different calibration/evaluation roots. Include task-only, forward,
reverse, equal-supervision random-source if qualified, and a
norm-matched shuffled-label or shuffled-credit control. No oracle
counterfactual label for arbitrary edited hidden states. Use the same
data, gradient collection budget and physical update radius. Use a
small preregistered update ladder (e.g. eta fractions 0.25/0.5/1 of a
calibrated task-only step norm); reject nonfinite, unreliable or
unsupported updates. Prefer a predeclared SGD-direction instrument here
to avoid conflating gradient alignment with Adam preconditioning. If
testing Adam, clone all optimizer state and measure actual delivered
parameter delta. Always restore exact initial parameter and optimizer
bytes, caches and RNG state before the next arm, including failed trials.
The gradient sign alone does not qualify an update.

Prespecify a meaningful terminal-loss improvement and no retention harm
on calibration. Native trainable path, lens reliability, gradient scale
and finite utility all must pass before expensive training. A failed
utility gate is a result; do not ramp loss weights based on evaluation.

## Stage 3: short native retraining pilot after gate

Keep the lens frozen within each round. Compare task-only, task+forward
lens, task+reversible lens, and shuffled credit with the same rank-four
shared adapter and data. Include BPD vs matched random-source only if
both qualified above. Use measured gradient-budget scaling fixed before
eval, preserve terminal and common retention loss. Use a bounded
optimizer budget with fixed checkpoints 0/1/2/4/8/16 updates; reduce
the entire matched roster prospectively to fit measured compute.
Run one seed initially; an independently paired seed is needed before
any generalization claim. Evaluate all predeclared checkpoints only
after freeze. Charge extra lens fitting, native VJPs, map measurements,
replay and retention forwards; equal optimizer steps do not guarantee
equal GPU cost. Include no-update baseline and independent task-only
repeat when feasible. Do not spend more compute on static atlas rank
sweeps or arbitrary teacher/lens coadaptation.

In the existing native loop use additive local loss at qualified
states. Exact cross-visit consistency is allowed only for a verified
semantic relation at actual aligned state boundaries. For paired clean
prompts, compute consistency across the two members of the batch at the
same read visit, with both gradients. Never force semantic permutations
between adjacent physical visits merely because the CI gym could.
Use exact replay for trainable shared weights; verify full-tape parity
and resource metrics separately. Add a reversible edge-loss training
arm only if the semantic alignment and gradient-utility gate justify it.

Primary endpoint: actual local model terminal exact task accuracy or
oracle reward without lens inference, on new logical roots, comparing
reversible guidance with task-only at the registered low-step budget.
Secondary: forward vs reversible guidance, terminal NLL, long-depth,
retention, actual secret endings, intermediate-token decoding, gradient
agreement, edit selectivity and runtime. Test model behavior directly;
the held-out lens score alone cannot be a success criterion. Refit a
small independent auditor lens on distinct post-update captures to
check probe exploitation. If a model update qualifies, freeze its
new checkpoint identity and remeasure affected maps before another
lens-guidance round. One alternating round maximum in the pilot.

## Reporting and governance

Read the pinned EvalMath skill; preserve root clustering, dependence
and all failed attempts. The proposed minimum model task effect is
+5 pp; the calibration gradient utility threshold must be specified
before fresh testing. No old protected cohort opened or confirmation
claim. Keep all source/target identities, exact labels, local model
answers, teacher/lens/adapter hashes, gradient vectors or bounded
summaries, finite update receipts and rollback checks, resource logs,
stage status and per-root/per-visit/step outcomes. Push a stacked PR
on #258 with a commit-pinned bundle and reproducible commands. No NDIF.

## Shared retention and finite-update implementation (SLT-BPD04)

LoopedTransformers [PR #460](https://github.com/MoralityLabAI/LoopedTransformers/pull/460),
source 4b9c9fb2d794bab095363721c57690a23fab3d10,
experiments/slt_bpd04/ provides the companion local objective and utility
interface. Its constructed autoregressive stress fixture reproduces
short wrong completions, shows that exact prefix KL alone can permit
collapse, and finds substantially better retention with finite guards
but still fails 95% on fresh retention roots. The guarded causal-credit
contrast is negative. This is separate engineered evidence, not native
mechanistic evidence. See RESULTS.md and RESULTS.json in that PR.

Use a pinned sibling LoopedTransformers checkout on PYTHONPATH, then:

    from experiments.slt_bpd04.native_utility import (
        Prefix, bind_dense, capture_reference, gradient_path_smoke, utility_trials
    )

Bind one actual qualified dense projection (e.g. the site-17 query linear
used in TRN08) with bind_dense after native checkpoint custody checks.
The original dense base is frozen; the rank-four delta uses FP32 leaves.
One module identity is reused across all actual recurrent calls. Supply
forward(Prefix) that computes full-sequence next-token native logits,
without inference-only detach or mutable cache. The invocation smoke
checks early output cotangents; it is not a substitute for exact
checkpoint replay and directional finite-difference parity.

Build fixed Prefix rows from fresh independently verified full
reasoning rollouts. Include selected actual pre-stop and final answer
prefixes. capture_reference disables just the adapter, stores full
teacher logits in a bounded CPU bank (default 64 MiB), and binds
caller-attested checkpoint/head/tokenizer/site identity. Use separate
retention-train and calibration banks. utility_trials streams one
native prefix graph at a time to accumulate root-weighted task/KL and
auxiliary gradients. Each frozen-lens auxiliary callback must execute
the actual native differentiable read path on its declared prefix,
with fixed semantic target and no per-case answer-option input.
Compare matched forward/reversible/shuffled callbacks at gamma .1/.3
and a predeclared norm ladder. For true two-state credit, use the exact
antisymmetric credit loss, not an arbitrary negative lens loss.

The free_score callback must execute actual full model generation with
independent exact verification, on calibration only; a prefix argmax
is insufficient for native retention. Include diverse difficult roots
and both efforts where relevant, and report the actual reasoning
length distribution and regressions. utility_trials measures task-only,
task+retention and auxiliary directions, all with finite rollback.
It never commits an update or authorizes training. Read all equal-radius
comparisons, actual delivered norm, prefix KL, worst-root KL and
premature-stop probability. Freeze direction selection on calibration
before a separate prospective evaluation. Retention remains mandatory
at the final checkpoint. No GPU run was executed in the CPU CI.

## Executable native stage 0

[NATIVE_STAGE0.md](NATIVE_STAGE0.md) specifies the first actual GPU command, tied site-17 adapter, expert-level checkpoint replay, full-tape and finite-secant checks. No training until separate semantic and retention qualification. Use the pinned TRN08 weights and supervisor.
