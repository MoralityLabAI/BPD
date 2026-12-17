# LENS-CAT-01: differentiable lens supervision of a tied loop module

## Intent and evidence

TRN08 native atlas readout is a negative/power-limited pilot, with failed
held-out effect prediction. TRN09-FB01 makes lens errors guide new map
measurements. The extension here uses a validated frozen semantic lens
as an auxiliary differentiable training instrument for the loop itself.
Local Inkling and the free hosted API only. No NDIF or official submission.

Source connection: Conal Elliott, The Simple Essence of Automatic
Differentiation (2018), https://arxiv.org/abs/1804.00746. CATLOOP
LoopedTransformers PR #456, source 2b7c1d6cf1e9c7cf20e54760d30a9eddefc1b381,
research/catloop/MATHEMATICS.md and checkpoint.py. Its recurrence
already gives exact composition and shared cotangent accumulation for a
terminal loss. Add local losses at qualified read sites.

## 1. Train the instrument

Let h_(t+1)=F_theta(h_t,x), t=0..T-1, be the complete recurrent state
(sequence positions and all necessary restart state), and L_phi,t(h_t)
a single-activation lens with fixed atlas coordinates and its own
vocabulary-facing output translator. Train phi with theta frozen, on
captured native states, independent exact intermediate labels, and
verified clean counterfactual transitions. Archived states can be
detached: ordinary lens training has no native activation tape.

Reversible semantic supervision is separate from reversing the neural
transition. For an exact bijective task transition P on a fixed finite
semantic roster, train the distributions p_t and p_u with the known
successor relation. A symmetric KL between P p_t and p_u is equivalent
to the reverse relation under permutation. Anchor both endpoints with
exact labels or verifier-allowed state sets. Consistency alone admits a
uniform distribution. For non-injective steps use forward/backward
reachable sets and retain necessary history, rather than assuming P^T
is an inverse. The allowed-state loss is -log sum_{z in S} p(z). These
are offline semantic heads/targets; they may use exact future constraints
during training. The deployed lens receives only current activation and
frozen visit identity, never oracle targets, donor states or candidate
sets. A semantic hop is not automatically a physical loop visit.
Use a registered alignment established on discovery/calibration; omit
unresolved visit labels. Distinct fact-flip, nuisance and same-decision
controls remain required. Do not infer a label from a lens prediction.

Measure actual signed native responses, supervise response effects as
numerical targets, and test whether the learned lens predicts verified
intermediate-state differences on independent roots. A lens must pass
the TRN09 competence and semantic/effect entry gates before it can guide
the native model. A qualified raw lens is a valid alternative to a
failed BPD-conditioned lens.

## 2. Train a tied loop adapter with frozen lens

Freeze phi, the native head and observation maps. Choose a small shared
LoRA or low-rank delta on a differentiable loop module. Keep exactly one
parameter identity across visits; no unrolled per-visit copies. Start
with dense/differentiable operations supported by the loaded checkpoint,
verify a native gradient smoke test before a GPU campaign. Packed expert
inference kernels may lack backward support. Do not silently dequantize
the full checkpoint or exceed the GPU supervisor budget.

For scalar local losses ell_t (semantic lens CE, optionally an allowed
state or pair loss) and terminal loss ell_T including true final-answer
CE, regularization and teacher retention as appropriate, let

    A_t = D_h F_theta(h_t,x)
    B_t = D_theta F_theta(h_t,x)
    lambda_T = grad_h ell_T(h_T)
    lambda_t = grad_h ell_t(h_t) + A_t^T lambda_(t+1)
    grad_theta J = sum_t B_t^T lambda_(t+1)
                   + sum_t partial_theta ell_t
                   + (D_theta h0)^T lambda_0.

When initial state and local losses do not explicitly depend on theta,
the last two terms vanish. Every visit contributes to the same shared
adapter gradient. A frozen lens remains differentiable with respect to
its input; do not run the lens in no_grad during loop training.
Elliott's reverse map for composition is this exact VJP, not an
inverse-state prediction. The code uses autograd for each primitive
pullback. Cross-visit pair losses can be expressed as cotangent
injections at both states, computed from their jointly evaluated
loss; the initial code handles additive local scalar losses only.
Compute pair injections explicitly or train through a complete
checkpointed graph before extending the local API.

Use the adjoint to attribute a candidate component write r at site t:

    estimated delta J = lambda_t^T r.

If r is a response at a later read site, use that site's cotangent.
The gradient at a local lens is only one term in lambda, which also
contains future task costs. This gives a route to prioritize BPD-SAE
directions by terminal usefulness. Finite signed native edits are
needed to validate first-order predictions at the actual BF16 dose.

## 3. Reversible execution and memory

The existing Inkling block is not verified invertible. Use CATLOOP
segment replay and the actual sequence-state boundaries for gradient
training. Preserve masks, positional/loop invocation context,
deterministic random choices, exact parameter bytes and relevant caches;
avoid mutable cache state or encode it in the replay state. No
parameter update until the complete pullback is finished. Check
reconstructed endpoints and local primals against saved states;
these checks cannot certify arbitrary impure closures.

For a new reversible adapter design, additive coupling on its own
two-register state can be inverted algebraically:
a'=a+f(b,x); b'=b+g(a',x), then b=b'-g(a',x), a=a'-f(b,x).
This requires x to be retained/recomputed. Floating-point roundoff and
information-erasing base transitions require their own tests or
checkpoint fallback. It is a separate architecture experiment;
never replace the backward of the existing frozen model by a learned
semantic inverse. See Gomez et al. https://arxiv.org/abs/1707.04585
and MacKay et al. NeurIPS 2018 reversible RNNs for context.

lens_adjoint.replay_adjoint provides a bounded PyTorch local-loss
reference. Call with a deterministic step(h,t), scalar loss_at(h,t),
complete initial tensor, unique trainable leaves, depth, and interval.
It returns initial/parameter cotangents without writing .grad or
updating weights. For parameter-dependent initial state, explicitly
compose its returned cotangent. The memory receipt counts retained
state snapshots only; report actual process and allocator peaks too.
This is an extension of CATLOOP's contract using local autograd VJPs,
not a port of its NumPy compiler or an optimal replay scheduler.

## 4. Training feedback and controls

Perform one bounded development round after passing TRN09 entry gates.
Before opening final evaluation freeze the objective, training roots,
adapter targets/rank, loss weights, optimizer schedule, and forward/
backward budget. Include:

* Terminal task SFT only (same tied adapter).
* Terminal + raw frozen semantic lens.
* Terminal + qualified joint BPD-SAE frozen lens.
* Terminal + equally supervised random-source lens.
* Terminal + matched shuffled/incorrect intermediate credit.
* Terminal + correct semantic lens with reversible-consistency training,
  paired against otherwise identical forward-only lens supervision.

Keep the initial oracle label and native model access budgets matched;
charge map/gradient measurements, replay and any additional fits.
Run all arms with equivalent gradient implementations; compare exact
full-tape and replay as a separate engineering parity check, not
independent efficacy arms. Include base checkpoint and frozen no-update
controls. Only apply reversible semantic consistency to verifier-known
bijective task transitions; backward-reachable set targets for other
steps get a separate evidence class. No broad toy tournament.

On discovery, measure gradient dot/cosine between terminal task loss
and frozen-lens loss in the actual shared parameter space. Auxiliary
loss is locally useful when their descent directions agree. A positive
dot does not guarantee a finite optimizer step improves actual task
performance. If gradients conflict, test a predeclared task-preserving
line-search or projected-gradient policy as a separate controlled arm;
do not change a policy on evaluation. Use small adapter updates and
independent exact final-answer, full secret-ending, retention and
longer-depth checks. Include re-readout by a fresh independently fit
lens. Training the loop to satisfy a frozen lens can exploit its
errors, so lower lens loss alone cannot pass the training gate.

After a qualified update, freeze the new teacher, recapture and refit
the atlas/lens on fresh development examples. Changing the base or
effective factor weights creates a new checkpoint/site/factor identity.
Reuse previous maps only as an initialization, not as a valid causal
certificate. One alternating round first; no joint collapse of teacher
and probe and no recursive self-training from unverified generated
labels. Keep a protected grammar/task bank outside all rounds.

## 5. Metrics and stop conditions

Primary model-training endpoint is oracle-verified actual task accuracy
or reward on fresh roots without lens assistance at inference. Compare
joint-lens guidance with task-only and raw/random-source lens guidance.
Report token/semantic accuracy and model-level outcomes separately.
Record gradient agreement, source direction coverage, signed finite
prediction error, correction radius, per-visit credit, seed and
checkpoint, actual compute and every failure. The initial scientific
minimum remains provisional +5 pp actual task accuracy, not lens score;
run pinned EvalMath preflight after new independent development
measurements. No calibrated sham envelope or confirmation population
exists yet. Do not interpret a numerical adjoint test as mechanism or
trained-model performance.

The CPU tests check tied/local-loss gradients against ordinary PyTorch
BPTT over several depths and replay intervals, frozen vs trainable lens,
semantic permutation and admissible-set losses, gradient agreement,
and rejection of impure replay or duplicated shared leaves. They are
calculus/engineering fixtures. No native model optimization, true
reversible Inkling layer or effect on task performance has been run.

## Executed engineering receipt

[CI run 47613780068](https://github.com/MoralityLabAI/BPD/actions/runs/47613780068) and [LENS_CAT_RESULTS.json](LENS_CAT_RESULTS.json) record 30 full-tape versus local-loss adjoint comparisons across depths 1/3/8/16/32, multiple replay intervals, and trainable/frozen lenses. Maximum measured absolute gradient error 0 in float64. All four implementation workflows passed. At depth 32 with frozen lens, the conservative accounted retained-state slot upper bound falls from 34 at interval 1 to 12 at interval 5 (2720 to 960 bytes in this fixture), with 96 step calls in both replay schedules. The full tape autograd reference has different storage/work accounting; no measured CUDA memory or speedup claim. Scope remains CPU calculus tests, not native model retraining.

## Adjacent-state consistency and CI retraining

[LENS_RETRAIN_GYM.md](LENS_RETRAIN_GYM.md) registers LENS-CAT-02, including an exact adjacent-state edge loss in the local replay adjoint and an actual paired frozen-lens shared-adapter training comparison. The native gates remain unchanged.

## Completed CI learning pilots and native decision

[LENS_RETRAIN_RESULTS.md](LENS_RETRAIN_RESULTS.md) records the null incremental model-training effect at both 64 updates and the short-budget curve. [LENS_NATIVE_GYM.md](LENS_NATIVE_GYM.md) specifies the next native derivative, lens-qualification, measured gradient-utility and bounded retraining pilot. No further structured-model sweep is registered.
