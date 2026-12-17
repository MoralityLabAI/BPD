# MLT-01: causal transport through MoLT memory

## Question and evidence scope

Can a graft at the final prefix position carry one bit of computational state
through a complete unary continuation signature? The primary contrast measures
joint KV donor transport against random controls matched for displacement and
endpoint radius. It is measured separately in four architectures: residual
looping, MoLT-R, MoLT-KV, and U-MoLT.

This is a new development pilot on CPU. Each architecture has three independently
initialized and trained seed roots. The 64 paired prefixes and 20 continuations
within a model provide repeated measurements. The architecture comparison remains
conditional on this task, training recipe, and small seed roster. A whole-history
donor graft supplies a structural replay control.

The authorized repository is `MoralityLabAI/BPD`, on
`research/mlt01-causal-memory-transport`. Commit this protocol, `REGISTRATION.json`,
the task generator, and the adapter contracts before training or scoring the
registered development models. Preserve later amendments with their timing and
reason. Historical protected cohorts remain outside this experiment.

## Pinned sources

Use the released implementation at
[`hustvl/MoLT@16eac5a8af0ebdc72d1b1a3e38ff8fa6ddea5ac5`](https://github.com/hustvl/MoLT/tree/16eac5a8af0ebdc72d1b1a3e38ff8fa6ddea5ac5).
The adapter exposes its caches while preserving the upstream attention and
fixed-loop forward contracts. Load this source from an external checkout at the
pinned revision and reject local changes to its model files.

MoLT-KV and the U-MoLT encoder restart each traversal from embeddings. Their
feedback reads use preceding-loop memory at earlier token positions. Their
current-loop local slots cover visible depths at the current token. U-MoLT's
cross-attention decoder reads encoder output with the causal mask that includes
the current position. The source audit and executable parity checks define the
exact cache components used by each adapter.

The unary signature follows the finite transformation contract used in
[FDN-06](https://github.com/MoralityLabAI/BPD/blob/a08246431197bb7564ca6ca04f7cd46151b4ef9f/research/bpd_foundations/fdn06/PROTOCOL.md)
and
[FDN-07](https://github.com/MoralityLabAI/BPD/blob/9ef2befde4ef3ee57afe96047f352426a13731aa/research/bpd_foundations/fdn07/PROTOCOL.md).
MLT-01 creates new models and prefix rosters under its own recipe.

`evalmath_preflight.py` is an unmodified copy from
[`EvalMath@bed334f032d31d777bad0e5152e732f57252092b`](https://github.com/MoralityLabAI/EvalMath/blob/bed334f032d31d777bad0e5152e732f57252092b/skills/evalmath-mechinterp-power/scripts/preflight.py).
Its SHA-256 is
`c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494`.
`EVALMATH_SOURCE.json` records provenance and command semantics.

## Frozen model and training recipe

All arms use hidden width 32, four query heads, two KV heads, and feed-forward
width 64. The plain architectures contain two blocks. U-MoLT has one encoder
block and one decoder block. Training uses two loops with feedback attached to
the gradient graph and equal weight on each loop's supervised loss. This recipe
uses full backpropagation through feedback. Record the actual parameter counts,
cache tensor shapes, scalar counts, and bytes for every arm.

Train every architecture at seeds `11`, `23`, and `37`. Each run performs 512
AdamW updates, batch size 64, learning rate 0.003, and weight decay 0.01. AdamW
uses betas (0.9, 0.95), epsilon 1e-8, and gradient norm clipping at 1.0. Use CPU
FP32 with one PyTorch thread per run. Select the final fixed-step checkpoint.
Keep every scheduled seed in the report, including low-fidelity fits and failed
runs. Record environment versions, deterministic settings, wall time, the final
weight hash, and the loss trajectory.

The runner supervises the true bit state at every non-BOS input position. The
loss uses the complete eight-token output head. The two loop losses receive
equal weight. The intermediate state labels are targets for supervision; the
input sequence contains the initial bit, operations, and read markers.

Training loop count remains two. Tests exercise loop counts 1, 2, 4, and 8 to
check the adapter's structural contracts. Larger models and additional task
families require their own registered experiments.

## Unary task and split

The vocabulary is fixed:

| Token | ID | State action |
|---|---:|---|
| BOS | 0 | Start marker |
| BIT_0 | 1 | Initial state 0 |
| BIT_1 | 2 | Initial state 1 |
| I | 3 | Preserve the bit |
| X | 4 | Flip the bit |
| Z | 5 | Set the bit to 0 |
| O | 6 | Set the bit to 1 |
| READ | 7 | Preserve the bit and expose a read boundary |

A prefix contains BOS, the initial bit, five operations, and READ. A training
example appends a continuation of one or two operations and another READ. The
continuation list comprises all four length-one words followed by all sixteen
length-two words, in the `I, X, Z, O` product order. The six reversible words are
`I`, `X`, `II`, `IX`, `XI`, and `XX`. The remaining fourteen contain a reset.

Encode a five-operation word as UTF-8 `MLT01/v1/` followed by its five letters
from `I, X, Z, O`. Interpret its SHA-256 digest as an unsigned big-endian integer.
A digest modulo five of zero assigns a word to development; the other residues
assign it to training. The resulting split contains 827 training words and 197
development words. A word's partition is shared across both initial bits and all
continuations. The complete training corpus has 33,080 sequences, each with ten
or eleven tokens and nine or ten supervised positions. Padding uses READ input
tokens with ignored target label -1.

`TASK_ROSTER.json` records the split and pair roster. The dataset semantic SHA-256
is `cfeaa918e46c0cc16db1f111d80a2fd09c8ac46edef67c94c81e1c67aed43819`.
The training sampler draws only from its assigned prefix words.

Every model shares the fixed development roster of 64 deterministic pairs with
128 distinct recipient/donor prefix tuples from the development pool. Each pair has equal prefix length and opposite oracle
bits at its READ boundary. Balance the donor target bits. Selection uses prefix
identities and oracle boundary states; continuation logits remain unavailable to
the pairing rule. Emit and hash the pair roster before training. Model seeds provide independently
initialized fits conditional on this fixed task and dataset.

This split protects the five-operation prefix words from direct training reuse.
The algebra and continuation family are shared across training and development.
Each model supplies 1,280 continuation endpoints per scored condition.

## Intervention contract

First run the recipient and donor prefixes through the same frozen model and
capture their boundary caches. Continue the recipient using the same continuation
word under each registered cache condition. Recompute every continuation from a
fresh copy of its prefix cache, so one continuation cannot affect another.

The primary intervention replaces K and V at the last prefix position with the
donor values in every cache component selected by the architecture adapter.
Earlier prefix entries remain unchanged. The intervention includes all selected
components at that position; individual components are examined only in the
registered diagnostics.

Four random shams use the recipient vector `x` and donor vector `y` for each
edited component. Each sham endpoint `q` satisfies

\[
\|q\|_2=\|y\|_2,\qquad
\|q-x\|_2=\|y-x\|_2.
\]

The random direction is drawn on the corresponding sphere intersection. Use a
fixed random seed recipe independent of continuation outcomes. Compute geometry
in sufficient precision and audit the actual cast tensors used for inference.
Keep all unedited cache entries equal to the recipient. Record endpoint radii,
actual displacements, tolerance residuals, and degenerate intersections. A
collinear or zero-radius case can leave little or no directional variation;
retain these cases and report their count.

The structural controls are recipient identity replay and a donor graft of the
whole prefix history. Compare the latter with continuations from the donor's
clean prefix. These controls establish that the adapter can preserve or replace
its full available prefix state. Exact whole-history replay supplies an
engineering check on cache completeness.

The partial diagnostics graft only K or only V at the final prefix position.
U-MoLT additionally receives encoder-cache-only and decoder-cache-only grafts.
Their physical effects and cache dimensions are recorded separately. A permitted
same-state diagnostic takes the recipient roster shifted cyclically by two as
the alternate donor, preserving the bit under the roster's alternating-bit
construction. This diagnostic uses its actual graft dose and is reported as
executed or skipped. Keep these diagnostics outside the four primary contrasts.
Store every condition name and its cache selection in the run manifest.

Intervention magnitude is matched within each architecture and selected cache
component. The architectures have different parameter counts and cache layouts;
raw transplant rates across them carry these differences. Report the matched
sham contrast with each raw rate and retain the actual dose measurements. The
architecture rates are descriptive; this protocol registers no ranking claim.

## Scoring

Each prediction uses argmax over all eight logits. A non-bit token is a wrong
answer and has its own diagnostic count. Save the complete logits for every
model, prefix pair, continuation, and scored condition.

For pair `i`, define `S_i(a)` as one when all twenty predictions under condition
`a` equal the oracle continuation signature beginning from the donor boundary
bit, and zero otherwise. The per-model primary effect is

\[
d=\frac{1}{64}\sum_{i=1}^{64}
\left[S_i(\text{joint KV})-
\frac14\sum_{h=1}^{4}S_i(\text{sham}_h)\right].
\]

Retain the three seed effects separately for each architecture. The scientific
minimum is 0.10, the planning target is 0.25, and the endpoint's measurement
resolution is 1/256. The registered family contains four primary contrasts, one
per architecture, at familywise alpha 0.05. Descriptive pooled counts accompany
the seed-level effects. Prefixes, continuations, or shams do not increase the
number of independent training roots.

Report the recipient's and donor's clean complete signatures. Additional
accounting covers every word, the joint reversible signature, reset accuracy,
wrong-bit and non-bit outputs, and disagreement between equivalent words. Use
recipient truth to count wrong answers recovered and correct answers corrupted
by each edit. For reset words, donor and recipient oracle targets agree, which
makes reset corruption a direct failure of state-independent operations. Keep
all denominator counts explicit.

A perfect whole-history donor score has a structural interpretation. Partial
transport with preserved continuation behavior supports a conditional causal
observation at the evaluated checkpoints. Generalization across trained models
requires adequate independent roots and sham calibration.

## Checks and failure handling

Freeze numerical tolerances in the adapter tests and source manifest before
scoring development outcomes. Required checks cover future-token masking,
strict-prefix feedback visibility, full-forward versus cache-continuation
parity, recipient identity, and whole-history donor replay. Verify that K-only
and V-only edits affect only their named components. Test sham displacement and
endpoint-radius equality, including degenerate geometries.

Check the unary oracle against every one- and two-operation word for both input
bits. Test full-vocabulary scoring with explicit non-bit outputs and reset
corruption. The executable suite exercises loop counts 1, 2, 4, and 8.

A failed structural replay check blocks interpretation of partial grafts from
that run. Preserve the failure receipt, source hashes, checkpoint hash, and all
completed outcomes. The baseline fidelity gate requires at least 90% exact twenty-word signatures
separately for clean recipient and clean donor prefixes in each model. With 64
pairs, each count must reach 58. Retain failed fits in the scheduled-seed
summaries and planner inputs, and flag their causal interpretation as
fidelity-limited. Model fidelity is reported for every seed. Improvements to
training or intervention selection after viewing outcomes require a new
amendment and fresh development protocol.

## EvalMath gate

Construct each architecture's planner input from its three measured model-root
effects. Matched-sham inputs comprise four sham-minus-clean donor-signature
effects and two paired sham-sham effects, each aggregated over that model's 64
pairs. The planner takes the largest absolute sham effect within each root.
Do not manufacture a numeric pilot before these measurements exist.

Use `scientific_min_effect="0.10"`, `target_effect="0.25"`,
`measurement_resolution="1/256"`, `planned_comparisons=4`, `alpha="0.05"`,
`sham_quantile="0.95"`, and `sham_confidence="0.95"`. Set
`pilot_from_development_only=true`, `units_independent=true`, and
`heldout_sealed=false`. The advisory future sample count is 64; the number of
authorized confirmation roots is zero. No external sham floor is supplied.

Run:

```sh
python evalmath_preflight.py --pilot INPUT.json --out OUTPUT.json --strict
```

Save both JSON files and the exit status. Three training roots leave the 95/95
sham envelope uncalibrated. The planner also checks the available root count,
observed effect, and absence of a sealed readout. Expect
`REDESIGN_OR_PILOT_ONLY`; strict exit 2 records that scientific gate. The current
run has no confirmation roster or release step. The source's sample-maximum
95/95 calibration requires at least 59 independent sham roots.

## Reproducibility and handoff

Keep the protocol, source, final synthetic checkpoints, full-logit NPZ files,
root scores, tests, and replay receipts together under `research/molt/mlt01/`.
Record the preregistration commit and the exact source hashes used for each run.
The receipt includes the task manifests, commands, environment, all failed or
missing outcomes, evidence class, and the next unresolved decision. An artifact
manifest locks each shareable file with SHA-256.

The report separates local test results from hosted checks and unexecuted work.
Commit and push the bundle to the research branch, then verify the remote commit
and bundle path. Include that immutable GitHub URI, full commit SHA, and test
status in the handoff. No GPU use, pretrained checkpoint download, hybrid-speed
benchmark, or 5–10M-parameter experiment is part of this pilot.
