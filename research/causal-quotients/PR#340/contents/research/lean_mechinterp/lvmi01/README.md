# LVMI01: Lean-checked mechanistic training factory

LVMI01 trains a tied or untied transformer against a finite causal-intervention
contract, exports its integer deployment program, and asks Lean to check that
program on the entire declared domain. A feedback treatment uses the resulting
proved mistakes to reweight later optimization steps.

The first implementation uses four tokens, four residual coordinates and an
eight-unit ReLU MLP at two block visits. Attention is the fixed uniform
`Q = K = 0` specialization with a learned OV map. The untied network has two
separate blocks initialized identically; the tied network reuses one block.
This narrow architecture makes a complete source-built certificate practical.

The research question is whether intervention training and certificate feedback
increase the frequency of satisfying a fixed mechanism contract. The
[prior-art survey](PRIOR_ART.md) identifies existing work on each component and
earlier train/extract/certify pipelines. [RESULTS.md](RESULTS.md) records this
pilot's outcomes and the unresolved next experiment.

## Contract

An input consists of Boolean variables `(a, b, nuisance)`. The clean task is
`a XOR b`. Each variable occupies its own input token; a fourth token acts as
the query. After the first block, the factory swaps coordinate zero of the
query token with that coordinate from a donor input. The required answer is
then `donor.a XOR base.b`.

The certificate covers every one of the eight inputs and every ordered
base/donor pair, including donors that change the unused variable. All 64
interventions operate at the same boundary. The complete finite domain is
available during training. These cases support an exhaustive theorem about a
particular model; statistical comparisons count independently initialized
training seeds.

The exported JSON supplies every weight, the scale and the architecture. Lean
recomputes the first-visit states and all logits from those weights. Required
theorems establish the exact wrong sets. A successful candidate also gets
universally quantified clean and interchange contracts over the `Bits` type.
The classifier chooses class one exactly when its integer logit is positive.
Zero belongs to class zero, and receipts retain strict margins.

## Training treatments

| Treatment | Objective or feedback |
|---|---|
| `task_only` | Clean task cross entropy |
| `state_aux` | Task loss plus supervision of the designated hidden coordinate |
| `causal_iit` | Task and state losses plus counterfactual interchange loss |
| `shuffled_iit` | Same additional loss budget with a fixed shuffled correspondence |
| `cegis_iit` | Causal IIT with fourfold weight on Lean-certified midpoint errors |

Each treatment uses 400 AdamW steps under the frozen
[registration](REGISTRATION.json). The same seed gives each treatment its
initial block and output head. Matching depth leaves the untied model with
more parameters. Certificate CPU time is recorded separately from optimization.

The differentiable trainer uses float64 and straight-through derivatives for
rounding and floor. Its forward pass produces integer-valued activations.
Every saved stage compares all 72 logits with arbitrary-precision Python
inference. The Lean theorem covers the exported integer program. The
float64 execution bridge remains an exhaustive measured check on the declared
finite domain, and optimizer correctness remains outside the proof scope.

## Certificate states

| State | Consequence |
|---|---|
| `EXACT_FINITE_DOMAIN` | Every required task and intervention classification passes |
| `CERTIFIED_COUNTEREXAMPLES` | Lean proves the exact failure sets; the candidate remains unaccepted |
| `LEAN_REJECTED` / `LEAN_TIMEOUT` | Keep the failed proof attempt and its compiler log |
| `INVALID_MODEL` | Reject unsupported dimensions, operators or numeric data |
| `TOOLCHAIN_MISMATCH` / `LEAN_UNAVAILABLE` | Preserve an unsuccessful certificate attempt |
| `PROVENANCE_MISMATCH` | Reject changed proof inputs or executable artifacts |

Certificates require Lean 4.19.0 and a fresh compiled object. Receipts bind the
model snapshot, formal semantics, generated source, toolchain executable,
compiler log and required theorem names by SHA-256. The checker audits all
required declarations for standard foundational axioms. It rejects `sorryAx`
and `ofReduceBool`.

The factory invokes Lean directly before feedback. Live receipt validation
checks that the proof artifacts belong to the current checkpoint. An
independent replay regenerates every proof from the model, then compiles it in
a fresh directory. That replay supplies the check for archived receipts.

## Reproduction

The original run used Python 3.12, CPU PyTorch 2.5.1+cpu and Lean 4.19.0.
`model.py`, certificate generation, the planner and proof replay use the Python
standard library. Training and its numeric bridge tests require PyTorch.

From the repository root, with the pinned Lean executable on `PATH`:

```bash
python -m unittest discover -s research/lean_mechinterp/lvmi01/tests -v
python research/lean_mechinterp/lvmi01/replay.py --lean lean --out /tmp/lvmi01-replay.json
```

Set `LEAN` to the absolute Lean executable when running tests on a machine
where it is outside `PATH`. The archived `.olean` objects are excluded from
Git; replay rebuilds every certificate from its source.

To repeat the registered training recipe in fresh directories:

```bash
python research/lean_mechinterp/lvmi01/factory.py \
  --out /tmp/lvmi01-calibration --lean lean --seeds 0
python research/lean_mechinterp/lvmi01/preflight.py \
  --summary /tmp/lvmi01-calibration/summary.json --out /tmp/lvmi01-preflight
python research/lean_mechinterp/lvmi01/factory.py \
  --out /tmp/lvmi01-development --lean lean --seeds 101 202
```

Strict preflight exits with code 2 for a pilot-only result. Retain that decision
when continuing the bounded development recipe. The run creates no sealed
confirmation cohort. A new scientific confirmation experiment requires its own
prospective protocol and sufficient independent roots.

## LeanDojo-v2 and the next model family

[LEANDOJO_PLAN.md](LEANDOJO_PLAN.md) pins the inspected LeanDojo-v2 source and
maps its prover APIs to fixed factory obligations. The current finite evaluator
uses kernel computation. LeanDojo integration is a documented next step and
has no executed result in this bundle.

The next architecture stage should introduce trainable softmax attention with
an explicit arithmetic semantics, then certify bounded interventions through
TorchLean or a proved interval bridge. Pointer traversal provides an existing
BPD training task with known intermediate states. For a claim about arbitrary
loop counts, the proof must establish transition preservation and closure of
the reachable-state invariant before induction can extend the result.

## Bundle contents

- `model.py`, `train.py`, `factory.py`: deployable semantics and training loop.
- `formal/Factory.lean`, `certify.py`: exact evaluator and certificate issuer.
- `preflight.py`, `vendor/`: pinned statistical planning workflow.
- `replay.py`, `tests/`: integrity checks and independent source replay.
- `results/`: full per-root outcomes, checkpoints, source proofs and logs.
- `SHA256SUMS.json`: complete manifest of shareable bundle files.

The scope remains a tiny integer transformer at two visits. Results about
full-scale softmax models, arbitrary loop depths, and held-out task families
require further experiments and formal work.
