# LoopScope and BPD callback bridge

`bridge.LoopAdapter` accepts the callable block `F(state, x)`, its JVP and
VJP, and a complete task readout. The readout returns a normalized
probability vector plus an independently defined Boolean `task_correct`.
A verifier identifier and its source digest bind this check to the receipt.

```python
adapter = LoopAdapter(
    block=run_actual_tied_block,
    jvp=actual_block_jvp,
    vjp=actual_block_vjp,
    readout=complete_head_and_task_verifier,
    provenance=checkpoint_and_source_identity,
)
receipt = adapter.trace(
    x, initial_state, root_id="model-root-001", case_id="case-001",
    max_steps=64, early_stop=False,
    loss_state_gradient=state_loss_gradient, norm_probe_steps=16,
)
```

Every transition appears in the trace with its state radius, displacement,
and digest. The final record keeps ordinary and restart residuals alongside
task correctness. `early_stop=False` executes the exact declared horizon
for tournament cells that compare finite edits. Early stopping uses an
explicit tolerance and receives its own receipt field.

The optional adjoint uses the matrix-free solver from `implicit.py` at the
recorded final state. It returns the state cotangent. The caller applies
the parameter VJP, including both finite-z restart factors when that is
the chosen objective. The optional norm probe estimates a singular value
from one starting vector. Each callback execution is counted. A callback's
internal model evaluations belong in the caller's complete resource ledger.

## Identity and native access

Synthetic fixtures carry `evidence_class: synthetic_callback`. Native use
requires `native_development_trace`, a checkpoint file and SHA-256 digest,
block source and digest, and verifier source and digest. The adapter checks
the bytes of all three files. Missing identities and mismatched hashes raise
an error before tracing. Sharded native models need a caller-side adapter
that first verifies all checkpoint shards and exposes a single pinned
checkpoint artifact for this reference API.

The caller supplies locally executable block and derivative functions.
Hidden-state and VJP access require those callbacks. Frozen stochastic
masks or deterministic execution keep successive solver calls attached
to one operator.

## BPD tournament contract

The current BPD-T01 metric is `bounded_probability_effect_mse`, computed on
the fixed teacher's edited probability readout minus its clean readout.
The bridge's `effect_row` constructs that target from two complete traces.
It also records the boundary-state patch's delivered L2 dose and both task
outcomes. A prediction commitment is created before either target trace.
The exporter binds every scored prediction back to its committed value.

`export_tournament_receipt` takes a complete caller-supplied plan, resources,
source identity, and exposure IDs. The emitted JSON follows the current
`tournament/receipt.schema.json` contract. The existing tournament harness
performs plan admission, registry readiness, complete-case matching, budget
limits, and evidence checks. The bridge leaves those checks intact.

| Family | Information the bridge supplies | Method work supplied by entrant |
|---|---|---|
| v1 | State cotangents, tied-block traces and complete readouts | Shared-parameter decomposition and credit assignments |
| v2 | Explicit transitions, bounded readouts and action identity | Quotient construction with its transition-query costs |
| v2b | Committed finite-effect predictions and evaluated targets | A fitted response predictor trained on declared exposure |
| v2c | Recurrence diagnostics and a training-lane resource contract | Training that shapes reusable transitions or mechanisms |

Export assigns the family slot requested by the caller. It measures no
family-specific method by itself. The included `v1` source fixture uses a
fixed zero-effect predictor solely to exercise the receipt schema.

Native export requires every trace to carry verified native provenance,
all model-root checkpoint identities, and the tournament's evidence hashes
for controls, full-head parity, delivered dose, and committed predictions.
The caller supplies a complete measured peak-memory and compute ledger;
the tiny source fixture labels its memory value as an estimate of stored
states. Native experiment readiness remains governed by the registered
plan and EvalMath evidence.

## Executed fixture

The tanh callback has an analytically prescribed equilibrium. Its clean
and patched trajectories run for 32 steps. Another callback holds the
wrong answer at a zero-residual fixed point. A period-two callback retains
residual one after its eight-step budget. These independent task checks
make the difference between recurrence consistency and answer validity
visible in the same receipt.

```bash
python -m unittest experiments.ctc01.test_bridge
python -c 'import json; from experiments.ctc01.bridge import demo; print(json.dumps(demo(), indent=2))' > /tmp/ctc01-bridge-demo.json
```

The complete example appears in `results/bridge_demo.json`, including a
source-fixture tournament plan and receipt. It supplies four trace records
and one bounded-effect row.

The executed export passed the existing tournament's receipt validator and
JSON Schema. The schema used in that check had SHA-256
`f560200562e565bb8ebbed4fe57250d0adaf4dcac33c54e2dc5f6a416db0cf98`.
The receipt retains its first source-fixture run under `superseded_runs`:
the follow-up assigned distinct configuration digests to the two Boolean
control operators and added the imported implicit solver's source digest.
