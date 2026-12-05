# BPD v2b: predict the effect of finite edits

v2b learns how a declared physical edit changes a later readout. Its reference
kernel fits a response surface over component doses, available context, and the
continuation horizon. The [tournament](../tournament/README.md) supplies the
experiment contract and scores held-out predictions.

**Status:** NumPy reference implementation with constructed source fixtures.
The adapter that captures native model edits and continuations is pending.
These fixtures establish the implementation's behavior on specified equations.

## Implemented model

For edit doses `d`, context `x`, and horizon `h`, `EditDesign` constructs features
from `d_i`, optional `d_i d_j` terms including squares, the declared context, and
the horizon powers selected before fitting. `ResponseModel` solves ridge least
squares for the observed difference between edited and clean continuations:

\[
\widehat{\Delta y}(d,x,h)=\phi(d,x,h)^\top B.
\]

Every feature contains a dose factor. The prediction at zero dose is exactly
zero. The cross-component terms allow a pair of finite edits to have an effect
beyond the sum of the single edits. The same regression without quadratic
terms supplies an additive ablation.

Horizon prediction uses the declared polynomial feature map. The prediction
report exposes whether the horizon appeared in training and whether it lies
outside the training range. Successful extrapolation on the source equation
has scope only over that equation.

```python
from v2b import EditDesign, EditExample, ResponseModel

design = EditDesign(("component_a", "component_b"), horizon_order=0)
rows = [
    EditExample((a, b), 2, (a + 2*b + 3*a*b,), f"fixture-{i}")
    for i, (a, b) in enumerate(
        (a, b) for a in (-1.0, 0.0, 1.0) for b in (-1.0, 0.0, 1.0)
    )
]
model = ResponseModel.fit(rows, design, ridge=0)
print(model.prediction_report((0.2, 0.4), 2))
print(model.fit_summary())
```

The fixture identifiers in this example label rows in a constructed function.
The example provides no independently trained model roots for inference.

## Native data contract

Each training response must come from a paired clean and edited continuation
with a fixed checkpoint, observer, intervention kind, and site definition.
The dose coordinates identify physical edits in that checkpoint. A shared
weight edit acts at every invocation of the edited matrix and uses
`persistent_parameter_edit`. A one-invocation mask uses `invocation_edit`;
a state patch uses `boundary_state_patch`. Each kind has its own tournament
condition.

Context features must be available when the prediction is requested. Future
states and post-edit readouts are targets and cannot become context features.
The fit method accepts `train` records only and reports row count separately
from root count. All discovery responses and calibration queries belong in the
access budget. The harness must check that roots used to score the model were
excluded from fitting and selection.

The fitted coordinate system stays local to its checkpoint. Cross-checkpoint
reuse requires a receiving-model study, including the same target access for
its direct estimator. The archived [NC-12/NC-13 transfer study](../papers/shared_weights_dark_fibers/BPD_TRANSFER_ADDENDUM_20261118.md)
provides the relevant measurement limits. [INK-BPD-06](../mechinterp/bpd/experiments/inkling_component_flow/README.md)
supplies existing writer-to-reader instrumentation for a future adapter.

## Source checks

```sh
python -m unittest discover -s v2b/tests -v
```

The suite checks a held-out dose and horizon from a known response polynomial,
the zero-edit anchor, explicit context, training exposure, fit rank, and invalid
inputs. These checks use supplied arrays and have no model or dataset loader.
