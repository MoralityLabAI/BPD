# BPD v2c: learn a dictionary during training

v2c trains shared computational components while a recurrent model learns its
task. This directory contains a small NumPy model whose recurrent operators
are built from a shared dictionary from initialization onward.

**Status:** reference trainer and constructed source fixtures. Integration into
a native transformer training loop is pending. The source trainer executes
real gradient updates in its declared linear recurrent model.

## Implemented recurrence

An action selects the coefficients of shared rank-one writes:

\[
h_{t+1}=W_{a_t}h_t,\qquad
W_a=I+\sum_c g_{a,c}u_cv_c^\top.
\]

`OperatorDictionary` learns the reads `v`, writes `u`, and action coefficients
`g`. The action labels are supplied by the task. A fixed readout maps the final
state to the supervised output. Training uses the full dataset at each update
and differentiates through every step of supplied short rollouts.

The objective combines mean squared one-step state error and terminal readout
error with a group penalty:

\[
L=\frac{1}{2N d}\sum_i\|W_{a_i}h_i-h'_i\|^2
 +\frac{\lambda_{\rm rollout}}{2M o}\sum_j
 \|R W_{a_{j,k}}\cdots W_{a_{j,1}}h_j-y_j\|^2
 +\lambda_{\rm sparse}\sum_c\|g_{:,c}\|_2.
\]

The implementation permits either supervised term on its own. It requires at
least one term with positive weight. Reads and writes have unit norm, so the
penalty measures each component's physical Frobenius norm across actions.
Directions receive projected gradients on their unit spheres. A proximal
group-lasso step can set an entire component's action coefficients to zero.

```python
from v2c import OperatorDictionary, TrainingConfig, TransitionExample

model = OperatorDictionary(1, ("grow", "shrink"), 1, seed=4)
rows = [
    TransitionExample((x,), action, (scale*x,), "constructed-fixture")
    for action, scale in (("grow", 1.1), ("shrink", 0.8))
    for x in (-2.0, -1.0, 1.0, 2.0)
]
history = model.train(rows, config=TrainingConfig(steps=250, learning_rate=0.08))
print(model.rollout((1.7,), ("shrink", "grow", "grow")))
print(history["updates"], history["parameter_count"])
```

The source fixture checks arithmetic and optimization on this specified model.
A comparison of reasoning capability requires the separate native experiment.

## Track learning

`train` reports exact update count, supervised row and root counts, transition
evaluations, rollout transition evaluations, gradient evaluations, and clipped
updates. The final diagnostic loss uses one additional gradient evaluation,
which appears in the access counts. Training accepts records labeled `train`
and validates the complete input before changing parameters.
`training_exposure()` preserves cumulative root and access counts when training
continues through several calls on the same model.
The attempted batch is charged before evaluating its loss. A numeric failure
retains the whole attempted batch in that ledger.

Periodic snapshots retain each physical operator along with the factors and
component norms. `compare_snapshots` reports each action's Frobenius change in
its physical operator. That quantity survives a permutation of the component
coordinates. Factor names alone provide no correspondence across separately
trained models; component tracking needs a declared matching procedure.

## Tournament placement

v2c enters the [training track](../tournament/README.md). Every participant gets
the same data, optimizer-update allowance, trainable parameter allowance, and
total discovery/training access. The supplied intermediate states and fixed
readout constitute supervision and must be available to each competing method.
Report the cost of learning the dictionary alongside any later efficiency gain.

The first native adapter must define how action coefficients are obtained from
transformer state, capture physical component writes, and measure task outcomes
after full continuations. Existing starting points are the
[depth steering gym](../mechinterp/bpd/experiments/depth_steering_gym/README.md)
and [causal Muon study](../mechinterp/bpd/experiments/causal_muon01/README.md).
Archived studies retain their own outcomes and split restrictions.

## Source checks

```sh
python -m unittest discover -s v2c/tests -v
```

The tests compare the multistep gradients with finite differences, train on a
specified scalar system and predict a fresh action sequence, verify a component
can be removed by the sparsity step, check physical snapshot covariance, and
reject invalid or exposed training records. The source runner performs no
external model calls and opens no historical evaluation cohort.
