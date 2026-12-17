# BPD v2: composition and observable state

v2 describes a recurrent computation through the state distinctions needed
to predict its response to a declared family of interventions. A shared
parameter component obtains meaning from those responses across execution
orders and continuation horizons.

**Readiness:** exact finite-domain reference kernels and source tests.
The adapter for a trained transformer remains pending. The tables used by
these kernels supply an exhaustive oracle and count as model access in any
future comparison.

## Code

| API | Contract |
| --- | --- |
| `FiniteSystem(states, actions, transitions, readouts)` | Captures complete finite transition tables and vector readouts; validates closure and keeps copied tables immutable |
| `horizon_quotients(system, H)` | Computes equivalence for every action word of length at most each horizon from zero through H |
| `HorizonQuotients.transition(H, block, action)` | Maps a class at horizon H into a class at horizon H−1 |
| `StableQuotient(system, partition)` | Admits a stationary quotient only when its partition preserves the current readout and every action maps each class into one class |
| `stable_quotient(system)` | Refines to the coarsest readout-preserving stationary partition |
| `predict(state, word)` | Composes abstract transitions and returns the predicted concrete readout |
| `order_effect(system, state, a, b)` | Measures the observable difference between executing a then b and executing b then a |
| `prediction_residuals(system, predictor, cases)` | Keeps a residual for every supplied state and intervention word |

The runtime uses Python's standard library. Integer and rational readouts
retain exact values. A floating-point readout uses exact equality of its
recorded values; numerical tolerance needs a separate approximation contract.

```python
from v2 import FiniteSystem, horizon_quotients, stable_quotient

system = FiniteSystem(
    states=("p", "q", "r", "s", "t"),
    actions=("advance",),
    transitions={"advance": {
        "p": "r", "q": "s", "r": "r", "s": "t", "t": "t",
    }},
    readouts={"p": (0,), "q": (0,), "r": (0,), "s": (0,), "t": (1,)},
)
finite = horizon_quotients(system, 2)
assert finite.partitions[1].equivalent("p", "q")
assert finite.predict("q", ("advance", "advance")) == (1,)
assert stable_quotient(system).predict("p", ("advance",) * 12) == (0,)
```

## Mathematical scope

For a finite state set S, readout R and action alphabet A, define

\[
s\sim_H s'\quad\Longleftrightarrow\quad
R(F_w(s))=R(F_w(s'))\quad\text{for every }w\in A^{\le H}.
\]

The empty word preserves the current readout. One transition sends equivalent
states at horizon H to equivalent states at horizon H−1. `HorizonQuotients`
implements this decreasing horizon explicitly:

\[
q_{H-1}\circ F_a=T_{a,H}\circ q_H.
\]

The example above has p and q equivalent at horizon one. Their successors r
and s fall into different horizon-one classes because s reaches t on its next
step. The source tests use this case to reject a stationary quotient built
from that horizon-one partition.

After refinement stabilizes under every action, the resulting q supports

\[
q\circ F_a=T_a\circ q,
\qquad
q\circ F_w=T_w\circ q
\]

for any finite word. This statement concerns the captured finite system.
Agreement on a sampled state set provides evidence only for that sampled set.
A condition such as distance at most epsilon may fail transitivity and needs
explicit clustering and error bounds before it can define an approximate
state abstraction.

## Physical handoff

A native adapter must bind each action to an executable intervention and a
pinned checkpoint. It must declare whether the action changes a single
invocation, a boundary state, or physical weights that remain changed on
every later invocation. Persistent weight edits require the active edit to
form part of the dynamical state when subsequent actions depend on it.

Captured tables must include the complete state required to continue the
model, including caches and recurrence-control state where relevant.
Intervened continuations need measured displacement, radius, full-head
readouts and external task outcomes. The exact residual scorer shares the
same finite states and words between predictions and targets. It supplies
no physical-dose calibration for a neural checkpoint.

For the first native tournament, compare v2 with v1 under the same observed
states, intervention calls, checkpoint and parameter budget. Reserve unseen
words and depths before fitting the representation. Record the discovery
cost of constructing the quotient alongside the cost of making predictions.

## Existing work

- [COL-01 observer calibration](../mechinterp/bpd/experiments/collatz_observability/README.md)
  supplies exact arithmetic partitions and delayed-visible effects.
- [Observable quotient theory](../papers/shared_weights_dark_fibers/CAUSAL_QUOTIENT_ARG03.md)
  specifies closure and the current-versus-trace distinction.
- [CQ07 reachability](../mechinterp/bpd/theory/cq07_reachability/THEORY.md)
  defines legal donor controls.
- [CQ08 mediation](../mechinterp/bpd/theory/cq08_nuisance_mediation/README.md)
  connects state edits to later component use.
- [LoopScope source](../mechinterp/loopscope01/)
  contains the earlier observer instruments.

## Verify

```bash
python -S -m unittest discover -s v2/tests -v
```

The tests check delayed visibility, a finite-horizon closure counterexample,
order effects, composition at longer horizons and malformed inputs. Their
evidence class is **exact finite domain**. Tournament admission and scoring
live in [tournament](../tournament/README.md).
