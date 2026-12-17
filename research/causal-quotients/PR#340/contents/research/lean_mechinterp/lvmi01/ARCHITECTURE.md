# Factory architecture and extension contracts

The current runner accepts a fixed mechanism specification and trains the
model that must satisfy it. The learned model and the proof-producing agent
have separate roles. A prover proposes evidence about the model; the kernel
checks the required declarations against a frozen model and domain.

## Artifact boundary

An accepted artifact consists of a deployment program, its parameters, a task
domain, intervention semantics and theorems about its outputs. LVMI01 binds
all of these through its source and SHA manifest. Its direct integer evaluator
closes the computational link between learned parameters and the theorem.

The current contract says that changing one designated hidden coordinate has
the same output consequence as swapping the high-level variable `a`. It
certifies that output relationship over every permitted base and donor. A
broader claim about the complete internal state would require a stronger
abstraction relation.

Candidate discovery can eventually use BPD or LoopScope to propose a subspace,
an intervention boundary or a state variable. That proposal enters the
development branch of the factory. Its chosen contract and all selection
queries must be frozen before an independent scientific readout.

## Optimization and counterexamples

The training objective combines task loss, intermediate-state supervision and
interchange loss with declared coefficients. The shuffled treatment retains
the intervention budget while changing the causal correspondence. Equal-dose
activation shams test whether a specified coordinate has the intended
functional effect within each trained model.

At the registered midpoint, the CEGIS treatment exports the current model.
Lean checks its exact outputs and wrong sets. The trainer gives those cases
fourfold weight for the remaining steps. The whole Boolean domain is already
available, so this feedback changes allocation of optimization effort within
known cases. The experiment measures that allocation separately from the
effect of the intervention loss itself.

For a larger domain, a certificate-producing verifier could search for new
counterexamples. Each returned witness must be checked against the current
model before it changes the curriculum. A timeout identifies an unfinished
proof obligation. A verified witness identifies a failed contract.

## Ordinary and looped transformers

An untied stack has transitions `F_0, ..., F_(L-1)`. A useful compositional
certificate supplies an abstraction at each boundary and proves the intended
transition at every layer over its stated input region. The proof must also
show that a layer's output remains inside the next layer's certified region.

For a tied model, the shared transition can support induction when the proof
establishes an invariant `I`, initialization in `I`, and closure under every
permitted update and intervention. A formal obligation has the form

```
h in I  ->  F_theta(h) in I
h in I  ->  alpha(F_theta(h)) = T(alpha(h))
```

Those obligations would allow the high-level transition `T` to describe any
certified number of iterations. LVMI01 checks exactly two visits and includes
the corresponding unrolling identity. Its learned weights have no arbitrary
depth theorem.

## Larger-model sequence

1. Add trainable attention under an explicit numerical specification. A
   TorchLean graph or a Lean-checked enclosure must cover the operators used
   by the model and the proposed interventions.
2. Port the same admission schema to BPD's pointer-traversal transformer, where
   each hop supplies a high-level state and a candidate loop invariant. Start
   with bounded lengths and depths.
3. Connect the pinned LeanDojo-v2 prover adapter to fixed obligations that need
   mathematical search. Preserve theorem statements independently of generated
   tactics, then rebuild the final declarations through the admission checker.
4. Register fresh task families, independent training roots and matched sham
   calibration before a generalization or performance claim. Treat model
   seeds, task families and data generation seeds according to the claim each
   comparison seeks to support.

The next scientific endpoint is a certified success-rate comparison against
ordinary intermediate supervision on fresh pointer-traversal instances, with
enough independent roots to resolve the declared mechanism effect. The current
finite factory supplies the artifact contract and rejection behavior for that
experiment.
