# CTC-01-G: implicit credit through a tied recurrence

The CPU reference uses `h = tanh(W h + B x + b)` and a learned initial state
`h0 = tanh(H x)`. It solves the adjoint with a callable vector-Jacobian
product. A native loop runner can supply that callable without constructing
its Jacobian.

## The objective being differentiated

For an ordinary equilibrium, write `J = dF/dh` and `g = dL/dh`. The exact
adjoint satisfies `(I - J.T) v = g`, and the parameter derivative is
`(dF/dtheta).T v`. Invertibility, a selected differentiable equilibrium
branch, and convergence accuracy are required.

The finite-z restart equation is

```text
h_z = z h0(theta) + (1-z) F_theta(h_z)
```

Its adjoint satisfies `(I - (1-z) J.T) v = g`. The full derivative is

```text
dL/dtheta = (1-z) (dF/dtheta).T v + z (dh0/dtheta).T v.
```

Every derivative is evaluated at the restart equilibrium. For a tanh map,
`dF/dh = diag(1 - F(h_z)^2) W`. Replacing `F(h_z)` by `h_z` in this expression
changes the derivative whenever the restart term moves the state.

The `regularized_surrogate` method evaluates the original equilibrium and
changes the inverse in its backward pass. Its output is a biased gradient
direction. This arm keeps the bias visible in the numerical receipts.

The z factor in Aaronson and Watrous's Abel projector serves a different
role. Applying `z (I-(1-z)J.T)^-1` as a gradient requires a separately stated
objective. Sources: [Aaronson and Watrous, Section 4.3](https://arxiv.org/pdf/0808.2669),
[Bai, Kolter, and Koltun, Deep Equilibrium Models](https://arxiv.org/abs/1909.01377).

## What runs

Five methods share each of eight teacher/student roots and exactly the same
training batches. Each receives 48 parameter updates of requested norm
0.05. An operator-norm cap of 0.85 keeps the learned tanh recurrence
contractive. The receipt includes the displacement after the cap, so any
dose mismatch can be inspected.

| Method | Forward state | Parameter direction |
|---|---|---|
| `unroll` | Eight tied steps | Explicit BPTT through those steps |
| `implicit` | Original equilibrium | Matrix-free exact implicit gradient to tolerance |
| `restart_implicit` | Equilibrium with z=0.1 | Full derivative of restart equation |
| `regularized_surrogate` | Original equilibrium | Damped adjoint direction |
| `matched_random_direction` | Original equilibrium | Random direction with the computed gradient's norm |

The readout uses a held-out set of inputs from the training distribution
and another set at twice the input scale. Both seeds differ from training.
The receipt scores each method's native output and a common original
equilibrium output. Each teacher/student root is one independent unit.
Examples and optimizer steps repeat measurements within that unit.

Scoring a model trained on the restart objective through the original
equilibrium tests transfer across those objectives. The native restart
readout remains in each row so the two scores can be inspected separately.
G's frozen 0.01 threshold is a descriptive half-MSE loss floor. Root's
preflight uses bounded readout gain under a fixed input intervention, with
its own 0.005 scientific minimum and calibrated sham floor. Those quantities
have different units and provide separate evidence.

These are synthetic development results. Root's EvalMath preflight remains
`REDESIGN_OR_PILOT_ONLY`. This study uses newly generated models and inputs.
It reads no protected repository cohort and makes no native transformer
mechanism claim.

## Budget and memory

The arms share data access and the number and requested norm of parameter
updates. Their compute differs. Receipts count batched forward calls,
sample-equivalent forward calls, VJPs, GMRES iterations, parameter VJPs,
operator-norm SVDs, and approximate multiply-add work. Training wall time
includes Python and solver overhead. Dense diagnostic factorizations and
teacher-label generation remain separate audit and setup costs.

The matrix-free solve stores Krylov vectors. For short unrolls its history
can exceed a BPTT tape. Workspace estimates report this cost and exclude
Python, BLAS, model parameters, and datasets.

## Validation and native adapter

Central differences test every parameter, including the initial-state map.
Explicit 256-step BPTT provides a second nonlinear derivative reference.
The linear checks include a nonnormal matrix and a marginal eigenvalue of
0.9999. A 512-step control reports the remaining derivative error in that
slow mode.

`solve_adjoint(vjp, g, z, ledger)` is the transfer API. Freeze the native
checkpoint and the state at which the VJP is taken. Disable stochastic
changes across calls or record fixed masks. Before attributing a training
effect to the recurrence, check the complete readout, physical intervention
dose, and ordinary finite-difference parity on a fresh development set.

`equilibrium_diagnostics(J, z)` returns the spectral radius, largest singular
value, nonnormality, and conditioning of both adjoint systems for small
states. `matrix_free_norm_probe(jvp, vjp, dimension)` estimates the largest
singular value from one start when the full Jacobian is too large. That
estimate supplies no global norm guarantee.

```bash
python -m unittest experiments.ctc01.test_implicit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.ctc01.run_implicit
```

The runner writes its configuration and source hashes before computing the
development results. A repeated run requires a fresh output name so earlier
receipts remain available.
