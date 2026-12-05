# CTC-01 results

5 December 2026. CPU, float64. The run implements all six finite-state solver
arms and the G implicit-gradient experiment. The accompanying derivations
and counterexamples are in [THEORY.md](docs/THEORY.md).

The finite suite scored **192 generated roots**, producing
**1,344 solver rows**. Its fitted predictor used 80 training
roots. Eight independent model roots supplied 40 paired training runs for G.
The source and configuration hashes were recorded before each primary run.
These are finite and synthetic development results.

## Finite systems

Each matrix has 32 states. The generators cover long pointer chains, periodic
Boolean counters, several absorbing states, near-degenerate absorption,
finite programs with an answer register, and fresh Sudoku propagation traces.
There are 16 roots per family in development and 16 in evaluation; both groups
are now exposed. The training partition contains 96 roots, with the 16 finite
programs excluded from F's fitting.

| Arm | Task correct /192 | Selected limit within 1e-6 TV /192 | Low-residual wrong |
|---|---:|---:|---:|
| A: forward, 256 steps | 101 | 96 | 51 |
| B: Cesaro average | 125 | 37 | 21 |
| C: Abel restart iteration | 101 | 5 | 21 |
| D: finite-z direct solve | 133 | 5 | 21 |
| E: Anderson | 133 | 5 | 21 |
| F: fitted predictor | 34 | 0 | 0 |
| C0: truncated-series diagnostic | 0 | 0 | 0 |

The original selected stationary state itself passes the task criterion on
**157 of 192** roots. Sixteen roots deliberately assign too much mass to a wrong
attractor; another 19 contain unfinished Sudoku boards where propagation stalls.
The receipts expose those strata. Task success uses each family's declared
readout rule, including a 2/3 answer-mass threshold for mass readouts. Selected
limit recovery requires TV distance at most 1e-6.

The direct and Anderson methods recover the **restarted** equation at z=0.001.
Their median restart residuals were 5.96e-19
and 1.6e-12. The finite restart
changes the state, which explains their limited recovery of the z-to-zero
target at the strict 1e-6 threshold. All six main arms return valid probability
vectors on this run.

C0 preserves the raw partial sum as a diagnostic. Its omitted geometric tail
has mass (1-0.001)^256, about 0.774, so every C0 output fails probability validity.
The main C recurrence retains that tail at its final iterate.

### Structural limit addendum

After the primary run, an explicit-state structural solver recovered the selected
limit on **192/192** already-exposed cases. Maximum TV error was 2.55e-16, and
maximum original-matrix L1 residual was 3.89e-16. Its task score was **157/192**;
the 35 stationary wrong-task controls remain visible.

This D_limit baseline finds closed communicating classes, solves the invariant
law in each class, and computes absorption weights from the initial distribution.
It reads only P and p0. The implementation forms a generator from off-diagonal
transition rates to avoid cancellation in a tiny escape probability. Its own
diagnostics quantify the floating-point difference from I-P.

All 192 solves completed in 0.117 seconds on this host, using about 4.72 million
estimated solver FLOPs plus 0.77 million diagnostic FLOPs. Class discovery read
196,608 matrix entries. These are costs for explicitly supplied 32-state
matrices. Seven tests cover independent cycle and absorption formulas, including
epsilon=1e-16. [Full addendum receipt](results/stationary_addendum.json).

The addendum establishes the structural ceiling for this exposed finite domain.
Its post-primary timing and source hashes are retained separately from the
registered A-F results.

F reads only the matrix, initial distribution and four charged transitions.
Its ridge fit uses training-only normalization. It scores 1/32 on the finite
program family held out from fitting, and recovers zero selected limits within
the declared TV threshold. Full failed outcomes remain available.

### What the Sudoku rows mean

All 288 legal 4x4 solutions are enumerated for an independent verifier. Newly
generated 9x9 puzzles reuse LoopScope02's synchronous singles rule and a valid
solution witness; uniqueness is unchecked there. A content hash assigns each
puzzle to one split. The 9x9 solutions share the symmetry orbit of a base grid.

The matrix constructor first executes each propagation trace. The ledger charges
that work as preprocessing. Solvers then place probability on boards from the
materialized trace. Thirteen of 32 scored traces reach a completed board.
Nineteen stop unfinished, which supplies a concrete stationary-but-unsolved
control. This experiment measures recovery within an explicit trace representation.

## Implicit gradients and paired training

G trains six-dimensional tanh recurrences on synthetic teacher outputs. Every
method receives the same batches and 48 updates per root. Requested parameter
displacement is 0.05 each update, and actual displacements agree within
4.86e-17. The recurrent operator norm is capped at 0.85.

The table evaluates every trained model using its original equilibrium, which
puts the results on one task objective. Each arm's own inference objective and
a separate OOD input distribution are also retained in the raw receipts.

| Training method | Mean held-out loss | Mean forward calls | Mean VJP calls | Estimated solver workspace |
|---|---:|---:|---:|---:|
| Eight-step BPTT | 0.00214468 | 432.0 | 384.0 | 18.75 KiB |
| Exact implicit | 0.00214474 | 1505.4 | 907.6 | 25.50 KiB |
| Restarted objective, z=0.1 | 0.00320306 | 1378.5 | 852.2 | 25.50 KiB |
| Damped adjoint surrogate | 0.00208663 | 1504.9 | 847.6 | 25.50 KiB |
| Matched random direction | 0.18750672 | 1404.4 | 882.4 | 25.50 KiB |

All 40 fits completed. Initial mean loss was 0.18465013. The damped surrogate
improved over exact implicit by 5.8105197e-05 in
mean loss, below G's declared 0.01 loss-scale floor. All eight paired differences
had that sign. Their magnitude remains a descriptive development result.

Exact implicit used about twice the counted multiply-add work of eight-step
BPTT and 7.99 times its measured training wall time on this small CPU
problem. The reported memory values estimate the retained tape or Krylov
arrays; model, dataset and runtime allocations are outside those estimates.
G's full training phase took 2.602 seconds on this host.

### Derivative checks

The largest relative finite-difference error across two nonlinear and six linear
checks was 6.77e-11. Nonlinear implicit gradients agreed with 256-step BPTT below
1e-12. Removing the restart factors and the initializer derivative produced
14.82% relative error; the damped surrogate had 5.24% bias on its tanh fixture.

At eigenvalue 0.9999, the 512-step gradient retained 99.75% relative error.
GMRES reached 3.72e-13 relative error in three iterations on that linear fixture.
The small representation dimension makes this a useful mechanism test for
long effective depth. Its extrapolation to larger model blocks requires their
own conditioning and operator-cost measurements.

## Exact failure witness and quantum checks

With absorption epsilon=1e-9 and restart z=0.001, the rational two-state witness
has selected-target TV distance **0.999999001** and stationary
L1 residual **1.999998e-09**. Its restart residual is exactly
zero. The wrong state's probability is also the TV error in this construction.

Twelve finite quantum-channel checks cover a unitary bit flip, dephasing and two
amplitude-damping rates. All outputs pass density-matrix validity and their
restarted equations. Slow amplitude damping retains a large distance to the
stationary target alongside a small stationary residual.

## Cost and evidence

The finite run took 1.441
seconds including generation, fitting and scoring. Its process high-water mark
was 36.74 MiB. F's fit used approximately
23.28 million estimated dense FLOPs, with a further 17.27 million for all scored
predictions. Exact label generation and matrix construction have separate costs.

A executes its full registered 256-step budget. A cost-to-accuracy claim would
need stopping rules and matched quality for both methods. The compactification
metric in THEORY.md includes preprocessing and fitting, and records failed
quality thresholds as censored costs.

The independent source review checked the restarted gradient, predictor inputs,
Anderson budgets and task scoring. Its findings led to the mass-preserving C
arm, a split-alias repair and stable case hashes. The startup failure occurred
before fitting or scoring and remains in the receipts.

Same-host replay matched **1,344 numerical rows**, all
288 generated case hashes and the fitted parameter arrays.
The semantic manifest is `8cac72188df71419b4c226d18069709c815605234640499408afb8ed39125e22`. Timing fields
retain their run-specific identities. Cross-host equality has a separate scope.

The EvalMath instrument calibration used 64 independent linear operators and
eight matched sham pairs within each operator. Its exact-adjoint direction is
optimal by construction, so its nonpositive comparison with damping is an
expected negative control. The planner returned `REDESIGN_OR_PILOT_ONLY`.
That bounded-readout calibration and G's 0.01 loss-scale floor measure different
outcomes. CTC-01 creates no confirmation population.

## Integration

[IMPLICIT.md](docs/IMPLICIT.md) documents the matrix-free VJP kernel.
[INTEGRATION.md](docs/INTEGRATION.md) describes the callable block and tournament
receipt bridge. The native interface binds a checkpoint identity and input to
each run. A native transformer measurement needs its recurrent block and
derivative access. This execution used finite systems and small trained tanh
models; its 9x9 transition is reused from the existing LoopScope code.

![CTC-01 results](CTC01_results.png)

## Receipts

- [Finite summary](results/finite_summary.json), [all rows](results/finite_results.jsonl)
  and [case definitions](results/finite_cases.jsonl).
- [Fitted predictor costs](results/finite_learned_training.json) and
  [same-host replay audit](results/finite_replay_audit.json).
- [All G fits](results/implicit.json), [gradient checks](results/implicit_gradchecks.json)
  and [frozen G configuration](results/implicit_registration.json).
- [Rational and quantum witnesses](results/witnesses.json) and
  [EvalMath preflight](results/preflight.json).
- [Structural stationary-limit addendum](results/stationary_addendum.json).

The mathematical source papers are listed in [THEORY.md](docs/THEORY.md).
