# ISP-04: recovery through weak protected directions

This CPU instrument asks how much a linear weight update must cost to change new
readouts while preserving previously protected readouts. Inputs use the physical
coordinates of the layer: `protected` is `X_old`, `new` is `X_new`, and `residual`
is the desired change `R`. The returned array has the orientation of `delta W.T`.

The constraints are

\[
X_{old}\Delta W^T=0,\qquad X_{new}\Delta W^T=R,
\qquad\|\Delta W^T\|_F\le b.
\]

With an orthonormal basis `N` of `ker(X_old)`, an unconstrained numerical
proposal is `N @ pinv(X_new @ N) @ R`. The existing
[`EFD-01`](../../mechinterp/bpd/experiments/efd01/energy_fibers.py) physical
nullspace helper supplies `N`. It is loaded directly to keep this NumPy path
independent of BPD's Torch package initialization. The physical basis and retained
SVD threshold appear in each receipt.

## Use

From the repository root, with NumPy and pytest installed:

```bash
python -m pytest experiments/isp04_nullspace_recovery/test_recovery.py -q
python -m experiments.isp04_nullspace_recovery.run --output /tmp/isp04-run
```

The Linux launcher gives its worker a 1-GiB address-space limit, 20 CPU seconds,
and a 25-second wall deadline. It uses one BLAS thread. The Python API works on
other platforms; the supplied experiment launcher requires Linux resource
limits. Output must be new or empty. Generated runs stay outside the repository.

```python
from experiments.isp04_nullspace_recovery.recovery import numerical_update, replay_update

old = [[1, 0, 0]]
new = [[0, 1, 0], [0, 0, 2.0 ** -80]]
residual = [[1], [1]]
proposal = numerical_update(old, new, residual, dtype="float64", rescale=True)
receipt = replay_update(old, new, residual, proposal.delta, norm_budget=2.0 ** 81)
```

Caller-supplied activation/readout matrices enter this interface directly. The
module has no model loader and performs no network request. A nonlinear model
needs a separate finite intervention replay on the original checkpoint before
this linear witness can support a claim about its behavior.

## What each check establishes

`numerical_update` casts the supplied inputs to the requested FP32/FP64 dtype,
then computes an orthonormal kernel in FP64 from the rounded protected inputs.
The restricted solve uses the requested dtype. Both rank cutoffs are explicit.
Column rescaling can recover a representable weak direction. A coefficient lost
while rounding the input remains zero.

Rescaling also changes the coordinate metric used by a pseudoinverse. Its
candidate carries `minimum_norm_claim=False`. For the redundant action map
`[1, 2]`, the rescaled candidate has squared physical norm `0.3125`; the exact
minimum is `1/5`. Every proposal faces the same original-coordinate norm gate.

`replay_update` multiplies the original rows and candidate with scalar sums,
checking protected error, target error, and physical Frobenius norm. This is
floating verification at a stated tolerance. It does not trust the candidate's
rank metadata.

For bounded rational inputs, `exact_minimum_update` independently reduces the
stacked constraint system. If `A` contains its independent rows and `y` the
corresponding right side, `A.T @ inverse(A @ A.T) @ y` is the minimum physical
norm solution. `verify_exact_update` then replays the original equations through
scalar `Fraction` arithmetic. The exact result distinguishes an inconsistent
system, an attainable target beyond the norm budget, and an attainable target
inside the budget. Inputs are capped at 32 rows/columns and 1024 bits per rational
coefficient; exponent-form strings are rejected before conversion.

## Finite development observations

The public fixture family has six dyadic exponents: 0, 8, 24, 48, 80, and 160.
Each root supplies an open bridge, an insufficient update budget, and a broken
bridge. All 18 exact oracle cases replay. Six targets are reachable within
budget. On the observed NumPy 2.3.5 run:

| Numerical proposal | Verified recoveries among the six reachable cases |
| --- | ---: |
| Raw FP32 | 2 |
| Rescaled FP32 | 5 |
| Raw FP64 | 4 |
| Rescaled FP64 | 6 |
| Random protected direction at matched physical norm | 0 |

Every method had zero false acceptances on the twelve obstructed cases.
At exponent 160, FP32 rounds the weak input to zero. A degree of numerical
reach therefore depends on the input representation as well as the solve.

These measurements concern constructed linear systems. The six exponent roots
come from one public family; they provide no independent trained-model sample.
The EvalMath gate in `preflight.py` records that distinction and rejects a
mechanistic confirmation label. No checkpoint was loaded or trained.

## Research contract

The unit is a constructed operator root, with six roots and 18 cases. The
primary descriptive contrast is recovery by rescaled FP64 versus an equally
large random protected update. Physical dose means the original Frobenius norm.
The comparison family contains all four precision/rescaling methods and the
random control. Its data and solver choices are public. Scientific effect-floor
and population power claims require fresh independent model roots and a sealed
readout; this experiment supplies neither. No existing BPD sealed cohort is
read, regenerated, or released.

Source context is the [pinned ISP paper][isp] and its finite reach construction.
This implementation uses ordinary finite linear algebra; it establishes no
infinite-dimensional invariant-subspace theorem and no learned-model uplift.

The EvalMath script comes from commit
`3c9afc089d4e3ef57b876d19952a270fe44944dc`. After obtaining that revision's
`skills/evalmath-mechinterp-power/scripts/preflight.py`, replay the scope gate:

```bash
python -m experiments.isp04_nullspace_recovery.preflight \
  --cases /tmp/isp04-run/cases.jsonl \
  --evalmath-script /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py \
  --output /tmp/isp04-preflight
```

The adapter checks the source SHA-256 before running it. Six related constructed
settings and their matched random controls cannot establish an independent
model population or calibrate a 95/95 sham tail. The returned decision is
`REDESIGN_OR_PILOT_ONLY`; the script's strict exit code 2 is expected. Its
hypothetical 59-root field satisfies the planner's schema and authorizes no
confirmation run.

[isp]: https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces/paper.tex
