# LT-07D: archived finite-radius directional geometry

For a stored paired displacement d(+a), d(-a), compute
O_a = (d(+a)-d(-a))/2 and E_a = (d(+a)+d(-a))/2.

O_a/a estimates the directional first derivative. 2 E_a/a^2 is a
central second secant. At finite a, higher-order terms may contribute
to both. Energy closure follows from the parallelogram identity, and
does not imply that the odd and even vectors are orthogonal.

The existing archive has two radii (0.1 and 1.0) and an independently
computed JVP. Replay in float64 arithmetic on the stored FP32 arrays
checks the archive hash, validates an exact polynomial fixture, reports
secant norms and cross-radius agreement, and partitions the displacement
between the 16 prefix tokens and 81 Sudoku tokens. This does not improve
the original native precision. There are no new model forward calls,
no newly collected independent roots, and no native BPD decomposition.
The archive lacks repeated-run noise measurements, negative sham
responses and the output-head matrix; do not claim a resolved curvature
mechanism or a trained-vs-sham comparison from this replay.

Reproduce from repo root:
    python -m Manifold.gym.looptrace07_native.curvature > lt07d-geometry.json

For the local continuation, first run LT07C.md with the original
SHA-locked inputs. If admitted, extend the same fixed control orientations
to signed radii 0.1, 0.5 and 1.0, with repeated clean passes and actual
delivered-dose receipts. At each radius record both first and second
secants on the coupled state plus cell-level recovery and corruption.
Keep engineering roots exposed, use independent new development
effects before running the EvalMath preflight, and leave all sealed
splits untouched. No automatic pretrained-weight downloads.
