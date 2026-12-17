# HC-BPD-03A: synthetic mechanism discrimination

Executed on CPU using Python 3.13.5, standard library only. Source commit c759531c46e864da74d5139d1b71f2f63bef94d3; local and GitHub blob SHA matched d1c9db54a24b2a01bd5bed8da65709af2e874c3c. Source SHA256 6057510d380d296f2bc7f27b969a7f3f96989e39cf6753bfd33c8d9261074d8b.

From this directory:
```sh
python synthetic_transport.py --selftest
python synthetic_transport.py > results.json
python synthetic_transport.py --noise .25
```

Default results.json SHA256 f0a36651b698c20e83b31a4ad958e1ca8f8b8b0ac6b8d2b7ef1f02b27f1290fb (exact Python 3.13.5 run).

## Design

64 seed blocks, each crossed with six known dynamical mechanisms, four signed edit directions, three doses and three observation horizons (1, 2, 4). This yields 384 matched worlds and 13,824 observation rows per noise setting. The 64 blocks, not the worlds or observations, are the independent simulation units. Coordinates, context sign, baseline drift and dynamical parameters vary per block. Measurements use paired edited-minus-clean trajectories. Noise is isotropic observation noise scaled to initial dose, not stochastic transition noise. Classification uses horizon 1; later horizons are descriptive.

## Default results

| Ground truth | Correct / intended abstention | Good survival | Bad survival | Orthogonal control survival | Absolute direction cosine | Absolute normalized margin |
|---|---:|---:|---:|---:|---:|---:|
| Isotropic contraction | 64/64 | .268 | .268 | .268 | 1.000 | .268 |
| Rotation | 64/64 | 1.000 | 1.000 | 1.000 | .085 | .085 |
| Readout shift | 64/64 | 1.000 | 1.000 | 1.000 | 1.000 | .0004 |
| Selective repair | 64/64 | 1.000 | .268 | 1.000 | 1.000 | .634 |
| Anisotropic contraction | 64/64 | .268 | .268 | 1.000 | 1.000 | .268 |
| Mixed rotation/contraction | 64/64 abstained | .707 | .707 | .707 | .535 | .378 |

Bad-direction survival after horizons 1/2/4: contraction, selective repair and anisotropic contraction .268/.077/.008; rotation and readout shift approximately 1 throughout; mixed .707/.502/.256. The same decaying bad-direction trajectory is compatible with three different dynamics. Signed directions and controls separate them.

A naive head-only binary rule (classify absolute normalized margin below .5 as contraction) got 129/384 binary decisions correct on this deliberately confounded roster. It is a diagnostic illustration, not a competitive classifier or a directly comparable multiclass accuracy.

| Noise relative to initial write norm | Expected classifications or abstentions |
|---|---:|
| 0 | 384/384 |
| .002 | 384/384 |
| .05 | 384/384 |
| .10 | 384/384 |
| .20 | 384/384 |
| .25 | 379/384 |

Selftest passed at 0/.002/.05. At .25 noise four isotropic and one anisotropic worlds abstained; no wrong mechanism label was emitted. All 64 mixed worlds abstained at every noise level.

## Evidence and next qualification

These are deliberately separated, analyst-constructed synthetic mechanisms with privileged edit-direction labels. Thresholds were specified in code before the run, but the generator and classifier were designed together. Perfect recovery is a plumbing/identifiability sanity check, not independent validation. Fixed-seed stress sweeps reuse worlds. The simulated selective repair is a sign-gated piecewise-linear map, not evidence that real models know which perturbation is wrong. The synthetic readout shift is an explicit orthogonal head. No learned probes, real model, SAE fit, native inference, or parameter-level BPD result is claimed. This exercise does not satisfy the sealed HC-BPD-01 replication gate.

HC-BPD-03B should challenge the rule with overlapping parameter ranges, small and multi-axis rotations, nonlinear state-dependent contraction, mixed mechanisms, wrong context labels, correlated observation noise, unknown control subspaces and clean-readout changes. Separate calibration and sealed seed blocks; score selective prediction (coverage and errors among emitted labels) and compare to a calibrated abstention baseline. Fit cross-validated transported-direction probes on separate training roots or within-root disjoint perturbations. Only then adapt to Dory native receipts, including explicit paired +/- writes, multiple orthogonal controls, exact residual trajectories, finite-dose series, and head-sensitivity checks. Native feasibility and real-world scientific claims remain blocked by the local checkpoint/runtime and sealed root custody.
