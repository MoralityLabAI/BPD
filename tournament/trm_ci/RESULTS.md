# BPD-T02: CI comparison of native TRM gyms

**2026-12-05.** All 18 registered teachers completed the
[CI run](https://github.com/MoralityLabAI/BPD/actions/runs/47488669091).
v1 has the lowest mean edit-response error among the four fitted references in
each gym. The native directional-Jacobian control has lower error throughout.
Storyworld reaches every evaluated ending under the corrected task recipe.
Sudoku4 and synthetic ARC remain at zero exact boards/grids.

Source commit: `58ee61fb5f6cb0623c6b20d0f403c22e1af9a0bf`.
The [protocol](PROTOCOL.md), [configuration](config.json) and
[64-file source lock](source_lock.json) were committed before registered roots
ran. [PR #248](https://github.com/MoralityLabAI/BPD/pull/248) builds on the
version-framework PR #246. Every EvalMath contrast returned
`REDESIGN_OR_PILOT_ONLY`; the scientific-winner field remains null.

## What ran

Each gym has two calibration teachers followed by four fresh comparison
teachers. All use the actual 14,082-parameter attention TRM, trained from scratch
for 64 CPU updates. The four references fit the same permitted discovery
observations, then predict a shared teacher's full 11-coordinate probability
change after a boundary edit.

There are 16 evaluation cases per comparison root, four edit actions and
continuation horizons 4, 6 and 10 after absolute depth 2. This produces 768
paired rows per family per gym, or 9,216 family-case rows across the comparison.
All 12 comparison roots remain in the denominator. Six calibration roots are
archived separately and count toward resource use. No method row failed.

| Family | Executed reference |
|---|---|
| v1 | Original BPD factors in the native TRM, rank 8 in two shared matrices, zero residual bypass, static active components |
| v2 | A 24-prototype graph with the original exact stable-quotient routine |
| v2b | Original finite edit-response regression with context, dose interactions and horizon |
| v2c | Original trained eight-component operator dictionary with a fitted probability decoder |

v1's run uses fixed ranks and omits learned CI gates. The v2 quotient is exact
for its finite graph, whose construction approximates native dynamics. v2c
learns a surrogate for the shared teacher. These concrete references define the
scope of the ranking.

## Primary comparison

Scores below average probability-effect MSE equally over independent model
roots, with all declared actions and horizons included. Lower is better.
The zero predictor measures the size of the target effect. The native Jacobian
control differentiates the complete future output and has privileged teacher
access; its compute stays outside entrant budgets.

| Predictor | Sudoku4 MSE | Synthetic ARC MSE | Storyworld MSE |
|---|---:|---:|---:|
| **v1** | **3.7481e-8** | **2.6660e-10** | **5.5938e-12** |
| v2 | 1.2542e-4 | 9.1273e-5 | 6.8335e-12 |
| v2b | 3.2850e-7 | 2.2974e-8 | 1.3994e-10 |
| v2c | 5.3203e-5 | 8.9470e-5 | 1.3977e-4 |
| Zero effect | 4.0528e-8 | 9.7440e-10 | 6.8335e-12 |
| Native Jacobian control | 1.7233e-8 | 4.6107e-11 | 1.6729e-14 |

![Per-root and mean response errors](results/response_mse.png)

The descriptive entrant order is v1, v2b, v2c, v2 for Sudoku and ARC.
Storyworld orders v1, v2, v2b, v2c. Full precision, root ranges and all 18 paired
contrasts are preserved in [COMPARISON.json](results/COMPARISON.json).

Relative to predicting zero, v1 reduces average MSE by 7.52% on Sudoku,
72.64% on ARC and 18.14% on storyworld. The corresponding absolute gains are
3.05e-9, 7.08e-10 and 1.24e-12 MSE. Each falls below the prospective 1e-6
meaningful-difference threshold. Mean effect RMS is 2.01e-4, 3.12e-5 and
2.61e-6 probability units, respectively. The very small target signals matter
when interpreting the large relative ratios.

## What the methods reveal

**v1 retains the strongest average fit among the entrants.** Its result uses
1,536 trainable BPD factor values, plus the shared 32-value normalizer counted
by the receipt. Frozen native weights and residual-target tensors remain in
the copied model. This storage advantage in structural knowledge is explicit
in the protocol. At continuation horizon 10, v1's Sudoku error is 5.8891e-8,
above the zero predictor's 4.3771e-8. The aggregate lead does not extend to
every horizon.

**v2 produced no quotient reduction.** Every comparison root retained all 24
prototype classes. Storyworld predictions equal zero for the tested edits.
Sudoku and ARC graph errors exceed the true effect scale. This run supports
further work on graph construction and observable-state resolution; it supplies
no evidence of native state compression by the quotient.

**v2b exposes an extrapolation failure.** On storyworld at the fitted
continuation horizon 4, v2b's MSE is 5.6209e-13, lower than v1's 8.8505e-12.
At unseen horizon 10 it rises to 3.7517e-10, while the zero predictor scores
1.8923e-12. Its direct response fit learns a useful local relation whose
registered horizon features extrapolate poorly. Sudoku and ARC also show
increasing v2b error with longer continuation.

**v2c predicts effects far larger than the native targets.** Its MSE exceeds
the zero predictor by about 1,313 times on Sudoku, 91,821 times on ARC and
20.5 million times on storyworld. The fitted one-step latent transitions and
probability decoder do not preserve these small causal responses under free
composition. This is a failure of the executed eight-operator, 64-update recipe.

## Teacher task competence and the old gyms

This table compares archived DT02-A outcomes at depth 12 with the current
depth-12 outcomes. Each number counts repeated cases within model roots.
The old comparison has two teachers per task; the current one has four.

| Task outcome | Archived DT02-A | BPD-T02 |
|---|---:|---:|
| Sudoku whole-board exactness | 0/128 | 0/64 |
| Synthetic ARC exact grids | 0/128 | 0/64 |
| Story expert action labels | 120/128, 93.75% | 64/64, 100% |
| Story terminal endings | 0/32 | 64/64, 100% |

Historical sources are [DT02-A results](../../mechinterp/bpd/experiments/depth_steering_gym/RESULTS_CI.md)
and the later [DT03 source review](../../mechinterp/bpd/experiments/depth_steering_gym/DT03_REVIEW.md).
The new recipe changes multiple conditions: canonical Sudoku splits and blank
supervision; ARC demonstrations; a reachable story teacher; and reuse of a
128-case training pool. The table therefore describes two studies. It cannot
attribute improvement to an isolated change.

The current Sudoku blank accuracy rises from 40.10% at depth 6 to 40.89% at
depth 8 and 41.67% at depth 12. At depth 12, clue preservation is 30.47%,
whole-board exactness is zero and board legality is zero. The blank-only
objective has not produced a complete Sudoku solver.

ARC's depth-12 cell accuracy is 20.90%. Training and evaluation use different
program families; evaluation also includes a target color absent from training
targets. Demonstrations are now present, while generalization remains weak.

Storyworld's action labels and terminal episodes both reach 100%. Its expert
public trajectories repeat the same 12 states across world roots and splits.
The terminal rollout verifies that the model follows the corrected public
control policy. This task provides no distinct test of hidden-gate inference.

Task-class decoding is also separate from the complete 11-output causal
observable. At depth 12, full-head token accuracy is 21.97% for Sudoku,
14.36% for ARC and 100% for storyworld. Mean probability mass on task classes
is 40.51%, 52.34% and 94.06%. Those measurements remain visible in
[task_means.json](results/task_means.json).

## Physical and evidence audit

Every recorded edit passed the dose and full-head checks. Across calibration
and comparison roots, delivered H/L L2 displacement lies between
0.4999999106 and 0.5000000596. The largest immediate probability discrepancy
across every head coordinate and position is 4.1724e-7, below the 1e-6 limit.
Random controls match dose, H/L energy and protected span. Their signed future
Jacobian response remains unmatched, as registered.

The independent [offline audit](results/audit.json) recomputed scores from
saved vectors and verified 423 file-hash references with zero errors. It checks
prediction commitments, source identities, learned and teacher checkpoint
references, calibration costs, exposure records and complete case coverage.
Source tests establish the committed runner's prediction-before-target ordering.
The offline audit consumes the saved targets; it performs no new neural replay.

CI passed 28 native/task/runner tests and 62 reference/harness tests. The
[compatibility workflow](https://github.com/MoralityLabAI/BPD/actions/runs/47488670460)
also passed the original engine's five core regressions and public API identity
checks. The 23 frozen engine files retain their hashes.

Recorded root execution times sum to 24.27 seconds for Sudoku's six roots,
101.22 seconds for ARC and 14.98 seconds for storyworld. Installation and
artifact upload are outside those timings. Largest observed process RSS is
about 1.16 GB. Shared work is charged separately to each entrant's resource
receipt, so adding entrant times would count that work repeatedly.

All 18 EvalMath pairwise preflights returned `REDESIGN_OR_PILOT_ONLY`. Two
calibration roots per task cannot establish the required sham tolerance bound.
Four comparison roots permit a descriptive check; estimated power remains
unresolved. All historical confirmation cohorts remain sealed.

## Files and replay

[COMPARISON.json](results/COMPARISON.json) includes CI artifact IDs and ZIP
SHA-256 hashes. Complete CI artifacts retain teacher and fitted checkpoints,
native discovery states, projection arrays and per-case JSON. The repository
also preserves numerical outcomes in [evidence.npz](results/evidence.npz), with
an [evidence manifest](results/EVIDENCE_MANIFEST.json), aggregated
[CSV](results/task_means.csv) and [per-root horizon CSV](results/root_family_horizon.csv).

The 10.52 MiB numerical archive includes all 18 roots and 13,824 family
predictions, including calibration. Its 505 array members and embedded JSON
metadata were checked against the downloaded artifacts. Every saved float64
array survived exactly, and replayed MSEs differed by 0.0. Archive SHA-256:
`ec5dec029718171b423e4c45d3abcd3303927e68d1c63591b82d8f43163ff7d1`.

To recompute losses from the repository's numerical archive:

```bash
python tools/package_bpd_t02_evidence.py verify --archive tournament/trm_ci/results/evidence.npz
```

To audit extracted CI artifacts without running models:

```bash
python tools/audit_bpd_t02_results.py --input /path/to/extracted/artifacts --output /path/to/audit
```

The next useful study needs competent puzzle teachers and edit effects that
remain behaviorally measurable at the registered horizons. A subsequent variant
test can require v2 to preserve finite responses during graph construction,
v2b to model decay across depth, and v2c to preserve causal responses during
operator training. Each change needs a fresh recipe and development roots;
the present results stay fixed.
