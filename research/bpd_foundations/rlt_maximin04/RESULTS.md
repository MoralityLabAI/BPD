# RLT-MAXIMIN-04: adaptive energy allocation

## Decision
Adaptive allocation of the one-write joint H/L budget improved all-four
reversible correctness from 267/512 to 276/512 (+1.7578125 pp). Two roots
were positive and two tied; 12 paired gains, 3 losses. This misses the
registered +10 pp scientific floor. EvalMath strict exit 2,
PILOT_EFFECT_BELOW_FLOOR, statistical gate BLOCKED. Retire this particular
adaptive recipe. The separate 80% all-four and Full16 gates also fail.
No further lens training or confirmation is authorized by this result.

| Selected arm | All-four /512 | Full16 /512 | Full20 /512 | Reset correct /7168 | Gross reset corruption /7168 |
|---|---:|---:|---:|---:|---:|
| Clean | 4 | 4 | 1 | 7139 | 0 |
| L-only | 237 | 236 | 184 | 7130 | 23 |
| Fixed joint | 267 | 247 | 208 | 7099 | 61 |
| Adaptive joint | 276 | 252 | 206 | 7102 | 56 |
| Allocation only | 117 | 73 | 63 | 7085 | 71 |

All four model/symbol environments share one unary algebra. All 128
prefixes/root and all 20 continuations are repeated measurements.
Oracle target and recipient future losses guide the solver. The selected
arm is a privileged intervention witness, not a deployable policy.
The union of the four selected success masks covers 285/512 (55.66%).
This is an achieved lower bound on the capped feasible recovery, not a
global optimum. Complete behavioral signatures deteriorated slightly
under adaptive allocation. Gross reset corruption stayed below 5 pp.

Mean per-token squared-chord fraction in H was 6.9995% for fixed and
5.6659% for adaptive. At fixed total chord, theta in [0, asin(min(1,r_H/r_L))]
parametrizes the allocation, with d_H=B sin(theta), d_L=B cos(theta),
B=1.5 r_L. This follows from the nonnegative circle and d_H<=1.5 r_H,
d_L<=1.5 r_L. The gradient-safe rotation is (1-c^2/(2r^2))*x +
c*sqrt(1-c^2/(4r^2))*unit_tangent; for nonzero r and a valid tangent this
preserves radius and yields chord c, including a finite derivative at c=0.
The source audit checks actual delivered geometry after FP32 cast.

The fixed comparator uses the exact MAXIMIN-03 split. Identical initial
directions, two restarts, 24 AdamW updates and full-head worst-margin
objective are used across modes. Adaptive jointly optimizes directions and
allocation; allocation-only keeps initial directions fixed. The allocation
variable has additional degrees of freedom. The observed effect does not
establish equivalence between optimal fixed and adaptive allocations.
The stronger fixed-vs-L-only contrast is descriptive in this registration.

The two matched random directions are reused across fixed and adaptive
allocations; the latter allocations are selected using recipient futures,
so these controls are conditional and not independent optimizer nulls.
Worst observed paired random contrast 0.78125 pp, uncalibrated 95/95 tail.
Four independent conditional roots, one primary, 1/128 resolution; +10 pp
floor, hypothetical +20 pp target. EvalMath's conditional power estimate
(5 roots) does not license confirmation; insufficient pilot roots, unsealed
holdout and uncalibrated shams remain blockers. Do not spend 59-root sham
calibration compute on the present subthreshold intervention.

## Reproduction and provenance
Registration d8aa90e74ef47e77d63e1fafe367e1f35ddb707b; parent MAXIMIN-03
8fd54e72a58284c3120c2e45487d3cc00c75e209. Four designated new seeds
1268401..1268404, smoke 1268499 excluded; no global seed-registry audit.
Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5; one thread. Full-checkout
network access failed DNS; executed prior verified native-source bridge
and pinned parent source. Three unit tests passed, smoke audited 43,520
endpoints. Main and replay independently audited 174,080 endpoints each,
maximum recomputed geometry discrepancy 1.5262454411413273e-7. Both runs
matched every raw NPZ hash, teacher weight hash, and all numerical root
records. Audit verifies saved geometry, exact labels, logits, and restart
selection, not independent native state execution. Main 44.778 s, replay
47.707 s excluding process startup. Hosted CI/full-checkout and cross-host
replay unverified. No GPU, downloads, protected cohorts or remote inference.

From full checkout with CPU Torch and NumPy, use fresh output directories:

    python -m unittest research.bpd_foundations.rlt_maximin04.test_experiment -v
    python -m research.bpd_foundations.rlt_maximin04.experiment --smoke --out smoke
    python -m research.bpd_foundations.rlt_maximin04.audit smoke
    python -m research.bpd_foundations.rlt_maximin04.experiment --out main
    python -m research.bpd_foundations.rlt_maximin04.audit main
    python -m research.bpd_foundations.rlt_maximin04.experiment --out replay
    python -m research.bpd_foundations.rlt_maximin04.audit replay
    python /path/to/pinned/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot main/pilot.json --report --strict --out main/preflight-report.json

EvalMath commit 814bc8f4bdac895f13c2811a204ba711503b8516, script blob
bc45006d675378ab963aae42dd3270939e25e150. Compare root and raw_sha256
records excluding wall_seconds. Offline archive contains all raw data,
source bridge, actual executed parent scripts, full receipts, audits and logs.
See compact summary and archive manifest.

## Next decision
Keep the fixed joint allocation as a simple development reference. The
near-saturated recovery at the fixed large budget has not been established;
55.66% witnessed union is far below the 80% target. A new experiment should
separate bounded search failure from the head-null constraint: compare
stronger continuation-aware optimization and a head-visible diagnostic
under the same combined dose, then quantify how much head parity must be
relaxed to deliver an adequate state. The head-visible arm is a distinct
geometry, not evidence of head-null transport. Preserve this negative
registered allocation comparison.
