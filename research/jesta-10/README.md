# JESTA-10: information allocation and component fixed points

Development-only result, 2026-12-14. Protocol and source locks frozen at 828309c8e3f0eae79d859934e687716d84f3d0cb before scoring. Based on JESTA-09 d506b1b4aac5854ab4785a32722840bcffac5c75. 64 independent fresh dynamics/sensor templates, 256 disjoint fit worlds, 128 fresh nominal/shifted development worlds, 11 arms, 405,504 state estimates (288 scored transitions/root/condition/arm). No GPU, pretrained weights, protected cohorts, external spending, or confirmation. This is a classical IMM prototype, not the full neural JESTA architecture.

## Design

Nine fixed slots (global fit plus eight source episode regressions). Source training boundaries available; no cues consumed, new slot writes, or true development boundaries used by the bank. Each component adapts using its own one-step smoothed expected statistics F=E[f f^T | o,j], Y=E[x_next f^T | o,j] anchored at its current operator:

    Delta M = alpha (Y-MF) (alpha F+6G)^(-1).

Euclidean per-component Frobenius cap .05; no gauge-invariant clipping claim. Single-step statistics, not cumulative EM. Separate frozen IMM computes post-observation joint KL between predicted and posterior approximate beliefs:

    D = KL(q || p) + sum_j q_j D_j,
    D_j = KL(N(m_j+,V_j+) || N(m_j-,V_j-)).
    b = min(1,D) on observed steps; b=0 at blackouts.
    alpha_j = b q_j D_j / sum_k q_k D_k.

Posterior-only uses b q_j. Two shams independently permute the same allocation entries across slots at each step; shared frozen reference, bank size, update opportunities, allocation multiset and mass, separate adaptive trajectories. Actual operator displacement differs. Reference costs another nine branches per step, in addition to nine adaptive branches (18 vs one global branch). No equal latency claim. Always and observed use their own posterior weights; pooled RLS is prior JESTA-09 decayed-statistic baseline, pooled_gate uses one branch and same reference mass.

## Results

| Arm | Nominal all-state MSE | Shifted all-state MSE | Shifted early MSE | Shifted early bounded loss |
|---|---:|---:|---:|---:|
| Global KF | .346055 | .457933 | .454439 | .798137 |
| Pooled posterior RLS | .280223 | .399359 | .402432 | .783188 |
| Privileged true-mode KF | .005169 | .006304 | .006226 | .104720 |
| Frozen IMM bank | .353340 | .471463 | .475731 | .803686 |
| Component always | .288848 | .417819 | .431825 | .789661 |
| Component observed-only | .288848 | .417819 | .431825 | .789661 |
| Reference posterior-only | .291010 | .418545 | .432550 | .789733 |
| Information allocation | .290289 | .417656 | .431500 | .789455 |
| Allocation shuffle0 | .301415 | .425780 | .434535 | .792071 |
| Allocation shuffle1 | .301958 | .426111 | .434801 | .792127 |
| Single-model gated update | .297410 | .407032 | .412380 | .782853 |

All ten predeclared contrasts, comparator minus info early bounded loss MSE/(MSE+.05), except nominal_sham on nominal data. Descriptive root bootstrap, all exposed; no confirmatory inference.

| Contrast | Mean | Positive roots | 95% root bootstrap |
|---|---:|---:|---|
| always | +.00020565 | 37/64 | [-.00009376,.00050932] |
| frozen_bank | +.01423144 | 64/64 | [.01223602,.01614111] |
| global | +.00868179 | 48/64 | [.00581113,.01168749] |
| nominal_sham | +.00546235 | 51/64 | [.00359121,.00743142] |
| observed | +.00020565 | 37/64 | [-.00009376,.00050932] |
| oracle_mode | -.68473493 | 0/64 | [-.69376458,-.67569408] |
| pooled_gate | -.00660195 | 18/64 | [-.00910013,-.00408573] |
| posterior | +.00027829 | 47/64 | [.00018718,.00036942] |
| primary (shuffle mean) | +.00264406 | 45/64 | [.00155762,.00374136] |
| rls | -.00626728 | 17/64 | [-.00903428,-.00338159] |

Information allocation improves shifted raw all-state MSE 8.80% relative to global KF, while pooled RLS leads in both conditions. Mean delivered cumulative Frobenius displacement on shift: info 16.547623, shuffle0 17.095047, shuffle1 17.084081, posterior 16.107206. Matching scalar allocation mass does not match displacement. Primary effect +.002644059 below scientific .02 and calibrated sham .0064045638. Exact pilot and pinned EvalMath result committed; strict exit 2, PILOT_EFFECT_BELOW_FLOOR, BLOCKED (heldout_unsealed, pilot_effect_not_above_mechanistic_variation_floor). Sham 95/95 rank64; target .08; hypothetical 128-root resolution .02144950. No confirmation or scale-up authorization. Shams are not exact population primary-null draws.

## Component no-observation fixed point

For a component predictive transition x_next=M_j f+noise with E[noise f^T | j]=0, when no new observation or conditioning evidence is supplied,

    Y_j = M_j F_j,
    Delta M_j = 0.

This holds after IMM mixing when moments are conditional on the same current component/anchor. Prior belief evolution is allowed. Pooled or stale moments need not satisfy the identity. In the executed feedback paths, max absolute blackout residual Y-MF was 7.10543e-15; every blackout increment below 1e-10. Always vs explicit observed-only estimates agree to 1.86517e-14 nominal, 8.88178e-15 shifted. This is a numerical engineering witness for the conditional fixed point, not prediction-accuracy evidence. Update cap .05 held up to rounding; current clipping is Euclidean.

## Post-pilot saturation audit

All 13,467 nominal and 6,806 shifted observed root-steps saturate b=1. Min visible KL 1.871939 nominal, 2.072556 shifted; max blackout KL 6.08e-16 across 28,879 blackouts. Max per-step sham mass discrepancy 4.44e-16. Mean visible L1 difference in info vs posterior allocations .057954/.066768. Thus the gate is temporally equivalent to observed-only under the frozen reference on this generator. Only allocation changes among those arms. This explains the weak incremental result without establishing a general impossibility.

State information and parameter information differ. If theta=vec(M) has Gaussian prior covariance Lambda and an observation y=A theta+e with A=f^T kron C for fixed feature f and sensor C, independent Gaussian e covariance R, then

    I(theta;y | f) = .5 log det(I + Lambda^(1/2) A^T R^(-1) A Lambda^(1/2)).

With a known operator (Lambda=0), parameter information is zero even if observing a broad uncertain state yields a large state KL. The identity follows from the Gaussian entropy difference; uncertain/correlated features require an explicit joint model or approximation. Proposed JESTA-11: compare prospective parameter information (per-component covariance) to simple observed/posterior allocation and pooled RLS with matched displacement, branch count and observation dose; derive metric-aware clipping and update once, then investigate bank diversity. This proposed parameter controller is not implemented here.

## Reproducibility

Python 3.13.5, NumPy 2.3.5, x86_64 Linux, single BLAS/OMP thread. First run success; second full CPU process byte-identical receipt. All ten named checks in run.py passed, including covariance, posterior, matched allocations, blackout fixed point, reference parity, suffix causality, exact same-path replay and update cap. Post-pilot audit success. Compact verifier passed 7,040 quantized root scores and exact pilot. No cross-host replay, hosted CI, GPU, neural fit or confirmation.

Repository carries all 64 roots' five arm metrics in roots_delta.b64, exact primary/sham pilot, planner output, source, audit and hashes. Decode base64, XZ/LZMA, little-endian int16, reshape (2,11,64,5); cumulative sum on arm axis, divide by 10,000. Condition order nominal/shift; arm order in verify_compact.py; metric order early bounded, all bounded, early raw MSE, all raw MSE, blackout raw MSE. Full-precision raw receipt (including stream hashes and all per-root diagnostic arrays) is SHA256-locked in MANIFEST.json and regenerates from source; compressed full receipt is in the separate downloadable replay archive, not committed here. Archive contains exact run09.py dependency and pinned preflight.py. No external storage upload asserted.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python run.py > receipt.json
    python verify_compact.py
    python audit.py > audit_replay.json
    python /path/to/pinned/preflight.py --pilot pilot.json --strict --report > preflight_replay.json
    sha256sum receipt.json audit_replay.json preflight_replay.json

EvalMath source: MoralityLabAI/EvalMath commit 814bc8f4bdac895f13c2811a204ba711503b8516, skills/evalmath-mechinterp-power/scripts/preflight.py. Expected strict status 2. Exact source and output SHA256 in manifest. All outcomes remain development-only.
