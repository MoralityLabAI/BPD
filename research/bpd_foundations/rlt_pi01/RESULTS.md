# RLT-PI-01: default Prime Muon ties stock; matched Prime modestly improves

Registered at fc2e63b0ebbc98991e785e2024d360ac6c85533a before new optimizer outcomes. Parent RLT02 33172d1b124402d9cb1d1a88189d51f02ee212f2. All 12 already-exposed RLT02 development roots, exact matched teacher hash, symbol mapping, H/L/labels and clean logits. One 60-degree L-only edit, same 532-parameter lens, 96 full-batch steps, lr .004, wd .01, joint loss. PI is the eager single-device unpartitioned 2D CPU adaptation of Prime RL v0.12.0 (commit 0c846e03b025a65b3c9a62a439f547a48ecc938a, upstream source blob 2765af2357a9413b338de5391b80ee4966d39720, exact source and Apache-2.0 license archived in upstream/). PIMC modifies its net step to match the saved A2 training-only per-matrix RMS. Neither the full upstream package nor its compiled/distributed GPU path was executed. The adapter arithmetic was transcribed from the upstream local matrix path; direct class parity remains unverified. This is an engineering extension of exposed development data, not fresh prospective model evidence.

## Primary and descriptive outcomes

Primary PI minus M0 all-six joint success: 9 vs 9 /1536, +0.0 pp, 0 gains and 0 losses, all 12 roots tied. Same successful recipients. Falls below +10 pp floor; default PI also fails scalar and full-signature improvement vetoes. Strict EvalMath exit 2, NO_POSITIVE_PILOT_SIGNAL; observed worst sham 2.34375 pp; uncalibrated 95/95 tolerance floor, unsealed confirmation, zero-variance pilot prevents power extrapolation. One primary comparison; all other contrasts descriptive.

| Arm | I/X /3072 | both I/X /1536 | all six /1536 | full /1536 | reset /21504 | gross reset corruption |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 1271 | 324 | 82 | 72 | 21284 | 149 |
| A2 | 684 | 162 | 109 | 99 | 21365 | 79 |
| M0 | 112 | 11 | 9 | 9 | 21372 | 55 |
| MC | 450 | 61 | 34 | 33 | 21423 | 37 |
| PI | 130 | 11 | 9 | 9 | 21374 | 57 |
| PIMC | 512 | 80 | 43 | 38 | 21405 | 41 |
| wrong_PI | 88 | 4 | 1 | 1 | 21351 | 79 |
| wrong_PIMC | 96 | 5 | 2 | 2 | 21244 | 174 |
| scalar | 349 | 42 | 28 | 23 | 21340 | 91 |
| fixed | 151 | 11 | 4 | 4 | 21376 | 65 |
| clean | 81 | 8 | 3 | 3 | 21341 | 0 |
| sham0 | 95 | 8 | 2 | 1 | 21368 | 53 |
| sham1 | 89 | 6 | 2 | 1 | 21375 | 50 |
| sham2 | 81 | 7 | 3 | 3 | 21361 | 56 |
| sham3 | 95 | 8 | 3 | 3 | 21344 | 67 |

PIMC vs MC: 43 vs 34 all-six (+0.586 pp, 15 gains/6 losses; three positive, two negative, seven tied roots), full 38 vs 33 (+0.326 pp), marginal I/X 512 vs 450 (+2.018 pp). Descriptive 20k-draw root bootstrap 95% [-0.521,+1.758] pp. Gross reset corruption 41/21504 vs 37/21504. Final mean joint loss M0 7.77928, PI 7.55976, MC 6.13315, PIMC 5.92417, A2 5.64603. Mean train all-six success M0/PI 0/480; MC 9/480; PIMC 13/480; A2 35/480. Default PI net update RMS remains approximately 0.00078 per matrix, well below A2 0.00214–0.00310. Median PIMC multiplier 3.2645. Matched recipes improve convergence but learned joint success remains low. No intrinsic optimizer superiority claim. Preserve Prime option as a secondary engineering control. Stop scaling the default substitution and prioritize attainable recipient-specific recovery with fixed geometry; no GPU/confirmation.

## Verification and limitations

CPU Python 3.13.5, Torch 2.10.0+cpu, NumPy 2.3.5. Four independent one-thread processes; dev 27.71 s, replay 25.63 s. All 12 new raw hashes, root scores and weights identical excluding fit times. 3/3 adapter unit tests, smoke pass (two steps on first exposed root, excluded), audit 122880 new endpoints, maximum radius/chord error 1.4305e-6, maximum matched RMS mismatch 6.2864e-9 (3456 step-matrix comparisons). H/head parity runner-checked; audit independently recomputed raw scores and L geometry, matched traces not reconstructed from snapshots. Old logits and traces hash-locked; prior archive SHA256 in replay-check.json. Full checkout unavailable due DNS (Could not resolve host raw.githubusercontent.com); direct upstream file transfer to runtime also blocked by web/download availability. Exact upstream source/Apache license stored remotely, adapter, experiment, audit and test files remote blob hashes matched local. Initial streaming process launch failed with StreamingExecNotEnabledContainerError; successful local subprocess launch. No hosted CI or upstream class parity claimed. No GPU, protected data, or confirmation cohort used. Compact Git receipts transcribed from the full local artifacts; archive manifest and SHA locked, archive requires prior RLT02 archive (extract its dev/), no external durable raw backup asserted.

## Replay

From full checkout with CPU Torch 2.10 and the prior RLT02 dev artifacts, or extract the PI archive into the same directory as the original RLT02 archive. Run:

    python -m unittest research.bpd_foundations.rlt_pi01.test_prime -v
    python -m research.bpd_foundations.rlt_pi01.experiment --prior dev --out pi-smoke --smoke
    python -m research.bpd_foundations.rlt_pi01.experiment --prior dev --out pi-dev
    python -m research.bpd_foundations.rlt_pi01.audit pi-dev dev
    python -m research.bpd_foundations.rlt_pi01.experiment --prior dev --out pi-replay
    python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot pi-dev/pilot.json --report --strict

Use empty output directories and retain exit 2. EvalMath pin 814bc8f4bdac895f13c2811a204ba711503b8516 (preflight blob bc45006d675378ab963aae42dd3270939e25e150). Full local source bridge included in archive. Prior receipt SHA256 b1e5868819f323d42d54ab93737fd1049c0a3b745d934cd4bbcc6875101d17c4. Cross-host byte parity untested; fail on teacher mismatch instead of treating mismatched baselines as paired. Parallel command in archive: python parallel_pi.py pi-dev; python parallel_pi.py pi-replay. Verify actual upstream optimizer's uncompiled local step against the adapter before describing it as a package-level run.
