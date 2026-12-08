# RLT-02: update RMS recovers part of Muon loss; joint objective improves bounded signatures

Registered before outcomes at cd88800545fc991059afdcccfe8d071bc12ea22b. Source 9f68a175060aefd31da3f4ddefcc4f92f6298ee2. Twelve fresh independently fitted TRM/symbol roots within one fixed unary algebra, 128 length-three prefixes per root, 20 continuations, 12 arms. CPU only. A1 one-step AdamW, A2 joint AdamW, M0 stock Muon joint, MC RMS-matched net update Muon joint; one L-only 60-degree edit with exact H parity. Teacher frozen; no repeated writeback or protected cohorts.

Primary MC-M0 all-six reversible correctness: 34 vs 9 of 1536, +25/1536 = +1.6276 pp, paired gain/loss 25/0, 6 positive and 6 tied roots. Descriptive 20k-draw root bootstrap 95% [+0.326,+3.385] pp, seed 1261450. Registered +10 pp gate fails. MC exceeds scalar (28), fixed (4), mean random (2.5), wrong target (2); full signature 33 vs 9; gross reset corruption 37/21504 = 0.172% <5%. These controls pass, primary floor does not. Pinned EvalMath strict exit 2, PILOT_EFFECT_BELOW_FLOOR. Observed max sham 2.34375 pp; 95/95 tolerance bound uncalibrated (minimum 59 independent roots); no sealed confirmation. Hypothetical 64-root normal-based resolution 11.02 pp conditional on science floor, not evidence of readiness. One registered comparison, secondary contrasts descriptive.

| Arm | I/X /3072 | both I/X /1536 | all six /1536 | full /1536 | reset /21504 | gross reset corruption |
|---|---:|---:|---:|---:|---:|---:|
| clean | 81 | 8 | 3 | 3 | 21341 | 0 |
| A1 | 1271 | 324 | 82 | 72 | 21284 | 149 |
| A2 | 684 | 162 | 109 | 99 | 21365 | 79 |
| M0 | 112 | 11 | 9 | 9 | 21372 | 55 |
| MC | 450 | 61 | 34 | 33 | 21423 | 37 |
| wrong_MC | 99 | 5 | 2 | 2 | 21308 | 124 |
| scalar | 349 | 42 | 28 | 23 | 21340 | 91 |
| fixed | 151 | 11 | 4 | 4 | 21376 | 65 |
| sham0 | 95 | 8 | 2 | 1 | 21368 | 53 |
| sham1 | 89 | 6 | 2 | 1 | 21375 | 50 |
| sham2 | 81 | 7 | 3 | 3 | 21361 | 56 |
| sham3 | 95 | 8 | 3 | 3 | 21344 | 67 |

Mean comparable joint train loss A1 6.0411, A2 5.6460, M0 7.7793, MC 6.1331. MC improves stock loss 21.16% with median net update multiplier 3.628 (range .802–7.877). Mean matched E/D/R RMS .00213549/.00310419/.00236919 vs stock .00066852/.00068999/.00068394. All 3456 step-matrix RMS targets delivered within 7.22e-9 absolute. MC is a modified Muon recipe, using train-only AdamW path magnitudes; total compute and trajectories differ. The residual optimizer gap persists. A2 beats A1 by 27 joint and 27 complete signatures (+1.758 pp each), while marginal I/X falls by 587. Train joint successes A1/A2/M0/MC 20/35/0/9 of 480. A2 has 7.29% train and 7.10% dev all-six success, MC 1.875% train and 2.21% dev. Low absolute training success is a central bottleneck, consistent with optimization, expressivity or the physical constraint; generalization failure alone is not established. Neither optimizer equivalence nor arbitrary-length behavioral equivalence follows.

**Next action:** stop scaling this MC-M0 contrast. First establish attainable all-six/full signatures under fixed H and 60-degree L geometry using a privileged recipient-specific direction solver, multiple prospectively fixed restarts and an explicit achieved lower bound, alongside train-only rank-four lens capacity controls. Privileged results do not select ordinary eval policy. If large attainable headroom exists, isolate parameterization and optimization; if even the diagnostic struggles, test geometry or solver limits. Keep unary algebra and CPU; no confirmation or TPU/GPU authorization. AdamW joint is current descriptive best on all-six; keep A1 as marginal accuracy comparator.

## Verification and replay

Read AGENTS.md and EvalMath skill pinned 814bc8f4bdac895f13c2811a204ba711503b8516. Local Python 3.13.5 Torch 2.10.0+cpu NumPy 2.3.5, one thread; dev 105.99 s. Same-host parallel replay (4 independent one-thread workers) 29.85 s; every raw NPZ hash, teacher/lens weight hash and root metric identical excluding times. Independent raw audit 368640 endpoints and L radius/chord 2.3842e-6 maximum; H/head parity checked in runner; optimizer trace audited for delivered RMS agreement (not independently reconstructed from per-step weight snapshots). 3/3 local unit tests, smoke passes. First session launch unavailable (StreamingExecNotEnabledContainerError); successful local process launch retained. Git DNS prevented ls-remote (Could not resolve host github.com); used previous native-source bridge in RLT01 archive, full-checkout and hosted CI unverified. Exact source blobs match remote (experiment 3bc8efb0f7e0aa0402e1ace0834bb9bfccdb617b; test be592ff46b96f189d8610eed184780dcd70cd7d8; audit d0f669683404cfa914336b469f44122efc64f607). EvalMath preflight blob bc45006d675378ab963aae42dd3270939e25e150, strict exit 2. No GPU/remote model calls. Git compact summary and planner report transcribed from local receipts; full raw data, training traces, per-word scores, fit weights hashes, logs and source bridge in chat transfer archive, locked in replay-check.json. The manifest is not a durable backup.

```sh
python -m unittest research.bpd_foundations.rlt02.test_experiment -v
python -m research.bpd_foundations.rlt02.experiment --smoke --out runs/rlt02-smoke
python -m research.bpd_foundations.rlt02.experiment --out runs/rlt02
python -m research.bpd_foundations.rlt02.audit runs/rlt02
python -m research.bpd_foundations.rlt02.experiment --out runs/rlt02-replay
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot runs/rlt02/pilot.json --report --strict
```

Compare root metrics excluding timings and all raw/weight hashes. Cross-host bit parity is unverified.