# JESTA-11 gym (prepared, CPU-qualified)

Parent: [JESTA-10](https://github.com/MoralityLabAI/BPD/tree/d7aa35ebc504750b3dbd81f2a5e9baea9817f483/research/jesta-10). JESTA-10 had a weak allocation effect and saturated state-KL mass; this gym compares prospective parameter-information allocation to stronger posterior-only and pooled RLS baselines, with **matched actual metric displacement**, not merely matching an allocation scalar.

Read AGENTS.md at repository root, PROTOCOL.md here, and the pinned EvalMath skill. The experiment runs on CPU with NumPy only; no GPU or model download is needed. Python 3.13.5, NumPy 2.3.5 were used for qualification. In the repository the runner resolves `../jesta-09/run.py` by SHA-256. The standalone replay bundle also includes exact `run09.py` and `preflight.py`.

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python gym.py --phase smoke --out runs/smoke
python gym.py --phase development --out runs/dev --preflight /path/to/pinned/preflight.py
```

Every output directory must be new. Capture stdout/stderr and nonzero status. The development command automatically writes receipt.json, pilot.json, preflight.json and status.json; strict EvalMath exit 2 is a recorded scientific block, not an execution error. The runner refuses an incorrect planner or generator hash. No confirmation mode exists. Use the original planner from https://github.com/MoralityLabAI/EvalMath/blob/814bc8f4bdac895f13c2811a204ba711503b8516/skills/evalmath-mechinterp-power/scripts/preflight.py .

**Qualification:** two independent CPU processes completed all 13 named checks with byte-identical smoke receipt after the final delivered-dose audit was added. Two roots, disjoint engineering-only seeds, all 11 arms executed; no scored smoke outcomes exported. No 64-root development run, hosted CI, GPU, native model training, sealed cohort or EvalMath pilot result. The fixed-feature information proxy deliberately freezes its parameter covariance reference and updates all component covariances on visible steps; this is not exact joint switching Bayesian learning. Metric-norm dose equalization can amplify weak directions. Reference cost and actual adaptive model path differ from pooled RLS; comparisons are not FLOP-matched. Temporal write selection is deferred. See protocol for complete scientific scope.

Run the full CPU development campaign from the pinned source before choosing any GPU work. Preserve every arm and strict planner output, including failures. No protected data and no automatic scale-up.
