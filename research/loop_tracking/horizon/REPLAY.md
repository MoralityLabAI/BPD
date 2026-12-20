# Replaying the horizon experiment

## Analysis and proof verification

Extract BPD-horizon-100.zip. Work from its root with LF source files,
Python 3.12, NumPy 2.5.4, assertions enabled and Node 22.24.0. The ZIP
includes the TraceFixer schema, pinned EvalMath planner and their licenses.
No GPU or private model is needed for replay. NumPy must be installed
in the interpreter environment because the isolated scorer uses Python -I.

```powershell
$env:PYTHONPATH = './dependencies;./research/loop_tracking;./research/loop_tracking/blind;./research/loop_tracking/transfer;./research/loop_tracking/multi'
$env:OPENBLAS_NUM_THREADS = '3'
$h = (Resolve-Path './research/loop_tracking/horizon').Path
python "$h/test_windows.py"
python "$h/verify_horizon.py" dependencies/preflight.py
```

This recomputes the preflight, cohort and grouping checks, all 358,400
pair margins twice, the complete enumeration, corrected comparisons,
mixed-adapter control, all 100 canonical paths and the 11,200 sign checks.
It checks proof artifact digests only. To execute the proof verifier
and compare fresh compiled circuit hashes, also run

```powershell
$build = (New-Item -ItemType Directory -Path './proof-check-build').FullName
Copy-Item -LiteralPath "$h/package.json","$h/package-lock.json","$h/counts.circom","$h/proof.cjs" -Destination $build
Push-Location $build
npm ci --ignore-scripts --no-audit --no-fund
node node_modules/circom2/cli.js counts.circom --r1cs --wasm --O2 -l node_modules
Pop-Location
python "$h/verify_horizon.py" dependencies/preflight.py --build $build
```

Use npm ci --offline with the same flags if all pinned packages are
cached. Package installation on an empty cache needs the npm registry.
The ZIP contains the lockfile, public verification key, proofs, code and
synthetic openings. The generated proving key and setup material remain
outside the bundle. The verification key is specific to this experiment.

For fresh **development** proofs, use a new build directory with the
same compiler steps and copy setup.cjs there. From that build directory
run node setup.cjs. Copy the new vk.json, paths.json and paths.jsonl
into a fresh evidence directory. Run node proof.cjs prove EVIDENCE
and then node proof.cjs verify EVIDENCE with that directory's absolute
path. Each new setup changes the keys. Keep the original evidence intact.
See [the exact relation and trust boundary](HYPOTHESES.md).

## Native reproduction

Use a separate reproduction copy, retaining the prior experiments and
private caches from [the preceding study](../multi/REPLAY.md). Start
with just the new source files and protocol, without horizon receipts,
observations, margins, paths, proof files or an existing TRACK_WORK/horizon.
Use the BPD checkout root as current directory. Include the root,
research/loop_tracking, its multi, transfer and blind subdirectories,
TraceFixer/src and PianoKeyNeckTie's research/nanbeige43_bitagent
directory on PYTHONPATH. Keep PKNT_ROOT, TRACK_WORK, NANBEIGE_LOCAL,
INKLING_LOCAL, HF_HUB_OFFLINE=1, OMP_NUM_THREADS=4 and
OPENBLAS_NUM_THREADS=3 as in the preceding run.

The planner is EvalMath 641088594873f15eb01d3880449c56867b6d788a.
Use TraceFixer 3a148db003177b976a8715ea1a12b06f6be5b6c4 and
PianoKeyNeckTie e111ec26ea76a1c82f767af22b8e7216e8c0b51c. Run scripts
by path from research/loop_tracking/horizon, with PLANNER set to the
EvalMath preflight.py path. The first script locks the frozen head
and window rule. Stop on a failed check.

| Order | Script | Environment |
|---|---|---|
| 1 | protocol.py PLANNER | CPU |
| 2 | train_horizon.py | Inkling 12100M |
| 3 | rx_horizon.py | Nanbeige 8900M |
| 4 | tx_horizon.py | Inkling 9700M |
| 5 | score_windows.py | PyTorch 2.15 CPU |
| 6 | estimate.py | CPU |
| 7 | trajectories.py | CPU |
| 8 | mechanism.py | CPU, exploratory |
| 9 | setup.cjs and proof.cjs as above | Node |
| 10 | certify.py BUILD | CPU and Node |
| 11 | verify_horizon.py PLANNER --build BUILD | CPU and Node |
| 12 | plot_windows.py | Matplotlib |

Use vramorama run with the indicated GPU leases, --settle 5 --wait 3600
--guard-power 60 and PyTorch 2.11.0+cu128. Transformers was 4.51.3 for
Nanbeige and 5.24.1 for Inkling. Keep the prior receiver axis, detector,
both earlier adapter banks and all physical bases. The observed study
is now exposed. New confirmatory tests need fresh data.

## Local transfer

The Git bundle requires f0b81303995b429b9d60b3f73bf88cec59145df2.
Use git bundle verify in a checkout containing that base. The incremental
patch horizon.patch begins at 5f86c1a010a24c738ddc5a7bf6629bcbbe10e6c5.
START.md records the final local branch and commit. SHA256SUMS covers
the archive contents except itself. No GitHub push or hosted evaluation
was performed.
