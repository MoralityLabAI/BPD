# BAE-CONFORMAL-01

Start with [the report](REPORT.md). The inversion survives as a TV comparison. The proposed conformal explanation is unverified on native models and failed to improve the synthetic selector over its distortion ablation.

* [Mathematics, counterexamples and codec](THEORY.md)
* [Rule and prospective tests](PREDICTIONS.md) frozen in 3036475f6bac6dfc85dc12ad0111d4031d8899f1, after the three retrospective releases and before the synthetic tournament
* [Neon registration](NEON.md) for an unrun fresh replication
* [Source URLs and blob identities](sources.json) and [file digests](SHA256SUMS)

## Offline replay

Run inside this directory. Tested on Windows 11 x64, CPython 3.12.10, NumPy 2.5.4. No Torch, download, credentials, external API or GPU required. The command below verifies existing receipts without overwriting them.

```sh
python replay.py
```

It checks file digests, reconstructs audit.json from the committed evidence.json summaries, runs the unittest suite, repeats the independent differential probe, regenerates the six-arm CPU comparisons and 64-world pilot in memory, and prints the forecast ablations. Synthetic outputs compare to eight decimal places and the probe to seven. LAPACK implementations may choose different bases near ties. A drift fails the comparison. Inspect it before interpreting another environment. Exact tested runtime inputs are in the source and receipts.

For the original input audit, use a BPD checkout with the numeric manifest revisions and blobs available locally. The additional EvalMath check needs the unmodified external planner file at EvalMath commit 98008b65123f2632f3979849d2bc36db05352c18. From the BPD research folder, for sibling repository checkouts, run

```sh
python replay.py --repo ../.. --preflight ../../../EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py
```

The full check resolves 32 BPD files by exact commit and path via offline git cat-file, checks Git object and SHA-256, re-extracts only the used public summary fields, checks the Qwen lock and unchanged base hashes, and compares both JSON artifacts. It validates all BPD numeric pins, including supplemental implementation files. Keys R9–R15 are independent reading references. Web guide URLs are live, the papers are versioned, and the two external Git documents have their own immutable revision and blob. They are not consumed by the numerical replay. No sealed data, weight files, cohort generators, fixture directories or raw model traces are needed. A missing Git object fails closed. A bundle containing just these research commits does not include historical blobs.

The optional planner check verifies its Git blob after CRLF normalization and executes the equivalent of

```sh
python path/to/preflight.py --pilot pilot.json --report --strict --out path/to/new-report.json
```

Expected strict exit **2** and statistical gate **BLOCKED** are part of the negative finding. The wrapper compares the report with preflight.json and exits successfully only on the expected result. Without the external planner the standard replay checks the stored gate and regenerates its inputs, skipping the external calculation.

## Files and scope

| Code | Input → output |
|---|---|
| audit.py | pinned public summaries → evidence.json → audit.json |
| geometry.py | linear maps and metrics → scale, partial isometry, anisotropy, rank, stability and policy |
| probe.py | two-step numerical derivatives and independent block calibration → probe.json |
| observers.py, qualify.py | seeded synthetic calibration, train and development splits → synthetic.json, pilot.json and optional preflight.json |
| compare.py | synthetic.json → common-cell excess TV and top choices |
| test_research.py | executable algebra, codec, gauge, source, policy and regression checks |

Each producer's explicit `--write` mode is for intentional regeneration in a scratch copy. The fixed CPU qualification and handoff end here. Native measurements, NDIF execution, model downloads, payment, release of protected data, publishing and external contact were never run. The repository's default push instruction is superseded by the user's local-only instruction.
