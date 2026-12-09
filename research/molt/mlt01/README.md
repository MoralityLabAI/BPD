# MLT-01: causal transport through MoLT memory

MLT-01 runs a registered CPU development experiment using the released MoLT
implementations. The largest observed mean gain is U-MoLT's **7.6823 percentage
points** over matched random edits. Every architecture's mean is below the
registered 10-point minimum. Six of twelve fits meet the clean-task fidelity
gate, and one FP32 parity gate remains failed.

Read [RESULTS.md](RESULTS.md) for the measured outcomes and
[PROTOCOL.md](PROTOCOL.md) for the frozen design. The machine-readable
[summary](results/pilot/SUMMARY.json) retains every seed. The independent
[review](REVIEW.md) reconstructs all 150 condition scores from the saved logits.

## What runs here

The adapter loads `hustvl/MoLT` at
[`16eac5a8af0ebdc72d1b1a3e38ff8fa6ddea5ac5`](https://github.com/hustvl/MoLT/tree/16eac5a8af0ebdc72d1b1a3e38ff8fa6ddea5ac5).
It exposes the fixed-loop autoregressive caches of a residual-loop baseline,
MoLT-R, MoLT-KV, and U-MoLT. All attention and forward computation use upstream
classes. The residual baseline uses `MoLTR` with depth attention disabled.

Each architecture has three fits, with 18,880 to 20,944 parameters, two loops,
and 512 training updates. A held-out prefix roster supplies 64 opposing-bit
donor/recipient pairs. After copying the last prefix position's K and V, the
runner scores all 20 unary continuations using the complete eight-token head.
Four shams match the donor edit's displacement and endpoint radius separately
for each cache component and example.

The complete-prefix donor graft is a cache replay control. K-only, V-only, and
U-MoLT encoder/decoder grafts are recorded diagnostics. The scientific unit is
the trained model seed. Continuation words remain repeated measurements.

## Install and verify

Run from the BPD repository root with Python 3.12:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r research/molt/mlt01/requirements.txt
python research/molt/mlt01/prepare_sources.py /tmp/mlt01-upstream
export MOLT_SOURCE=/tmp/mlt01-upstream
python research/molt/mlt01/verify_bundle.py
python -m unittest discover -s research/molt/mlt01 -p 'test_*.py' -v
```

The final local test receipt contains **25 passing tests**. The suite checks
causality, cache parity, the independent unary oracle, full-vocabulary scoring,
sham geometry, and failure-receipt preservation. Its architecture cases exercise
loop counts 1, 2, 4, and 8.

## Replay saved checkpoints

Copy the original receipts before replay so their manifests remain unchanged:

```bash
cp -a research/molt/mlt01/results/pilot /tmp/mlt01-replay
python research/molt/mlt01/run_registered.py --output /tmp/mlt01-replay --workers 2 --replay
python research/molt/mlt01/audit_replays.py --results /tmp/mlt01-replay
```

The first command that invokes Python returns **1** because it preserves
MoLT-KV seed 11's original parity-gate failure. The following audit separately
checks reproduction of the outputs and gate outcomes. On the recorded host,
all twelve checkpoint outputs replayed bit for bit, and that audit returned 0.

The numerical diagnostic can be replayed independently:

```bash
python research/molt/mlt01/numerical_audit.py --run /tmp/mlt01-replay/molt_kv_seed11 --output /tmp/mlt01-numerical-audit.json
```

Its receipt is [results/numerical_audit.json](results/numerical_audit.json).
The unchanged checkpoint, promoted to FP64, reduces the failed comparison's raw
readout error to approximately 4.4e-14. The original FP32 gate remains failed.

## Recompute the registered analysis

```bash
python research/molt/mlt01/analyze.py --results /tmp/mlt01-replay
```

The analysis retains every scheduled fit and returns **2** for the recorded
structural failure. Each strict EvalMath receipt also records exit 2 and
`REDESIGN_OR_PILOT_ONLY`. These are explicit research outcomes. All source and
integer score audits completed successfully. The summary's `analysis_complete`
field includes structural admission, so it remains false for this bundle.

## Repeat the frozen training recipe

```bash
python research/molt/mlt01/run_registered.py --output /tmp/mlt01-new-run --workers 2
```

This creates twelve new local fits under the same registered recipe. Preserve
their own environment and provenance. Checkpoint replay is the first verification
step for the published experiment.

## Bundle contents

`REGISTRATION.json` and `TASK_ROSTER.json` freeze the recipe and data split.
`experiment.py` performs training and interventions, while `analyze.py` audits
the raw logits and calls the pinned EvalMath planner. Each model directory holds
its checkpoint, full logits, geometry receipts, losses, metadata, file hashes,
and replay result. `MANIFEST.json` covers the complete bundle.

The CPU workflow at `.github/workflows/bpd-mlt01-cpu.yml` verifies the source
locks, runs the test suite, and replays copied checkpoints. The first
[hosted run](https://github.com/MoralityLabAI/BPD/actions/runs/48314572305) passed
its 24 tests and reproduced all 192,000 predictions and integer metrics. All
twelve models exceeded the frozen 1e-6 cross-host logit tolerance, with maximum
drift 7.43866e-5; the strict replay check remains failed. The
[hosted audit](results/hosted_48314572305/AUDIT.json) and original artifact retain
that result. A subsequent regression test separates numeric replay from the
cache parity gate. This experiment covers the short unary task and fixed-loop
schedule; GPU kernels, hybrid-decoding performance, language-model benchmarks,
and the proposed 5–10M model stage remain unexecuted.
