# Replaying the BLC-08 cloud CPU evidence

The experiment uses Python 3.11+, curl, one CPU worker per phase, a
single in-flight request, and a two-second minimum between request
starts. The only inference route is the provider's free
`thinkingmachines/Inkling-2-Mini:peft:65536:free` ID. The API key is read
from `TINKER_API_KEY` and passed to curl on stdin. The client rejects
redirects, identity mismatches, missing provider usage and cap
violations. Completion limits include any provider-accounted reasoning.
Latency is elapsed client request time and excludes the pacing delay.
Provider serving can vary at temperature zero.

## Reproduce the exact reference

Extract this experiment from original merge commit
`da0aaf5efc3fbadfdeadf82cd27762563a966cbf`. Run from the extracted
experiment directory.

```sh
python -m unittest -v test_run.py
python run.py --backend reference --roots 8 --out /path/to/checkpoints/reference
```

The checked-in cloud reference reproduction verifies the original
runner, test and protocol Git blobs. The symbolic solver has no model
token usage. Its outputs are an implementation check.

## Run the hosted development panels

For the registered smoke, use `run.py` from commit `26f48fa` and the
current `smoke_tail.py` for the observed early-stop transport coverage.
The supplemental probes are only needed when the first inverse check
ends its cell after two calls, yielding nine registered calls. A new
smoke can reach eleven on its own. Follow its halt conditions before
launching the sweep.

```sh
python /path/to/smoke/run.py --backend inkling --roots 1 --depths 8 \
  --caps 2048 --max-requests 11 --out /path/to/checkpoints/smoke
python smoke_tail.py /path/to/checkpoints/smoke

python run.py --backend inkling --roots 8 --max-requests 2848 \
  --priority-first --out /path/to/checkpoints/dev8

python followup.py --backend inkling --panel train --out /path/to/checkpoints/train
python followup.py --backend inkling --panel size --out /path/to/checkpoints/size
python followup.py --backend inkling --panel verifier --out /path/to/checkpoints/verifier
python followup.py --backend inkling --panel sham --out /path/to/checkpoints/sham
python corruption.py --out /path/to/checkpoints/corruption
```

Run phases serially under the free-tier limits. Keep the same runner
bytes and settings when resuming an output directory. The config pins
the source and the design. Each started attempt has a durable journal
entry before transport. A start without a durable end is retained as
an unknown failure. Use the same directory to resume without sending
it again. Stop on an auth, payment, rate, identity or usage failure and
preserve the terminal receipt. The run has no fallback. The main
sweep's ceiling of 2,848 attempts is a ceiling on requests, separate
from the per-solution token budget.

## Replay reports and stage the training export offline

```sh
mkdir -p /path/to/checkpoints
tar -xzf hosted_results/receipts.tar.gz -C /path/to/checkpoints
python finish.py /path/to/checkpoints /path/to/reports \
  --evalmath ../nc09_fixed12/calibration/evalmath_preflight.py
python render_results.py /path/to/reports > /path/to/RESULTS.md
python export_datagoblin.py /path/to/checkpoints/train /path/to/export \
  --corruption-checkpoint /path/to/checkpoints/corruption \
  --zip /path/to/blc08-train.zip
```

The EvalMath command reads the pinned planner source only from the
neighboring directory. It checks the script's Git blob before invoking
strict mode. The native input records unavailable physical shams. The
behavioral repeatability input uses the same-prompt rerun as a surrogate.
The raw archive contains the exposed development and separate training
calls, including provider replies and failed attempts. Only the train
bundle is intended for DataGoblin intake.
