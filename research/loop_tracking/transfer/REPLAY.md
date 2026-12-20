# Replaying the meter transfer test

## Offline verification

Use Python 3.12 with NumPy 2.5.4 in the interpreter environment.
The isolated detector uses Python -I. The companion ZIP includes the
pinned EvalMath planner, TraceFixer schema and their licenses. Inside
the extracted folder, run

```powershell
$env:PYTHONPATH = './dependencies;./research/loop_tracking;./research/loop_tracking/blind'
python research/loop_tracking/transfer/verify_transfer.py dependencies/preflight.py
```

No GPU, adapter files, model weights, external calls or detector fitting
are needed. The verifier checks the source and six receipts, recomputes
the receiver gate, reproduces the preceding blind test scores from
the same frozen detector, reconstructs each shuffled row, runs the
detector, verifies every decision and joins scores to the wiring labels.
Version-specific floating-point differences may fail exact checks.
The two structurally null views of the original blind study have
near-zero scores whose signs are sensitive to numerical roundoff.

The ZIP contains an incremental Git bundle for the cumulative research
branch, with prerequisite f0b81303995b429b9d60b3f73bf88cec59145df2.
It also includes a patch from 4c91e23d795426614e7a317f30928943ab96d3af.
Use git bundle verify in a repo containing the base. Git commits and
the archive are local only.

## Native reproduction

Use a separate copy of the source with the parent study, the original
blind receipts, the transfer plan, source and frozen.npz, with no
transfer measurement JSON or generated projection or decision tables.
Keep original files intact. Set up the environments documented in the
[parent study](../REPLAY.md) and [blind study](../blind/REPLAY.md).
Use normal Python with assertions, the BPD root as current directory,
and add research/loop_tracking/transfer and research/loop_tracking/blind
to PYTHONPATH. Set HF_HUB_OFFLINE=1 and four OpenMP threads. Keep the
original TRACK_WORK tree with the old private fit, detector, physical
bases and router basis. Data for this run go into TRACK_WORK/transfer.
Do not reuse partial caches from a different version of the code.

Set PLANNER to the EvalMath skills/evalmath-mechinterp-power/scripts/preflight.py
from 641088594873f15eb01d3880449c56867b6d788a. Keep TraceFixer
3a148db003177b976a8715ea1a12b06f6be5b6c4 and PianoKeyNeckTie
e111ec26ea76a1c82f767af22b8e7216e8c0b51c. Use the scripts below, relative
to research/loop_tracking/transfer. Require the previous stage to succeed.
GPU steps use vramorama run with --settle 5 --wait 3600 --guard-power 60
and PyTorch 2.11.0+cu128. Use Transformers 4.51.3 for Nanbeige and 5.24.1
for Inkling.

| Stage | Runner | Script |
|---|---|---|
| Prior identity and instrument gate | CPU | binding.py PLANNER |
| Fresh receiver responses | Nanbeige 8900M | new_receiver.py |
| Independent training | Inkling 12100M | train.py |
| Shared prefix and per-fit layer replay | Inkling 9700M | new_sender.py |
| Blind scoring, two row permutations | CPU PyTorch and NumPy | score.py |
| Join and estimate | CPU | statistics_transfer.py |
| Verify | CPU | verify_transfer.py PLANNER |
| Optional diagram | CPU Matplotlib | plot.py |

Training stops at the actual input and output of the third application
of the layer-17 attention output linear. Each adapter is fitted separately
using the captured frozen features. Stopping there avoids computing
unneeded later layers for training. The original and all new fitted
adapters act only at that site. At evaluation, new_sender.py first
checks full-head parity with and without hooks. It retains the common
inputs to the third visit and executes that native layer for each
adapter and event through the next expert router. Receiver routing
uses the sign at the adapted write. The detector observes no later
sender computation. Check the actual edited write and downstream
router input against full native passes on both event settings of
the first new adapter. Full sender logits for the remaining adapters
are outside the tested endpoint.

Only low-dimensional component observations, detector coefficients,
scores, aggregate statistics, code and synthetic metadata are included.
Source and cache digests bind this experiment to recorded files.
The replay neither attests hardware execution nor proves the private
training or inference traces in zero knowledge. All test seeds become
exposed on first readout.
