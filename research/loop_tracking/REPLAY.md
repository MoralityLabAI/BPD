# Reproduction and handoff

## CPU verification

The companion ZIP contains this study, a Git increment, the licensed
TraceFixer schema module and EvalMath planner. From the unzipped folder
use Python 3.12 with NumPy. The verifier reads compressed per-world
sufficient statistics without pickle, verifies content hashes, reconstructs
both development gates, refits the low-rank forecasts, replays every
reported result and checks the family of numerical bounds.

```powershell
$env:PYTHONPATH = './dependencies'
python research/loop_tracking/verify.py --planner dependencies/preflight.py
```

In the original checkout substitute the TraceFixer src directory for
dependencies and point --planner at the pinned EvalMath script below.
The standalone verifier requires no torch import. Test modules additionally
use pytest and PyTorch. The loader test requires Transformers 5.24.1.

The bundle is incremental to BPD f0b81303995b429b9d60b3f73bf88cec59145df2.
Use `git bundle verify` from a clone with that base commit. Inspect the
branch and verify its head against the handoff before importing. No
upstream write, hosted inference or PR is part of this handoff.

## Native rerun

The inputs include local weights and a prior fitted Nanbeige axis. They
stay outside Git. Native reruns should use a separate fresh output copy of
the study source with no prior result files. Keep the original receipts
intact. The scripts refuse to overwrite receipts. Use normal Python without
-O since experimental preconditions include assertions. Use the frozen
PianoKeyNeckTie handoff layout so native.py can find its manifest.

| Input | Revision or binding |
|---|---|
| PianoKeyNeckTie | e111ec26ea76a1c82f767af22b8e7216e8c0b51c |
| TraceFixer | 3a148db003177b976a8715ea1a12b06f6be5b6c4 |
| EvalMath | 641088594873f15eb01d3880449c56867b6d788a |
| Inkling checkpoint | PROTOCOL.md and sender-cal.json |
| Nanbeige checkpoint | 2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12 |
| quote43.safetensors | b6e6c5fd0e0e524ec8e38fbee33a069cbb33d7f470e311e62f067514ca7f8e7d |

The axis file is the original frozen PKNT fit.py output, in the parent of
NANBEIGE_LOCAL. Only its axis tensor is read. Use the prior research
folder's REPLAY.md for its provenance and local recovery. Recreating the
whole file may yield a different byte hash even for equivalent tensors.
Do not treat an unverified replacement as this experiment.

Use PyTorch 2.11.0+cu128 for GPU inference. The two checkpoints require
different local Transformer imports. Set INKLING_LOCAL, NANBEIGE_LOCAL,
TRACK_WORK, HF_HOME and HF_HUB_OFFLINE=1. Include the BPD root,
research/loop_tracking, TraceFixer/src and the PKNT
research/nanbeige43_bitagent directory on PYTHONPATH. Prepend the pinned
4.51.3 environment only for receiver.py. The sender uses 5.24.1.
Use four OpenMP threads. Invoke GPU steps via a local vramorama lease,
with 8900M for receiver.py and 11800M for sender.py. For example from BPD

```powershell
vramorama run --vram 11800M --owner bpd-track --settle 5 --wait 900 --guard-power 60 -- $gpu -u research/loop_tracking/sender.py cal
```

For the CPU steps use the project PYTHONPATH, NumPy and CPU torch.
The planner path is EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py.
Run these scripts in sequence with the indicated runner. Review each gate
and require READY_FOR_CONFIRMATION before moving on. Predictions must
exist before opening fresh test measurements. Repeating the same public
seeds reproduces an already disclosed experiment.

| Runner | Script and arguments relative to research/loop_tracking |
|---|---|
| GPU 4.51.3 | receiver.py cal |
| CPU | gate.py instrument PLANNER |
| GPU 5.24.1 | sender.py cal |
| CPU | gate.py gate PLANNER |
| CPU | factors.py sender cal, then factors.py receiver cal |
| CPU | forecast.py |
| GPU 5.24.1 | sender.py test |
| GPU 4.51.3 | receiver.py test |
| CPU | factors.py sender test, then factors.py receiver test |
| CPU | results.py, then verify.py --planner PLANNER |

The GPU stages save model-derived activation caches, the adapter and
readout coefficients under TRACK_WORK. The CPU factors stage reads them
locally and publishes only aggregate per-pair numerical observations in
NPZ files. These preserve scores for independent arithmetic verification.
TraceFixer receipts bind the raw cache digests and the active source.
Replay validates the recorded arithmetic, with no attestation of hardware,
model execution, training provenance or zero-knowledge property.
